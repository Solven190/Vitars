//! The preemptive cooperative scheduler: many guest threads sharing
//! one guest address space, run one-at-a-time on a single OS thread
//! and switched at their blocking points, over the Dynarmic CPU
//! engine. All the discipline (priority, deadlock/timed-wait, frame
//! counting) is in `vitars_core::sched`; this module stands the
//! engine and the main thread up and delegates.
//!
//! Cooperative and single-threaded by default: only one guest thread
//! runs at any instant, a thread yields control only at a host call
//! (a blocking primitive, or a tick-quantum preemption), and
//! scheduling is deterministic - the same inputs drive the same
//! interleaving, which every scripted run, capsule and test depends
//! on. `VITARS_SMP` opts into the parallel loop instead (see
//! [`crate::smp`]): up to the guest core count resumed at once on
//! worker threads, every scheduling decision still made serially by
//! the coordinator, interleaving no longer deterministic.
//!
//! # The switch points
//! Each host call returns an [`SvcOutcome`]. [`Continue`] keeps the
//! thread running; [`Block`] parks it until another thread wakes it;
//! [`Flip`] is a display frame boundary (and the only thing that
//! counts one - [`Reschedule`] is the voluntary yield that does
//! not); [`ThreadExit`] ends just this thread; [`Halt`] ends the
//! whole process. Thread creation and wakeups are side channels the
//! host and scheduler agree on through
//! [`ImportDispatch::take_spawns`] / [`take_wakes`].
//!
//! [`SvcOutcome`]: vitars_core::SvcOutcome
//! [`Continue`]: vitars_core::SvcOutcome::Continue
//! [`Block`]: vitars_core::SvcOutcome::Block
//! [`Flip`]: vitars_core::SvcOutcome::Flip
//! [`Reschedule`]: vitars_core::SvcOutcome::Reschedule
//! [`ThreadExit`]: vitars_core::SvcOutcome::ThreadExit
//! [`Halt`]: vitars_core::SvcOutcome::Halt
//! [`take_wakes`]: ImportDispatch::take_wakes

use std::sync::{Arc, Mutex};

use vitars_core::ImportDispatch;
use vitars_core::sched::Scheduler;
use vitars_dynarmic::engine::DynarmicEngine;
use vitars_loader::Extern;

use crate::RunError;

/// The scheduler verdict is shared policy; re-export it so
/// `vitars_native`'s public path (`threaded::RunReport`) is
/// unchanged.
pub use vitars_core::sched::RunReport;

/// Fuel a thread may retire before it yields back to the scheduler
/// even without a host call, in the runtime's fuel units (converted
/// to Dynarmic ticks by [`dynarmic_quantum_ticks`]). It is the
/// runtime's [`QUANTUM_FUEL`] rather than a number of its own,
/// because the same constant is the denominator the game clock
/// prices guest work against.
///
/// [`QUANTUM_FUEL`]: vitars_core::host_calls::QUANTUM_FUEL
const DEFAULT_QUANTUM_FUEL: u64 = vitars_core::host_calls::QUANTUM_FUEL;

/// Headroom reserved above the main thread's initial stack pointer,
/// below the top of the guest region. ELF/crt startup and some libc
/// routines address memory at and just above the initial SP (the
/// argc/argv/env/auxv block a kernel would have placed there, plus
/// large formatting scratch buffers), so putting SP exactly at the
/// region end (`base + mem_bytes`) makes those touches run one past
/// the last valid byte and trap. This guard gives them valid slack.
/// Spawned threads get their own allocated stacks and do not need it.
const MAIN_STACK_HEADROOM: u32 = 0x0010_0000; // 1 MiB

/// The main thread's initial stack pointer: the top of the guest
/// region minus the startup headroom, 16-byte aligned (AAPCS at a
/// public entry).
fn main_stack_top(base: u32, mem_bytes: u32) -> u32 {
    // A small raw image may be no larger than the headroom itself;
    // never put the stack below the region.
    let headroom = MAIN_STACK_HEADROOM.min(mem_bytes / 2);
    base.wrapping_add(mem_bytes).wrapping_sub(headroom) & !0xF
}

/// A preemptive multi-thread guest run on Dynarmic: a thin front for
/// the shared [`Scheduler`] policy, which owns the thread table and
/// the scheduling loop.
pub struct ThreadedScheduler<H: ImportDispatch + Send + 'static> {
    inner: Box<Scheduler<DynarmicEngine<H>, H>>,
    /// Guest threads resumed at once when SMP is on; `None` is the
    /// deterministic baton, the default on every host.
    smp_cores: Option<usize>,
}

/// Warn when a knob asks for an engine this build does not carry, so
/// a set knob never silently does nothing.
/// The Dynarmic code cache a backend gets:
/// `VITARS_CODE_CACHE_MB` clamped to the backend's own
/// bounds, else its 32 MiB default. Logged once, since
/// the resident cost is this times live plus pooled
/// backends and a phone log must name the arm it ran.
fn code_cache_size() -> usize {
    use vitars_dynarmic::backend::{DEFAULT_CODE_CACHE, MAX_CODE_CACHE, MIN_CODE_CACHE};
    static ONCE: std::sync::Once = std::sync::Once::new();
    let size = vitars_core::knobs::var("VITARS_CODE_CACHE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|mb| (mb * 1024 * 1024).clamp(MIN_CODE_CACHE, MAX_CODE_CACHE))
        .unwrap_or(DEFAULT_CODE_CACHE);
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::status",
            "dynarmic code cache {} MiB per backend",
            size / (1024 * 1024)
        );
    });
    size
}

fn warn_ignored_engine_knobs() {
    let value = vitars_core::knobs::var("VITARS_DYNARMIC").ok();
    let off = matches!(
        value.as_deref().map(str::trim),
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
    );
    if off {
        tracing::warn!(
            target: "vitars::status",
            "VITARS_DYNARMIC=0 is set but Dynarmic is the only engine; using Dynarmic"
        );
    }
}

/// Convert fuel to Dynarmic guest-instruction ticks at the same
/// preemption interval.
fn dynarmic_quantum_ticks(quantum_fuel: u64) -> u64 {
    const QUANTUM_ARM: u128 = 506_586;
    let ticks = (quantum_fuel as u128).saturating_mul(QUANTUM_ARM)
        / vitars_core::host_calls::QUANTUM_FUEL as u128;
    u64::try_from(ticks).unwrap_or(u64::MAX).max(1)
}

/// Deduplicate linked stubs for Dynarmic. Identical repeats are
/// harmless; conflicting wiring is a construction failure, never a
/// silent choice.
fn dynarmic_stubs(
    linked: &vitars_core::link::LinkedProgram,
) -> Result<(Vec<(u32, u32)>, Vec<(u32, u32, bool)>), String> {
    use std::collections::HashMap;
    // Stub and target addresses may carry the Thumb bit; the
    // engine traps on the even address, so normalize before any
    // conflict check (an odd extern and an even redirect at the
    // same stub are the same stub). Nothing is patched into guest
    // memory, so a stub at redirect+4 is an ordinary neighbour.
    let mut externs: HashMap<u32, u32> = HashMap::new();
    for e in &linked.externs {
        let index = e.import;
        if index as usize >= linked.imports.len() {
            return Err(format!(
                "extern at {:#x} has import index {index} out of range",
                e.addr
            ));
        }
        let addr = e.addr & !1;
        match externs.get(&addr) {
            Some(&old) if linked.imports[old as usize] != linked.imports[index as usize] => {
                return Err(format!("conflicting externs at {:#x}", e.addr));
            }
            Some(_) => {}
            None => {
                externs.insert(addr, index);
            }
        }
    }
    let mut redirects: HashMap<u32, (u32, bool)> = HashMap::new();
    for r in &linked.redirects {
        let addr = r.addr & !1;
        if externs.contains_key(&addr) {
            return Err(format!("extern and redirect share stub {:#x}", r.addr));
        }
        let target = (r.target & !1, r.thumb || r.target & 1 != 0);
        match redirects.get(&addr) {
            Some(&old) if old != target => {
                return Err(format!("conflicting redirects at {:#x}", r.addr));
            }
            Some(_) => {}
            None => {
                redirects.insert(addr, target);
            }
        }
    }
    let mut externs: Vec<_> = externs.into_iter().collect();
    externs.sort_unstable();
    let mut redirects: Vec<_> = redirects
        .into_iter()
        .map(|(addr, (target, thumb))| (addr, target, thumb))
        .collect();
    redirects.sort_unstable();
    Ok((externs, redirects))
}

impl ThreadedScheduler<vitars_core::VitaEnv> {
    /// Retail boot shared by Android, desktop and the playbook
    /// tools: stand the linked title up on Dynarmic. A construction
    /// failure is the boot error - there is no second engine to fall
    /// back to, and pretending otherwise would hide a broken title
    /// behind a missing backend.
    pub fn from_linked_auto(
        linked: &vitars_core::link::LinkedProgram,
        host: vitars_core::VitaEnv,
        quantum_fuel: u64,
        smp: bool,
    ) -> Result<(Self, Vec<(u32, u32)>), RunError> {
        warn_ignored_engine_knobs();
        let (mut sched, stubs) = Self::from_linked_dynarmic(linked, host, quantum_fuel)
            .map_err(|(_, why)| RunError::Engine(format!("Dynarmic construction failed ({why})")))?;
        if smp {
            sched.enable_smp(vitars_core::host_calls::guest_cores());
        }
        Ok((sched, stubs))
    }
}

impl<H: ImportDispatch + Send + 'static> ThreadedScheduler<H> {
    /// Stand up a preemptive run of a raw image: `code` loaded at
    /// `base`, main thread at `entries[0]` (Thumb per `thumb`), the
    /// image seeded into shared guest memory of `mem_bytes`.
    /// `externs` wires the guest's import stubs to dense host
    /// indices; further entries need no registration, Dynarmic
    /// compiles on demand and thread entries are reached as code
    /// pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code: &[u8],
        base: u32,
        thumb: bool,
        entries: &[u32],
        externs: &[Extern],
        mem_bytes: u32,
        host: H,
    ) -> Result<ThreadedScheduler<H>, RunError> {
        Self::with_quantum(
            code,
            base,
            thumb,
            entries,
            externs,
            mem_bytes,
            host,
            DEFAULT_QUANTUM_FUEL,
        )
    }

    /// Like [`new`](Self::new) with an explicit fuel quantum (the
    /// preemption granularity, and the knob tests use to force fine
    /// interleaving).
    #[allow(clippy::too_many_arguments)]
    pub fn with_quantum(
        code: &[u8],
        base: u32,
        thumb: bool,
        entries: &[u32],
        externs: &[Extern],
        mem_bytes: u32,
        host: H,
        quantum_fuel: u64,
    ) -> Result<ThreadedScheduler<H>, RunError> {
        let Some(&entry) = entries.first() else {
            return Err(RunError::Engine("raw image has no entry".into()));
        };
        let extern_pairs: Vec<(u32, u32)> = externs.iter().map(|e| (e.addr, e.import)).collect();
        let host = Arc::new(Mutex::new(host));
        let engine = DynarmicEngine::new(
            code,
            base,
            mem_bytes,
            &extern_pairs,
            &[],
            &[],
            thumb,
            host.clone(),
            dynarmic_quantum_ticks(quantum_fuel),
            code_cache_size(),
            256,
        )
        .ok_or_else(|| RunError::Engine("Dynarmic engine construction refused".into()))?;
        let entry = if thumb { entry | 1 } else { entry };
        let main = engine
            .spawn_main(
                entry,
                main_stack_top(base, mem_bytes),
                vitars_core::host_calls::MAIN_THID,
                vitars_core::host_calls::DEFAULT_THREAD_PRIORITY,
            )
            .ok_or_else(|| RunError::Engine("Dynarmic main thread construction refused".into()))?;
        Ok(ThreadedScheduler {
            inner: Box::new(Scheduler::new(engine, host, main)),
            smp_cores: None,
        })
    }

    /// Stand up a preemptive run of a multi-module linked title on
    /// Dynarmic: every `module_start` in load order, then the eboot
    /// entry, on the main thread. Returns the scheduler and the
    /// stub list, which is empty - Dynarmic traps stubs on fetch
    /// instead of stubbing unlifted functions.
    pub fn from_linked(
        linked: &vitars_core::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
    ) -> Result<(ThreadedScheduler<H>, Vec<(u32, u32)>), RunError> {
        Self::from_linked_dynarmic(linked, host, quantum_fuel)
            .map_err(|(_, why)| RunError::Engine(format!("Dynarmic construction failed ({why})")))
    }

    /// Stand up a linked title on Dynarmic. No transpile or compile
    /// cache access happens on this path. On failure the host comes
    /// back with the reason.
    pub fn from_linked_dynarmic(
        linked: &vitars_core::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
    ) -> Result<(ThreadedScheduler<H>, Vec<(u32, u32)>), (H, String)> {
        use vitars_dynarmic::engine::DynarmicEngine;

        if linked.module_inits.is_empty() {
            return Err((host, "linked title has no module entries".into()));
        }
        let (externs, redirects) = match dynarmic_stubs(linked) {
            Ok(stubs) => stubs,
            Err(why) => return Err((host, why)),
        };
        let priority = host.main_thread_priority();
        let host = Arc::new(Mutex::new(host));
        let ticks = dynarmic_quantum_ticks(quantum_fuel);
        let Some(engine) = DynarmicEngine::new(
            &linked.image,
            linked.base,
            linked.mem_bytes,
            &externs,
            &redirects,
            &linked.imports,
            true,
            host.clone(),
            ticks,
            code_cache_size(),
            256,
        ) else {
            return Err((
                Arc::try_unwrap(host)
                    .unwrap_or_else(|_| panic!("host still shared after Dynarmic refusal"))
                    .into_inner()
                    .unwrap_or_else(|e| e.into_inner()),
                "Dynarmic engine construction refused".into(),
            ));
        };
        let arg_block: &[u8] = b"app0:/eboot.bin\0";
        let arg_ptr = linked
            .base
            .wrapping_add(linked.mem_bytes)
            .wrapping_sub(0x1000);
        engine.write_guest(arg_ptr, arg_block);
        let Some(main) = engine.spawn_main_seq(
            &linked.module_inits,
            [arg_block.len() as u32, arg_ptr, 0, 0],
            main_stack_top(linked.base, linked.mem_bytes),
            vitars_core::host_calls::MAIN_THID,
            priority,
        ) else {
            drop(engine);
            return Err((
                Arc::try_unwrap(host)
                    .unwrap_or_else(|_| panic!("host still shared after Dynarmic spawn refusal"))
                    .into_inner()
                    .unwrap_or_else(|e| e.into_inner()),
                "Dynarmic main thread construction refused".into(),
            ));
        };
        {
            let h = host.clone();
            let e = engine.clone();
            crate::watchdog::register_sync_dump(Box::new(move || match h.try_lock() {
                Ok(g) => Ok(g.sync_dump_with(&|addr| e.try_read_word(addr).unwrap_or(0))),
                Err(std::sync::TryLockError::WouldBlock) => {
                    Err("the host lock was held by a thread inside a host call")
                }
                Err(std::sync::TryLockError::Poisoned(_)) => Err("the host lock is poisoned"),
            }));
        }
        tracing::info!(
            target: "vitars::status",
            "boot: Dynarmic engine ({} module entries, {} externs, {} redirects, {} ticks/quantum; no transpile or Cranelift compile)",
            linked.module_inits.len(),
            externs.len(),
            redirects.len(),
            ticks
        );
        Ok((
            ThreadedScheduler {
                inner: Box::new(Scheduler::new(engine, host, main)),
                smp_cores: None,
            },
            Vec::new(),
        ))
    }

    /// The shared host, for reading captured state after a run.
    pub fn host(&self) -> std::sync::MutexGuard<'_, H> {
        self.inner
            .core()
            .host()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Scheduler-side faults (traps recorded at thread end).
    pub fn fault_log(&self) -> vitars_core::fault::FaultLog {
        self.inner.core().faults().clone()
    }

    /// What this run has translated at run time. Dynarmic
    /// translates nothing through the runtime-code path, so this is
    /// the default.
    pub fn runtime_stats(&self) -> crate::RuntimeStats {
        crate::RuntimeStats::default()
    }

    /// Whether this run resumes guest threads in parallel
    /// (`VITARS_SMP`); false is the deterministic baton.
    pub fn is_smp(&self) -> bool {
        self.smp_cores.is_some()
    }

    /// Resume up to `cores` guest threads at once on worker threads
    /// from the next run call. The baton stays the default; this is
    /// the `VITARS_SMP` opt-in, decided once when the scheduler is
    /// built so a settings change applies at the next boot.
    pub fn enable_smp(&mut self, cores: usize) {
        self.smp_cores = Some(cores.max(1));
        tracing::info!(
            target: "vitars::status",
            "smp: parallel guest scheduling on {} workers (baton off; interleaving not deterministic)",
            cores.max(1)
        );
    }

    /// Whether this run is the Dynarmic engine. Always.
    pub fn is_dynarmic(&self) -> bool {
        true
    }

    /// Whether a frame's scenes must be taken through its flip only.
    /// Never yet: the parallel loop collects every in-flight resume
    /// at the frame boundary, so no guest builds the next frame
    /// while this one presents.
    pub fn overlapped(&self) -> bool {
        false
    }

    /// Stop the guest at a switch point for a write into memory it
    /// may be writing. Nothing to do between frames on either loop:
    /// a run call returns only with no guest thread live.
    pub fn pause_guest(&mut self) {}

    pub fn resume_guest(&mut self) {}

    /// The game time display frame `frame` took, flip to flip, when
    /// a parallel engine remembers it. `None` here, where the clock
    /// around the step that ran the frame is that frame's.
    pub fn frame_advance_us(&self, _frame: u64) -> Option<u64> {
        None
    }

    /// The game time from frame `from`'s flip to frame `to`'s.
    /// `None` on the one-at-a-time engine.
    pub fn frame_span_us(&self, _from: u64, _to: u64) -> Option<u64> {
        None
    }

    /// The presenter's late-present handle: `None` on the
    /// one-at-a-time engine.
    pub fn late_handle(&self) -> Option<crate::smp::LatePresent> {
        None
    }

    /// Frames the guest ran during slow presents. None here.
    pub fn late_opened(&self) -> u64 {
        0
    }

    /// The parallel loop's report line; `None` on the baton.
    pub fn smp_report(&self) -> Option<String> {
        self.smp_cores.map(|cores| {
            format!(
                "smp: {cores} workers, {} resumes, {} frames",
                self.inner.rounds_total(),
                self.inner.frames()
            )
        })
    }

    /// Run `f` against the host with guest memory in hand.
    pub fn with_host_words<R>(
        &mut self,
        f: impl FnOnce(&mut H, &mut dyn vitars_core::host_calls::GuestWords) -> R,
    ) -> R {
        self.inner.core_mut().with_host_words(f)
    }

    /// Read `len` bytes of guest memory at guest address `addr`.
    /// Returns an empty vec if the range is out of bounds.
    pub fn read_guest(&self, addr: u32, len: usize) -> Vec<u8> {
        self.inner.engine().read_guest(addr, len)
    }

    /// Diagnostic: overwrite guest memory at `addr`.
    pub fn write_guest(&self, addr: u32, bytes: &[u8]) {
        self.inner.engine().write_guest(addr, bytes)
    }

    /// Bulk-read `buf.len()` bytes of guest memory at `addr` into
    /// `buf`. Returns false if the range is out of bounds.
    pub fn read_guest_into(&self, addr: u32, buf: &mut [u8]) -> bool {
        self.inner.engine().read_guest_into(addr, buf)
    }

    /// The guest address range backed by memory, as `(base, len)`.
    pub fn guest_region(&self) -> (u32, usize) {
        self.inner.engine().guest_region()
    }

    /// The engine's dirty-stamp map as a lendable handle, for a
    /// stamp prover worker proving deferred texture sets off the
    /// guest thread - see `vitars_core::host_calls::run_stamp_prover`.
    /// The handle carries no guest-memory access.
    pub fn stamp_handle(&self) -> vitars_core::StampHandle {
        self.inner.engine().stamp_handle()
    }

    /// Guest memory lent to a worker - the geometry worker,
    /// or the stamp prover's compare - with its region base.
    /// See `vitars_core::host_calls::run_geometry_worker` and
    /// `run_stamp_prover`.
    pub fn resolver_memory(&self) -> (vitars_dynarmic::engine::ResolverMemory, u32) {
        (
            self.inner.engine().resolver_memory(),
            self.inner.engine().guest_region().0,
        )
    }

    /// Display frame boundaries (flips) observed so far.
    pub fn frames(&self) -> u64 {
        self.inner.frames()
    }

    /// Thread resumes so far.
    pub fn rounds_total(&self) -> u64 {
        self.inner.rounds_total()
    }

    /// Host-call dispatches so far.
    pub fn imports_total(&self) -> u64 {
        self.inner.engine().imports_total()
    }

    /// Cumulative guest-execution counters for the frame
    /// timing split; see the engine's `guest_stats`.
    pub fn guest_stats(&self) -> [u64; 15] {
        self.inner.engine().guest_stats()
    }

    /// `(live, finished)` guest threads.
    pub fn thread_census(&self) -> (usize, usize) {
        self.inner.thread_census()
    }

    /// Take the retired census window since the last take.
    pub fn census_take(&mut self) -> vitars_core::CensusWindow {
        self.inner.census_take()
    }

    /// Who actually got the CPU.
    pub fn cpu_share_report(&self) -> String {
        self.inner.cpu_share_report()
    }

    /// How much of the device's parallelism the run used.
    pub fn runnable_report(&self) -> String {
        self.inner
            .runnable_report(vitars_core::host_calls::guest_cores())
    }

    /// `(total fuel burned, samples, largest single burn)`.
    pub fn fuel_report(&self) -> (u64, u64, u64) {
        self.inner.fuel_report()
    }

    /// Cumulative retired guest ARM instructions.
    pub fn arm_report(&self) -> u64 {
        self.inner.arm_report()
    }

    /// Run until the process halts, every thread finishes, or the
    /// run deadlocks / errors. Parallel when SMP is on, the
    /// deterministic baton otherwise.
    pub fn run(&mut self) -> RunReport {
        self.run_frames_interruptible(u64::MAX, vitars_core::sched::MAX_ROUNDS, || false)
    }

    /// Like [`run`](Self::run) but stop after `max_frames` frame
    /// boundaries; `max_rounds` caps thread resumes.
    pub fn run_frames(&mut self, max_frames: u64, max_rounds: u64) -> RunReport {
        self.run_frames_interruptible(max_frames, max_rounds, || false)
    }

    /// Like [`run_frames`](Self::run_frames), checking `interrupt`
    /// between rounds.
    pub fn run_frames_interruptible(
        &mut self,
        max_frames: u64,
        max_rounds: u64,
        interrupt: impl Fn() -> bool,
    ) -> RunReport {
        match self.smp_cores {
            Some(cores) => self
                .inner
                .run_frames_parallel(max_frames, max_rounds, cores, interrupt),
            None => self
                .inner
                .run_frames_interruptible(max_frames, max_rounds, interrupt),
        }
    }
}

/// Block histogram dump. The histogram was a Wasm-engine diagnostic;
/// Dynarmic keeps none, so this only says so when asked.
pub fn dump_block_hist(_top: usize) {
    if std::env::var_os("VITARS_BLOCK_HIST").is_some() {
        tracing::warn!(
            target: "vitars::status",
            "VITARS_BLOCK_HIST is set but Dynarmic keeps no block histogram; ignored"
        );
    }
}

/// Suspends no host call accounted for. A Wasm-engine diagnostic;
/// always zero here.
pub fn unattributed_suspends() -> u64 {
    0
}

/// Software-fuel comparison report. A Wasm-engine diagnostic;
/// never here.
pub fn software_fuel_report() -> Option<(u64, u64, u64)> {
    None
}

pub use vitars_core::Reentry as ThreadSpawn;

#[cfg(test)]
mod tests {
    use super::*;
    use vitars_loader as loader;

    #[test]
    fn dynarmic_quantum_conversion() {
        assert_eq!(dynarmic_quantum_ticks(5_000_000), 506_586);
        assert_eq!(dynarmic_quantum_ticks(1), 1);
        assert_eq!(dynarmic_quantum_ticks(u64::MAX), 1_868_972_458_664_845_382);
    }

    fn linked_for_dynarmic_test() -> vitars_core::link::LinkedProgram {
        let base = 0x8100_0000;
        let mut image = Vec::new();
        for half in [0x2407u16, 0x4770, 0x4620, 0x4770] {
            image.extend_from_slice(&half.to_le_bytes());
        }
        vitars_core::link::LinkedProgram {
            base,
            image,
            mem_bytes: 2 * 1024 * 1024,
            externs: Vec::new(),
            redirects: Vec::new(),
            imports: Vec::new(),
            module_inits: vec![base, base + 4],
            main_entry: base + 4,
            process_param: 0,
            tls_template: (0, 0, 0),
            tls_blocks: Vec::new(),
            tls_var_diagnostics: Vec::new(),
            alloc_base: base + 0x10000,
            host_import_count: 0,
            unresolved_var_imports: Vec::new(),
            tls_var_imports: Vec::new(),
            unhandled_imports: Vec::new(),
            loaded_modules: Vec::new(),
        }
    }

    #[test]
    fn dynarmic_stub_dedup_and_conflicts() {
        let mut linked = linked_for_dynarmic_test();
        linked.imports = vec![(1, 2), (1, 2), (1, 3)];
        linked.externs = vec![
            loader::Extern {
                addr: 0x1000,
                import: 0,
            },
            loader::Extern {
                addr: 0x1000,
                import: 1,
            },
        ];
        linked.redirects = vec![
            loader::Redirect {
                addr: 0x2000,
                target: 0x3000,
                thumb: true,
            },
            loader::Redirect {
                addr: 0x2000,
                target: 0x3000,
                thumb: true,
            },
        ];
        let (externs, redirects) = dynarmic_stubs(&linked).unwrap();
        assert_eq!(externs, [(0x1000, 0)]);
        assert_eq!(redirects, [(0x2000, 0x3000, true)]);
        linked.externs.push(loader::Extern {
            addr: 0x1000,
            import: 2,
        });
        assert!(dynarmic_stubs(&linked).is_err());
        // Thumb bits normalize away, and a stub at redirect+4 is a
        // neighbour, not a veneer-literal collision.
        linked.externs = vec![loader::Extern {
            addr: 0x2005,
            import: 0,
        }];
        linked.redirects = vec![loader::Redirect {
            addr: 0x2001,
            target: 0x3001,
            thumb: false,
        }];
        let (externs, redirects) = dynarmic_stubs(&linked).unwrap();
        assert_eq!(externs, [(0x2004, 0)]);
        assert_eq!(redirects, [(0x2000, 0x3000, true)]);
        // An odd extern on an even redirect's stub still conflicts.
        linked.externs = vec![loader::Extern {
            addr: 0x2001,
            import: 0,
        }];
        assert!(dynarmic_stubs(&linked).is_err());
    }

    #[test]
    fn dynarmic_retail_sequence_runs_through_threaded_scheduler() {
        let linked = linked_for_dynarmic_test();
        let host = vitars_core::VitaEnv::new(
            Vec::new(),
            linked.base,
            linked.mem_bytes,
            Box::new(vitars_core::DeterministicWorld::default()),
        );
        let (mut sched, stubs) =
            ThreadedScheduler::from_linked_dynarmic(&linked, host, DEFAULT_QUANTUM_FUEL)
                .unwrap_or_else(|(_, why)| panic!("Dynarmic construction: {why}"));
        assert!(sched.is_dynarmic());
        assert!(stubs.is_empty());
        assert_eq!(
            sched.guest_region(),
            (linked.base, linked.mem_bytes as usize)
        );
        assert_eq!(sched.read_guest(linked.base, 2), [0x07, 0x24]);
        sched.write_guest(linked.base + 0x100, &[9, 8, 7]);
        let mut buf = [0u8; 3];
        assert!(sched.read_guest_into(linked.base + 0x100, &mut buf));
        assert_eq!(buf, [9, 8, 7]);
        assert!(matches!(sched.run(), RunReport::Finished(7)));
    }
}
