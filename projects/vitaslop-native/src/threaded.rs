//! The preemptive cooperative scheduler: many guest threads sharing one
//! guest address space, run one-at-a-time on a single OS thread and
//! switched at their blocking points. [`ThreadedScheduler`] dispatches
//! over whichever CPU engine the build carries: the Wasm engine
//! (`wasm` feature, the default - each guest thread its own wasmtime
//! instance on its own fiber), the Dynarmic engine (`dynarmic`
//! feature), or both, in which case Dynarmic is the retail default and
//! the Wasm engine is the fallback. The shipped Android build carries
//! Dynarmic only. A build with neither engine does not compile - the
//! `compile_error!` below says so rather than leaving an empty
//! scheduler that fails at boot.
//!
//! # Why one instance per thread
//! The transpiler keeps the ARM register file in wasm **globals** (see
//! [`abi`](vitaslop_transpiler::abi)); a global is per-instance, so two guest
//! threads sharing one instance would clobber each other's registers on every
//! switch. Giving each thread its own instance makes each register file naturally
//! private. What the threads must share - the guest's flat memory - is provided by
//! importing one wasm **shared** linear memory into every instance (the transpiler
//! emits this when [`import_memory`](vitaslop_transpiler::Program::import_memory)
//! is set). One address space, private registers: exactly the thread model.
//!
//! wasmtime forbids two in-flight calls on one `Store`, and a fiber belongs to the
//! call that spawned it, so N suspended guest stacks require N stores anyway. The
//! shared memory is the one object that legally crosses stores (the wasm threads
//! proposal), so it is what we lean on.
//!
//! # Why cooperative and single-threaded - by default
//! Under [`ThreadedScheduler`]'s one-at-a-time engine only one guest thread runs at any
//! instant; a thread yields control only at a host call (a blocking primitive, or a
//! fuel-quantum preemption). No two guest threads touch memory truly concurrently, and
//! scheduling is deterministic - the same inputs drive the same interleaving, which every
//! scripted run, capsule and test depends on.
//!
//! The PARALLEL engine (`crate::smp`, `VITASLOP_SMP`) runs these same instances on several
//! OS threads at once, over the same shared memory, with a module built for it (atomics, the
//! per-instance exclusive monitor, preempt words). There the "no fiber runs" arguments below
//! hold only for the thread making the access: host-side copies are the browser's parallel
//! engine's plain shared-memory accesses (racy, as wasm shared memory is, never torn below a
//! byte), and the one place a race would be WRONG rather than merely racy - a host-side
//! compare-and-swap on a word guest atomics also use - is a real atomic
//! (`SharedView::cas_u32`).
//!
//! # The switch points
//! Each host call returns an [`SvcOutcome`]. [`Continue`](SvcOutcome::Continue)
//! keeps the thread running; [`Block`](SvcOutcome::Block) parks it until another
//! thread wakes it; [`Flip`](SvcOutcome::Flip) is a display frame boundary (and the
//! only thing that counts one - [`Reschedule`](SvcOutcome::Reschedule) is the
//! voluntary yield that does not);
//! [`ThreadExit`](SvcOutcome::ThreadExit) ends just this thread;
//! [`Halt`](SvcOutcome::Halt) ends the whole process. Thread creation and wakeups
//! are side channels the host and scheduler agree on through
//! [`ImportDispatch::take_spawns`] / [`take_wakes`](ImportDispatch::take_wakes).

#[cfg(feature = "wasm")]
use std::future::Future;
#[cfg(feature = "wasm")]
use std::pin::Pin;
use std::sync::{Arc, Mutex};
#[cfg(feature = "wasm")]
use std::task::{Context, Poll, Waker};

#[cfg(feature = "wasm")]
use vitaslop_runtime::fault::TrapSlot;
use vitaslop_runtime::sched::Scheduler;
#[cfg(feature = "wasm")]
use vitaslop_runtime::sched::{
    FiberEnd, GuestEngine, GuestThread, Stop, ThreadHandle, ThreadStep,
};
use vitaslop_runtime::ImportDispatch;
#[cfg(feature = "wasm")]
use vitaslop_runtime::{Reentry, SvcOutcome, VFP_ARG_COUNT};
#[cfg(feature = "wasm")]
use vitaslop_transpiler::abi;
#[cfg(feature = "wasm")]
use vitaslop_transpiler::{self as transpiler};
#[cfg(feature = "wasm")]
use wasmtime::{Caller, Config, Engine, Instance, InstancePre, Linker, Module, SharedMemory, Store, Val};

use crate::RunError;

#[cfg(not(any(feature = "wasm", feature = "dynarmic")))]
compile_error!(
    "vitaslop-native has no CPU engine: enable the `wasm` feature (the default) or the `dynarmic` feature"
);

/// The scheduler verdict is shared policy; re-export it so `vitaslop_native`'s public
/// path (`threaded::RunReport`) is unchanged.
pub use vitaslop_runtime::sched::RunReport;

/// Fuel a thread may retire before the fiber yields back to the scheduler even
/// without a host call. A deterministic (retired-instruction) quantum so the
/// interleaving is reproducible; large enough that a normal run of guest code
/// between host calls completes in one slice.
///
/// It is the runtime's [`QUANTUM_FUEL`](vitaslop_runtime::host_calls::QUANTUM_FUEL) rather than a
/// number of its own, because the same constant is the denominator the game clock prices
/// guest work against. Two engines that preempt at different intervals may still keep the
/// same clock - the charge is per unit of fuel - but the clock's calibration is stated
/// against this one, so it must not drift from it silently.
#[cfg(any(feature = "wasm", test))]
const DEFAULT_QUANTUM_FUEL: u64 = vitaslop_runtime::host_calls::QUANTUM_FUEL;

/// Headroom reserved above the main thread's initial stack pointer, below the top
/// of the guest region. ELF/crt startup and some libc routines address memory at
/// and just above the initial SP (the argc/argv/env/auxv block a kernel would have
/// placed there, plus large formatting scratch buffers), so putting SP exactly at
/// the region end (`base + mem_bytes`) makes those touches run one past the last
/// valid byte and trap. This guard gives them valid slack. Spawned threads get
/// their own allocated stacks and do not need it.
const MAIN_STACK_HEADROOM: u32 = 0x0010_0000; // 1 MiB

/// The main thread's initial stack pointer: the top of the guest region minus the
/// startup headroom, 16-byte aligned (AAPCS at a public entry).
fn main_stack_top(base: u32, mem_bytes: u32) -> u32 {
    base.wrapping_add(mem_bytes).wrapping_sub(MAIN_STACK_HEADROOM) & !0xF
}

/// The one-word channel from a thread's host-call closure (running inside its
/// fiber, hence inside its store) out to the [`WasmtimeThread::resume`] that polled
/// it, which cannot otherwise see into the borrowed store. Only the [`Stop`] reason
/// needs to cross; exit codes and halt/exit kinds ride the fiber's own return value.
#[cfg(feature = "wasm")]
struct Signal {
    stop: Stop,
    /// Engine fuel this thread has burned in total, as of the last moment anything could
    /// observe it. The game clock is charged for the DIFFERENCE across a resume, so this
    /// is what makes a suspend cost what the guest actually executed.
    ///
    /// Two paths reach it, and both are exact. A host call can read `Caller::get_fuel`
    /// directly, so any suspend that goes through the closure below samples the true
    /// value. wasmtime's OWN periodic yield does not run any of our code - but it fires
    /// every [`quantum_fuel`](WasmtimeEngine::quantum_fuel) units by construction, so a
    /// resume that suspended without passing through the closure burned exactly that much,
    /// and [`WasmtimeThread::resume`] adds it.
    ///
    /// Getting this second path right is not an edge case: a title's vblank spin reads the
    /// clock through an INLINED mirror load and makes no host call at all, so it suspends
    /// only on the periodic yield. Charging it nothing is a stopped clock, which is the
    /// exact livelock the CPU charge exists to prevent.
    fuel: u64,
    /// GUEST ARM INSTRUCTIONS this thread has retired in total, from the emitted per-block
    /// counter. This - not [`Self::fuel`] - is what the game clock is billed in, because an
    /// ARM instruction is the same amount of guest work whatever the codegen turns it into.
    /// See `sched::ThreadHandle::arm_retired`.
    arm: u64,
    /// How many times the host-call closure has suspended this thread. `resume` compares
    /// it across a poll to tell a suspend it can see (a host call, which sampled `fuel`)
    /// from one it cannot (wasmtime's periodic fuel yield).
    host_suspends: u64,
    /// Trap detail for the resume that just ended in a genuine trap (see `note_trap`).
    /// Unset for a fatal pass-through, which is how the scheduler tells the two apart.
    trap: Option<TrapSlot>,
}

/// The scheduler's per-thread store data: the shared host, this thread's id, the
/// shared memory (so a host call can view guest memory), the image base, and the
/// flags the host-call closure raises for the fiber's return value.
#[cfg(feature = "wasm")]
struct ThreadData<H: ImportDispatch + Send + 'static> {
    host: Arc<Mutex<H>>,
    thid: i32,
    shared_mem: SharedMemory,
    base: u32,
    /// Linear-memory offset of the guest-store dirty block, when this build was
    /// transpiled with one (`VITASLOP_DIRTY_PAGES`). `None` in an ordinary NATIVE
    /// build, and deliberately so: wasmtime bills every operator it executes, so the
    /// stamps would burn fuel and speed the game clock up. It exists here to let the
    /// mechanism be tested against the desktop's cheap bit-exact oracles before it is
    /// trusted in the browser, which is the engine that uses it.
    dirty_off: Option<u64>,
    signal: Arc<Mutex<Signal>>,
    /// Set by a host call that returned `Halt`, read by the fiber's async block.
    process_halt: bool,
    /// Set by a host call that returned `ThreadExit`.
    thread_exit: bool,
    /// Set by a host call that returned `Fatal`: the run must stop with this message
    /// (surfaced as `FiberEnd::Error` -> `RunReport::Error`). Read by the fiber's
    /// async block after the guest call unwinds.
    fatal: Option<String>,
    /// This thread's guest register/VFP globals, resolved once at instantiation.
    /// `None` only in the window before the instance exists. See [`GuestGlobals`].
    globals: Option<GuestGlobals>,
    /// This thread's SOFTWARE fuel counter (`abi::FUEL_EXPORT`), present only when the
    /// build emitted software fuel (`VITASLOP_FUEL`). Native does not need it - wasmtime
    /// meters the store - so it exists here purely to be COMPARED against wasmtime's own
    /// reading. See [`software_fuel_report`].
    sw_fuel: Option<wasmtime::Global>,
    /// The software counter's value at the last reading. It counts DOWN and reloads to a
    /// full interval after each yield, so only differences accumulate to guest work -
    /// exactly the arithmetic the browser host does, deliberately duplicated so a bug in
    /// it shows up HERE, next to the ground truth.
    sw_last: i64,
    /// wasmtime's own cumulative reading at the last software-fuel sample, so the two
    /// counters are differenced over exactly the same intervals.
    sw_wasmtime_last: u64,
    /// The EMITTED work counter's yield interval in wasm operators, or 0 when this build
    /// carries no counter. Taken from the engine rather than from
    /// `transpiler::fuel_interval()`, which is a THREAD-LOCAL set at transpile time: what
    /// the module contains is a property of the module, and a runtime reading of it must
    /// not depend on which thread asks.
    fuel_interval: u32,
    /// Set when this thread runs under the PARALLEL scheduler (`crate::smp`): its worker, that
    /// worker's PREEMPT word and runnable counts, and the elided-yield global the module resets
    /// against. `None` on the one-at-a-time engine.
    smp: Option<SmpThread>,
    /// Code found at run time - see [`crate::runtime_code`]. Shared by every thread of the run.
    runtime: Option<Arc<RuntimeLink<H>>>,
}

/// Compile stack size.
#[cfg(feature = "wasm")]
const COMPILE_STACK: usize = 256 * 1024 * 1024;

/// Wasm size above which retail compilation is serial.
#[cfg(feature = "wasm")]
const SERIAL_COMPILE_WASM_BYTES: usize = 160 * 1024 * 1024;

#[cfg(feature = "wasm")]
fn serial_compile(wasm_len: usize) -> bool {
    wasm_len > SERIAL_COMPILE_WASM_BYTES
}

#[cfg(feature = "wasm")]
fn retail_engine(explicit_bounds: bool, parallel_compilation: bool) -> Result<Engine, RunError> {
    let mut cfg = Config::new();
    cfg.wasm_threads(true);
    cfg.shared_memory(true);
    cfg.consume_fuel(true);
    cfg.parallel_compilation(parallel_compilation);
    if explicit_bounds {
        cfg.signals_based_traps(false);
    }
    Engine::new(&cfg).map_err(|e| RunError::Wasm(e.to_string()))
}

/// Compile on a large-stack thread. Wasmtime validates while compiling, so a
/// standalone validation pass runs only on failure, for its precise error.
#[cfg(feature = "wasm")]
fn compile_module(engine: &Engine, wasm: Vec<u8>) -> Result<Module, RunError> {
    let engine = engine.clone();
    let handle = std::thread::Builder::new()
        .name("vitaslop-compile".to_string())
        .stack_size(COMPILE_STACK)
        .spawn(move || {
            Module::from_binary(&engine, &wasm).map_err(|e| match wasmparser::validate(&wasm) {
                Err(v) => format!("invalid module: {v}"),
                Ok(_) => e.to_string(),
            })
        })
        .map_err(|e| RunError::Wasm(format!("compile thread: {e}")))?;
    match handle.join() {
        Ok(result) => result.map_err(RunError::Wasm),
        Err(_) => Err(RunError::Wasm("compile thread panicked".to_string())),
    }
}

/// Whether guest memory accesses are bounds-checked in code instead of by catching the
/// fault, so an out-of-bounds guest access is an ordinary trap with a backtrace. Off by
/// default on the retail path; `VITASLOP_EXPLICIT_BOUNDS=1` enables explicit bounds.
///
/// Explicit checks are opt-in because of their compile-memory cost on large modules:
/// with them on by default, a title whose module had compiled repeatedly died inside
/// Cranelift compilation instead. That cost is the strongest explanation for the death,
/// not a proven cause. Signal-based traps are therefore the default again.
///
/// That default carries a known risk once a run has SIDE MODULES (see
/// [`crate::runtime_code`]): wasmtime attributes a caught fault by asking every instance
/// in the store whether the address is in one of its memories, and asserts that only one
/// says yes - but a side module imports the very memory its main instance does, so two
/// do, and the process aborts on the assertion instead of reporting the trap. Explicit
/// checks make the same access a named trap the run can end on, at the compile cost
/// above; the opt-in is for runs that need that attribution and can afford it.
#[cfg(feature = "wasm")]
fn explicit_bounds() -> bool {
    // Through the knobs table, not the environment directly: Android has no environment
    // to set, so a direct read would make the opt-in unreachable there.
    vitaslop_runtime::knobs::var("VITASLOP_EXPLICIT_BOUNDS")
        .map(|v| v.trim() == "1")
        .unwrap_or(false)
}

/// A run's runtime-code record and the linker its side modules take their host functions from.
#[cfg(feature = "wasm")]
pub(crate) struct RuntimeLink<H: ImportDispatch + Send + 'static> {
    code: Arc<crate::RuntimeCode>,
    linker: Linker<ThreadData<H>>,
}

/// What a thread's host-call closure needs on a parallel run - the native form of the
/// browser's `SmpHooks` (`vitaslop-web/src/browser_sched.rs`).
#[cfg(feature = "wasm")]
pub(crate) struct SmpThread {
    /// The worker this thread is bound to for life (`crate::smp`): it never moves.
    worker: usize,
    /// Linear ADDRESS of that worker's PREEMPT word in the shared memory. A thread spinning
    /// through host calls never reaches a loop back edge, so the call that returns is where
    /// it yields when another worker asked for the CPU.
    preempt: usize,
    /// Runnable threads per worker, kept by the scheduler: "would a yield find anyone to
    /// yield to" is a question about THIS worker's queue, asked per call.
    runnable: Arc<[std::sync::atomic::AtomicUsize]>,
    /// The per-thread words the inline forms read (`InlineOp::ThreadWord`): the scheduler's
    /// current thread and the id `sceKernelGetThreadId` reports. NOT constant - a thread
    /// running a fiber reports its runner, and that mapping moves at `sceFiberSwitch`/`Run`
    /// (which block the caller) - so the worker writes them into `words` before every resume
    /// and the closure applies them where the resume lands: right after its suspend, or at the
    /// fiber's start for the first run. The browser's `set_smp_words`, from inside the store.
    words: Arc<[std::sync::atomic::AtomicU32; 2]>,
    cur_thread: wasmtime::Global,
    thread_id: wasmtime::Global,
    /// The module's elided-yield run counter (`abi::ELIDE_EXPORT`), zeroed at every resume.
    elide: wasmtime::Global,
}

#[cfg(feature = "wasm")]
impl SmpThread {
    fn preempt_requested(&self) -> bool {
        // SAFETY: an aligned i32 inside the shared memory's reserved mirror page, which lives
        // as long as the memory; read atomically.
        unsafe { &*(self.preempt as *const std::sync::atomic::AtomicI32) }.load(std::sync::atomic::Ordering::Relaxed) != 0
    }
}

/// Apply a resume's per-thread words to this instance - see [`SmpThread::words`].
#[cfg(feature = "wasm")]
fn apply_smp_words(mut store: impl wasmtime::AsContextMut, s: &SmpThreadGlobals) {
    use std::sync::atomic::Ordering::Relaxed;
    let _ = s.cur_thread.set(&mut store, Val::I32(s.words[0].load(Relaxed) as i32));
    let _ = s.thread_id.set(&mut store, Val::I32(s.words[1].load(Relaxed) as i32));
    let _ = s.elide.set(&mut store, Val::I32(0));
}

/// The handles [`apply_smp_words`] needs, cloned out of [`SmpThread`] so they can be used while
/// the store is mutably borrowed.
#[cfg(feature = "wasm")]
struct SmpThreadGlobals {
    words: Arc<[std::sync::atomic::AtomicU32; 2]>,
    cur_thread: wasmtime::Global,
    thread_id: wasmtime::Global,
    elide: wasmtime::Global,
}

#[cfg(feature = "wasm")]
impl SmpThread {
    fn globals(&self) -> SmpThreadGlobals {
        SmpThreadGlobals {
            words: self.words.clone(),
            cur_thread: self.cur_thread,
            thread_id: self.thread_id,
            elide: self.elide,
        }
    }
}

/// How the parallel scheduler (`crate::smp`) asks for a thread: the worker it is bound to,
/// that worker's PREEMPT word as a LAYOUT offset (what the module's back-edge check loads) and
/// as a linear address (what the host-call closure reads), the runnable counts, and the
/// per-thread words the inline forms read (`InlineOp::ThreadWord`) - constant for a thread.
#[cfg(feature = "wasm")]
pub(crate) struct SmpSpawn {
    pub(crate) worker: usize,
    pub(crate) preempt_off: u32,
    pub(crate) preempt_ptr: usize,
    pub(crate) runnable: Arc<[std::sync::atomic::AtomicUsize]>,
    /// Shared with the scheduler, which writes `[current thread, reported id]` before every
    /// resume - see [`SmpThread::words`].
    pub(crate) words: Arc<[std::sync::atomic::AtomicU32; 2]>,
}

/// The wasm globals holding the guest register file, resolved once per thread.
///
/// Every host call marshals the whole ARM register file plus the VFP argument
/// registers across the boundary in both directions - 64 global accesses per call on
/// this ABI. Resolving each one by its export NAME (`format!("r{i}")` into
/// `Caller::get_export`) makes that 64 string allocations and 64 export-table lookups
/// per host call, on a path a title takes millions of times. The handles are constant
/// for the life of the instance, so they are resolved once here and the closure just
/// indexes them.
///
/// Diagnostic paths (the function tracer, register dumps) still resolve by name: they
/// run at most thousands of times and the name is what they are reporting.
#[cfg(feature = "wasm")]
struct GuestGlobals {
    regs: [wasmtime::Global; abi::REG_COUNT],
    vfp: [wasmtime::Global; VFP_ARG_COUNT],
}

#[cfg(feature = "wasm")]
impl GuestGlobals {
    /// Resolve every register and VFP-argument global of `instance`. The transpiler
    /// always emits the full register file and `s0..s31`, so a missing export is a
    /// broken module rather than a title that happens not to use the register - it
    /// panics here, at instantiation, instead of on the first host call.
    fn resolve<T>(store: &mut Store<T>, instance: &Instance) -> Self {
        let regs = std::array::from_fn(|i| {
            instance
                .get_global(&mut *store, &abi::reg_export(i))
                .expect("module exports registers")
        });
        let vfp = std::array::from_fn(|i| {
            instance
                .get_global(&mut *store, &abi::vfp_s_export(i as u8))
                .expect("module exports vfp registers")
        });
        GuestGlobals { regs, vfp }
    }
}

/// One suspendable guest thread on the wasmtime engine: an async fiber (the in-flight
/// `call_async`) that owns its store and suspends at each switch point. This is the
/// wasmtime implementation of the engine-agnostic [`GuestThread`]; the shared
/// [`Scheduler`] drives it.
#[cfg(feature = "wasm")]
pub struct WasmtimeThread {
    thid: i32,
    /// The in-flight guest call; owns its store, suspends at each switch point.
    future: Pin<Box<dyn Future<Output = FiberEnd> + Send>>,
    signal: Arc<Mutex<Signal>>,
    /// SceKernel priority (lower number = higher priority). The scheduler always
    /// runs the highest-priority runnable thread, matching the real kernel.
    priority: i32,
    /// This thread's preemption interval, so [`resume`](GuestThread::resume) can price a
    /// suspend that wasmtime took on its own (see [`Signal::fuel`]).
    quantum_fuel: u64,
    /// The EMITTED work counter's interval, or 0 on a build without one. Non-zero means
    /// [`Signal::arm`] is sampled at every switch point and the game clock is billed in
    /// guest instructions - see [`ThreadHandle::arm_retired`].
    fuel_interval: u32,
}

#[cfg(feature = "wasm")]
impl ThreadHandle for WasmtimeThread {
    fn thid(&self) -> i32 {
        self.thid
    }
    fn priority(&self) -> i32 {
        self.priority
    }

    fn fuel_used(&mut self) -> Option<u64> {
        Some(self.signal.lock().unwrap().fuel)
    }

    /// Drop the in-flight guest call, and with it the store, the instance and the fiber stack.
    ///
    /// A thread that FINISHED has a completed future, whose store is already gone, so this
    /// only frees the box. A thread the runtime TERMINATED while parked
    /// (`ImportDispatch::take_terminations`) has a future suspended inside its host call, and
    /// dropping it is how wasmtime is told it will never be resumed: its `FiberFuture` drop
    /// resumes the fiber once with a "future dropped" error, the host call's `block_on` returns
    /// that error without polling our closure again - so none of the code after its suspend
    /// runs and no host lock is taken - the guest frames unwind as a trap, and the stack goes
    /// back to the allocator. Holding the future instead kept every terminated thread's store
    /// and stack for the rest of the run, which is the leak termination exists to end.
    fn release(&mut self) {
        self.future = Box::pin(std::future::ready(FiberEnd::Returned(0)));
    }

    /// Guest ARM instructions this thread has retired, from the EMITTED per-block counter
    /// - the unit the game clock is billed in on both engines.
    ///
    /// # Why this needs native's preemption to be ours rather than wasmtime's
    /// The counter is a wasm GLOBAL, and reading a global needs the thread's `Store`,
    /// which only exists inside the fiber. So it is sampled from the host-call closure
    /// ([`note_suspend`]) and sees only suspends that pass through it. While native
    /// preempted with `fuel_async_yield_interval`, wasmtime's own periodic yield ran none
    /// of our code, so a thread that spun WITHOUT making a host call was never sampled at
    /// all - and that thread is ordinary, since a title's vblank spin reads the clock
    /// through an INLINED mirror load. Billing an unsampled counter charged it nothing,
    /// the clock stopped, and the wait it was spinning on could never complete. MEASURED
    /// at the time: a retail boot ran in 6 s and then fast-forwarded for over ten minutes
    /// without reaching frame 300.
    ///
    /// The retail path now emits the transpiler's own fuel check
    /// (`from_linked` -> `set_fuel_interval`), so a preemption IS an `env.import` call and
    /// every switch point passes through the closure - the mechanism the browser already
    /// used. A spin with no host call yields on its loop back edge instead, which is
    /// exactly the case that used to livelock.
    ///
    /// And the high half is CUMULATIVE (see `abi::WORK_GLOBAL`), never cleared, so even a
    /// stretch that somehow suspends without being sampled - wasmtime's backstop yield,
    /// see [`GuestThread::resume`] - only DEFERS the charge to the next sample. It cannot
    /// lose it. That is what makes a stopped clock unreachable by this route.
    ///
    /// `None` on a build with no counter (the raw-image path: the ARM corpus and unit
    /// tests, whose mock hosts have no clock), which selects the fuel-derived fallback in
    /// `on_guest_work`.
    fn arm_retired(&mut self) -> Option<u64> {
        (self.fuel_interval != 0).then(|| self.signal.lock().unwrap().arm)
    }

    fn take_trap_slot(&mut self) -> Option<TrapSlot> {
        self.signal.lock().unwrap_or_else(|e| e.into_inner()).trap.take()
    }
}

#[cfg(feature = "wasm")]
impl GuestThread for WasmtimeThread {
    fn resume(&mut self) -> ThreadStep {
        // Poll the fiber once: it runs until its next `.await` (a switch point) or
        // returns. A no-op waker is right because the scheduler, not a reactor,
        // decides when to poll again. Reset the reason first; the host-call closure
        // overwrites it only if it suspends.
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let before = {
            let mut s = self.signal.lock().unwrap();
            s.stop = Stop::Quantum;
            s.host_suspends
        };
        match self.future.as_mut().poll(&mut cx) {
            Poll::Ready(end) => ThreadStep::Finished(end),
            Poll::Pending => {
                let mut s = self.signal.lock().unwrap();
                if s.host_suspends == before {
                    // Nothing of ours ran, so this is wasmtime's own periodic yield and
                    // the thread burned exactly one interval getting here. Without this the
                    // only threads that ever cost game time would be the ones that make
                    // host calls, and a guest spin that reads an inlined mirror makes none.
                    s.fuel = s.fuel.saturating_add(self.quantum_fuel);
                    // A build with the emitted work check has wasmtime's periodic yield
                    // switched OFF (see `instantiate_thread_seq`), so there is nothing left
                    // that can suspend a fiber without running our code. Reaching here is
                    // therefore an ENGINE surprise rather than a preemption, and it is
                    // silent otherwise: the thread just resumes.
                    if self.fuel_interval != 0 {
                        note_unattributed_suspend();
                    }
                }
                ThreadStep::Suspended(s.stop)
            }
        }
    }
}

/// The wasmtime execution engine: the transpiled module, the one shared memory every
/// thread instance imports, the shared host, and the knobs to stand up a new thread.
/// This is the wasmtime implementation of the engine-agnostic [`GuestEngine`].
#[cfg(feature = "wasm")]
pub struct WasmtimeEngine<H: ImportDispatch + Send + 'static> {
    engine: Engine,
    /// The raw module. Never read: every instantiation goes through the PRE-INSTANTIATED form
    /// below, which is the whole point of that field. Held so the module outlives the
    /// pre-instance built from it, and allowed rather than deleted for that reason.
    #[allow(dead_code)]
    module: Module,
    /// The module with its imports ALREADY resolved and typechecked against the linker.
    ///
    /// >>> A SPAWN IS A FULL INSTANTIATION, AND A TITLE SPAWNS ONE PER FLIP.
    ///
    /// MEASURED with the phase table: a football title takes **3,834 spawns over 3,800 frames** - 1.009
    /// per flip, exactly the display-queue-callback-as-a-thread shape `Phase::ThreadSpawn`'s
    /// own doc predicts - at **507 us each**, which is 1.94 s of an 8.16 s draw budget. A baseball title
    /// takes 13,233 at 224 us.
    ///
    /// Building a fresh `Linker`, re-wrapping its three host functions and re-resolving every
    /// import against the module on each of those is work that does not depend on the thread
    /// being started. `InstancePre` is wasmtime's name for hoisting exactly that: the imports
    /// are matched to the module's import list once, here, and a spawn is left with the part
    /// that is genuinely per-instance.
    instance_pre: InstancePre<ThreadData<H>>,
    shared_mem: SharedMemory,
    host: Arc<Mutex<H>>,
    base: u32,
    quantum_fuel: u64,
    /// The EMITTED work counter's yield interval, in wasm operators, or 0 when this
    /// build carries no counter (see [`ThreadData::fuel_interval`]).
    fuel_interval: u32,
    /// Linear-memory offset of the "diagnostics armed" word, when this build was
    /// transpiled with `VITASLOP_ARM_AT_FRAME` (see
    /// [`vitaslop_transpiler::arm_at_frame`]). `None` in an ordinary build.
    arm_word_off: Option<u64>,
    /// Linear-memory offset of the host-mirror block, when this build inlined any read
    /// of it (see `vitaslop_transpiler::InlineOp::LoadMirror`). The scheduler refreshes
    /// it before every resume.
    mirror_off: Option<u64>,
    /// Linear-memory offset of the guest-store dirty block - see [`ThreadData`], which
    /// carries it to the host-call view.
    dirty_off: Option<u64>,
    /// Code found at run time - see [`ThreadData::runtime`].
    runtime: Option<Arc<RuntimeLink<H>>>,
}

#[cfg(feature = "wasm")]
impl<H: ImportDispatch + Send + 'static> WasmtimeEngine<H> {
    /// What this run has translated at run time.
    pub fn runtime_stats(&self) -> crate::RuntimeStats {
        self.runtime.as_ref().map(|r| r.code.stats()).unwrap_or_default()
    }
}


#[cfg(feature = "wasm")]
impl<H: ImportDispatch + Send + 'static> GuestEngine for WasmtimeEngine<H> {
    type Thread = WasmtimeThread;

    fn spawn(&mut self, reentry: &Reentry) -> Result<WasmtimeThread, ()> {
        self.instantiate_thread(
            reentry.thid,
            reentry.entry,
            reentry.arg_len,
            reentry.arg_ptr,
            reentry.r2,
            reentry.r3,
            reentry.stack_top,
            reentry.priority,
        )
        .map_err(|_| ())
    }

    fn write_mem(&mut self, addr: u32, bytes: &[u8]) {
        let off = addr.wrapping_sub(self.base) as usize;
        if off + bytes.len() <= self.shared_mem.data().len() {
            write_shared(&self.shared_mem, off, bytes);
            // A scheduler-side write is a host write like any other - see
            // `SharedView::stamp_written`.
            SharedView::new(&self.shared_mem, self.dirty_off).stamp_written(off, bytes.len());
        }
    }

    fn read_mem(&self, addr: u32, out: &mut [u8]) -> bool {
        let off = addr.wrapping_sub(self.base) as usize;
        let data = self.shared_mem.data();
        if off.checked_add(out.len()).is_none_or(|end| end > data.len()) {
            return false;
        }
        for (i, b) in out.iter_mut().enumerate() {
            // SAFETY: the same condition `write_shared` relies on - the scheduler calls
            // this between fiber steps, with one fiber at a time and none running, so
            // there is no concurrent guest access to this shared memory.
            *b = unsafe { *data[off + i].get() };
        }
        true
    }

    /// Arm the frame-gated diagnostics the instant the run reaches the requested
    /// frame. One word in shared linear memory covers every guest thread at once,
    /// which is the whole reason the gate is not a wasm global.
    fn on_frame(&mut self, frames: u64) {
        // Stamp the frame first, unconditionally: every host-side diagnostic that
        // prints a line reads it, and a trace line with no frame on it cannot be
        // placed against a crash frame or a playbook cue at all.
        CURRENT_FRAME.store(frames, std::sync::atomic::Ordering::Relaxed);
        let (Some(off), Some(at)) = (self.arm_word_off, transpiler::arm_at_frame()) else {
            return;
        };
        if frames != at {
            return;
        }
        write_shared(&self.shared_mem, off as usize, &1u32.to_le_bytes());
        DIAG_ARMED.store(true, std::sync::atomic::Ordering::Relaxed);
        eprintln!("[diag] armed at frame {frames} (VITASLOP_ARM_AT_FRAME)");
    }

    fn mirror_base(&self) -> Option<u32> {
        // The block sits above the guest region, so its guest address is the rebase
        // origin plus the offset - the same convention `write_mem` undoes.
        self.mirror_off.map(|off| self.base.wrapping_add(off as u32))
    }
}

/// Set once the run reaches `VITASLOP_ARM_AT_FRAME`, for the HOST-side diagnostics
/// (the qemu-diff snapshot and register trace) that live in this file rather than in
/// emitted code. True from the start when no frame gate was requested, so an
/// ungated run behaves exactly as before.
#[cfg(feature = "wasm")]
static DIAG_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The frame the run has reached, stamped by [`WasmtimeEngine::on_frame`]. Read by the
/// host-side diagnostics so every line they print carries a frame number: a block trace
/// that says only "this happened" cannot be lined up with a crash frame, a playbook cue or
/// another instrument's output, which is most of what such a trace is for.
#[cfg(feature = "wasm")]
static CURRENT_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The frame the run has reached (0 before the first flip).
#[cfg(feature = "wasm")]
pub fn current_frame() -> u64 {
    CURRENT_FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

/// Are the frame-gated diagnostics live yet?
#[cfg(feature = "wasm")]
fn diag_armed() -> bool {
    transpiler::arm_at_frame().is_none()
        || DIAG_ARMED.load(std::sync::atomic::Ordering::Relaxed)
}

/// A preemptive multi-thread guest run. A thin wasmtime front for the shared
/// [`Scheduler`] policy: it stands up the wasmtime [`WasmtimeEngine`] plus the main
/// thread, then hands both to the policy, which owns the thread table and the
/// scheduling loop. All the discipline (priority, deadlock/timed-wait, frame
/// counting) is in `vitaslop_runtime::sched`, shared with the browser scheduler.
pub struct ThreadedScheduler<H: ImportDispatch + Send + 'static> {
    inner: Inner<H>,
}

/// How a linked title's main thread starts: every `module_start` in load order then the eboot's
/// entry, its launch arguments, its stack, and the priority its `SceProcessParam` asks for.
#[cfg(feature = "wasm")]
struct MainBirth {
    entries: Vec<u32>,
    args: [u32; 4],
    sp: u32,
    priority: i32,
}

/// One guest thread at a time (deterministic - every scripted run, capsule and test), or several at
/// once on OS threads (`crate::smp`, `VITASLOP_SMP`).
enum Inner<H: ImportDispatch + Send + 'static> {
    #[cfg(feature = "wasm")]
    Baton(Box<Scheduler<WasmtimeEngine<H>, H>>),
    #[cfg(feature = "dynarmic")]
    Dynarmic(Box<Scheduler<vitaslop_dynarmic::engine::DynarmicEngine<H>, H>>),
    #[cfg(feature = "wasm")]
    Smp(Box<dyn SmpOps<H>>),
}

/// Whether a compiled Dynarmic backend should be selected. It is the
/// retail default in builds that compile it; `VITASLOP_DYNARMIC=0`
/// (or another off spelling) forces the Wasm engine where the build
/// carries one, and is warned about and ignored where it does not
/// (the shipped Android, desktop and playbook builds).
fn dynarmic_selected(value: Option<&str>, compiled: bool) -> bool {
    compiled
        && !matches!(
            value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "false" | "no" | "off")
        )
}

fn dynarmic_enabled() -> bool {
    let value = vitaslop_runtime::knobs::var("VITASLOP_DYNARMIC").ok();
    let off = matches!(
        value.as_deref().map(str::trim),
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
    );
    if !cfg!(feature = "dynarmic") && value.is_some() && !off {
        tracing::warn!(
            target: "vitaslop::status",
            "VITASLOP_DYNARMIC is set but this build has no Dynarmic backend; using Wasm"
        );
    }
    if cfg!(all(feature = "dynarmic", not(feature = "wasm"))) && off {
        tracing::warn!(
            target: "vitaslop::status",
            "VITASLOP_DYNARMIC=0 is set but this build has no Wasm engine; using Dynarmic"
        );
        return true;
    }
    dynarmic_selected(value.as_deref(), cfg!(feature = "dynarmic"))
}

/// Convert wasm fuel to Dynarmic guest-instruction ticks at the same
/// preemption interval.
#[cfg(any(feature = "dynarmic", test))]
fn dynarmic_quantum_ticks(quantum_fuel: u64) -> u64 {
    const QUANTUM_ARM: u128 = 506_586;
    let ticks = (quantum_fuel as u128).saturating_mul(QUANTUM_ARM)
        / vitaslop_runtime::host_calls::QUANTUM_FUEL as u128;
    u64::try_from(ticks).unwrap_or(u64::MAX).max(1)
}

/// Deduplicate linked stubs for Dynarmic. Identical repeats are
/// harmless; conflicting wiring is a construction failure, never a
/// silent choice.
#[cfg(any(feature = "dynarmic", test))]
fn dynarmic_stubs(
    linked: &vitaslop_runtime::link::LinkedProgram,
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
            return Err(format!("extern at {:#x} has import index {index} out of range", e.addr));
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

/// What [`ThreadedScheduler`] asks of a parallel run. A trait object because only the title
/// host (`VitaEnv`) has the scheduling state a parallel run needs - see `crate::smp`.
#[cfg(feature = "wasm")]
pub(crate) trait SmpOps<H>: Send {
    fn host(&self) -> std::sync::MutexGuard<'_, H>;
    fn runtime_stats(&self) -> crate::RuntimeStats;
    fn engine_read_guest(&self, addr: u32, len: usize) -> Vec<u8>;
    fn engine_read_guest_into(&self, addr: u32, buf: &mut [u8]) -> bool;
    fn engine_write_guest(&self, addr: u32, bytes: &[u8]);
    fn guest_region(&self) -> (u32, usize);
    fn with_host_words_dyn(&mut self, f: &mut dyn FnMut(&mut H, &mut dyn vitaslop_runtime::host_calls::GuestWords));
    fn frames(&self) -> u64;
    fn resumes(&self) -> u64;
    fn census(&self) -> (usize, usize);
    fn fuel_report(&self) -> (u64, u64, u64);
    fn arm_report(&self) -> u64;
    fn report(&self) -> String;
    fn run_frames(&mut self, target: u64) -> RunReport;
    fn run_frames_interruptible(&mut self, target: u64, interrupt: &dyn Fn() -> bool) -> RunReport;
    fn pause_guest(&mut self);
    fn resume_guest(&mut self);
    fn frame_advance_us(&self, frame: u64) -> Option<u64>;
    fn frame_span_us(&self, from: u64, to: u64) -> Option<u64>;
    fn late_handle(&self) -> Option<crate::smp::LatePresent>;
    fn late_opened(&self) -> u64;
}

impl ThreadedScheduler<vitaslop_runtime::VitaEnv> {
    /// [`Self::from_linked_with_cache`] as a PARALLEL run (`crate::smp`): the module is built for
    /// it, and the guest's threads run at once on [`crate::smp::worker_count`] OS threads. The
    /// link must have been made for it too (`vita::set_smp_linking`), which is the caller's.
    #[cfg(feature = "wasm")]
    pub fn from_linked_smp(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: vitaslop_runtime::VitaEnv,
        quantum_fuel: u64,
        cache: Option<&crate::compile_cache::CompileCache>,
    ) -> Result<(Self, Vec<(u32, u32)>), RunError> {
        let (engine, main, stubs) = Self::build_linked(linked, host, quantum_fuel, cache, true)?;
        let run = crate::smp::SmpRun::start(engine, main.entries, main.args, main.sp)?;
        Ok((ThreadedScheduler { inner: Inner::Smp(Box::new(run)) }, stubs))
    }

    /// Retail engine selection shared by Android, desktop and the
    /// playbook tools. Compiled Dynarmic is default and skips
    /// transpile/Cranelift. Where the build also carries the Wasm
    /// engine, a Dynarmic construction failure falls back to it;
    /// where it does not (every shipped host), the failure is the
    /// boot error - there is no second engine to fall back to, and
    /// pretending otherwise
    /// would hide a broken title behind a missing backend.
    pub fn from_linked_auto(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: vitaslop_runtime::VitaEnv,
        quantum_fuel: u64,
        cache: Option<&crate::compile_cache::CompileCache>,
        smp: bool,
    ) -> Result<(Self, Vec<(u32, u32)>), RunError> {
        #[cfg(all(feature = "dynarmic", not(feature = "wasm")))]
        {
            // No compile cache is read or written: that cache holds
            // transpiled, Cranelift-compiled modules.
            let _ = cache;
            // Warns and is ignored if `VITASLOP_DYNARMIC=0` asked for
            // the engine this build does not carry.
            let _ = dynarmic_enabled();
            if smp {
                tracing::warn!(
                    target: "vitaslop::status",
                    "Dynarmic runs the deterministic baton; VITASLOP_SMP is ignored"
                );
            }
            Self::from_linked_dynarmic(linked, host, quantum_fuel).map_err(
                |(_, why)| {
                    RunError::Wasm(format!(
                        "Dynarmic construction failed ({why}); this build has no Wasm engine to fall back to"
                    ))
                },
            )
        }
        #[cfg(feature = "wasm")]
        {
        #[cfg(feature = "dynarmic")]
        let host = if dynarmic_enabled() {
            match Self::from_linked_dynarmic(linked, host, quantum_fuel) {
                Ok(done) => {
                    if smp {
                        tracing::warn!(
                            target: "vitaslop::status",
                            "Dynarmic runs the deterministic baton; VITASLOP_SMP is ignored"
                        );
                    }
                    return Ok(done);
                }
                Err((host, why)) => {
                    tracing::warn!(
                        target: "vitaslop::status",
                        "Dynarmic construction failed ({why}); falling back to Wasm"
                    );
                    host
                }
            }
        } else {
            host
        };
        #[cfg(not(feature = "dynarmic"))]
        let _ = dynarmic_enabled();
        if smp {
            tracing::info!(
                target: "vitaslop::status",
                "boot: PARALLEL guest threads on {} worker(s) (VITASLOP_SMP) - not deterministic",
                crate::smp::worker_count()
            );
            Self::from_linked_smp(linked, host, quantum_fuel, cache)
        } else {
            Self::from_linked_with_cache(linked, host, quantum_fuel, cache)
        }
        }
    }
}

impl<H: ImportDispatch + Send + 'static> ThreadedScheduler<H> {
    /// Transpile `code` (loaded at `base`) with a shared imported memory, seed the
    /// image into that memory, and stand up the main thread ready to run from
    /// `entry`. `host` is the shared host every thread dispatches its NID calls to
    /// (its [`ImportDispatch`] provides the spawn/wake/exit signals); `externs`
    /// wires the guest's import stubs to dense host indices.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "wasm")]
    pub fn new(
        code: &[u8],
        base: u32,
        thumb: bool,
        entries: &[u32],
        externs: &[transpiler::Extern],
        mem_bytes: u32,
        host: H,
    ) -> Result<ThreadedScheduler<H>, RunError> {
        Self::with_quantum(code, base, thumb, entries, externs, mem_bytes, host, DEFAULT_QUANTUM_FUEL)
    }

    /// Like [`new`](Self::new) with an explicit fuel quantum (the preemption
    /// granularity, and the knob tests use to force fine interleaving).
    ///
    /// `entries[0]` is the main thread's entry. Any further entries are extra
    /// functions to transpile up front; real Vita modules leave these out and let
    /// code-pointer discovery find thread entries, but a caller that already knows
    /// the entry addresses (a test, or a module with an export table) can name them.
    #[allow(clippy::too_many_arguments)]
    #[cfg(feature = "wasm")]
    pub fn with_quantum(
        code: &[u8],
        base: u32,
        thumb: bool,
        entries: &[u32],
        externs: &[transpiler::Extern],
        mem_bytes: u32,
        host: H,
        quantum_fuel: u64,
    ) -> Result<ThreadedScheduler<H>, RunError> {
        let entry = entries[0] & !1;
        let entries: Vec<u32> = entries.iter().map(|e| e & !1).collect();
        let program = transpiler::Program {
            code,
            base,
            thumb,
            entries: &entries,
            arm_entries: &[],
            externs,
            redirects: &[],
            // Raw-image entry point (the ARM corpus and tests): no NID import table,
            // so nothing here is known to be inlinable. The retail path goes through
            // `from_linked`, which passes the linker's list.
            inline_imports: &[],
            noreturn_svc: &[],
            noreturn_imports: &[],
            mem_bytes,
            discover_code_pointers: true,
            import_memory: true,
            host_off: 0,
        };
        let artifact = transpiler::transpile(&program)?;
        let settings = transpiler::EmitSettings::capture();
        wasmparser::validate(&artifact.wasm)
            .map_err(|e| RunError::Wasm(format!("invalid module: {e}")))?;

        let mut cfg = Config::new();
        cfg.wasm_threads(true);
        cfg.shared_memory(true);
        cfg.consume_fuel(true);
        let engine = Engine::new(&cfg).map_err(|e| RunError::Wasm(e.to_string()))?;
        let module = Module::from_binary(&engine, &artifact.wasm)?;
        let runtime = Arc::new(crate::RuntimeCode::new(
            &engine,
            program.to_owned(),
            artifact.funcs.iter().map(|f| f.addr).collect(),
            settings,
            artifact.runtime_off,
        ));

        // One shared memory, sized exactly as the transpiler declared (the guest
        // region plus the appended indirect-dispatch address table), imported into
        // every thread instance. Seed the image into it once.
        let pages = artifact.mem_pages;
        let mem_ty = wasmtime::MemoryType::shared(pages, pages);
        let shared_mem =
            SharedMemory::new(&engine, mem_ty).map_err(|e| RunError::Wasm(e.to_string()))?;
        write_shared(&shared_mem, 0, code);

        let host = Arc::new(Mutex::new(host));
        let (instance_pre, runtime) =
            build_instance_pre(&engine, &module, &shared_mem, &host, base, artifact.dirty_off, Some(runtime))?;
        let engine = WasmtimeEngine {
            engine,
            module,
            instance_pre,
            shared_mem,
            host: host.clone(),
            base,
            quantum_fuel,
            // The raw-image path (the ARM corpus, unit tests) keeps wasmtime's own
            // periodic preemption: its hosts are mock `ImportDispatch`es with no
            // scheduler and no game clock, so there is nothing for a work counter to
            // bill. See `from_linked`, which is the retail path.
            fuel_interval: 0,
            arm_word_off: artifact.arm_word_off,
            mirror_off: artifact.mirror_off,
            dirty_off: artifact.dirty_off,
            runtime,
        };

        // The main thread: sp near the top of the region (with startup headroom), no
        // entry args, and the host's own id for the initial thread - which is NOT zero,
        // because the guest is told this id and no SceUID on hardware is ever zero
        // (see `MAIN_THID`).
        let main = engine.instantiate_thread(
            vitaslop_runtime::host_calls::MAIN_THID,
            entry & !1,
            0,
            0,
            0,
            0,
            main_stack_top(base, mem_bytes),
            vitaslop_runtime::host_calls::DEFAULT_THREAD_PRIORITY,
        )?;
        Ok(ThreadedScheduler { inner: Inner::Baton(Box::new(Scheduler::new(engine, host, main))) })
    }

    /// Stand up a preemptive run of a multi-module linked title
    /// ([`vitaslop_runtime::link::LinkedProgram`]) - the faithful counterpart to the
    /// single-thread [`Vm::from_linked`](crate::Vm::from_linked). Transpiles
    /// *leniently* (still-unlifted functions become trapping stubs) with an imported
    /// shared memory and the inter-module redirects, seeds the combined image, and
    /// makes the main thread run every module's `module_start` in load order (shared
    /// libraries first, the executable last) before returning control to the
    /// scheduler loop. Returns the scheduler and the addresses that became stubs (as
    /// `(guest addr, wasm function index)`).
    #[cfg(feature = "wasm")]
    pub fn from_linked(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
    ) -> Result<(ThreadedScheduler<H>, Vec<(u32, u32)>), RunError> {
        Self::from_linked_with_cache(linked, host, quantum_fuel, None)
    }

    /// [`Self::from_linked`], reusing the COMPILED module from `cache` when this exact build made
    /// one for this program under these transpile settings - see [`crate::compile_cache`]. A hit
    /// skips the transpile, the validation and the whole Cranelift compile.
    #[cfg(feature = "wasm")]
    pub fn from_linked_with_cache(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
        cache: Option<&crate::compile_cache::CompileCache>,
    ) -> Result<(ThreadedScheduler<H>, Vec<(u32, u32)>), RunError> {
        let (engine, main, stubs) = Self::build_linked(linked, host, quantum_fuel, cache, false)?;
        let main = engine.instantiate_thread_seq(
            vitaslop_runtime::host_calls::MAIN_THID,
            main.entries,
            main.args[0],
            main.args[1],
            main.args[2],
            main.args[3],
            main.sp,
            main.priority,
            None,
        )?;
        let host = engine.host_handle();
        Ok((ThreadedScheduler { inner: Inner::Baton(Box::new(Scheduler::new(engine, host, main))) }, stubs))
    }

    /// Stand up a linked title on Dynarmic. No transpile, Cranelift
    /// compile or compile-cache access happens on this path.
    #[cfg(feature = "dynarmic")]
    pub fn from_linked_dynarmic(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
    ) -> Result<(ThreadedScheduler<H>, Vec<(u32, u32)>), (H, String)> {
        use vitaslop_dynarmic::backend::DEFAULT_CODE_CACHE;
        use vitaslop_dynarmic::engine::DynarmicEngine;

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
            true,
            host.clone(),
            ticks,
            DEFAULT_CODE_CACHE,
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
            vitaslop_runtime::host_calls::MAIN_THID,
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
            target: "vitaslop::status",
            "boot: Dynarmic engine ({} module entries, {} externs, {} redirects, {} ticks/quantum; no transpile or Cranelift compile)",
            linked.module_inits.len(),
            externs.len(),
            redirects.len(),
            ticks
        );
        Ok((
            ThreadedScheduler {
                inner: Inner::Dynarmic(Box::new(Scheduler::new(engine, host, main))),
            },
            Vec::new(),
        ))
    }

    /// Transpile (or load from `cache`), compile and seed a linked title, and say how its main
    /// thread starts - everything both schedulers share. `smp` builds the PARALLEL module
    /// (`transpiler::set_smp`: atomics, the per-instance exclusive monitor, preempt words) and
    /// is restored afterwards, the transpiler's flag being a thread-local the next build on this
    /// thread would otherwise inherit.
    #[cfg(feature = "wasm")]
    fn build_linked(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
        cache: Option<&crate::compile_cache::CompileCache>,
        smp: bool,
    ) -> Result<(WasmtimeEngine<H>, MainBirth, Vec<(u32, u32)>), RunError> {
        let was_smp = transpiler::smp();
        transpiler::set_smp(smp);
        let built = Self::build_linked_inner(linked, host, quantum_fuel, cache);
        transpiler::set_smp(was_smp);
        built
    }

    /// This process's resident memory, from /proc/self/status (Linux only).
    /// Best-effort: (0, 0) when the file cannot be read, e.g. on desktop OSes.
    #[cfg(feature = "wasm")]
    fn host_rss_mb() -> (usize, usize) {
        let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
            return (0, 0);
        };
        let mut rss = 0;
        let mut hwm = 0;
        for line in status.lines() {
            let Some((key, rest)) = line.split_once(':') else {
                continue;
            };
            let kb: usize = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            match key {
                "VmRSS" => rss = kb / 1024,
                "VmHWM" => hwm = kb / 1024,
                _ => {}
            }
        }
        (rss, hwm)
    }

    /// One line of memory state for the compile phase brackets: host RSS and the
    /// Rust heap, both live and peak. A death inside validate or Cranelift compile
    /// leaves the last such line as the only memory reading for the phase.
    #[cfg(feature = "wasm")]
    fn log_compile_memory(phase: &str) {
        let (rss, hwm) = Self::host_rss_mb();
        let (live, peak) = vitaslop_platform::heap::live_peak_mb();
        tracing::info!(
            target: "vitaslop::status",
            "compile: {phase} (host rss {rss} MB, peak {hwm} MB; rust heap {live} MB live, {peak} MB peak)",
        );
    }

    #[cfg(feature = "wasm")]
    fn build_linked_inner(
        linked: &vitaslop_runtime::link::LinkedProgram,
        host: H,
        quantum_fuel: u64,
        cache: Option<&crate::compile_cache::CompileCache>,
    ) -> Result<(WasmtimeEngine<H>, MainBirth, Vec<(u32, u32)>), RunError> {
        // >>> THE RETAIL PATH EMITS THE WORK COUNTER, AND PREEMPTS ON IT. This is what
        // lets native bill its game clock in GUEST INSTRUCTIONS like the browser does,
        // rather than in wasm operators - see `WasmtimeThread::arm_retired` for the
        // livelock that kept it on operators until now, and `host_calls::QUANTUM_ARM` for what
        // the unit buys. The interval is the same quantum wasmtime's periodic yield used,
        // so the preemption GRANULARITY is unchanged; what changes is that every
        // preemption is now a call through our own import, where the counter can be read.
        transpiler::set_fuel_interval(u32::try_from(quantum_fuel).unwrap_or(u32::MAX));
        let explicit_bounds = explicit_bounds();
        let mut engine = retail_engine(explicit_bounds, true)?;
        // The cache's name for this module: this executable's build, the transpile settings in
        // force (read now, with the fuel interval set), and the program - see `compile_cache`.
        // The link's inline choices are baked into the module too, so they name it as well, and
        // so does the trap mode: it changes the compiled code, and a cached module made under
        // the other mode must be a miss here rather than a deserialize wasmtime refuses.
        let cache_entry = cache.map(|c| {
            c.entry(&format!(
                "{}{}explicit-bounds={}",
                transpiler::codegen_fingerprint(),
                vitaslop_runtime::vita::inline_settings_fingerprint(),
                u8::from(explicit_bounds)
            ))
        });
        // The settings the main module is made (or was made, on a hit) under, for the side
        // modules code found at run time becomes - see `crate::runtime_code`.
        let settings = transpiler::EmitSettings::capture();
        let t_boot = std::time::Instant::now();
        let hit = cache_entry.as_ref().and_then(|e| e.load(&engine));
        let (module, layout) = if let Some(hit) = hit {
            transpiler::set_fuel_interval(u32::MAX);
            tracing::info!(
                target: "vitaslop::status",
                "compile cache HIT: loaded the compiled module in {:.0} ms - no transpile, no Cranelift compile",
                t_boot.elapsed().as_secs_f64() * 1000.0
            );
            hit
        } else {
        // >>> THE TRANSPILE'S OWN PEAK, SPLIT FROM THE ENGINE COMPILE THAT FOLLOWS IT.
        //
        // Transpile is the allocation peak of the whole system and the browser does it in a
        // worker under a 4,096 MB ceiling, so "which half of the boot took 2 GB" is the
        // question that decides whether a title can be brought up at all. The transpiler crate
        // is deliberately dependency-light and cannot read these counters itself; this is the
        // nearest caller that can. See `vitaslop_platform::heap`.
        vitaslop_platform::heap::reset_peak();
        let mut built = transpiler::transpile_lenient(&linked.shared_program());
        let t_transpiled = std::time::Instant::now();
        {
            let (live, peak) = vitaslop_platform::heap::live_peak_mb();
            // `vitaslop::status`, not `vitaslop::perf`: every documented repro command in this
            // project runs at `warn,vitaslop::status=info`, so a boot fact on the perf target is
            // a boot fact nobody ever sees
            // [[vitaslop-a-diagnostic-at-debug-is-a-diagnostic-that-does-not-exist]].
            tracing::info!(
                target: "vitaslop::status",
                "transpile: RUST HEAP peaked at {peak} MB and holds {live} MB after it (the module's bytes plus whatever the lift did not give back)",
            );
        }
        vitaslop_platform::heap::reset_peak();
        // Leave the thread as we found it: the emitted module carries its own interval
        // and every runtime reader takes it from `ThreadData`, so nothing after this
        // point should depend on a thread-local that another transpile could inherit.
        transpiler::set_fuel_interval(u32::MAX);
        // >>> THE CODE EXPANSION FACTOR, reported unconditionally on the engine that takes
        // every calibration measurement. The game clock is charged per unit of fuel and a
        // unit of fuel is one executed wasm operator, so the emulated Vita's CPU speed is
        // `fuel rate / this number`. Codegen work moves it, and until it was printed
        // nothing in a run said so - the constant it calibrates
        // (`vitaslop_runtime::host_calls::QUANTUM_CPU_US`) derives from a figure that was only
        // ever estimated in a comment.
        {
            let x = built.artifact.expansion;
            // >>> MODULE SIZE, which is a cost no operator count and no wall clock reports.
            // The engine this ships on is a phone browser, where the module has to be
            // fetched, parsed and compiled before a frame is drawn and where the project
            // has repeatedly found itself memory-bound. A codegen change that emits fewer
            // operators emits fewer BYTES too, and that is worth something on its own.
            tracing::info!(
                target: "vitaslop::perf",
                "module: {:.2} MB of wasm ({} bytes) for {} guest instructions - {:.1} bytes \
                 each",
                built.artifact.wasm.len() as f64 / (1024.0 * 1024.0),
                built.artifact.wasm.len(),
                x.arm_instructions,
                built.artifact.wasm.len() as f64 / x.arm_instructions.max(1) as f64,
            );
            tracing::info!(
                target: "vitaslop::perf",
                "code expansion: {:.2} wasm operators per guest instruction \
                 ({} instructions -> {} operators), of which {:.1}% ({}) are moves of the \
                 ARM registers and flags to and from the instance globals. The game clock \
                 is billed in guest INSTRUCTIONS where the emitted work counter exists \
                 (the browser), and that counter rides the fuel commit at no extra cost, \
                 so the expansion no longer divides the emulated CPU's speed there",
                x.per_instruction(),
                x.arm_instructions,
                x.emitted_ops,
                x.core_state_share(),
                x.core_state_ops,
            );
            // The low-bank NEON cache, statically: how often a vector operand on Q0..Q7
            // came out of a local instead of a four-global gather or scatter.
            tracing::info!(
                target: "vitaslop::perf",
                "neon low-bank cache: {} operand accesses served from a local against {} \
                 quad gathers and {} write-backs (the uncached code did one gather per read \
                 and one scatter per write)",
                x.neon_cache_hits,
                x.neon_cache_gathers,
                x.neon_cache_writebacks,
            );
            // >>> AND THE SPLIT OF THAT BOOKKEEPING, because the total names no fix. Three
            // unrelated mechanisms share it: the work counter (commits + fuel checks), the
            // guest-store dirty map, and the promotion cache. The commits-per-guest-
            // instruction figure is the one that says whether the flush POLICY costs more
            // than the commit does.
            {
                let cache = x
                    .unbilled_ops
                    .saturating_sub(x.unbilled_work_ops)
                    .saturating_sub(x.unbilled_dirty_ops);
                let pct = |n: u64| 100.0 * n as f64 / x.unbilled_ops.max(1) as f64;
                tracing::info!(
                    target: "vitaslop::perf",
                    "bookkeeping split: work counter {} ops ({:.1}%) over {} commits \
                     ({:.2} commits per guest instruction), dirty map {} ops ({:.1}%) over \
                     {} marks ({} ELIDED, {:.1}% of the store sites, by the run coalescer; \
                     {} of them ({:.1}%) are SP-relative, which is the alternative cut                      that was rejected), \
                     promotion cache {} ops ({:.1}%)",
                    x.unbilled_work_ops,
                    pct(x.unbilled_work_ops),
                    x.work_flushes,
                    x.work_flushes as f64 / x.arm_instructions.max(1) as f64,
                    x.unbilled_dirty_ops,
                    pct(x.unbilled_dirty_ops),
                    x.dirty_marks,
                    x.dirty_marks_elided,
                    100.0 * x.dirty_marks_elided as f64
                        / (x.dirty_marks + x.dirty_marks_elided).max(1) as f64,
                    x.dirty_sp_stores,
                    100.0 * x.dirty_sp_stores as f64
                        / (x.dirty_marks + x.dirty_marks_elided).max(1) as f64,
                    cache,
                    pct(cache),
                );
            }
            // >>> AND WHICH LOWERING SPENDS THEM. The average is a corpus statistic; a fix
            // has to land on a particular lowering, and the two are not the same question.
            // Ranked by TOTAL operators (what a change is worth) with the per-statement
            // cost alongside (how bad the lowering is), because those two rankings
            // disagree: a 40-operator lowering used twice is not the target a 6-operator
            // one used a million times is.
            {
                let mut rows: Vec<(&'static str, u64, u64)> =
                    vitaslop_transpiler::StmtKind::ALL
                        .iter()
                        .enumerate()
                        .map(|(i, k)| (k.label(), x.by_stmt[i].0, x.by_stmt[i].1))
                        .filter(|r| r.2 != 0)
                        .collect();
                rows.sort_by_key(|r| std::cmp::Reverse(r.1));
                let total: u64 = rows.iter().map(|r| r.1).sum();
                let line: Vec<String> = rows
                    .iter()
                    .map(|(label, ops, n)| {
                        format!(
                            "{label} {:.1}% ({ops} ops over {n}, {:.1} each)",
                            100.0 * *ops as f64 / total.max(1) as f64,
                            *ops as f64 / *n as f64,
                        )
                    })
                    .collect();
                tracing::info!(
                    target: "vitaslop::perf",
                    "operators by lowering: {}",
                    line.join("; "),
                );
            }
            // >>> AND INSIDE THE LARGEST LINE, the shape that dominates it. `flags-add` is
            // already gated on flag liveness, so its cost is decided by WHICH flags stay
            // live - and C alone is nine of its operators.
            {
                let total: u64 = x.flags_add_live.iter().sum();
                let mut rows: Vec<(String, u64)> = (0..16usize)
                    .filter(|m| x.flags_add_live[*m] != 0)
                    .map(|m| {
                        let name: String = [(0, 'N'), (1, 'Z'), (2, 'C'), (3, 'V')]
                            .iter()
                            .filter(|(b, _)| m & (1 << b) != 0)
                            .map(|(_, c)| *c)
                            .collect();
                        (if name.is_empty() { "-".into() } else { name }, x.flags_add_live[m])
                    })
                    .collect();
                rows.sort_by_key(|r| std::cmp::Reverse(r.1));
                let line: Vec<String> = rows
                    .iter()
                    .map(|(n, c)| format!("{n} {c} ({:.1}%)", 100.0 * *c as f64 / total.max(1) as f64))
                    .collect();
                tracing::info!(
                    target: "vitaslop::perf",
                    "flags-add by live mask: {} - and {} of {total} ({:.1}%) have a \
                     compile-time carry-in",
                    line.join(", "),
                    x.flags_add_const_cin,
                    100.0 * x.flags_add_const_cin as f64 / total.max(1) as f64,
                );
            }
            // >>> THE CONTROL-FLOW SHAPE. Not an operator count and not priced by one: a
            // dispatch re-entry is an INDIRECT BRANCH through the function's `br_table`,
            // which costs a prediction rather than an operator.
            tracing::info!(
                target: "vitaslop::perf",
                "control flow: {} blocks ({:.1} guest instructions each), {:.1}% end in a \
                 FALLTHROUGH (straight-line, free), {} dispatch re-entries - one indirect \
                 branch per {:.1} guest instructions",
                x.blocks,
                x.arm_instructions as f64 / x.blocks.max(1) as f64,
                100.0 * x.fallthrough_blocks as f64 / x.blocks.max(1) as f64,
                x.dispatch_reentries,
                x.arm_instructions as f64 / x.dispatch_reentries.max(1) as f64,
            );
            // What the counter does NOT bill, so the standing cross-check against
            // wasmtime's own metering (`software_fuel_report`) has a predicted value
            // instead of an unexplained one.
            tracing::info!(
                target: "vitaslop::perf",
                "work counter: {} operators of its own bookkeeping are NOT billed \
                 ({:.1}% of what the module executes), so a real engine's metering of the \
                 same code reads that much HIGHER than ours",
                x.unbilled_ops,
                x.unbilled_share(),
            );
            // >>> AND WHAT PROMOTING THOSE MOVES INTO WASM LOCALS WOULD ACTUALLY BE
            // WORTH. The share above is a CEILING and reads far higher than the truth:
            // most core-state accesses sit in straight-line runs too short to pay a
            // promotion back. See `transpiler::promote` for the policy and for the
            // measured price of a converted access.
            let p = x.promotion;
            tracing::info!(
                target: "vitaslop::perf",
                "register promotion model: {} straight-line runs, {} accesses would \
                 become LOCAL ({:.1}% of all operators), {} would stay on their globals, \
                 costing {} added operators ({:+.1}%); longest run {} accesses",
                p.runs,
                p.converted,
                p.converted_share(x.emitted_ops),
                p.left,
                p.overhead,
                p.overhead_share(x.emitted_ops),
                p.longest_run,
            );
            // WHAT ENDED THE RUNS the unpromotable accesses were in. A call is not
            // negotiable - the callee reaches the same globals - but a scope boundary is
            // an `if`/`end` from ARM predication, which a smarter policy could carry a
            // cache across. This split is what says whether writing that policy pays.
            tracing::info!(
                target: "vitaslop::perf",
                "register promotion, accesses left behind by cause: {} call, {} scope \
                 (if/else/end), {} branch, {} return/trap",
                p.lost_to[transpiler::promote::Ender::Call as usize],
                p.lost_to[transpiler::promote::Ender::Scope as usize],
                p.lost_to[transpiler::promote::Ender::Branch as usize],
                p.lost_to[transpiler::promote::Ender::Exit as usize],
            );
        }
        // The layout by move, and `built` dropped before the compile: only the layout
        // numbers are needed after it, and the artifact's function table (an export
        // string per function) should not sit resident through Cranelift.
        let layout = crate::compile_cache::Layout {
            funcs: built.artifact.funcs.iter().map(|f| f.addr).collect(),
            mem_pages: built.artifact.mem_pages,
            arm_word_off: built.artifact.arm_word_off,
            mirror_off: built.artifact.mirror_off,
            dirty_off: built.artifact.dirty_off,
            runtime_off: built.artifact.runtime_off,
            stubbed: std::mem::take(&mut built.stubbed),
            stub_wasm_indices: std::mem::take(&mut built.stub_wasm_indices),
            decode_gaps: std::mem::take(&mut built.decode_gaps),
        };
        Self::log_compile_memory("Cranelift compile starting");
        let wasm = std::mem::take(&mut built.artifact.wasm);
        drop(built);
        if serial_compile(wasm.len()) {
            tracing::info!(
                target: "vitaslop::status",
                "compile: serial Cranelift compilation for {} MiB wasm module",
                wasm.len() / (1024 * 1024)
            );
            engine = retail_engine(explicit_bounds, false)?;
        }
        let module = compile_module(&engine, wasm)?;
        let t_compiled = std::time::Instant::now();
        tracing::info!(
            target: "vitaslop::status",
            "boot: transpile {:.0} ms, Cranelift compile {:.0} ms",
            (t_transpiled - t_boot).as_secs_f64() * 1000.0,
            (t_compiled - t_transpiled).as_secs_f64() * 1000.0
        );
        if let Some(e) = &cache_entry {
            Self::log_compile_memory("compiled, before cache store");
            e.store(&module, &layout);
            Self::log_compile_memory("cache stored");
        }
        (module, layout)
        };
        // Record the wasm-index -> guest-address table before anything can trap, so a
        // backtrace names guest code instead of listing module indices.
        record_function_addresses(layout.funcs.clone());
        // Record the decode gaps the same way, so a trap can say whether its block
        // is one of them. The layout carries them on a cache hit too.
        record_decode_gaps(layout.decode_gaps.iter().map(|g| g.addr).collect());
        let fuel_interval = u32::try_from(quantum_fuel).unwrap_or(u32::MAX);

        let pages = layout.mem_pages;
        let mem_ty = wasmtime::MemoryType::shared(pages, pages);
        let shared_mem =
            SharedMemory::new(&engine, mem_ty).map_err(|e| RunError::Wasm(e.to_string()))?;
        write_shared(&shared_mem, 0, &linked.image);

        // The main module's `module_start(SceSize args, void *argp)` is handed the launch
        // arguments the way a Vita loader passes them: `argp` points to a run of
        // NUL-terminated strings (argv), `args` is their total byte length. The executable's
        // `main` parses this argv and derives its data paths from `argv[0]` (the self path);
        // handed an empty block it walks off an uninitialized path and faults deep in startup.
        // Seed a one-argument block (the app's own eboot path) in the stack headroom - the
        // region the crt already expects the kernel to have populated.
        let arg_block: &[u8] = b"app0:/eboot.bin\0";
        // High in the 1 MiB headroom (well above the initial SP and its crt scratch, below the
        // region end), so nothing the stack does can clobber it.
        let arg_ptr = linked.base.wrapping_add(linked.mem_bytes).wrapping_sub(0x1000);
        write_shared(&shared_mem, (arg_ptr - linked.base) as usize, arg_block);
        let arg_len = arg_block.len() as u32;

        let main_prio = host.main_thread_priority();
        let host = Arc::new(Mutex::new(host));
        // Let the stall watchdog read the sync state from outside the run. Registered here
        // rather than on the raw-image path because this is the retail one - the only one a
        // title can hang in. Costs nothing when no watchdog is armed.
        {
            let h = host.clone();
            // The dump reads GUEST memory too, so a lightweight mutex a stalled thread is
            // parked on names its HOLDER (`vita::lwwork` keeps owner and count in the work
            // area, not on the host). Reading it from here is sound for the same reason
            // `read_mem` is: the watchdog fires when nothing has advanced, so no fiber is
            // mid-write, and a word read that raced one would still only misreport a
            // diagnostic - it can never disturb the run.
            let mem = shared_mem.clone();
            let mem_base = linked.base;
            let read_word = move |addr: u32| -> u32 {
                let off = addr.wrapping_sub(mem_base) as usize;
                let data = mem.data();
                if off.checked_add(4).is_none_or(|end| end > data.len()) {
                    return 0;
                }
                // SAFETY: as `read_mem` above - a stalled run has no fiber running.
                let mut b = [0u8; 4];
                for (i, out) in b.iter_mut().enumerate() {
                    *out = unsafe { *data[off + i].get() };
                }
                u32::from_le_bytes(b)
            };
            crate::watchdog::register_sync_dump(Box::new(move || match h.try_lock() {
                Ok(g) => Ok(g.sync_dump_with(&read_word)),
                Err(std::sync::TryLockError::WouldBlock) => {
                    Err("the host lock was held by a thread inside a host call")
                }
                Err(std::sync::TryLockError::Poisoned(_)) => Err("the host lock is poisoned"),
            }));
        }
        let runtime = Arc::new(crate::RuntimeCode::new(
            &engine,
            linked.shared_program().to_owned(),
            layout.funcs.clone(),
            settings,
            layout.runtime_off,
        ));
        let (instance_pre, runtime) = build_instance_pre(
            &engine,
            &module,
            &shared_mem,
            &host,
            linked.base,
            layout.dirty_off,
            Some(runtime),
        )?;
        let engine = WasmtimeEngine {
            engine,
            module,
            instance_pre,
            shared_mem,
            host: host.clone(),
            base: linked.base,
            quantum_fuel,
            fuel_interval,
            arm_word_off: layout.arm_word_off,
            mirror_off: layout.mirror_off,
            dirty_off: layout.dirty_off,
            runtime,
        };

        // The main thread runs every module_start in load order, then (as the last
        // entry) the eboot's - which is where a render loop lives.
        let sp = main_stack_top(linked.base, linked.mem_bytes);
        let main = MainBirth { entries: linked.module_inits.clone(), args: [arg_len, arg_ptr, 0, 0], sp, priority: main_prio };

        // >>> EVERY DECODE GAP INSIDE A LIFTED FUNCTION, REPORTED UNCONDITIONALLY.
        //
        // A stub is loud (calling it traps), but a gap INSIDE a function that otherwise
        // lifted is silent: the block is cut at the bad instruction and the rest of the
        // loop simply never runs. On one title that was two undecodable NEON ops in an
        // audio mixer, and the symptom was a null dereference several calls away with
        // nothing anywhere naming the cause. `VITASLOP_TRANSPILE_REPORT` cannot cover
        // this - it walks the call graph, and these functions are reached only through
        // vtables - so the census is printed here, from the build that actually runs
        // (the layout carries the gaps on a compile-cache hit too).
        //
        // The list is mostly noise - tentative discovery proposes addresses that turn
        // out to be DATA - so it is deduplicated by REASON, with the count and one
        // example (address and raw word) per reason, top reasons first. Every reason
        // is eligible, not only the SIMD/VFP space: a refused integer opcode is the
        // same hole in coverage. A gap is a hole in ISA COVERAGE, not a defect in
        // this run; each one TRAPS if its path is ever executed, and that trap names
        // the address that actually mattered.
        if !layout.decode_gaps.is_empty() {
            let census = decode_gap_census(&layout.decode_gaps);
            tracing::warn!(
                target: "vitaslop::status",
                gaps = layout.decode_gaps.len(),
                reasons = census.len(),
                "decode gaps INSIDE lifted functions. Each one TRAPS if its path runs, so a gap here is a hole in ISA coverage, not a crash waiting to happen. Many are tentative discovery walking into data; confirm each example against the decoder at its real alignment before implementing it."
            );
            for (reason, count, example) in census.iter().take(12) {
                tracing::warn!(
                    target: "vitaslop::status",
                    "  decode gap reason: {reason} x{count} (e.g. @ {:#010x} raw {:#010x})",
                    example.addr,
                    example.raw,
                );
            }
            if census.len() > 12 {
                tracing::warn!(
                    target: "vitaslop::status",
                    "  decode gap reasons: {} further reason(s) not listed",
                    census.len() - 12,
                );
            }
        }
        let stubs = layout
            .stubbed
            .iter()
            .copied()
            .zip(layout.stub_wasm_indices.iter().copied())
            .collect();
        let _ = &host;
        Ok((engine, main, stubs))
    }

    /// Borrow the shared host (e.g. to read captured output after the run).
    pub fn host(&self) -> std::sync::MutexGuard<'_, H> {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.engine().host.lock().unwrap_or_else(|e| e.into_inner()),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.core().host().lock().unwrap_or_else(|e| e.into_inner()),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.host(),
        }
    }

    /// Scheduler-side faults (traps recorded at thread end). The parallel engine
    /// has no scheduler core, so it reports none; host-side faults still come
    /// from the host state.
    pub fn fault_log(&self) -> vitaslop_runtime::fault::FaultLog {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.core().faults().clone(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.core().faults().clone(),
            #[cfg(feature = "wasm")]
            Inner::Smp(_) => vitaslop_runtime::fault::FaultLog::new(),
        }
    }

    /// What this run has translated at run time - see [`crate::runtime_code`].
    pub fn runtime_stats(&self) -> crate::RuntimeStats {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.engine().runtime_stats(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(_) => crate::RuntimeStats::default(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.runtime_stats(),
        }
    }

    /// Whether this run is the PARALLEL engine (`crate::smp`).
    pub fn is_smp(&self) -> bool {
        #[cfg(feature = "wasm")]
        {
            matches!(self.inner, Inner::Smp(_))
        }
        #[cfg(not(feature = "wasm"))]
        {
            false
        }
    }

    /// Whether this run is the Dynarmic engine.
    pub fn is_dynarmic(&self) -> bool {
        #[cfg(feature = "dynarmic")]
        {
            matches!(self.inner, Inner::Dynarmic(_))
        }
        #[cfg(not(feature = "dynarmic"))]
        {
            false
        }
    }

    /// Whether a frame's scenes must be taken THROUGH ITS FLIP only - the parallel engine
    /// overlapped (`crate::smp::overlap`), where the next frame's are already arriving.
    pub fn overlapped(&self) -> bool {
        #[cfg(feature = "wasm")]
        {
            matches!(self.inner, Inner::Smp(_)) && crate::smp::overlap()
        }
        #[cfg(not(feature = "wasm"))]
        {
            false
        }
    }

    /// Stop the guest at a switch point for a write into memory it may be writing (a render
    /// target's write-back), and let it go again. Nothing on the one-at-a-time engine, where no
    /// guest runs between frames.
    pub fn pause_guest(&mut self) {
        #[cfg(feature = "wasm")]
        if let Inner::Smp(s) = &mut self.inner {
            s.pause_guest();
        }
    }

    pub fn resume_guest(&mut self) {
        #[cfg(feature = "wasm")]
        if let Inner::Smp(s) = &mut self.inner {
            s.resume_guest();
        }
    }

    /// The game time display frame `frame` took, flip to flip, when the parallel engine
    /// remembers it - see `crate::smp::SmpRun::frame_advance_us`. `None` on the one-at-a-time
    /// engine, where the clock around the step that ran the frame IS that frame's.
    pub fn frame_advance_us(&self, frame: u64) -> Option<u64> {
        #[cfg(not(feature = "wasm"))]
        let _ = frame;
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.frame_advance_us(frame),
            #[cfg(feature = "wasm")]
            Inner::Baton(_) => None,
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(_) => None,
        }
    }

    /// The game time from frame `from`'s flip to frame `to`'s on the parallel engine - see
    /// `crate::smp::SmpRun::frame_span_us`. `None` on the one-at-a-time engine.
    pub fn frame_span_us(&self, from: u64, to: u64) -> Option<u64> {
        #[cfg(not(feature = "wasm"))]
        let _ = (from, to);
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.frame_span_us(from, to),
            #[cfg(feature = "wasm")]
            Inner::Baton(_) => None,
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(_) => None,
        }
    }

    /// The presenter's late-present handle (`crate::smp::late_present`): `None` on the
    /// one-at-a-time engine and when it is off.
    pub fn late_handle(&self) -> Option<crate::smp::LatePresent> {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.late_handle(),
            #[cfg(feature = "wasm")]
            Inner::Baton(_) => None,
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(_) => None,
        }
    }

    /// Frames the guest ran during slow presents (`crate::smp::late_present`).
    pub fn late_opened(&self) -> u64 {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.late_opened(),
            #[cfg(feature = "wasm")]
            Inner::Baton(_) => 0,
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(_) => 0,
        }
    }

    /// The parallel engine's per-worker line for an end-of-run report; `None` on the
    /// one-at-a-time engine.
    pub fn smp_report(&self) -> Option<String> {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => Some(s.report()),
            #[cfg(feature = "wasm")]
            Inner::Baton(_) => None,
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(_) => None,
        }
    }

    /// Run `f` against the host WITH guest memory in hand - the accessor for anything that
    /// reaches guest-resident state from outside a host call. See
    /// [`vitaslop_runtime::sched::SchedCore::with_host_words`].
    pub fn with_host_words<R>(
        &mut self,
        f: impl FnOnce(&mut H, &mut dyn vitaslop_runtime::host_calls::GuestWords) -> R,
    ) -> R {
        match &mut self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.core_mut().with_host_words(f),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.core_mut().with_host_words(f),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => {
                let mut f = Some(f);
                let mut out = None;
                s.with_host_words_dyn(&mut |h, w| {
                    if let Some(f) = f.take() {
                        out = Some(f(h, w));
                    }
                });
                out.expect("with_host_words_dyn runs its closure once")
            }
        }
    }

    /// Read `len` bytes of guest memory at guest address `addr` (diagnostic; the
    /// shared image outlives any trap, so a probe can inspect object state after a
    /// fault). Returns an empty vec if the range is out of bounds.
    pub fn read_guest(&self, addr: u32, len: usize) -> Vec<u8> {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.engine().read_guest(addr, len),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.engine().read_guest(addr, len),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.engine_read_guest(addr, len),
        }
    }

    /// Diagnostic: overwrite guest memory at `addr` (used by the probe's POKE knob).
    pub fn write_guest(&self, addr: u32, bytes: &[u8]) {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.engine().write_guest(addr, bytes),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.engine().write_guest(addr, bytes),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.engine_write_guest(addr, bytes),
        }
    }

    /// Bulk-read `buf.len()` bytes of guest memory at `addr` into `buf`. Returns
    /// false (leaving `buf` untouched) if the range is out of bounds. This is the
    /// whole-region read a memory scanner does repeatedly, so it is one block copy
    /// rather than [`read_guest`](Self::read_guest)'s allocate-and-loop.
    pub fn read_guest_into(&self, addr: u32, buf: &mut [u8]) -> bool {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.engine().read_guest_into(addr, buf),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.engine().read_guest_into(addr, buf),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.engine_read_guest_into(addr, buf),
        }
    }

    /// The guest address range backed by linear memory, as `(base, len)`. A memory
    /// scanner needs it to know what there is to search.
    pub fn guest_region(&self) -> (u32, usize) {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => {
                let e = b.engine();
                (e.base, e.shared_mem.data().len())
            }
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.engine().guest_region(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.guest_region(),
        }
    }

    /// Display frame boundaries (flips) observed so far. A live windowed front-end
    /// steps one frame per redraw via `run_frames(frames() + 1, ..)`.
    pub fn frames(&self) -> u64 {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.frames(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.frames(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.frames(),
        }
    }

    /// Thread resumes so far - the scheduler's own activity, for a profiler that has
    /// to separate the guest's work from the cost of switching between guest threads.
    pub fn rounds_total(&self) -> u64 {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.rounds_total(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.rounds_total(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.resumes(),
        }
    }

    /// `(live, finished)` guest threads - see
    /// [`vitaslop_runtime::sched::SchedCore::thread_census`].
    pub fn thread_census(&self) -> (usize, usize) {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.thread_census(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.thread_census(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.census(),
        }
    }

    /// Who actually got the CPU - see
    /// [`vitaslop_runtime::sched::SchedCore::cpu_share_report`].
    pub fn cpu_share_report(&self) -> String {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.cpu_share_report(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.cpu_share_report(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.report(),
        }
    }

    /// How much of the device's parallelism the run used - see
    /// [`vitaslop_runtime::sched::SchedCore::runnable_report`].
    pub fn runnable_report(&self) -> String {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.runnable_report(vitaslop_runtime::host_calls::guest_cores()),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.runnable_report(vitaslop_runtime::host_calls::guest_cores()),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.report(),
        }
    }

    /// `(total fuel burned, samples, largest single burn)` - see
    /// [`vitaslop_runtime::sched::SchedCore::fuel_report`].
    pub fn fuel_report(&self) -> (u64, u64, u64) {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.fuel_report(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.fuel_report(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.fuel_report(),
        }
    }

    /// Cumulative retired guest ARM instructions - see
    /// [`vitaslop_runtime::sched::SchedCore::arm_report`].
    pub fn arm_report(&self) -> u64 {
        match &self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.arm_report(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.arm_report(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.arm_report(),
        }
    }

    /// Run cooperatively until the process halts, every thread finishes, or the run
    /// deadlocks / errors. Delegates to the shared scheduler policy.
    pub fn run(&mut self) -> RunReport {
        match &mut self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.run(),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.run(),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.run_frames(u64::MAX),
        }
    }

    /// Like [`run`](Self::run) but stop after `max_frames` frame boundaries; `max_rounds`
    /// caps thread resumes so a busy-waiting guest cannot run unbounded.
    pub fn run_frames(&mut self, max_frames: u64, max_rounds: u64) -> RunReport {
        match &mut self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.run_frames(max_frames, max_rounds),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.run_frames(max_frames, max_rounds),
            // No round cap: the parallel engine bounds a run by its frame gate, and a worker
            // that spins is preempted by its own quantum.
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.run_frames(max_frames),
        }
    }

    /// Like [`run_frames`](Self::run_frames), checking `interrupt` between rounds
    /// on the cooperative engine and between frame-gate waits on the parallel
    /// engine, which has no round cap to check against.
    pub fn run_frames_interruptible(
        &mut self,
        max_frames: u64,
        max_rounds: u64,
        interrupt: impl Fn() -> bool,
    ) -> RunReport {
        match &mut self.inner {
            #[cfg(feature = "wasm")]
            Inner::Baton(b) => b.run_frames_interruptible(max_frames, max_rounds, interrupt),
            #[cfg(feature = "dynarmic")]
            Inner::Dynarmic(b) => b.run_frames_interruptible(max_frames, max_rounds, interrupt),
            #[cfg(feature = "wasm")]
            Inner::Smp(s) => s.run_frames_interruptible(max_frames, &interrupt),
        }
    }
}

#[cfg(feature = "wasm")]
impl<H: ImportDispatch + Send + 'static> WasmtimeEngine<H> {
    /// `(guest base, bytes)` of the shared memory.
    pub(crate) fn region(&self) -> (u32, usize) {
        (self.base, self.shared_mem.data().len())
    }

    /// The shared host, for a scheduler that owns the run (`crate::smp`).
    /// Run `f` over a guest-memory view of the shared linear memory and the region's base -
    /// for a worker that reads guest memory with no guest thread of its own (the SMP resolver).
    pub(crate) fn with_guest_view<R>(&self, f: impl FnOnce(&mut dyn vitaslop_runtime::GuestMemory, u32) -> R) -> R {
        let mut view = SharedView::new(&self.shared_mem, self.dirty_off);
        f(&mut view, self.base)
    }

    pub(crate) fn host_handle(&self) -> Arc<Mutex<H>> {
        self.host.clone()
    }

    /// Layout offset of the host-mirror block, when the module has one.
    pub(crate) fn mirror_off(&self) -> Option<u64> {
        self.mirror_off
    }

    /// The LINEAR address (a host pointer) of layout offset `off` in the shared memory, or `None`
    /// past its end - for words the scheduler and the guest both touch atomically.
    pub(crate) fn linear_address(&self, off: u64) -> Option<usize> {
        let data = self.shared_mem.data();
        ((off as usize) < data.len()).then(|| data.as_ptr() as usize + off as usize)
    }

    /// Guest word `addr` as an atomic, when it is in range and aligned - for a parallel run's
    /// compare-and-swap, which must be one step to the guest threads running beside it.
    pub(crate) fn guest_atomic_u32(&self, addr: u32) -> Option<&std::sync::atomic::AtomicU32> {
        let off = addr.wrapping_sub(self.base) as usize;
        if !off.is_multiple_of(4) || off + 4 > self.shared_mem.data().len() {
            return None;
        }
        let a = self.linear_address(off as u64)?;
        // SAFETY: in range and 4-aligned (the memory's base is page-aligned); shared memory is
        // accessed atomically by the guest's own atomics and lives as long as `self`.
        Some(unsafe { &*(a as *const std::sync::atomic::AtomicU32) })
    }

    /// The frame-boundary engine hook (`GuestEngine::on_frame`) for a scheduler holding `&self`.
    pub(crate) fn note_frame(&self, frames: u64) {
        CURRENT_FRAME.store(frames, std::sync::atomic::Ordering::Relaxed);
        let (Some(off), Some(at)) = (self.arm_word_off, transpiler::arm_at_frame()) else {
            return;
        };
        if frames == at {
            write_shared(&self.shared_mem, off as usize, &1u32.to_le_bytes());
            DIAG_ARMED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Read `len` bytes of guest memory at guest address `addr`. Returns an empty vec
    /// if the range is out of bounds.
    fn read_guest(&self, addr: u32, len: usize) -> Vec<u8> {
        let off = addr.wrapping_sub(self.base) as usize;
        let data = self.shared_mem.data();
        if off + len > data.len() {
            return Vec::new();
        }
        // SAFETY: bounds checked above; no fiber runs concurrently with the probe.
        let mut out = vec![0u8; len];
        for (i, b) in out.iter_mut().enumerate() {
            unsafe {
                *b = *data[off + i].get();
            }
        }
        out
    }

    /// Bulk-read guest memory into `buf`; false if the range is out of bounds.
    pub(crate) fn read_guest_into(&self, addr: u32, buf: &mut [u8]) -> bool {
        let off = addr.wrapping_sub(self.base) as usize;
        let data = self.shared_mem.data();
        let Some(end) = off.checked_add(buf.len()) else { return false };
        if end > data.len() {
            return false;
        }
        // SAFETY: bounds checked above, and the scheduler holds the baton - no fiber
        // runs concurrently with a host-side read. `UnsafeCell<u8>` has the same
        // layout as `u8`, so the region is one contiguous byte block.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data[off].get() as *const u8,
                buf.as_mut_ptr(),
                buf.len(),
            );
        }
        true
    }

    /// A host write into guest memory - the probe's POKE knob, and the render-target WRITEBACK
    /// of rendered pixels. No-op if out of bounds.
    ///
    /// >>> IT STAMPS THE PAGES IT WRITES, like every other host write (`write_mem`). It did not
    /// when it was only a diagnostic poke; once the writeback used it, a target the guest renders
    /// and then SAMPLES as an ordinary texture was served from a snapshot the stamps called
    /// current. MEASURED (`VITASLOP_STAMP_VERIFY=1`): a pool title's rendered cube map,
    /// 0x90767d60+0x20c00, changed every frame with no stamp, and the balls reflecting it
    /// rendered as blocky noise.
    pub(crate) fn write_guest(&self, addr: u32, bytes: &[u8]) {
        let off = addr.wrapping_sub(self.base) as usize;
        let data = self.shared_mem.data();
        if off + bytes.len() > data.len() {
            return;
        }
        // SAFETY: bounds checked; no fiber runs concurrently with the probe.
        for (i, b) in bytes.iter().enumerate() {
            unsafe {
                *data[off + i].get() = *b;
            }
        }
        SharedView::new(&self.shared_mem, self.dirty_off).stamp_written(off, bytes.len());
    }

    /// Build one thread from a single entry (a spawned worker).
    fn instantiate_thread(
        &self,
        thid: i32,
        entry: u32,
        r0: u32,
        r1: u32,
        r2: u32,
        r3: u32,
        sp: u32,
        priority: i32,
    ) -> Result<WasmtimeThread, RunError> {
        self.instantiate_thread_seq(thid, vec![entry], r0, r1, r2, r3, sp, priority, None)
    }

    /// Build one thread that runs `entries` in sequence on a single fiber, resetting
    /// the stack pointer before each so they nest cleanly. This is how the main
    /// thread runs a linked title's shared-library constructors (in load order)
    /// before the executable's own entry: each `module_start` runs to completion,
    /// and the last entry (the eboot's) is the one that may spin a render loop. Only
    /// the first entry receives `(r0, r1)`; the rest are called with no arguments,
    /// matching how a loader invokes `module_start(0, NULL)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn instantiate_thread_seq(
        &self,
        thid: i32,
        entries: Vec<u32>,
        r0: u32,
        r1: u32,
        r2: u32,
        r3: u32,
        sp: u32,
        priority: i32,
        smp: Option<SmpSpawn>,
    ) -> Result<WasmtimeThread, RunError> {
        let signal =
            Arc::new(Mutex::new(Signal { stop: Stop::Quantum, fuel: 0, arm: 0, host_suspends: 0, trap: None }));
        let data = ThreadData {
            host: self.host.clone(),
            thid,
            shared_mem: self.shared_mem.clone(),
            base: self.base,
            dirty_off: self.dirty_off,
            signal: signal.clone(),
            process_halt: false,
            thread_exit: false,
            fatal: None,
            globals: None,
            sw_fuel: None,
            sw_last: 0,
            sw_wasmtime_last: 0,
            fuel_interval: self.fuel_interval,
            smp: None,
            runtime: self.runtime.clone(),
        };
        let mut store = Store::new(&self.engine, data);
        store.set_fuel(u64::MAX).map_err(|e| RunError::Wasm(e.to_string()))?;
        // >>> ON A BUILD WITH THE EMITTED WORK CHECK, THAT CHECK IS THE ONLY THING THAT
        // PREEMPTS. wasmtime's periodic yield is switched OFF rather than kept as a
        // backstop, and the reason is that it is not one: its interval is free-running on
        // ITS own fuel and our yields do not reset it, so it fires on a fixed period no
        // matter how often the emitted check has already preempted. MEASURED with it left
        // on at eight times the interval: it fired anyway, and because that path credits a
        // blind quantum to a reading that is otherwise absolute, the per-suspend burn read
        // up to 9.1 M against a 5 M interval.
        //
        // Switching it off also makes native preempt at EXACTLY the points the browser
        // does - the same emitted check in the same module - which is what lets a desktop
        // run stand in for a browser one. The runaway risk it used to cover is the risk
        // the browser has always carried: a guest loop with no back-edge check would spin
        // there too, and the product does not.
        //
        // Fuel consumption stays ON either way: `note_suspend` reads it as the second
        // opinion the software counter is checked against.
        let yield_at = match self.fuel_interval {
            0 => Some(self.quantum_fuel),
            _ => None,
        };
        store.fuel_async_yield_interval(yield_at).map_err(|e| RunError::Wasm(e.to_string()))?;

        // No start section, so instantiation completes without suspending. The imports were
        // resolved once at engine construction - see `WasmtimeEngine::instance_pre`.
        let instance = pollster::block_on(self.instance_pre.instantiate_async(&mut store))?;
        // Resolve the register-file globals once, now, so no host call ever looks one
        // up by name (see `GuestGlobals`).
        let globals = GuestGlobals::resolve(&mut store, &instance);
        store.data_mut().globals = Some(globals);
        // Absent unless this build emitted software fuel, which native never needs and
        // only a comparison run turns on.
        let sw_fuel = instance.get_global(&mut store, abi::FUEL_EXPORT);
        store.data_mut().sw_fuel = sw_fuel;
        // >>> A PARALLEL THREAD: point this instance's back-edge check at its worker's PREEMPT
        // word (per INSTANCE, for life - the thread never leaves its worker) and resolve the
        // per-thread words it is given at every resume. A module built without
        // `transpiler::set_smp` has none of these exports, which is a scheduler/module mismatch
        // and is said so here rather than running a parallel thread that cannot be preempted.
        let smp_globals = match smp {
            Some(sp) => {
                let g = |store: &mut Store<ThreadData<H>>, name: &str| {
                    instance.get_global(&mut *store, name).ok_or_else(|| {
                        RunError::Wasm(format!("a parallel run was handed a module built WITHOUT SMP (no `{name}` export)"))
                    })
                };
                let preempt = g(&mut store, abi::PREEMPT_EXPORT)?;
                preempt
                    .set(&mut store, Val::I32(sp.preempt_off as i32))
                    .map_err(|e| RunError::Wasm(e.to_string()))?;
                let t = SmpThread {
                    worker: sp.worker,
                    preempt: sp.preempt_ptr,
                    runnable: sp.runnable,
                    words: sp.words,
                    cur_thread: g(&mut store, abi::CUR_THREAD_EXPORT)?,
                    thread_id: g(&mut store, abi::THREAD_ID_EXPORT)?,
                    elide: g(&mut store, abi::ELIDE_EXPORT)?,
                };
                let globals = t.globals();
                store.data_mut().smp = Some(t);
                Some(globals)
            }
            None => None,
        };

        // This thread's thread-local-storage: a private block whose base becomes the
        // thread pointer (TPIDRURO). Copy the template's initialized `.tdata` head into
        // it (its `.tbss` tail is already zero); the guest reaches `__thread` variables
        // at `tp + offset`. No fiber is running here, so the shared-memory copy is safe.
        let (tp, tls_src, tls_len) = self.host.lock().unwrap().thread_tls_base(thid);
        if tls_len != 0 && tp != 0 {
            let src_off = tls_src.wrapping_sub(self.base) as usize;
            let dst_off = tp.wrapping_sub(self.base) as usize;
            copy_shared(&self.shared_mem, src_off, dst_off, tls_len as usize);
        }

        let future = Box::pin(async move {
            // The thread pointer is a per-thread constant: set it once before running
            // any entry (a `MRC p15,0,Rt,c13,c0,3` reads it via the `tp` global).
            set_tp_store(&mut store, &instance, tp);
            // A parallel thread's first resume lands HERE, not after a suspend.
            if let Some(g) = &smp_globals {
                apply_smp_words(&mut store, g);
            }
            let mut last_r0 = 0u32;
            let last = entries.len().saturating_sub(1);
            for (i, &entry) in entries.iter().enumerate() {
                // Each entry starts with a fresh stack. The executable's `module_start` (the
                // LAST entry - shared libraries are constructed first and take no arguments)
                // is the one a loader hands the launch argv to; give the args to it.
                let carries_args = i == last;
                set_reg_store(&mut store, &instance, abi::SP, sp);
                set_reg_store(&mut store, &instance, 0, if carries_args { r0 } else { 0 });
                set_reg_store(&mut store, &instance, 1, if carries_args { r1 } else { 0 });
                set_reg_store(&mut store, &instance, 2, if carries_args { r2 } else { 0 });
                set_reg_store(&mut store, &instance, 3, if carries_args { r3 } else { 0 });
                // Only the final entry's end is the thread's (it owes the EXIT handlers).
                store.data().host.lock().unwrap().thread_entry_starting(thid, i == last);
                let func = match instance
                    .get_typed_func::<(), ()>(&mut store, &abi::func_export(entry))
                {
                    Ok(f) => f,
                    // >>> AN ENTRY THAT WAS NEVER LIFTED IS A FAILURE, NOT A SKIP. Skipping it
                    // ended the thread as if it had RETURNED code 0: MEASURED, a title's
                    // UI/graphics/loader threads (an ARM-state entry discovery had missed) all
                    // "finished" before running an instruction, and the run stalled on a
                    // semaphore one of them owed, with nothing naming the cause.
                    Err(_) => {
                        return FiberEnd::Error(format!(
                            "thread {thid:#x}: entry {entry:#010x} is not a transpiled function \
                             (discovery never reached it) - the thread cannot run"
                        ));
                    }
                };
                let call_res = func.call_async(&mut store, ()).await;
                last_r0 = get_reg_store(&mut store, &instance, 0);
                if let Err(e) = call_res {
                    let d = store.data_mut();
                    if let Some(msg) = d.fatal.take() {
                        return FiberEnd::Error(msg);
                    }
                    if d.process_halt {
                        return FiberEnd::ProcessHalt(last_r0);
                    }
                    if d.thread_exit {
                        // A module_start can end its (initial) thread with
                        // sceKernelExitThread instead of returning. When that entry
                        // is not the last, it just ends that init - clear the flag
                        // and run the next one, so an early library constructor
                        // exiting cannot tear down the whole main thread before the
                        // executable's own entry has run.
                        if i != last {
                            d.thread_exit = false;
                            continue;
                        }
                        return FiberEnd::ThreadExit(last_r0);
                    }
                    let regs = reg_dump(&mut store, &instance);
                    let pointees = reg_pointees(&mut store, &instance);
                    note_trap(&mut store, &instance);
                    return FiberEnd::Error(format!("{}\n{}{}", trap_detail(&e), regs, pointees));
                }
            }
            // The thread RETURNED from its entry. Its EXIT event handlers run on it now,
            // before it counts as ended - on this instance, stack and thread pointer, as a
            // C library's TLS destructor needs. (An `sceKernelExitThread` ends the thread
            // through the host call instead, which runs them itself.)
            let calls = store.data().host.lock().unwrap().thread_return_calls(thid, last_r0);
            for call in calls {
                let mut regs = [0u32; abi::REG_COUNT];
                regs[abi::SP] = sp;
                {
                    let data = store.data();
                    let mut view = SharedView::new(&data.shared_mem, data.dirty_off);
                    call.seed(&mut regs, &mut view, data.base);
                }
                for r in [0, 1, 2, 3, abi::SP] {
                    set_reg_store(&mut store, &instance, r, regs[r]);
                }
                let dispatch = match instance.get_typed_func::<(i32, i32), ()>(&mut store, abi::DISPATCH_EXPORT) {
                    Ok(f) => f,
                    Err(e) => return FiberEnd::Error(format!("thread exit handler: module exports no dispatcher: {e}")),
                };
                if let Err(e) = dispatch.call_async(&mut store, ((call.entry & !1) as i32, 0)).await {
                    let d = store.data_mut();
                    if let Some(msg) = d.fatal.take() {
                        return FiberEnd::Error(msg);
                    }
                    // A handler that exits the PROCESS ends it with the code it exits with
                    // (its r0 now), not the code the entry returned.
                    if d.process_halt {
                        return FiberEnd::ProcessHalt(get_reg_store(&mut store, &instance, 0));
                    }
                    // A handler that exits the thread itself ends it with the code it had.
                    if d.thread_exit {
                        return FiberEnd::ThreadExit(last_r0);
                    }
                    let regs = reg_dump(&mut store, &instance);
                    note_trap(&mut store, &instance);
                    return FiberEnd::Error(format!("thread exit handler {:#x}: {}\n{}", call.entry, trap_detail(&e), regs));
                }
            }
            FiberEnd::Returned(last_r0)
        });

        Ok(WasmtimeThread {
            thid,
            future,
            signal,
            priority,
            quantum_fuel: self.quantum_fuel,
            fuel_interval: self.fuel_interval,
        })
    }
}

/// Bind `env.svc`. Unused by the Vita NID path (which never traps a real `svc`), but
/// the diagnostic function tracer (`VITASLOP_TRACE_FUNCS`) routes guest-function-entry
/// announcements through it: a selector with the top bit set is a traced function's own
/// address (guest addresses are always >= 0x81000000; real `svc` immediates are 24-bit),
/// and we log the entry with its incoming argument registers. A real (small) selector is
/// a genuine syscall and stays a no-op on this path.
/// Resolve the module's imports against the host functions and the shared memory ONCE.
///
/// See [`WasmtimeEngine::instance_pre`] for the measurement. Every item defined here is
/// store-independent - the three host functions are engine-scoped and a `SharedMemory` belongs
/// to no store, which is what makes `instantiate_pre` legal at all. The throwaway `Store` is
/// only there to satisfy `Linker::define`'s signature; nothing from it survives.
/// The pre-instantiated main module, and - given the run's runtime-code record - the link every
/// thread's side-module installs go through.
#[allow(clippy::type_complexity)]
#[cfg(feature = "wasm")]
fn build_instance_pre<H: ImportDispatch + Send + 'static>(
    engine: &Engine,
    module: &Module,
    shared_mem: &SharedMemory,
    host: &Arc<Mutex<H>>,
    base: u32,
    dirty_off: Option<u64>,
    runtime: Option<Arc<crate::RuntimeCode>>,
) -> Result<(InstancePre<ThreadData<H>>, Option<Arc<RuntimeLink<H>>>), RunError> {
    let mut linker = Linker::new(engine);
    bind_svc(&mut linker)?;
    bind_import(&mut linker)?;
    bind_dispatch_miss(&mut linker)?;
    let scratch = Store::new(
        engine,
        ThreadData {
            host: host.clone(),
            thid: 0,
            shared_mem: shared_mem.clone(),
            base,
            dirty_off,
            signal: Arc::new(Mutex::new(Signal {
                stop: Stop::Quantum,
                fuel: 0,
                arm: 0,
                host_suspends: 0,
                trap: None,
            })),
            process_halt: false,
            thread_exit: false,
            fatal: None,
            globals: None,
            sw_fuel: None,
            sw_last: 0,
            sw_wasmtime_last: 0,
            fuel_interval: 0,
            smp: None,
            runtime: None,
        },
    );
    linker
        .define(&scratch, abi::IMPORT_MODULE, abi::MEMORY_EXPORT, shared_mem.clone())
        .map_err(|e| RunError::Wasm(e.to_string()))?;
    let pre = linker.instantiate_pre(module).map_err(|e| RunError::Wasm(e.to_string()))?;
    let link = runtime.map(|code| Arc::new(RuntimeLink { code, linker }));
    Ok((pre, link))
}

#[cfg(feature = "wasm")]
fn bind_svc<H: ImportDispatch + Send + 'static>(
    linker: &mut Linker<ThreadData<H>>,
) -> Result<(), RunError> {
    linker
        .func_wrap_async(
            abi::IMPORT_MODULE,
            abi::SVC_NAME,
            |mut caller: Caller<'_, ThreadData<H>>, (selector,): (i32,)| {
                Box::new(async move {
                    use std::sync::atomic::Ordering::Relaxed;
                    let sel = selector as u32;
                    if sel & 0x8000_0000 != 0 {
                        // Block-visit histogram: count entries per block PC (and record the
                        // exact entry sequence for the first few thousand) instead of printing.
                        // Reveals a hot loop's structure without flooding stderr or perturbing
                        // the schedule the way a per-block eprintln does.
                        // Inside the `VITASLOP_TRACE_FRAMES` window only, when one is set: a
                        // histogram of the frames around one event is what two runs can be
                        // DIFFED by, and the boot's millions of entries would drown it.
                        if block_hist_enabled() && trace_frame_window_open(current_frame()) {
                            block_hist_record(sel);
                        }
                        // The verbose per-block eprintln is the human trace; suppress it when
                        // a machine register trace is being captured (the file is the record,
                        // and a wide qdiff hook range would otherwise flood stderr), or when
                        // only the histogram is wanted.
                        if qdiff_regtrace().is_none()
                            && !block_hist_enabled()
                            && trace_frame_window_open(current_frame())
                        {
                            let thid = caller.data().thid;
                            let r: [u32; 13] = std::array::from_fn(|i| get_reg(&mut caller, i));
                            let frame = current_frame();
                            // The watched words (VITASLOP_REGTRACE_WATCH) belong on this line
                            // too, not only in the machine regtrace file. A control-flow trace
                            // says which branch was taken but never WHICH STATE decided it, and
                            // for a guard that another thread or a host call writes, the
                            // deciding word is not in any register the block reads.
                            let watched = watch_words(&mut caller);
                            eprintln!(
                                "[trace] frame={frame} t{thid} f_{sel:x}  r0={:#010x} r1={:#010x} r2={:#010x} \
                                 r3={:#010x} r4={:#010x} r5={:#010x} r6={:#010x} r7={:#010x} \
                                 r8={:#010x} r9={:#010x} r10={:#010x} r11={:#010x} r12={:#010x} sp={:#010x} lr={:#010x}{watched}",
                                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                                r[8], r[9], r[10], r[11], r[12],
                                // SP, which the browser's copy of this line already carries. A
                                // watched store names the FUNCTION and its registers, but the
                                // value a caller is about to copy out of its own frame lives at
                                // an address only SP gives - which is how a table pointer held in
                                // a callee's frame is reached at all.
                                get_reg(&mut caller, 13),
                                get_reg(&mut caller, 14),
                            );
                        }
                        // qemu-diff capture (opt-in; see the qdiff_* helpers below). The
                        // snapshot fires on the (skip+1)-th entry to its block, so a specific
                        // invocation of a repeatedly-called function can be targeted.
                        if let Some((snap_pc, path)) = qdiff_snapshot().as_ref().filter(|_| diag_armed())
                            && *snap_pc == sel && !QDIFF_SNAP_FIRED.load(Relaxed) {
                                let seen = QDIFF_SNAP_SEEN.fetch_add(1, Relaxed);
                                if seen >= qdiff_snapshot_skip() {
                                    QDIFF_SNAP_FIRED.store(true, Relaxed);
                                    qdiff_dump_snapshot(&mut caller, sel, path);
                                }
                            }
                        if let Some((lo, hi, path)) = qdiff_regtrace() {
                            let armed = diag_armed()
                                && (qdiff_snapshot().is_none() || QDIFF_SNAP_FIRED.load(Relaxed));
                            if armed && sel >= *lo && sel <= *hi {
                                qdiff_log_regtrace(&mut caller, sel, path);
                            }
                        }
                    }
                    Ok(())
                })
            },
        )
        .map_err(|e| RunError::Wasm(e.to_string()))?;
    Ok(())
}

/// `VITASLOP_TRACE_FRAMES=<from>-<to>` (decimal display frames, inclusive) - print the
/// per-block `[trace]` lines only inside that frame window. Unset traces the whole run.
///
/// `VITASLOP_TRACE_BLOCKS` selects WHICH blocks to trace but not WHEN, and the two are
/// not interchangeable: a function that a title calls every frame emits its whole boot
/// history before reaching the frame under investigation. On this codebase's own titles
/// that is a quarter of a million lines before the first flip, which buries the twenty
/// lines the question is about and slows the run enough to move the schedule being
/// measured. The window is applied HOST-side, so it needs no re-transpile and can be
/// changed between runs of the same build.
///
/// This is the block tracer's counterpart to [`transpiler::arm_at_frame`], which already
/// gates the qdiff snapshot and register trace the same way.
#[cfg(feature = "wasm")]
fn trace_frame_window() -> &'static Option<(u64, u64)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(u64, u64)>> = OnceLock::new();
    CELL.get_or_init(|| {
        let s = std::env::var("VITASLOP_TRACE_FRAMES").ok()?;
        let (from, to) = s.split_once('-').unwrap_or_else(|| {
            panic!("VITASLOP_TRACE_FRAMES: {s:?} is not <from>-<to> (decimal frames)")
        });
        match (from.trim().parse::<u64>(), to.trim().parse::<u64>()) {
            (Ok(from), Ok(to)) if from <= to => Some((from, to)),
            _ => panic!("VITASLOP_TRACE_FRAMES: {s:?} is not a valid frame window <from>-<to>"),
        }
    })
}

/// The `VITASLOP_REGTRACE_WATCH` words, formatted as ` mADDR=VALUE` fields ready to append
/// to a trace line. Empty when the knob is unset, so an unwatched trace is unchanged.
///
/// Shared by the human block trace and the machine register trace so the two never disagree
/// about what a word held at the same block entry.
#[cfg(feature = "wasm")]
fn watch_words<H: ImportDispatch + Send + 'static>(caller: &mut Caller<'_, ThreadData<H>>) -> String {
    let watch = qdiff_regtrace_watch();
    if watch.is_empty() {
        return String::new();
    }
    let base = caller.data().base;
    let shared = caller.data().shared_mem.clone();
    let data = shared.data();
    // SAFETY: as in `qdiff_dump_snapshot` - `UnsafeCell<u8>` is repr(transparent) over `u8`,
    // and no other fiber runs while this svc handler executes.
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
    let word = |addr: u32| -> Option<u32> {
        let off = addr.wrapping_sub(base) as usize;
        bytes.get(off..off + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    let mut out = String::new();
    for path in watch {
        // A chain `a>o1>o2` reads `*(*(*a + o1) + o2)`: each hop dereferences and adds the
        // next offset, and the LAST hop is the word printed. A plain address is a chain of one.
        let mut at = path[0];
        let mut value = word(at);
        for &o in &path[1..] {
            at = match value {
                Some(v) => v.wrapping_add(o),
                None => break,
            };
            value = word(at);
        }
        let label: Vec<String> = path.iter().map(|p| format!("{p:x}")).collect();
        match value {
            Some(v) => out.push_str(&format!(" m{}={v:08x}", label.join(">"))),
            None => out.push_str(&format!(" m{}=oob", label.join(">"))),
        }
    }
    out
}

/// Is `frame` inside the [`trace_frame_window`]? True everywhere when no window is set.
#[cfg(feature = "wasm")]
fn trace_frame_window_open(frame: u64) -> bool {
    match trace_frame_window() {
        Some((from, to)) => frame >= *from && frame <= *to,
        None => true,
    }
}

// --- qemu-diff capture: full-state snapshot + per-block register trace ------------
//
// A REUSABLE differential-oracle capture (not game-specific): piggyback the per-block
// `svc` hook (emitted by VITASLOP_TRACE_BLOCKS) to (a) dump the whole guest state once
// at a chosen block PC and (b) log the register+flag file at every block entry from that
// point on. An external reference ARMv7 CPU (qemu-arm, driven by the qdiff host tool)
// then replays the SAME instruction stream from the SAME state, and a per-block diff
// pinpoints the first block whose entry state departs from the reference - i.e. the
// mis-lifted op lives in the preceding block. To use, transpile with VITASLOP_TRACE_BLOCKS
// covering the window (so the hooks are emitted) plus these two knobs.

/// `VITASLOP_SNAPSHOT=<hexpc>:<path>` - dump full state on first entry to block `hexpc`.
#[cfg(feature = "wasm")]
fn qdiff_snapshot() -> &'static Option<(u32, String)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(u32, String)>> = OnceLock::new();
    CELL.get_or_init(|| {
        let s = std::env::var("VITASLOP_SNAPSHOT").ok()?;
        // First ':' splits the (colon-free) hex PC from the path (which may be a
        // Windows path containing a drive-letter colon).
        let (pc, path) = s.split_once(':')?;
        let pc = u32::from_str_radix(pc.trim().trim_start_matches("0x"), 16).ok()?;
        Some((pc, path.trim().to_string()))
    })
}

/// `VITASLOP_REGTRACE=<lo>-<hi>:<path>` - append the reg+flag file per block entry in
/// `[lo,hi]` (starting once the snapshot has fired, or immediately if none is configured).
#[cfg(feature = "wasm")]
fn qdiff_regtrace() -> &'static Option<(u32, u32, String)> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<(u32, u32, String)>> = OnceLock::new();
    CELL.get_or_init(|| {
        let s = std::env::var("VITASLOP_REGTRACE").ok()?;
        // The range "lo-hi" is colon-free, so the first ':' delimits range from path.
        let (range, path) = s.split_once(':')?;
        let (lo, hi) = range.split_once('-')?;
        let lo = u32::from_str_radix(lo.trim().trim_start_matches("0x"), 16).ok()?;
        let hi = u32::from_str_radix(hi.trim().trim_start_matches("0x"), 16).ok()?;
        Some((lo, hi, path.trim().to_string()))
    })
}

/// `VITASLOP_REGTRACE_WATCH=<hex guest addr>[,<hex guest addr>...]` - append the WORD
/// AT each address to every register-trace line, as extra `mNNNNNNNN=VVVVVVVV` fields.
///
/// The register trace alone answers "which block did the register go bad after"; this
/// answers the same question for a memory location, which is the one a corrupted stack
/// slot needs. It is deliberately not a watchpoint: `VITASLOP_WATCH_STORE` traps on the
/// first (or Nth) GUEST store to an address, which is useless for a heavily-reused
/// stack slot and blind to host-side writes - a host call writes guest memory straight
/// from Rust and never goes through a lifted store at all. Sampling the word at every
/// block entry catches the change whoever made it, and names the block it happened
/// under.
///
/// An entry may be a POINTER CHAIN, `a>o1>o2...` (all hex): the word at `*(*a + o1) + o2`.
/// A heap object reached through a global has no fixed address to watch, and the chain
/// reads it where it is at each block entry instead of costing a run per hop.
#[cfg(feature = "wasm")]
fn qdiff_regtrace_watch() -> &'static Vec<Vec<u32>> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Vec<Vec<u32>>> = OnceLock::new();
    CELL.get_or_init(|| {
        let hex = |a: &str| u32::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok();
        std::env::var("VITASLOP_REGTRACE_WATCH")
            .ok()
            .map(|s| {
                s.split(',')
                    .filter_map(|e| e.split('>').map(hex).collect::<Option<Vec<u32>>>())
                    .filter(|p| !p.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Set once the snapshot block has been dumped, so the register trace records only the
/// window from the snapshot forward (not earlier passes through the same blocks).
#[cfg(feature = "wasm")]
static QDIFF_SNAP_FIRED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// How many matching block entries have been seen (to honor the skip count).
#[cfg(feature = "wasm")]
static QDIFF_SNAP_SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// `VITASLOP_SNAPSHOT_SKIP=<n>` - skip the first `n` entries to the snapshot block before
/// firing (default 0 = first entry). Targets a specific call of a re-entered function
/// (e.g. the 4th `find` invocation) without the colon-ambiguity of packing it into the path.
#[cfg(feature = "wasm")]
fn qdiff_snapshot_skip() -> u32 {
    use std::sync::OnceLock;
    static CELL: OnceLock<u32> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_SNAPSHOT_SKIP")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0)
    })
}

/// Lazily-opened register-trace file (plain `File`: each line is written straight
/// through, so no flush is needed at process exit where the static is leaked).
#[cfg(feature = "wasm")]
fn qdiff_regtrace_writer() -> &'static Mutex<Option<std::fs::File>> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Mutex<Option<std::fs::File>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(None))
}

/// Dump the full guest state (all non-zero pages + r0..r15 + NZCV) to `path`, in the
/// simple `VSNP` container the qdiff host tool reads. Fired once, at block `pc`.
#[cfg(feature = "wasm")]
fn qdiff_dump_snapshot<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    pc: u32,
    path: &str,
) {
    let mut regs = [0u32; 16];
    for (i, r) in regs.iter_mut().enumerate() {
        *r = get_reg(caller, i);
    }
    let flags = [
        get_flag(caller, abi::Flag::N),
        get_flag(caller, abi::Flag::Z),
        get_flag(caller, abi::Flag::C),
        get_flag(caller, abi::Flag::V),
    ];
    let base = caller.data().base;
    let shared = caller.data().shared_mem.clone();
    let data = shared.data();
    // SAFETY: `UnsafeCell<u8>` is repr(transparent) over `u8`; under the cooperative
    // scheduler no other fiber runs while this svc handler executes on the live thread.
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
    // Coalesce contiguous non-zero 4 KiB pages into regions (sparse: skips the huge
    // zero gaps between image, heap, and stack).
    const PAGE: usize = 4096;
    // `VITASLOP_SNAPSHOT_DENSE=lo-hi` (hex guest addrs) forces every page in that range
    // into the snapshot even when it reads as all-zero. The default sparse dump omits
    // zero pages to stay small, but a loop that WRITES to fresh (currently-zero) pages
    // ahead of a marching pointer - a table build, memset, hash fill - would leave qemu
    // (which maps only the snapshot's pages) faulting on the first such store while our
    // engine, holding the whole linear memory, does not. Including those pages as zeros
    // lets the reference CPU follow the same stores. Multiple ranges are comma-separated.
    let dense_ranges: Vec<(u32, u32)> = std::env::var("VITASLOP_SNAPSHOT_DENSE")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|item| {
                    let (lo, hi) = item.split_once('-')?;
                    Some((
                        u32::from_str_radix(lo.trim().trim_start_matches("0x"), 16).ok()?,
                        u32::from_str_radix(hi.trim().trim_start_matches("0x"), 16).ok()?,
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    let page_dense = |page_addr: u32| dense_ranges.iter().any(|&(lo, hi)| page_addr < hi && page_addr + PAGE as u32 > lo);
    let mut regions: Vec<(u32, usize, usize)> = Vec::new(); // (guest_addr, linear_off, len)
    let mut i = 0usize;
    while i < bytes.len() {
        let end = (i + PAGE).min(bytes.len());
        if bytes[i..end].iter().any(|&b| b != 0) || page_dense(base + i as u32) {
            if let Some(last) = regions.last_mut()
                && last.1 + last.2 == i {
                    last.2 += end - i;
                    i = end;
                    continue;
                }
            regions.push((base + i as u32, i, end - i));
        }
        i = end;
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"VSNP");
    buf.extend_from_slice(&1u32.to_le_bytes()); // version
    buf.extend_from_slice(&pc.to_le_bytes());
    for r in regs {
        buf.extend_from_slice(&r.to_le_bytes());
    }
    for f in flags {
        buf.extend_from_slice(&f.to_le_bytes());
    }
    buf.extend_from_slice(&(regions.len() as u32).to_le_bytes());
    for (addr, off, len) in &regions {
        buf.extend_from_slice(&addr.to_le_bytes());
        buf.extend_from_slice(&(*len as u32).to_le_bytes());
        buf.extend_from_slice(&bytes[*off..*off + *len]);
    }
    match std::fs::write(path, &buf) {
        Ok(()) => eprintln!(
            "[qdiff] snapshot at {pc:#010x}: {} region(s), {} bytes -> {path}",
            regions.len(),
            buf.len()
        ),
        Err(e) => eprintln!("[qdiff] snapshot write to {path} failed: {e}"),
    }
}

/// `VITASLOP_REGTRACE_MAX=<n>` caps the register trace at `n` lines (0 = unbounded).
/// Bounds the qdiff replay: a host-call-free loop emits millions of in-range blocks, but
/// a few hundred (a dozen loop iterations) already decide escape-vs-loop, and qdiff single
/// -continues qemu once per record, so an uncapped trace makes it crawl.
#[cfg(feature = "wasm")]
fn qdiff_regtrace_max() -> u64 {
    use std::sync::OnceLock;
    static CELL: OnceLock<u64> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_REGTRACE_MAX")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}
#[cfg(feature = "wasm")]
static QDIFF_REGTRACE_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Append one `pc r0..r15 n z c v [mADDR=VAL...] tTHID` line (all hex, flags 0/1) to the
/// register trace. The watched words and the thread come AFTER the 21 fixed columns the
/// qdiff host tool parses, so both are additive.
#[cfg(feature = "wasm")]
fn qdiff_log_regtrace<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    pc: u32,
    path: &str,
) {
    let cap = qdiff_regtrace_max();
    if cap != 0 && QDIFF_REGTRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= cap {
        return;
    }
    let mut line = format!("{pc:08x}");
    for i in 0..16 {
        line.push_str(&format!(" {:08x}", get_reg(caller, i)));
    }
    for f in [abi::Flag::N, abi::Flag::Z, abi::Flag::C, abi::Flag::V] {
        line.push_str(&format!(" {}", get_flag(caller, f)));
    }
    // Optional watched memory words (VITASLOP_REGTRACE_WATCH). Appended after the
    // fixed reg+flag columns so the qdiff host tool's parser, which reads the leading
    // 21 fields, is unaffected.
    line.push_str(&watch_words(caller));
    // `VITASLOP_REGTRACE_VFP=1`: the single-precision bank s0..s31 as raw bits, ` sN=XXXXXXXX`.
    // A float value that goes bad lives here, and the core columns cannot show it. Read from
    // the globals, which is what a block entry after a call holds - a low-bank NEON value
    // still cached in a local mid-block is not visible, so read it at a block that follows a
    // `bl`.
    if std::env::var_os("VITASLOP_REGTRACE_VFP").is_some() {
        for n in 0..abi::VFP_S_COUNT as u8 {
            let v = caller
                .get_export(&abi::vfp_s_export(n))
                .and_then(|e| e.into_global())
                .and_then(|g| g.get(&mut *caller).i32())
                .unwrap_or(0) as u32;
            line.push_str(&format!(" s{n}={v:08x}"));
        }
        // And the upper bank q8..q15 (d16..d31), held as v128 globals: ` qN=<16 bytes, LE>`.
        for q in abi::VFP_Q_HI_FIRST as u8..(abi::VFP_Q_HI_FIRST + abi::VFP_Q_HI_COUNT) as u8 {
            let v = caller
                .get_export(&abi::vfp_qhi_export(q))
                .and_then(|e| e.into_global())
                .and_then(|g| g.get(&mut *caller).v128())
                .map(|v| v.as_u128())
                .unwrap_or(0);
            let words: Vec<String> = (0..4).map(|k| format!("{:08x}", (v >> (32 * k)) as u32)).collect();
            line.push_str(&format!(" q{q}={}", words.join(",")));
        }
    }
    // >>> AND THE THREAD, for the same reason and in the same place - AFTER the fixed columns.
    //
    // The `[trace]` form of this hook has carried `t{thid}` all along; the FILE form did not,
    // so a range traced during a multi-threaded stall came back as one undifferentiated stream
    // and "which thread is spinning here" had to be answered from a separate backtrace run.
    // MEASURED on a stalled title: two threads run the same engine dispatcher, and reading the
    // file without this attributed the spin to the wrong one.
    line.push_str(&format!(" t{}", caller.data().thid));
    line.push('\n');
    let mut guard = qdiff_regtrace_writer().lock().unwrap();
    if guard.is_none() {
        match std::fs::File::create(path) {
            Ok(f) => *guard = Some(f),
            Err(e) => {
                eprintln!("[qdiff] regtrace create {path} failed: {e}");
                return;
            }
        }
    }
    use std::io::Write;
    if let Some(w) = guard.as_mut() {
        // Unbuffered on purpose: the lines that matter are the last ones before a
        // trap, and a trap does not run destructors.
        let _ = w.write_all(line.as_bytes());
    }
}

// --- block-visit histogram (VITASLOP_BLOCK_HIST) --------------------------------
//
// A cheap, non-flooding companion to VITASLOP_TRACE_BLOCKS. For a hot loop, printing
// every block entry both floods stderr and (because the print costs guest fuel) shifts
// the preemptive schedule so successive runs cannot be cross-correlated. Instead this
// counts entries per block PC and records the exact PC sequence for the first few
// thousand entries. The result maps a loop's structure empirically: the hottest blocks
// are the loop body, the relative counts give the nesting/trip counts, and the recorded
// prefix shows the exact repeating cycle - whose head is the loop head (the block to
// snapshot for qemu-diff). Enable by transpiling with VITASLOP_TRACE_BLOCKS=lo-hi (so
// the per-block svc hooks are emitted) plus VITASLOP_BLOCK_HIST=1; dumped at run end by
// `dump_block_hist`. Zero cost when unset.
#[cfg(feature = "wasm")]
struct BlockHist {
    counts: std::collections::HashMap<u32, u64>,
    /// The most recent `SEQ_CAP` block PCs in execution order (a ring buffer, so it
    /// holds the STEADY-STATE cycle at run end, not the warmup prefix).
    seq: std::collections::VecDeque<u32>,
    total: u64,
    /// The first and last display frame each block was entered on. `VITASLOP_BLOCK_HIST_FIRST=<path>`
    /// writes them per block, ordered by first frame, so two runs can be diffed by which
    /// code an input reached (see `dump_block_hist`).
    span: std::collections::HashMap<u32, (u64, u64)>,
}
#[cfg(feature = "wasm")]
const BLOCK_HIST_SEQ_CAP: usize = 8192;
#[cfg(feature = "wasm")]
static BLOCK_HIST: Mutex<Option<BlockHist>> = Mutex::new(None);

#[cfg(feature = "wasm")]
fn block_hist_enabled() -> bool {
    use std::sync::OnceLock;
    static CELL: OnceLock<bool> = OnceLock::new();
    *CELL.get_or_init(|| std::env::var("VITASLOP_BLOCK_HIST").is_ok())
}

#[cfg(feature = "wasm")]
fn block_hist_record(pc: u32) {
    let mut g = BLOCK_HIST.lock().unwrap();
    let h = g.get_or_insert_with(|| BlockHist {
        counts: std::collections::HashMap::new(),
        seq: std::collections::VecDeque::new(),
        total: 0,
        span: std::collections::HashMap::new(),
    });
    *h.counts.entry(pc).or_insert(0) += 1;
    let frame = current_frame();
    h.span.entry(pc).or_insert((frame, frame)).1 = frame;
    if h.seq.len() >= BLOCK_HIST_SEQ_CAP {
        h.seq.pop_front();
    }
    h.seq.push_back(pc);
    h.total += 1;
}

/// Print the block-visit histogram gathered under `VITASLOP_BLOCK_HIST`: the `top`
/// most-entered block PCs with their counts, the recorded entry-sequence prefix, and
/// the shortest exact repeating period detected in that prefix (the loop's cycle
/// length, if it settled into one). Call once after the run.
#[cfg(feature = "wasm")]
pub fn dump_block_hist(top: usize) {
    let g = BLOCK_HIST.lock().unwrap();
    let Some(h) = g.as_ref() else {
        return;
    };
    // If VITASLOP_BLOCK_HIST_SEQ=<path> is set, write the full recorded steady-state
    // entry sequence (one hex PC per line) there, so the macro-structure (outer-loop
    // period, pass boundaries) can be analyzed offline when it is not a short cycle.
    if let Ok(path) = std::env::var("VITASLOP_BLOCK_HIST_SEQ") {
        let mut s = String::with_capacity(h.seq.len() * 11);
        for pc in &h.seq {
            s.push_str(&format!("{pc:08x}\n"));
        }
        match std::fs::write(&path, &s) {
            Ok(()) => eprintln!("wrote {} block-seq entries to {path}", h.seq.len()),
            Err(e) => eprintln!("block-seq write to {path} failed: {e}"),
        }
    }
    // If VITASLOP_BLOCK_HIST_FIRST=<path> is set, write EVERY recorded block as
    // `<pc> <first frame> <last frame> <count>` (hex pc, decimal rest), ordered by first
    // frame. This is the file two runs are DIFFED by: over a window that straddles one input,
    // the blocks first entered on or after that input's frame are the code the input reached,
    // and the earliest of them that one run enters and the other never does is where the two
    // diverge. The `top` list cannot say this - a handler that runs once is never near the top.
    if let Ok(path) = std::env::var("VITASLOP_BLOCK_HIST_FIRST") {
        let mut rows: Vec<(u32, (u64, u64), u64)> =
            h.span.iter().map(|(&pc, &span)| (pc, span, h.counts[&pc])).collect();
        rows.sort_by_key(|&(pc, (first, _), _)| (first, pc));
        let mut s = String::with_capacity(rows.len() * 32);
        for (pc, (first, last), count) in &rows {
            s.push_str(&format!("{pc:08x} {first} {last} {count}\n"));
        }
        match std::fs::write(&path, &s) {
            Ok(()) => eprintln!("wrote {} block first/last-frame rows to {path}", rows.len()),
            Err(e) => eprintln!("block-first write to {path} failed: {e}"),
        }
    }
    eprintln!(
        "--- block histogram: {} distinct blocks, {} total entries (seq prefix {} of them) ---",
        h.counts.len(),
        h.total,
        h.seq.len()
    );
    let mut pairs: Vec<(u32, u64)> = h.counts.iter().map(|(&a, &c)| (a, c)).collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (addr, count) in pairs.iter().take(top) {
        eprintln!("  {addr:#010x}: {count}");
    }
    if pairs.len() > top {
        eprintln!("  ...({} more blocks)", pairs.len() - top);
    }
    // Detect the shortest period p such that the tail of the recorded sequence repeats
    // with period p (loop cycle length). Check the last 4*p entries agree. Searches up
    // to a long period so a big nested body (many blocks per outer iteration) is still
    // caught. The ring buffer holds the steady-state tail, so this is the real cycle.
    let seq: Vec<u32> = h.seq.iter().copied().collect();
    if seq.len() >= 8 {
        let mut period = None;
        for p in 1..=(seq.len() / 4) {
            let window = 4 * p;
            let start = seq.len() - window;
            if (start..seq.len() - p).all(|i| seq[i] == seq[i + p]) {
                period = Some(p);
                break;
            }
        }
        match period {
            Some(p) => {
                let cycle: Vec<String> =
                    seq[seq.len() - p..].iter().map(|a| format!("{a:#x}")).collect();
                eprintln!("  detected loop cycle length {p}; blocks in one cycle (order):");
                // Wrap the (possibly long) cycle over several lines for readability.
                for chunk in cycle.chunks(12) {
                    eprintln!("    {}", chunk.join(" -> "));
                }
            }
            None => eprintln!("  no exact short period in the recorded tail (nested/irregular)"),
        }
    }
}

/// Dynarmic-only stand-in: the histogram hooks are emitted into
/// transpiled code, which this build does not produce. Asking for it
/// (`VITASLOP_BLOCK_HIST`) is warned about rather than silently
/// dropped, like `VITASLOP_SMP` on the `smp` stub.
#[cfg(not(feature = "wasm"))]
pub fn dump_block_hist(_top: usize) {
    tracing::warn!(
        target: "vitaslop::status",
        "VITASLOP_BLOCK_HIST is set but this build has no Wasm engine; no block histogram was gathered"
    );
}

/// Bind `env.dispatch_miss`: an indirect call that resolves to no translated
/// function traps here with the faulting `(target, caller)` addresses, so an
/// unmapped `blx`/`bx` target surfaces as a clear report (with the trapping thread's
/// register dump, added by `instantiate_thread_seq`) instead of an opaque
/// `unreachable`.
#[cfg(feature = "wasm")]
fn bind_dispatch_miss<H: ImportDispatch + Send + 'static>(
    linker: &mut Linker<ThreadData<H>>,
) -> Result<(), RunError> {
    linker
        .func_wrap_async(
            abi::IMPORT_MODULE,
            abi::DISPATCH_MISS_NAME,
            |mut caller: Caller<'_, ThreadData<H>>, (target, from): (i32, i32)| {
                Box::new(async move {
                    let link = caller.data().runtime.clone();
                    let miss = crate::runtime_code::prepare_miss(
                        &mut caller,
                        link.as_ref().map(|l| &*l.code),
                        link.as_ref().map(|l| &l.linker),
                        target as u32,
                        from as u32,
                    )?;
                    match miss {
                        crate::runtime_code::Miss::Ready(slot) => Ok(slot),
                        crate::runtime_code::Miss::Install { slot, module, imports } => {
                            wasmtime::Instance::new_async(&mut caller, &module, &imports).await?;
                            Ok(slot)
                        }
                    }
                })
            },
        )
        .map_err(|e| RunError::Wasm(e.to_string()))?;
    Ok(())
}

/// Diagnostic memory watchpoint state (see the poll in `bind_import`).
#[cfg(feature = "wasm")]
static POLL_LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(feature = "wasm")]
static POLL_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host calls between periodic stall dumps, matching the browser's window so the two
/// engines' dumps line up call-for-call.
#[cfg(feature = "wasm")]
const STALL_DUMP_EVERY: u64 = 250_000;
#[cfg(feature = "wasm")]
static STALL_DUMP_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Guest address to sample after each host call, from `VITASLOP_POLL_ADDR` (hex).
#[cfg(feature = "wasm")]
fn poll_addr() -> Option<u32> {
    use std::sync::OnceLock;
    static CELL: OnceLock<Option<u32>> = OnceLock::new();
    *CELL.get_or_init(|| {
        std::env::var("VITASLOP_POLL_ADDR")
            .ok()
            .and_then(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
    })
}

/// Bind the `env.import` NID trap: read guest state, dispatch to the shared host
/// as the current thread, write state back, and act on the outcome - suspend for
/// a block or a frame flip, trap for a thread exit or a process halt.
#[cfg(feature = "wasm")]
fn bind_import<H: ImportDispatch + Send + 'static>(
    linker: &mut Linker<ThreadData<H>>,
) -> Result<(), RunError> {
    linker
        .func_wrap_async(
            abi::IMPORT_MODULE,
            abi::IMPORT_NAME,
            |mut caller: Caller<'_, ThreadData<H>>, (selector,): (i32,)| {
                Box::new(async move {
                    let perf = crate::perf::enabled();
                    let call_start = perf.then(std::time::Instant::now);

                    let mut regs = [0u32; abi::REG_COUNT];
                    let mut vfp = [0u32; VFP_ARG_COUNT];
                    read_guest_regs(&mut caller, &mut regs, &mut vfp);
                    // The state as the guest left it, so write-back can skip every
                    // register the handler did not touch.
                    let before = (regs, vfp);

                    let dispatch_start = perf.then(std::time::Instant::now);
                    let outcome = {
                        let data = caller.data();
                        let thid = data.thid;
                        let base = data.base;
                        let shared = data.shared_mem.clone();
                        let mut view = SharedView::new(&shared, data.dirty_off);
                        let t_lock = data.smp.is_some().then(std::time::Instant::now);
                        let mut host = data.host.lock().unwrap();
                        if let Some(t) = t_lock {
                            HOST_CALL_WAIT.note(t);
                        }
                        if let Some(s) = &data.smp {
                            // "Would a yield find anyone to yield to" is a question about THIS
                            // worker's runnable threads on a parallel run, asked per call.
                            host.note_runnable_others(s.runnable[s.worker].load(std::sync::atomic::Ordering::Relaxed));
                        }
                        host.set_current_thread(thid);
                        host.dispatch(selector as u32, &mut regs, &mut vfp, &mut view, base)
                    };
                    let dispatch_ns = dispatch_start.map_or(0, |t| t.elapsed().as_nanos() as u64);

                    write_guest_regs(&mut caller, &before, &regs, &vfp);

                    // Charged before the outcome is acted on: a `Block` outcome parks
                    // the fiber here, and the time the thread spends descheduled is the
                    // scheduler's, not this call's.
                    if let Some(t) = call_start {
                        crate::perf::note_import(
                            selector as u32,
                            t.elapsed().as_nanos() as u64,
                            dispatch_ns,
                        );
                    }

                    // Periodic stall dump (`vitaslop::sched=debug`), on the same schedule
                    // and in the same format as the browser's, so a run that stalls on
                    // one engine and not the other can be diffed line for line rather
                    // than argued about. Off unless the target is enabled, and the
                    // counter is a relaxed add.
                    {
                        let n = STALL_DUMP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if n.is_multiple_of(STALL_DUMP_EVERY) && tracing::enabled!(target: "vitaslop::sched", tracing::Level::DEBUG) {
                            let host = caller.data().host.lock().unwrap();
                            tracing::debug!(
                                target: "vitaslop::sched",
                                "stall dump after {n} host calls:\n{}",
                                host.sync_dump()
                            );
                        }
                    }

                    // Diagnostic memory watchpoint (VITASLOP_POLL_ADDR=<hex guest
                    // addr>): sample the word after every host call and report each
                    // transition. Path- and thread-agnostic - catches writes my
                    // transpiler-side store watchpoint misses (NEON/multi stores) or
                    // that happen on another thread's instance. Brackets the writer
                    // to a [prev host call, this host call] window by NID.
                    if let Some(addr) = poll_addr() {
                        let data = caller.data();
                        let off = addr.wrapping_sub(data.base) as usize;
                        let shared = data.shared_mem.data();
                        if off + 4 <= shared.len() {
                            let mut b = [0u8; 4];
                            for (i, bb) in b.iter_mut().enumerate() {
                                // SAFETY: bounds checked; cooperative scheduling.
                                unsafe {
                                    *bb = *shared[off + i].get();
                                }
                            }
                            let now = u32::from_le_bytes(b);
                            let prev = POLL_LAST.swap(now, std::sync::atomic::Ordering::Relaxed);
                            let n = POLL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if now != prev {
                                eprintln!(
                                    "[poll] {addr:#010x}: {prev:#010x} -> {now:#010x} \
                                     after host call #{n} sel={:#x} thid={:#x}",
                                    selector, data.thid
                                );
                            }
                        }
                    }

                    // A library calling back into the title before it returns - see
                    // `SvcOutcome::CallGuest`. Each round runs one guest call and replays
                    // the host call, until it finishes with an ordinary outcome.
                    let mut outcome = outcome;
                    while matches!(outcome, SvcOutcome::CallGuest) {
                        outcome = run_guest_call(&mut caller, selector as u32).await?;
                    }

                    match outcome {
                        // Another worker asked for this one's CPU (a better-priority wake, the
                        // frame gate closing) and the thread is spinning through host calls,
                        // which never reach a loop back edge: the call that returns yields.
                        SvcOutcome::Continue if caller.data().smp.as_ref().is_some_and(SmpThread::preempt_requested) => {
                            note_suspend(&mut caller, Stop::Quantum, selector as u32);
                            YieldNow(false).await;
                            resumed_smp(&mut caller);
                        }
                        SvcOutcome::Continue => {}
                        SvcOutcome::CallGuest => unreachable!("drained above"),
                        SvcOutcome::Reschedule => {
                            // Stay runnable but suspend so the scheduler re-picks by
                            // priority now (a higher-priority thread just became
                            // runnable and must preempt us).
                            note_suspend(&mut caller, Stop::Quantum, selector as u32);
                            YieldNow(false).await;
                            resumed_smp(&mut caller);
                        }
                        SvcOutcome::Block => {
                            note_suspend(&mut caller, Stop::Blocked, selector as u32);
                            YieldNow(false).await;
                            resumed_smp(&mut caller);
                            // Resumed. A timed wait that expired owes this thread a
                            // return code other than the 0 it parked with (a
                            // WAIT_TIMEOUT); apply it to r0 before returning to the
                            // guest. A signal wake has no code and keeps r0 = 0.
                            let code = {
                                let data = caller.data();
                                let thid = data.thid;
                                data.host.lock().unwrap().take_resume_code(thid)
                            };
                            if let Some(code) = code {
                                set_reg_caller(&mut caller, 0, code); // r0 = return value
                            }
                        }
                        SvcOutcome::Flip => {
                            note_suspend(&mut caller, Stop::Flip, selector as u32);
                            YieldNow(false).await;
                            resumed_smp(&mut caller);
                        }
                        SvcOutcome::ThreadExit => {
                            caller.data_mut().thread_exit = true;
                            return Err(wasmtime::Error::msg("thread exit"));
                        }
                        SvcOutcome::Halt => {
                            caller.data_mut().process_halt = true;
                            return Err(wasmtime::Error::msg("process halt"));
                        }
                        SvcOutcome::Fatal(msg) => {
                            // Unfaithful call (e.g. unimplemented NID): stop the run
                            // loudly. Stash the message and unwind; the fiber surfaces
                            // it as FiberEnd::Error -> RunReport::Error.
                            caller.data_mut().fatal = Some(msg.clone());
                            return Err(wasmtime::Error::msg(msg));
                        }
                    }
                    Ok(())
                })
            },
        )
        .map_err(|e| RunError::Wasm(e.to_string()))?;
    // The non-suspending trap is the same call here - see `abi::IMPORT_FAST_NAME`.
    linker
        .alias(abi::IMPORT_MODULE, abi::IMPORT_NAME, abi::IMPORT_MODULE, abi::IMPORT_FAST_NAME)
        .map_err(|e| RunError::Wasm(e.to_string()))?;
    Ok(())
}

/// A parallel thread has just been RESUMED (its suspend in the host-call closure returned):
/// give the instance this resume's per-thread words - see [`SmpThread::words`]. Nothing on the
/// one-at-a-time engine, whose mirror refresh covers the same words.
#[cfg(feature = "wasm")]
fn resumed_smp<H: ImportDispatch + Send + 'static>(caller: &mut Caller<'_, ThreadData<H>>) {
    if let Some(g) = caller.data().smp.as_ref().map(SmpThread::globals) {
        apply_smp_words(&mut *caller, &g);
    }
}

/// Run the guest call the last dispatch of `selector` asked for, on THIS thread, then
/// dispatch `selector` again - see `SvcOutcome::CallGuest`.
///
/// The call nests on this thread's own instance and fiber: `call_async` of the module's
/// dispatcher from inside the host call, so guest code that blocks in it suspends this whole
/// stack, exactly as it would inside any other guest function the thread called. The register
/// file is saved around it; only r0/r1 (its result) and its effects on memory survive.
#[cfg(feature = "wasm")]
async fn run_guest_call<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    selector: u32,
) -> Result<SvcOutcome, wasmtime::Error> {
    let thid = caller.data().thid;
    let Some(call) = caller.data().host.lock().unwrap().take_guest_call(thid) else {
        return Ok(SvcOutcome::Fatal(format!(
            "host call selector {selector} on thread {thid:#x} asked for a guest call and left none to run"
        )));
    };
    let mut saved = ([0u32; abi::REG_COUNT], [0u32; VFP_ARG_COUNT]);
    read_guest_regs(caller, &mut saved.0, &mut saved.1);
    let mut seeded = saved.0;
    {
        let data = caller.data();
        let mut view = SharedView::new(&data.shared_mem, data.dirty_off);
        call.seed(&mut seeded, &mut view, data.base);
    }
    write_guest_regs(caller, &saved, &seeded, &saved.1);
    let dispatch = caller
        .get_export(abi::DISPATCH_EXPORT)
        .and_then(|e| e.into_func())
        .ok_or_else(|| wasmtime::Error::msg("module exports no dispatcher"))?
        .typed::<(i32, i32), ()>(&*caller)?;
    dispatch.call_async(&mut *caller, ((call.entry & !1) as i32, 0)).await?;
    let (r0, r1) = (get_reg(caller, 0), get_reg(caller, 1));
    // Back to the file the host call was made with - every lane, whatever the call left.
    let mut now = ([0u32; abi::REG_COUNT], [0u32; VFP_ARG_COUNT]);
    read_guest_regs(caller, &mut now.0, &mut now.1);
    write_guest_regs(caller, &now, &saved.0, &saved.1);

    let (mut regs, mut vfp) = saved;
    let outcome = {
        let data = caller.data();
        let base = data.base;
        let shared = data.shared_mem.clone();
        let mut view = SharedView::new(&shared, data.dirty_off);
        let mut host = data.host.lock().unwrap();
        host.set_current_thread(thid);
        host.guest_call_returned(thid, r0, r1, &view, base);
        host.dispatch(selector, &mut regs, &mut vfp, &mut view, base)
    };
    write_guest_regs(caller, &saved, &regs, &vfp);
    Ok(outcome)
}

/// Record that this thread is about to suspend at `stop`, and sample the fuel it has
/// burned so far.
///
/// The fuel reading is the point: `Caller::get_fuel` is the exact remaining fuel of this
/// thread's store, and the store started at `u64::MAX`, so the difference is everything the
/// thread has executed. Sampling it HERE - at the switch point, before the scheduler can
/// look - is what lets the game clock be charged for guest work rather than for the number
/// of times a thread happened to stop. See [`Signal::fuel`].
#[cfg(feature = "wasm")]
fn note_suspend<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    stop: Stop,
    selector: u32,
) {
    // `get_fuel` fails only on a store without fuel consumption enabled, which this engine
    // always enables; leave the previous reading rather than invent one if it ever does.
    let burned = caller.get_fuel().ok().map(|left| u64::MAX - left);
    sample_software_fuel(caller, burned, selector);
    let retired = sample_arm_instructions(caller);
    let mut s = caller.data().signal.lock().unwrap();
    s.stop = stop;
    s.host_suspends = s.host_suspends.wrapping_add(1);
    if let Some(burned) = burned {
        s.fuel = burned;
    }
    if let Some(retired) = retired {
        s.arm = retired;
    }
}

/// Read this thread's cumulative GUEST ARM INSTRUCTION count out of the emitted work
/// counter's high half (see `abi::WORK_GLOBAL`). `None` on a build without the counter.
///
/// This is the reading the game clock is billed from - see
/// [`ThreadHandle::arm_retired`], which is where the unit is argued for.
#[cfg(feature = "wasm")]
fn sample_arm_instructions<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
) -> Option<u64> {
    if caller.data().fuel_interval == 0 {
        return None;
    }
    let g = caller.data().sw_fuel?;
    let packed = g.get(&mut *caller).i64()? as u64;
    Some(packed >> abi::WORK_INSTR_SHIFT)
}

/// Times a fiber suspended without any of our code running, on a build where the emitted
/// work check is the only preemption there is. See [`GuestThread::resume`].
#[cfg(feature = "wasm")]
static UNATTRIBUTED_SUSPENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Report a suspend nothing of ours produced, the FIRST time it happens. Silence here
/// would read as the ordinary path, which is exactly what it is not.
#[cfg(feature = "wasm")]
fn note_unattributed_suspend() {
    use std::sync::atomic::Ordering::Relaxed;
    if UNATTRIBUTED_SUSPENDS.fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            target: "vitaslop::sched",
            "a guest fiber suspended without passing through the host-call closure, on a \
             build whose only preemption is the emitted work check. Nothing in this engine \
             should be able to do that (wasmtime's periodic yield is off), so the thread's \
             burn for that slice is priced from a stale reading",
        );
    }
}

/// Suspends nothing of ours produced, over the whole run. Zero is the expected reading;
/// see [`note_unattributed_suspend`].
#[cfg(feature = "wasm")]
pub fn unattributed_suspends() -> u64 {
    UNATTRIBUTED_SUSPENDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Dynarmic-only stand-in: there are no fibers to suspend unattributed,
/// so the expected reading is the only reading. Keeps the headless
/// report one spelling across engine builds, like the `smp` stub.
#[cfg(not(feature = "wasm"))]
pub fn unattributed_suspends() -> u64 {
    0
}

/// Report the one reading that says the software work counter is being read wrong: it
/// went DOWN between two samples, which can only mean a clear this closure never saw.
#[cfg(feature = "wasm")]
fn note_software_fuel_went_backwards(last: i64, now: i64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            target: "vitaslop::sched",
            "the software work counter went BACKWARDS ({last} -> {now}): the operator half \
             was cleared by a fuel yield this host never saw, so its comparison against \
             wasmtime undercounts by whole intervals",
        );
    }
}

/// The comparison totals: `(software fuel burned, wasmtime fuel burned over the same
/// intervals, samples)`. A process-global because it is a whole-run diagnostic and the
/// threads it is summed over are released as they finish.
#[cfg(feature = "wasm")]
static SW_FUEL: [std::sync::atomic::AtomicU64; 3] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// `(software fuel, wasmtime fuel, samples)` over the whole run, or `None` when this
/// build emitted no software fuel.
///
/// # It runs on every retail run now, and it is a STANDING cross-check
/// The retail path emits the work counter unconditionally (it is what preempts and what
/// the game clock is billed from), so this comparison is no longer an opt-in experiment.
/// It costs one global read per switch point and it is the only thing in the project that
/// can say the counter still agrees with a real engine's accounting after a codegen
/// change. A ratio that walks away from one is a codegen change the counter does not
/// model.
///
/// # What it is for
/// The browser has no engine fuel, so the transpiler emits a counter that is supposed to
/// reproduce wasmtime's own accounting - its operator cost table and its flush points -
/// and the browser's game clock is driven by it. That claim was measured against the
/// desktop's and disagreed by a factor of ten, which is either a wrong counter or a
/// browser that really does ten times the work; nothing in a browser run can tell those
/// apart, because it has no second opinion.
///
/// Running the SAME module on wasmtime with the counter compiled in gives it one. Both
/// numbers here are sampled at the same instants (every host-call switch point) and cover
/// the same guest execution, so their ratio is the counter's error and nothing else.
///
/// Note the wasmtime side is measured on an INSTRUMENTED module, so it legitimately reads
/// a little high - it bills the counter's own `global.get`/`i32.sub`/`global.set`, which
/// the module native normally runs does not contain. That biases the ratio TOWARDS one,
/// so a ratio far from one is not an artefact of the experiment.
#[cfg(feature = "wasm")]
pub fn software_fuel_report() -> Option<(u64, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let samples = SW_FUEL[2].load(Relaxed);
    if samples == 0 {
        return None;
    }
    Some((SW_FUEL[0].load(Relaxed), SW_FUEL[1].load(Relaxed), samples))
}

/// Dynarmic-only stand-in: no emitted work counter and no wasmtime
/// metering to compare it against, so there is no report. The
/// headless caller already prints nothing on `None`.
#[cfg(not(feature = "wasm"))]
pub fn software_fuel_report() -> Option<(u64, u64, u64)> {
    None
}

/// Read this thread's software fuel counter, difference it the way the browser host does,
/// and accumulate it next to wasmtime's reading for the same interval. A no-op on a build
/// without software fuel, which is every ordinary native run.
#[cfg(feature = "wasm")]
fn sample_software_fuel<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    wasmtime_total: Option<u64>,
    selector: u32,
) {
    // The global is exported unconditionally; it only COUNTS when this build emitted
    // fuel. Without this the report would fire on every ordinary run and read a flat
    // zero as "the counter says the guest did no work".
    let interval = i64::from(caller.data().fuel_interval);
    if interval == 0 {
        return;
    }
    let Some(g) = caller.data().sw_fuel else { return };
    // The counter is the PACKED i64 work global: operators in the low half, guest
    // instructions in the high half (see `abi::WORK_GLOBAL`). Only the operator half is
    // wasmtime's unit, so only that half is comparable with wasmtime's own reading.
    let Some(now) = g.get(&mut *caller).i64().map(|v| v & abi::WORK_OPS_MASK) else { return };
    let last = caller.data().sw_last;
    // >>> THE CLEAR IS TRACKED, NOT INFERRED FROM THE READING, AND THAT IS THE WHOLE
    // ACCURACY OF THIS INSTRUMENT. The operator half counts UP and the emitted code zeroes
    // it immediately after each fuel yield, so a reading below the last one means a yield
    // happened in between - but "how MANY" is not recoverable from two readings, and
    // guessing one undercounts by a whole interval for every extra yield. MEASURED with
    // the guess in place: the counter read 0.41x wasmtime over a 3000-frame run, which
    // looks exactly like a counter that bills 41% of what it should.
    //
    // Every clear is preceded by a `FUEL_SELECTOR` call through this very closure, so the
    // clears can be COUNTED instead: after one, the next reading starts from zero.
    let burned = (now - last).max(0);
    caller.data_mut().sw_last =
        if selector == vitaslop_transpiler::abi::FUEL_SELECTOR { 0 } else { now };
    // A reading below the last one is now impossible - it would mean a clear this closure
    // never saw, i.e. an operator charge going unbilled somewhere.
    if now < last {
        note_software_fuel_went_backwards(last, now);
    }

    use std::sync::atomic::Ordering::Relaxed;
    SW_FUEL[0].fetch_add(burned.max(0) as u64, Relaxed);
    // wasmtime's side is a cumulative total, so difference it per thread the same way.
    if let Some(total) = wasmtime_total {
        let prev = caller.data().sw_wasmtime_last;
        caller.data_mut().sw_wasmtime_last = total;
        SW_FUEL[1].fetch_add(total.saturating_sub(prev), Relaxed);
    }
    SW_FUEL[2].fetch_add(1, Relaxed);
}

/// A future that suspends the fiber exactly once (the switch point), then
/// completes. The scheduler decides when the fiber is polled again - immediately
/// for a fuel/frame yield, or only after a wake for a block.
#[cfg(feature = "wasm")]
struct YieldNow(bool);
#[cfg(feature = "wasm")]
impl Future for YieldNow {
    type Output = ();
    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            Poll::Pending
        }
    }
}

/// A [`GuestMemory`](vitaslop_runtime::GuestMemory) view over the shared linear
/// memory. Cooperative single-OS-thread scheduling means only one guest thread's
/// host call touches this at a time, so the unsynchronized access is sound.
#[cfg(feature = "wasm")]
struct SharedView {
    ptr: *mut u8,
    len: usize,
    /// Offset of the guest-store dirty block, when this build was transpiled with one.
    /// See [`ThreadData::dirty_off`] for why an ordinary native build has none.
    dirty_off: Option<u64>,
}

#[cfg(feature = "wasm")]
impl SharedView {
    fn new(mem: &SharedMemory, dirty_off: Option<u64>) -> SharedView {
        let data = mem.data();
        SharedView { ptr: data.as_ptr() as *mut u8, len: data.len(), dirty_off }
    }

    /// The dirty block's `[epoch byte][page map]`, as one mutable slice.
    ///
    /// SAFETY of the caller's use: the block lies above the guest region inside the
    /// same linear memory, and scheduling is cooperative, so no fiber runs while a host
    /// call holds this.
    // The `&self -> &mut [u8]` shape is what clippy denies, and it is deliberate here: the
    // view owns a raw pointer into the guest's linear memory, and the SAFETY paragraph above
    // is the argument for why handing out one mutable slice is sound. Taking `&mut self`
    // instead would move the aliasing question rather than answer it.
    #[allow(clippy::mut_from_ref)]
    unsafe fn dirty_block(&self) -> Option<&mut [u8]> { unsafe {
        let off = self.dirty_off? as usize;
        let end = self.len.min(off + vitaslop_transpiler::DIRTY_MAP_OFF as usize + self.pages() + 1);
        Some(std::slice::from_raw_parts_mut(self.ptr.add(off), end - off))
    }}

    fn pages(&self) -> usize {
        self.len >> vitaslop_transpiler::DIRTY_SHIFT
    }

    /// Stamp every page `[off, off + len)` touches with the current epoch.
    ///
    /// # This is not an extra - it is the other half of the map
    /// The transpiler stamps what the GUEST stores, and a host call writes guest memory
    /// too: a file read, a `memcpy` NID, a GXM transfer. Those writes are invisible to
    /// translated code [[vitaslop-host-write-watch]], so a map that only the guest
    /// wrote would report a texture the host had just overwritten as untouched - a
    /// silent stale texture, the exact bug the compare exists to prevent. Every backing
    /// with a map must do this in its `write`.
    fn stamp_written(&self, off: usize, len: usize) {
        if len == 0 {
            return;
        }
        // SAFETY: see `dirty_block`.
        let Some(block) = (unsafe { self.dirty_block() }) else { return };
        let epoch = block[vitaslop_transpiler::DIRTY_EPOCH_OFF as usize];
        let map = &mut block[vitaslop_transpiler::DIRTY_MAP_OFF as usize..];
        let shift = vitaslop_transpiler::DIRTY_SHIFT;
        let first = off >> shift;
        let last = ((off + len - 1) >> shift).min(map.len().saturating_sub(1));
        map[first..=last].fill(epoch);
    }
}

#[cfg(feature = "wasm")]
impl vitaslop_runtime::GuestMemory for SharedView {
    fn len(&self) -> usize {
        self.len
    }
    fn read(&self, off: usize, buf: &mut [u8]) {
        // SAFETY: `off + buf.len() <= len` is guaranteed by GuestCtx bounds checks,
        // and no other thread runs concurrently (cooperative scheduling).
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(off), buf.as_mut_ptr(), buf.len());
        }
    }
    fn write(&mut self, off: usize, bytes: &[u8]) {
        // SAFETY: see `read`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(off), bytes.len());
        }
        self.stamp_written(off, bytes.len());
    }
    /// A REAL compare-and-swap - the browser's `GuestMem::cas_u32`. On the parallel engine
    /// (`crate::smp`) guest code on other workers writes this memory while a host call runs: the
    /// lightweight mutex's inline SMP form takes and releases the very word its host handler
    /// compares-and-swaps (see `vita::lwwork`), and the default read-then-write lost that race -
    /// MEASURED, about one arcade-fighter boot in five died on a garbage object pointer within its first
    /// 60 frames on three workers, never on one. A misaligned word cannot be atomic and never
    /// needs to be: the inline form refuses one, so only the host (under its mutex) touches it.
    fn cas_u32(&mut self, off: usize, expect: u32, new: u32) -> u32 {
        if off.checked_add(4).is_none_or(|end| end > self.len) {
            return 0;
        }
        // SAFETY: bounds checked; the atomic arm only for an aligned address.
        let p = unsafe { self.ptr.add(off) };
        let cur = if (p as usize) & 3 == 0 {
            let a = unsafe { &*(p as *const std::sync::atomic::AtomicU32) };
            match a.compare_exchange(expect, new, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst) {
                Ok(v) | Err(v) => v,
            }
        } else {
            let cur = unsafe { std::ptr::read_unaligned(p as *const u32) };
            if cur == expect {
                unsafe { std::ptr::write_unaligned(p as *mut u32, new) };
            }
            cur
        };
        if cur == expect {
            self.stamp_written(off, 4);
        }
        cur
    }
    fn borrow(&self, off: usize, len: usize) -> Option<&[u8]> {
        if off.checked_add(len)? > self.len {
            return None;
        }
        // SAFETY: bounds checked above; the lifetime is tied to `&self`, which lives only
        // for the host call. On the one-at-a-time engine no fiber runs while a host call
        // holds this borrow, so the bytes cannot change under it. On the parallel engine
        // another worker's guest code CAN write them meanwhile - exactly as in the browser's
        // parallel run, whose borrow is the same - so a comparison against a borrow is only
        // as stable as the guest's own synchronisation makes it there.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(off), len) })
    }

    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        if len == 0 {
            return Some(false);
        }
        // SAFETY: see `dirty_block`.
        let block = unsafe { self.dirty_block()? };
        let map = &block[vitaslop_transpiler::DIRTY_MAP_OFF as usize..];
        let shift = vitaslop_transpiler::DIRTY_SHIFT;
        // One page BELOW the range too - a store is stamped against the page it STARTS
        // in. See `GuestMemory::dirty_since`.
        let first = (off >> shift).saturating_sub(1);
        // `max(first)` so a clamped range is a single page rather than a reversed slice.
        let last = ((off + len - 1) >> shift).min(map.len().saturating_sub(1)).max(first);
        Some(map[first..=last].iter().any(|&s| s >= stamp))
    }

    /// See `GuestMemory::dirty_runs_since`. Same map, same overhang rule, reading the pages
    /// instead of folding them to one bit.
    fn dirty_runs_since(
        &self,
        off: usize,
        len: usize,
        stamp: u8,
        out: &mut Vec<(usize, usize)>,
    ) -> Option<()> {
        if len == 0 {
            return Some(());
        }
        // SAFETY: see `dirty_block`.
        let block = unsafe { self.dirty_block()? };
        let map = &block[vitaslop_transpiler::DIRTY_MAP_OFF as usize..];
        let shift = vitaslop_transpiler::DIRTY_SHIFT;
        let first = off >> shift;
        let last = (off + len - 1) >> shift;
        if last >= map.len() {
            return None;
        }
        // The rule, and the loop, live in `vitaslop_runtime::host_calls::dirty_runs_from_pages` -
        // both engines answer this and a copy each is how they came to disagree about the
        // page-below overhang.
        vitaslop_runtime::host_calls::dirty_runs_from_pages(first, last, off, len, stamp, |p| map[p], out);
        Some(())
    }

    fn dirty_epoch(&self) -> Option<u8> {
        // SAFETY: see `dirty_block`.
        let block = unsafe { self.dirty_block()? };
        Some(block[vitaslop_transpiler::DIRTY_EPOCH_OFF as usize])
    }

    /// See `GuestMemory::rebase_dirty_epoch`. Mirrors the browser's, over the slice.
    fn rebase_dirty_epoch(&self, floor: u8) -> Option<u8> {
        // SAFETY: see `dirty_block`.
        let block = unsafe { self.dirty_block()? };
        for p in block[vitaslop_transpiler::DIRTY_MAP_OFF as usize..].iter_mut() {
            *p = if *p >= floor { *p - floor + 1 } else { 0 };
        }
        let at = vitaslop_transpiler::DIRTY_EPOCH_OFF as usize;
        let next = if block[at] >= floor { block[at] - floor + 1 } else { 1 };
        block[at] = next;
        Some(next)
    }

    fn bump_dirty_epoch(&self) -> Option<(u8, bool)> {
        // SAFETY: see `dirty_block`.
        let block = unsafe { self.dirty_block()? };
        let next = block[vitaslop_transpiler::DIRTY_EPOCH_OFF as usize].wrapping_add(1);
        // A one-byte epoch compared with `>=` may not wrap silently - see the browser's
        // impl, which this mirrors exactly, for why the map is zeroed instead.
        if next == 0 || next == u8::MAX {
            block[vitaslop_transpiler::DIRTY_MAP_OFF as usize..].fill(0);
            block[vitaslop_transpiler::DIRTY_EPOCH_OFF as usize] = 1;
            return Some((1, true));
        }
        block[vitaslop_transpiler::DIRTY_EPOCH_OFF as usize] = next;
        Some((next, false))
    }

    fn stamp_dirty_pages(&self, off: usize, len: usize) {
        if off.checked_add(len).is_some_and(|end| end <= self.len()) {
            self.stamp_written(off, len);
        }
    }
}

/// Write `bytes` into the shared memory at `off` (host-side seeding).
#[cfg(feature = "wasm")]
fn write_shared(mem: &SharedMemory, off: usize, bytes: &[u8]) {
    let data = mem.data();
    for (i, &b) in bytes.iter().enumerate() {
        // SAFETY: called only at points where no fiber is running - initial image
        // seeding (before any fiber starts) and a scheduler drain (between fiber
        // steps, one fiber at a time) - so there is no concurrent guest access.
        unsafe {
            *data[off + i].get() = b;
        }
    }
}

/// A concise trap description (kind + message), matching the sync `Vm`'s detail.
/// Snapshot the guest core register file (r0..r15) at the point of a trap. Because
/// every lifted register read/write goes straight to its global (no caching in wasm
/// locals across statements), the globals hold the exact ARM state at the faulting
/// instruction - so on a MemoryOutOfBounds this shows the garbage pointer that was
/// dereferenced (and `this` in r0..r3 for a C++ vtable dispatch). Diagnostic only.
///
/// >>> THAT "no caching in wasm locals" IS A REAL PRECONDITION, AND ONE BUILD BREAKS IT.
/// > > > `VITASLOP_PROMOTE_REGS` holds the register file in wasm LOCALS along each straight-line
/// > > > run and writes back only at calls, branches and returns (see `transpiler::promote`). A
/// > > > trap in the middle of such a run therefore leaves the globals holding the values from
/// > > > the last write-back, not the faulting instruction - so this dump goes STALE rather than
/// > > > wrong-looking, which is the worse failure for a diagnostic. The knob is off by default;
/// > > > if it is ever made the default, this dump has to spill the promoted locals first or say
/// > > > that it cannot.
#[cfg(feature = "wasm")]
fn reg_dump<T>(store: &mut Store<T>, instance: &Instance) -> String {
    // >>> AND SAY SO WHEN THIS DUMP CANNOT BE TRUSTED, rather than printing stale numbers
    // that look exactly like live ones. Under `VITASLOP_PROMOTE_REGS` the register file is
    // held in wasm LOCALS along each straight-line run and written back only at calls,
    // branches and returns - so a trap in the middle of a run leaves these globals holding
    // the values from the last write-back, not the faulting instruction. A dump that goes
    // STALE is the worse failure for a diagnostic: every value is plausible and some are
    // wrong, and nothing in the output distinguishes the two. This does not make the dump
    // correct; it makes it honest, which is the rule this codebase applies to every other
    // fallback. Spilling the promoted locals here would be the real fix and needs the
    // emitter's cooperation.
    let mut s = if vitaslop_transpiler::promote_registers() {
        String::from(
            "regs at trap (>>> STALE: this build promotes the register file into wasm locals,              so these globals hold the last WRITE-BACK - at the previous call, branch or              return - and NOT the faulting instruction. Re-run with VITASLOP_PROMOTE_REGS=0              for an exact dump.):",
        )
    } else {
        String::from("regs at trap:")
    };
    for i in 0..abi::REG_COUNT {
        let name = match i {
            abi::SP => "sp".to_string(),
            abi::LR => "lr".to_string(),
            abi::PC => "pc".to_string(),
            n => format!("r{n}"),
        };
        if i % 4 == 0 {
            s.push_str("\n  ");
        }
        s.push_str(&format!("{name}={:#010x} ", get_reg_store(store, instance, i)));
    }
    // Diagnostic guest-PC tracker (nonzero only when the module was emitted with
    // VITASLOP_TRACK_PC): the address of the basic block executing at the trap.
    let mut named_a_block = false;
    if let Some(g) = instance.get_global(&mut *store, abi::GUEST_PC_EXPORT) {
        let pc = g.get(&mut *store).i32().unwrap_or(0) as u32;
        if pc != 0 {
            s.push_str(&format!("\n  guest_block={pc:#010x}"));
            named_a_block = true;
        }
    }
    // >>> AND SAY WHERE THE FAULTING ADDRESS IS, RATHER THAN PRINTING `pc=0x00000000` AND
    // >>> LEAVING IT AT THAT.
    //
    // `pc` above is `abi::PC`, which the lifter never maintains - a lifted block has no use
    // for it - so it reads zero at every trap and looks exactly like a register the fault
    // cleared. The address that DOES name the faulting instruction is the tracked block, and
    // that is emitted only when the module was built with `VITASLOP_TRACK_PC`. Without this
    // line the next reader gets a backtrace whose frame 0 is the whole enclosing function -
    // 1.4 KB of Thumb on the case that prompted this - and no way to know a knob would have
    // narrowed it to one basic block. It cost exactly that once already.
    if !named_a_block {
        s.push_str(
            "\n  guest_block=<not tracked> - `pc` above is never maintained by the lifter and \
             is not the faulting address. Re-run with VITASLOP_TRACK_PC=1 to have each basic \
             block record its own guest start address, which names the faulting block exactly.",
        );
    }
    s
}

/// What each register that holds a guest address POINTS AT, at a trap: its first words, and,
/// when the first word is itself a guest address (a C++ object's vtable), that table's first
/// words too.
///
/// A null-target dispatch through `ldr r0,[rX]; ldr ip,[r0,#off]; blx ip` leaves only `rX` in
/// the register dump, and the question it raises - is the OBJECT unbuilt (no vtable), or is
/// the register itself wrong - needs the memory the moment it trapped. A heap object's address
/// moves between runs under SMP and a trap there is intermittent, so a watch armed by address
/// in a later run cannot answer it; this does, in the run that fails.
#[cfg(feature = "wasm")]
fn reg_pointees<H: ImportDispatch + Send + 'static>(store: &mut Store<ThreadData<H>>, instance: &Instance) -> String {
    let regs: Vec<u32> = (0..13).map(|i| get_reg_store(store, instance, i)).collect();
    let base = store.data().base;
    let data = store.data().shared_mem.data();
    // SAFETY: as in `watch_words` - `UnsafeCell<u8>` is repr(transparent) over `u8`, and the
    // faulting fiber is not running while its trap is reported.
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
    let word = |addr: u32| -> Option<u32> {
        let off = addr.checked_sub(base)? as usize;
        bytes.get(off..off + 4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
    };
    let words = |addr: u32, n: u32| -> String {
        (0..n).map(|k| word(addr.wrapping_add(4 * k)).map_or("--------".into(), |v| format!("{v:08x}"))).collect::<Vec<_>>().join(" ")
    };
    let mut s = String::from("\nmemory at trap (registers holding a guest address):");
    let mut seen = Vec::new();
    for (i, &r) in regs.iter().enumerate() {
        if word(r).is_none() || seen.contains(&r) {
            continue;
        }
        seen.push(r);
        s.push_str(&format!("\n  r{i}={r:#010x}: {}", words(r, 8)));
        if let Some(first) = word(r).filter(|&v| word(v).is_some()) {
            s.push_str(&format!("\n      *[{first:#010x}]: {}", words(first, 16)));
        }
    }
    s
}

/// Guest address of each transpiled function, indexed by wasm function index minus
/// [`abi::IMPORT_FUNC_COUNT`]. Recorded when the module is built - and REPLACED when a new one
/// is, see [`record_function_addresses`].
#[cfg(feature = "wasm")]
static FUNC_ADDRS: std::sync::RwLock<Vec<u32>> = std::sync::RwLock::new(Vec::new());

/// Record the emitted module's function table so a trap backtrace can name guest code.
///
/// # Why a process-wide slot rather than plumbing
/// A trap surfaces deep inside a fiber closure that has no reference to the artifact.
/// Threading the table down to that point would touch every layer between for a diagnostic;
/// a static set at build time reaches it from anywhere.
///
/// # >>> AND THE LATEST MODULE WINS: A RUN CAN BUILD MORE THAN ONE.
/// This was a `OnceLock`, on the belief that a run builds one module. A title that
/// `sceAppMgrLoadExec`s its real executable builds two, and the latch kept the LAUNCHER's
/// table: every frame of every later trap was named from the wrong module. MEASURED on
/// an action title: a fault in the game's own code read as `wasm function 12901 = dispatcher/reset
/// (not guest code)`, which sent a whole investigation after the dispatcher.
#[cfg(feature = "wasm")]
pub fn record_function_addresses(addrs: Vec<u32>) {
    if let Ok(mut g) = FUNC_ADDRS.write() {
        *g = addrs;
    }
}

/// Decode-gap addresses of the module just built, sorted for binary search.
/// Same process-wide slot as [`FUNC_ADDRS`]: a trap needs them where no artifact
/// reference reaches. Replaced when a new module is built, like the function table.
#[cfg(feature = "wasm")]
static DECODE_GAPS: std::sync::RwLock<Vec<u32>> = std::sync::RwLock::new(Vec::new());

/// Decode gaps grouped by reason: `(reason, count, first example)`, most
/// frequent first, ties broken by reason so the census is deterministic.
#[cfg(feature = "wasm")]
fn decode_gap_census(
    gaps: &[transpiler::DecodeGap],
) -> Vec<(transpiler::DecodeGapReason, usize, transpiler::DecodeGap)> {
    let mut by_reason: std::collections::BTreeMap<
        transpiler::DecodeGapReason,
        (usize, transpiler::DecodeGap),
    > = std::collections::BTreeMap::new();
    for g in gaps {
        let entry = by_reason.entry(g.reason.clone()).or_insert_with(|| (0, g.clone()));
        entry.0 += 1;
    }
    let mut census: Vec<_> =
        by_reason.into_iter().map(|(reason, (count, example))| (reason, count, example)).collect();
    census.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    census
}

/// Record the emitted module's decode gaps (see [`record_function_addresses`]).
#[cfg(feature = "wasm")]
pub fn record_decode_gaps(mut addrs: Vec<u32>) {
    addrs.sort_unstable();
    addrs.dedup();
    if let Ok(mut g) = DECODE_GAPS.write() {
        *g = addrs;
    }
}

/// Whether `addr` is exactly a recorded decode gap (equality, not a range: a gap
/// has no extent).
#[cfg(feature = "wasm")]
fn in_decode_gap(addr: u32) -> bool {
    DECODE_GAPS
        .read()
        .map(|g| g.binary_search(&addr).is_ok())
        .unwrap_or(false)
}

/// Start of the transpiled function `block` sits in, if any (greatest recorded
/// function address at or below it).
#[cfg(feature = "wasm")]
fn function_start(block: u32) -> Option<u32> {
    FUNC_ADDRS
        .read()
        .ok()
        .and_then(|addrs| addrs.iter().copied().filter(|&a| a <= block).max())
}

/// Faulting block for the trap the fiber is unwinding from, for the scheduler's
/// fault record: the tracked block start, whether it is a recorded decode gap,
/// and the function it sits in. Only a genuine trap sets it; a fatal pass-through
/// returns before this point, which is how the scheduler tells the two apart.
#[cfg(feature = "wasm")]
fn note_trap<H: ImportDispatch + Send + 'static>(
    store: &mut Store<ThreadData<H>>,
    instance: &Instance,
) {
    let block = instance
        .get_global(&mut *store, abi::GUEST_PC_EXPORT)
        .and_then(|g| g.get(&mut *store).i32())
        .map(|v| v as u32)
        .filter(|&v| v != 0);
    let slot = TrapSlot {
        guest_block: block,
        in_decode_gap: block.is_some_and(in_decode_gap),
        function_start: block.and_then(function_start),
    };
    let signal = store.data().signal.clone();
    signal
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trap = Some(slot);
}

/// Rewrite `<wasm function N>` in a trap backtrace to name the GUEST function it is.
///
/// # Why this is not optional
/// A wasm backtrace is a list of module indices. On its own it says a fault happened
/// nineteen frames deep and nothing about where, and the indices are useless to anyone
/// without the module in front of them - a device capture pasted into a chat window is
/// exactly that situation. The mapping is `funcs[N - IMPORT_FUNC_COUNT]` (the imports occupy
/// the low indices), which is the same arithmetic the retail probe's `VITASLOP_WASM_INDICES`
/// does by hand, applied where the trap is actually printed.
///
/// MEASURED on the crash this was written for: the raw backtrace is
/// `6676 -> 12889 -> 6808` repeating nineteen frames, which reads as noise. Named, the
/// repeat is a guest routine recursing through the indirect-call dispatcher, which is a
/// description of the bug.
#[cfg(feature = "wasm")]
fn name_guest_frames(s: &str) -> String {
    let Ok(addrs) = FUNC_ADDRS.read() else { return s.to_string() };
    if addrs.is_empty() {
        return s.to_string();
    }
    const MARK: &str = "<wasm function ";
    let mut out = String::with_capacity(s.len() + 32);
    let mut rest = s;
    while let Some(at) = rest.find(MARK) {
        let (head, tail) = rest.split_at(at + MARK.len());
        out.push_str(head);
        let end = tail.find('>').unwrap_or(tail.len());
        let (num, after) = tail.split_at(end);
        out.push_str(num);
        if let Ok(widx) = num.trim().parse::<usize>() {
            match widx.checked_sub(abi::IMPORT_FUNC_COUNT as usize).and_then(|i| addrs.get(i)) {
                Some(a) => out.push_str(&format!(" = guest {a:#010x}")),
                // Above every guest function sit the dispatcher and `reset`, emitted last.
                // Saying so is as useful as an address: a backtrace that ALTERNATES with the
                // dispatcher is an indirect-call chain, which is a fact about the bug.
                None => out.push_str(" = dispatcher/reset (not guest code)"),
            }
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

#[cfg(feature = "wasm")]
fn trap_detail(e: &wasmtime::Error) -> String {
    let mut s = match e.downcast_ref::<wasmtime::Trap>() {
        Some(t) => format!("{t:?}: {e}"),
        None => e.to_string(),
    };
    // Walk the CAUSE CHAIN. Without this the report is the wrapper alone - "error while
    // executing at wasm backtrace: ..." - which names the frames and not the reason, and
    // the reason is the whole point. A host import that fails, or a panic caught at the
    // boundary, carries its explanation one or more levels down.
    let mut src = std::error::Error::source(e.as_ref() as &dyn std::error::Error);
    let mut depth = 0;
    while let Some(c) = src {
        // A wasm backtrace repeated at every level would bury the causes.
        let text = c.to_string();
        if !s.contains(&text) {
            s.push_str(&format!("\ncaused by: {text}"));
        }
        src = c.source();
        depth += 1;
        if depth > 8 {
            break;
        }
    }
    // Name the guest functions in the backtrace. Done here, at the one place a trap is
    // turned into text, so every caller gets it and none has to remember.
    name_guest_frames(&s)
}

// --- register/vfp accessors (Caller during a call, Store during setup) --------

/// Marshal the guest register file and VFP argument registers OUT of the wasm
/// globals into host arrays, through this thread's cached handles ([`GuestGlobals`]).
/// This and its write-back counterpart are the whole host-call marshalling cost, so
/// they take the register file in one call rather than per register.
#[cfg(feature = "wasm")]
fn read_guest_regs<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    regs: &mut [u32; abi::REG_COUNT],
    vfp: &mut [u32; VFP_ARG_COUNT],
) {
    let g = caller.data().globals.as_ref().expect("globals resolved at instantiation");
    // `Global` is a Copy handle; copy them out so the store can be borrowed mutably.
    let (rg, vg) = (g.regs, g.vfp);
    for (i, r) in regs.iter_mut().enumerate() {
        *r = rg[i].get(&mut *caller).i32().expect("register global is i32") as u32;
    }
    for (i, s) in vfp.iter_mut().enumerate() {
        *s = vg[i].get(&mut *caller).i32().expect("vfp global is i32") as u32;
    }
}

/// Marshal the register file back INTO the wasm globals after a host call.
///
/// Any register a handler CHANGED is written, not just the ABI's return registers: a
/// handler may rewrite the whole file (a context switch does). But a register it left
/// alone is written back to the identical value it was read from, so comparing against
/// `before` and skipping those is exactly equivalent and much cheaper - a compare is a
/// couple of instructions where a `Global::set` is a store lookup, a type check and a
/// `Val` round trip. The typical call returns in r0 and touches nothing else, so this
/// turns 32 global writes into one.
#[cfg(feature = "wasm")]
fn write_guest_regs<H: ImportDispatch + Send + 'static>(
    caller: &mut Caller<'_, ThreadData<H>>,
    before: &([u32; abi::REG_COUNT], [u32; VFP_ARG_COUNT]),
    regs: &[u32; abi::REG_COUNT],
    vfp: &[u32; VFP_ARG_COUNT],
) {
    let g = caller.data().globals.as_ref().expect("globals resolved at instantiation");
    let (rg, vg) = (g.regs, g.vfp);
    for (i, &v) in regs.iter().enumerate() {
        if v != before.0[i] {
            rg[i].set(&mut *caller, Val::I32(v as i32)).expect("register global is mutable i32");
        }
    }
    for (i, &v) in vfp.iter().enumerate() {
        if v != before.1[i] {
            vg[i].set(&mut *caller, Val::I32(v as i32)).expect("vfp global is mutable i32");
        }
    }
}

#[cfg(feature = "wasm")]
fn get_reg<T>(caller: &mut Caller<'_, T>, i: usize) -> u32 {
    caller
        .get_export(&abi::reg_export(i))
        .and_then(|e| e.into_global())
        .expect("module exports registers")
        .get(&mut *caller)
        .i32()
        .expect("register global is i32") as u32
}

/// Read condition flag `f` (0 or 1) from its wasm global. Absent global (a title that
/// never uses the flag) reads as 0.
#[cfg(feature = "wasm")]
fn get_flag<T>(caller: &mut Caller<'_, T>, f: abi::Flag) -> u32 {
    caller
        .get_export(abi::flag_export(f))
        .and_then(|e| e.into_global())
        .map(|g| g.get(&mut *caller).i32().unwrap_or(0) as u32)
        .unwrap_or(0)
}

#[cfg(feature = "wasm")]
fn set_reg_caller<T>(caller: &mut Caller<'_, T>, i: usize, v: u32) {
    caller
        .get_export(&abi::reg_export(i))
        .and_then(|e| e.into_global())
        .expect("module exports registers")
        .set(&mut *caller, Val::I32(v as i32))
        .expect("register global is mutable i32");
}

#[cfg(feature = "wasm")]
fn set_reg_store<T>(store: &mut Store<T>, instance: &Instance, i: usize, v: u32) {
    instance
        .get_global(&mut *store, &abi::reg_export(i))
        .expect("module exports registers")
        .set(&mut *store, Val::I32(v as i32))
        .expect("register global is mutable i32");
}

/// Seed the per-thread pointer global (`tp`, ARM `TPIDRURO`) for this thread's
/// instance. A title with no TLS leaves the export absent and every read of the
/// thread pointer is dead code, so a missing global is not an error.
#[cfg(feature = "wasm")]
fn set_tp_store<T>(store: &mut Store<T>, instance: &Instance, tp: u32) {
    if let Some(g) = instance.get_global(&mut *store, abi::TP_EXPORT) {
        let _ = g.set(&mut *store, Val::I32(tp as i32));
    }
}

/// Copy `len` bytes within the shared guest memory (`src_off` -> `dst_off`, both
/// linear offsets). Used to lay a TLS template's initialized data into a thread's
/// private block. Called only when no fiber is running (thread instantiation), so
/// there is no concurrent guest access.
#[cfg(feature = "wasm")]
fn copy_shared(mem: &SharedMemory, src_off: usize, dst_off: usize, len: usize) {
    let data = mem.data();
    for i in 0..len {
        // SAFETY: as write_shared - no fiber runs during instantiation. The TLS
        // block is freshly allocated above the image, so it never overlaps the source.
        unsafe {
            *data[dst_off + i].get() = *data[src_off + i].get();
        }
    }
}

#[cfg(feature = "wasm")]
fn get_reg_store<T>(store: &mut Store<T>, instance: &Instance, i: usize) -> u32 {
    instance
        .get_global(&mut *store, &abi::reg_export(i))
        .expect("module exports registers")
        .get(&mut *store)
        .i32()
        .expect("register global is i32") as u32
}

/// The scheduler wants `Reentry` (shared with the synchronous re-entry path) as
/// its spawn descriptor; re-export the type so hosts naming it need only this crate.
pub use vitaslop_runtime::Reentry as ThreadSpawn;

/// Time the guest's host calls spent WAITING for the host lock on a parallel run - summed over
/// every worker, with the call count. Busy time in the SMP report includes this wait: a guest
/// thread blocked on the window thread (or another worker) holding the host looks busy there.
pub struct LockWait {
    calls: std::sync::atomic::AtomicU64,
    wait_ns: std::sync::atomic::AtomicU64,
}

impl LockWait {
    #[cfg(feature = "wasm")]
    fn note(&self, since: std::time::Instant) {
        use std::sync::atomic::Ordering::Relaxed;
        self.calls.fetch_add(1, Relaxed);
        self.wait_ns.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
    }

    /// `(calls, seconds waited)` since the run began.
    pub fn read(&self) -> (u64, f64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.calls.load(Relaxed), self.wait_ns.load(Relaxed) as f64 / 1e9)
    }
}

/// See [`LockWait`].
pub static HOST_CALL_WAIT: LockWait =
    LockWait { calls: std::sync::atomic::AtomicU64::new(0), wait_ns: std::sync::atomic::AtomicU64::new(0) };

#[cfg(test)]
mod tests {
    use super::*;
    // The stub types the Dynarmic dedup test names; without the Wasm
    // engine they come from the dev-dependency instead of `super`.
    #[cfg(not(feature = "wasm"))]
    use vitaslop_transpiler as transpiler;
    #[cfg(feature = "wasm")]
    use transpiler::DecodeGapReason;

    #[test]
    fn dynarmic_selection_and_quantum() {
        assert!(dynarmic_selected(None, true));
        assert!(dynarmic_selected(Some("1"), true));
        assert!(!dynarmic_selected(Some("0"), true));
        assert!(!dynarmic_selected(Some(" off "), true));
        assert!(!dynarmic_selected(None, false));
        assert_eq!(dynarmic_quantum_ticks(5_000_000), 506_586);
        assert_eq!(dynarmic_quantum_ticks(1), 1);
        assert_eq!(dynarmic_quantum_ticks(u64::MAX), 1_868_972_458_664_845_382);
    }

    fn linked_for_dynarmic_test() -> vitaslop_runtime::link::LinkedProgram {
        let base = 0x8100_0000;
        let mut image = Vec::new();
        for half in [0x2407u16, 0x4770, 0x4620, 0x4770] {
            image.extend_from_slice(&half.to_le_bytes());
        }
        vitaslop_runtime::link::LinkedProgram {
            base,
            image,
            mem_bytes: 2 * 1024 * 1024,
            entries: vec![base, base + 4],
            arm_entries: Vec::new(),
            externs: Vec::new(),
            redirects: Vec::new(),
            imports: Vec::new(),
            inline_imports: Vec::new(),
            noreturn_imports: Vec::new(),
            module_inits: vec![base, base + 4],
            main_entry: base + 4,
            process_param: 0,
            tls_template: (0, 0, 0),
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
            transpiler::Extern { addr: 0x1000, import: 0 },
            transpiler::Extern { addr: 0x1000, import: 1 },
        ];
        linked.redirects = vec![
            transpiler::Redirect { addr: 0x2000, target: 0x3000, thumb: true },
            transpiler::Redirect { addr: 0x2000, target: 0x3000, thumb: true },
        ];
        let (externs, redirects) = dynarmic_stubs(&linked).unwrap();
        assert_eq!(externs, [(0x1000, 0)]);
        assert_eq!(redirects, [(0x2000, 0x3000, true)]);
        linked.externs.push(transpiler::Extern { addr: 0x1000, import: 2 });
        assert!(dynarmic_stubs(&linked).is_err());
        // Thumb bits normalize away, and a stub at redirect+4 is a
        // neighbour, not a veneer-literal collision.
        linked.externs = vec![transpiler::Extern { addr: 0x2005, import: 0 }];
        linked.redirects = vec![transpiler::Redirect { addr: 0x2001, target: 0x3001, thumb: false }];
        let (externs, redirects) = dynarmic_stubs(&linked).unwrap();
        assert_eq!(externs, [(0x2004, 0)]);
        assert_eq!(redirects, [(0x2000, 0x3000, true)]);
        // An odd extern on an even redirect's stub still conflicts.
        linked.externs = vec![transpiler::Extern { addr: 0x2001, import: 0 }];
        assert!(dynarmic_stubs(&linked).is_err());
    }

    #[cfg(feature = "dynarmic")]
    #[test]
    fn dynarmic_retail_sequence_runs_through_threaded_scheduler() {
        let linked = linked_for_dynarmic_test();
        let host = vitaslop_runtime::VitaEnv::new(
            Vec::new(),
            linked.base,
            linked.mem_bytes,
            Box::new(vitaslop_runtime::DeterministicWorld::default()),
        );
        let (mut sched, stubs) =
            ThreadedScheduler::from_linked_dynarmic(&linked, host, DEFAULT_QUANTUM_FUEL)
                .unwrap_or_else(|(_, why)| panic!("Dynarmic construction: {why}"));
        assert!(sched.is_dynarmic());
        assert!(stubs.is_empty());
        assert_eq!(sched.guest_region(), (linked.base, linked.mem_bytes as usize));
        assert_eq!(sched.read_guest(linked.base, 2), [0x07, 0x24]);
        sched.write_guest(linked.base + 0x100, &[9, 8, 7]);
        let mut buf = [0u8; 3];
        assert!(sched.read_guest_into(linked.base + 0x100, &mut buf));
        assert_eq!(buf, [9, 8, 7]);
        assert!(matches!(sched.run(), RunReport::Finished(7)));
    }

    #[test]
    #[cfg(feature = "wasm")]
    fn compile_module_reports_the_precise_validation_error() {
        let engine = Engine::default();
        let empty = b"\0asm\x01\0\0\0".to_vec();
        assert!(compile_module(&engine, empty).is_ok());
        let invalid = b"\0asm\x01\0\0\0\xff".to_vec();
        match compile_module(&engine, invalid) {
            Err(RunError::Wasm(message)) => {
                assert!(message.starts_with("invalid module: "), "{message}")
            }
            Err(_) => panic!("unexpected error kind"),
            Ok(_) => panic!("invalid module compiled"),
        }
    }

    #[test]
    #[cfg(feature = "wasm")]
    fn serial_compile_starts_above_the_large_module_threshold() {
        assert!(!serial_compile(SERIAL_COMPILE_WASM_BYTES));
        assert!(serial_compile(SERIAL_COMPILE_WASM_BYTES + 1));
    }

    #[test]
    #[cfg(feature = "wasm")]
    fn serial_compiled_module_loads_under_the_parallel_engine() {
        let serial = retail_engine(false, false).expect("serial engine");
        let module = compile_module(&serial, b"\0asm\x01\0\0\0".to_vec())
            .expect("empty module compiles serially");
        let bytes = module.serialize().expect("module serializes");
        let parallel = retail_engine(false, true).expect("parallel engine");
        // SAFETY: `bytes` was just produced by `Module::serialize` in this test.
        let loaded = unsafe { Module::deserialize(&parallel, &bytes) };
        assert!(loaded.is_ok(), "serial-compiled cache entry must remain loadable");
    }

    #[test]
    #[cfg(feature = "wasm")]
    fn decode_gap_census_dedupes_by_reason_with_evidence() {
        let gap = |addr, raw, reason| transpiler::DecodeGap { addr, raw, reason };
        let gaps = vec![
            gap(0x1000, 0xaaaa, DecodeGapReason::Undecodable),
            gap(0x1004, 0xbbbb, DecodeGapReason::Unsupported("VMUL".to_string())),
            gap(0x1008, 0xcccc, DecodeGapReason::Undecodable),
            gap(0x100c, 0xdddd, DecodeGapReason::Unsupported("VMUL".to_string())),
            gap(0x1010, 0xeeee, DecodeGapReason::Unsupported("VMUL".to_string())),
            gap(0x1014, 0, DecodeGapReason::MissingTarget),
        ];
        let census = decode_gap_census(&gaps);
        assert_eq!(census.len(), 3);
        // Most frequent first; the example is the first gap of that reason,
        // carrying its address and raw word.
        assert_eq!(census[0].0, DecodeGapReason::Unsupported("VMUL".to_string()));
        assert_eq!((census[0].1, census[0].2.addr, census[0].2.raw), (3, 0x1004, 0xbbbb));
        assert_eq!(census[1].0, DecodeGapReason::Undecodable);
        assert_eq!((census[1].1, census[1].2.addr, census[1].2.raw), (2, 0x1000, 0xaaaa));
        assert_eq!(census[2].0, DecodeGapReason::MissingTarget);
        assert_eq!(census[2].1, 1);
    }

    #[cfg(feature = "wasm")]
    fn run_thumb(halfwords: &[u16]) -> Result<crate::Vm, crate::RunError> {
        let code: Vec<u8> = halfwords.iter().flat_map(|h| h.to_le_bytes()).collect();
        let abi = crate::HostAbi::default();
        let mut vm = crate::Vm::new(
            &code,
            0x10000,
            true,
            &[0x10000],
            &[],
            crate::DEFAULT_MEM_BYTES,
            &abi,
        )?;
        vm.call(0x10000)?;
        Ok(vm)
    }

    #[test]
    #[cfg(feature = "wasm")]
    fn a_breakpoint_traps_at_runtime_and_a_walk_off_returns() {
        // `bkpt #0; bx lr` must fault, not return.
        assert!(run_thumb(&[0xbe00, 0x4770]).is_err(), "bkpt traps");
        // `cmp r0, #0; it eq; bkpt #0; bx lr`: taken, so it traps.
        assert!(
            run_thumb(&[0x2800, 0xbf08, 0xbe00, 0x4770]).is_err(),
            "conditional bkpt traps when its condition holds"
        );
        // `cmp r0, #1; it eq; bkpt #0; bx lr`: not taken, so it returns.
        assert!(
            run_thumb(&[0x2801, 0xbf08, 0xbe00, 0x4770]).is_ok(),
            "conditional bkpt falls through when its condition fails"
        );
        // Walk-off: `mov r0, #1` and the image ends. Returns by default.
        let mut vm = run_thumb(&[0x2001]).expect("walk-off returns");
        assert_eq!(vm.get_reg(0), 1);
    }

    #[test]
    #[cfg(feature = "wasm")]
    fn vmul_vmla_vmls_i8_compute_wrapping_byte_products() {
        let a: [u8; 16] = [0, 1, 2, 127, 128, 255, 16, 32, 3, 5, 7, 11, 13, 17, 19, 23];
        let b: [u8; 16] =
            [255, 255, 128, 2, 2, 255, 16, 8, 17, 19, 23, 29, 31, 37, 41, 43];
        let product: Vec<u8> =
            a.iter().zip(&b).map(|(x, y)| x.wrapping_mul(*y)).collect();
        let seed = |vm: &mut crate::Vm| {
            for (i, bytes) in a.chunks(4).chain(b.chunks(4)).enumerate() {
                vm.set_s(i as u8, f32::from_bits(u32::from_le_bytes(bytes.try_into().unwrap())));
            }
        };
        let q2 = |vm: &mut crate::Vm| -> Vec<u8> {
            (8..12).flat_map(|n| vm.get_s_bits(n).to_le_bytes()).collect()
        };
        // vmul.i8 q2, q0, q1; bx lr
        let code: Vec<u8> =
            [0xef00u16, 0x4952, 0x4770].iter().flat_map(|h| h.to_le_bytes()).collect();
        let abi = crate::HostAbi::default();
        let mut vm =
            crate::Vm::new(&code, 0x10000, true, &[0x10000], &[], crate::DEFAULT_MEM_BYTES, &abi)
                .expect("build");
        seed(&mut vm);
        vm.call(0x10000).expect("vmul.i8 runs");
        assert_eq!(q2(&mut vm), product, "vmul.i8 q2");

        // vmul.i8 q2, q0, q1; vmla.i8 q2, q0, q1; bx lr  (twice the product)
        let code: Vec<u8> = [0xef00u16, 0x4952, 0xef00, 0x4942, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let mut vm =
            crate::Vm::new(&code, 0x10000, true, &[0x10000], &[], crate::DEFAULT_MEM_BYTES, &abi)
                .expect("build");
        seed(&mut vm);
        vm.call(0x10000).expect("vmla.i8 runs");
        let twice: Vec<u8> = product.iter().map(|x| x.wrapping_add(*x)).collect();
        assert_eq!(q2(&mut vm), twice, "vmla.i8 q2 accumulates");

        // vmul.i8 q2, q0, q1; vmls.i8 q2, q0, q1; bx lr  (back to zero)
        let code: Vec<u8> = [0xef00u16, 0x4952, 0xff00, 0x4942, 0x4770]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let mut vm =
            crate::Vm::new(&code, 0x10000, true, &[0x10000], &[], crate::DEFAULT_MEM_BYTES, &abi)
                .expect("build");
        seed(&mut vm);
        vm.call(0x10000).expect("vmls.i8 runs");
        assert_eq!(q2(&mut vm), vec![0u8; 16], "vmls.i8 q2 subtracts");

        // D form: vmul.i8 d0, d1, d2; bx lr. d1/d2 are q0's halves.
        let code: Vec<u8> =
            [0xef01u16, 0x0912, 0x4770].iter().flat_map(|h| h.to_le_bytes()).collect();
        let mut vm =
            crate::Vm::new(&code, 0x10000, true, &[0x10000], &[], crate::DEFAULT_MEM_BYTES, &abi)
                .expect("build");
        seed(&mut vm);
        vm.call(0x10000).expect("vmul.i8 d-form runs");
        let d0: Vec<u8> =
            (0..2).flat_map(|n| vm.get_s_bits(n).to_le_bytes()).collect();
        let want: Vec<u8> =
            a[8..].iter().zip(&b[..8]).map(|(x, y)| x.wrapping_mul(*y)).collect();
        assert_eq!(d0, want, "vmul.i8 d0 = d1 * d2 lanewise");
    }
}
