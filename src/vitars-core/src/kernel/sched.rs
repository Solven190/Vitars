//! The engine-agnostic preemptive scheduler policy: many guest threads sharing one
//! guest address space, run one-at-a-time and switched at their blocking points.
//!
//! This is the *policy* half of the preemptive model - the part that is identical
//! whatever runs the guest code underneath. The native host drives this loop through
//! two small traits:
//!
//! - [`GuestThread`] is one suspendable guest thread. [`resume`](GuestThread::resume)
//!   runs it (servicing however many non-blocking host calls it makes) until it hits
//!   a switch point - a block, a frame flip, or a preemption slice - or finishes.
//! - [`GuestEngine`] stands up a new thread ([`spawn`](GuestEngine::spawn)) and
//!   writes shared guest memory ([`write_mem`](GuestEngine::write_mem)).
//!
//! The scheduling discipline - strict priority with round-robin within a level,
//! deadlock detection with a virtual-clock jump for timed waits, and frame counting
//! at each display flip - lives here and is shared verbatim. See the native host for
//! the [`GuestEngine`] implementation. (The retired browser host drove the
//! same policy from an async loop; comments naming it describe that history,
//! and the traits stay because the native host is built on them.)
//!
//! # Why cooperative and single-guest-at-a-time by default
//! On the baton only one guest thread runs at any instant; a thread yields control
//! only at a host call (a blocking primitive, or a preemption slice), and scheduling
//! stays deterministic - the same inputs drive the same interleaving. Scripted runs,
//! capsules and tests depend on that order, so the baton is the default everywhere.
//!
//! [`Scheduler::run_frames_parallel`] is the opt-in widening: up to `cores` threads
//! resumed at once on worker threads, with every scheduling decision still made
//! serially by the coordinator here. It relies on the substrate the engine now
//! guarantees - shared guest memory safe under concurrent access, atomic sync and
//! fast-import forms, a shared exclusive monitor, invalidation that may race a run -
//! and on host calls serializing on the host lock. What it gives up is determinism,
//! which is why nothing selects it without the SMP gate.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::census::{self, CensusRow, CensusWindow};
use crate::fault::{FaultKind, FaultLog, TrapSlot};
use crate::host_calls::{ImportDispatch, Reentry};

/// Backstop on scheduler rounds in [`Scheduler::run`], so a runaway or live-locking
/// guest cannot spin forever. A round is one thread resume.
pub const MAX_ROUNDS: u64 = 100_000_000;

/// Why a thread's [`resume`](GuestThread::resume) returned without the thread
/// finishing: the switch point it suspended at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stop {
    /// A preemption slice: no host call blocked, the thread is still runnable and
    /// simply used up its quantum. Also how a voluntary yield that is NOT a frame
    /// boundary arrives (`SvcOutcome::Reschedule`) - both mean "still runnable, let
    /// someone else go", and both earn the spin cooldown.
    Quantum,
    /// The thread hit a blocking primitive and must be parked until woken.
    Blocked,
    /// The thread ended one DISPLAY FRAME (it queued a finished frame for scanout).
    /// The only stop that advances the frame count; see [`crate::SvcOutcome::Flip`]
    /// for why nothing else may.
    Flip,
}

/// How a thread's guest execution finished.
pub enum FiberEnd {
    /// The guest entry returned normally; the value is its r0 (the thread's exit
    /// code).
    Returned(u32),
    /// The thread called `sceKernelExitThread` (or equivalent): it ends, but the
    /// process continues. The value is its r0.
    ThreadExit(u32),
    /// The thread called `sceKernelExitProcess`: the whole run stops. The value is
    /// the process exit code (r0).
    ProcessHalt(u32),
    /// The guest trapped for a reason that was not a clean halt/exit.
    Error(String),
}

/// The result of one [`resume`](GuestThread::resume): the thread suspended at a
/// switch point, or it finished.
pub enum ThreadStep {
    Suspended(Stop),
    Finished(FiberEnd),
}

/// A scheduled thread's lifecycle state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ThreadState {
    /// On the run queue; the scheduler may resume it.
    Runnable,
    /// Resumed on a parallel worker right now; its engine thread is
    /// out of the slot until the step comes back. Only the parallel
    /// loop produces it - the baton leaves a resumed thread
    /// [`ThreadState::Runnable`] - and everywhere a count asks "could
    /// this thread be running on hardware" it counts beside Runnable.
    Running,
    /// Parked at a blocking primitive; not resumed until a wake makes it runnable.
    Blocked,
    /// Done. The value is its exit code.
    Finished(u32),
}

/// The verdict of a [`Scheduler::run`] / [`Scheduler::run_frames`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunReport {
    /// Every thread finished cleanly (or the process exited). The value is the
    /// process exit code (the halting thread's r0, or the main thread's).
    Finished(u32),
    /// No thread is runnable but some remain blocked: a deadlock (e.g. a wait with
    /// no possible signaller). The value lists the still-blocked thread ids.
    Deadlock(Vec<i32>),
    /// A thread trapped. The run cannot continue.
    Error(String),
    /// The round budget was exhausted (a live-lock backstop).
    RoundLimit,
    /// The requested number of frame boundaries was reached; the run was stopped
    /// deliberately (used to bound a title whose render loop never returns). The
    /// value is the number of frames observed.
    FramesReached(u64),
}

/// A handle that asks a thread mid-resume on another host thread to
/// stop at its next switch point, as if its quantum had ended. The
/// parallel loop calls it for every resume still in flight when the
/// run reaches a stop (a frame boundary, a halt, a trap, the round
/// budget, an interrupt), so collecting those resumes costs a switch
/// point, not the rest of a quantum - and a peer does not keep
/// mutating guest and host state after the process has halted.
/// Calling it when no resume is live must be harmless: the resume it
/// names may have finished a moment before the call, in which case
/// the next resume stops at once and is re-picked, losing one round
/// and nothing else.
pub type StopHandle = Arc<dyn Fn() + Send + Sync>;

/// Tells the parallel coordinator that a dispatch queued scheduler
/// work - a wake, a spawn, a termination, a stat write - while its
/// producer is still mid-resume, so the coordinator drains and
/// picks on an idle core instead of waiting for some resume to end
/// (up to a whole quantum with a runnable thread beside an idle
/// worker). Installed on the host only while the parallel loop is
/// live; the baton never sees one.
///
/// [`notify`](Self::notify) never blocks and never takes the host
/// lock: it swaps a dedupe flag and, only on the false-to-true
/// edge, sends on the coordinator's unbounded event channel. The
/// coordinator clears the flag BEFORE the drain the notification
/// asked for, and the drain takes the queues under the host lock,
/// so no wake is lost: work pushed before the clear is in that
/// drain's take (the push preceded the swap the clear followed),
/// and work pushed after the clear swaps the flag false-to-true
/// again and re-notifies.
#[derive(Clone)]
pub struct WorkNotifier {
    notify: Arc<dyn Fn() + Send + Sync>,
}

impl WorkNotifier {
    /// Queue one coordinator drain, unless one is already queued.
    pub fn notify(&self) {
        (self.notify)();
    }
}

/// The identity a scheduled thread must expose regardless of engine: its SceUID and
/// its priority. The scheduler needs only this to run the priority/round-robin
/// discipline; how the thread is actually resumed differs by engine (a sync
/// [`GuestThread::resume`] natively, an async loop in the browser), so that is kept
/// off this trait.
pub trait ThreadHandle {
    /// The thread's SceUID (its exit code becomes a joiner's result). The main thread
    /// is 0 by convention.
    fn thid(&self) -> i32;
    /// SceKernel priority (lower number = higher priority).
    fn priority(&self) -> i32;

    /// Drop everything the ENGINE holds for this thread, keeping only its identity.
    ///
    /// Called once the scheduler has recorded the thread as finished. Nothing resumes a
    /// finished thread - [`SchedCore::pick_next`] skips it - so the instance, its entry
    /// functions and its stack are dead weight from that moment on. Only `thid` and
    /// `priority` are still read, by the joins and the sync dumps.
    ///
    /// The default is a no-op, which is right for an engine whose per-thread state is
    /// cheap. It is NOT right for the browser, where a guest thread is a whole
    /// `WebAssembly.Instance` of the entire transpiled title: measured at about 7 MB
    /// each, so a title that spawns a few hundred short-lived threads over a few hundred
    /// frames grows the renderer by a gigabyte and is killed. The slot itself stays -
    /// indices are stable for the whole run and the exit code has to outlive the thread.
    fn release(&mut self) {}

    /// Drop everything the engine holds for a thread that is PARKED mid-call and will never
    /// be resumed - the runtime ended it ([`crate::host_calls::ImportDispatch::take_terminations`]).
    ///
    /// Distinct from [`Self::release`] because a finished thread's stack has already
    /// unwound, and a terminated one's has not: an engine whose release would pool or reset
    /// state the parked stack still references must first dispose of that stack. The default
    /// is a plain release, which is right for an engine that frees a parked stack by dropping
    /// it.
    fn terminate(&mut self) {
        self.release();
    }

    /// Drop everything the ENGINE holds for a thread whose
    /// resume PANICKED, without pooling or resetting any of it
    /// for reuse: the panic may have left the backend mid-run
    /// in a state no reset contract covers, and handing it to
    /// the next thread would run that thread on a corrupt
    /// engine. The default is a plain terminate, right for an
    /// engine whose release pools nothing.
    fn discard(&mut self) {
        self.terminate();
    }

    /// Total engine FUEL this thread has burned since it started, or `None` from an
    /// engine with no fuel accounting.
    ///
    /// Fuel is the only measure of guest work that is exactly proportional to executed
    /// wasm and identical on both engines, which is what makes it the thing to charge the
    /// game clock for. Host wall time would be neither - it varies with the machine, so it
    /// would break determinism.
    ///
    /// It must be CUMULATIVE rather than per-resume: the scheduler differences it, and a
    /// per-resume figure would have to be reset by whoever read it, which is exactly the
    /// bookkeeping that goes wrong when a resume ends on a path nobody remembered.
    fn fuel_used(&mut self) -> Option<u64> {
        None
    }

    /// Total GUEST ARM INSTRUCTIONS this thread has retired since it started, from the
    /// emitted per-block counter (`abi::ARM_COUNT_GLOBAL`), or `None` from an engine that
    /// does not carry one.
    ///
    /// # Why the clock is billed in this and not in fuel
    /// Fuel counts executed WASM OPERATORS. That is the right unit for PREEMPTION - it
    /// bounds real work on both engines - and the wrong unit for the emulated CPU clock,
    /// because the number of operators a guest instruction becomes is a property of THIS
    /// TRANSPILER's codegen. Billing the clock in operators means every codegen improvement
    /// silently speeds the emulated console up: three changes in one session cut executed
    /// operators 28% for identical guest work, which would have made the emulated Vita
    /// 1.39x faster with nothing in a run to notice it by, and it took a hand-tuned
    /// compensation constant to undo. Guest instructions do not move when the codegen does.
    ///
    /// Cumulative, for the same reason [`Self::fuel_used`] is: the scheduler differences it.
    fn arm_retired(&mut self) -> Option<u64> {
        None
    }

    /// Trap detail the engine recorded for this thread's last resume, if it ended
    /// in a genuine trap. Takes it: a second ask returns nothing. The default is
    /// nothing - an engine with no trap site (or a fatal pass-through, which never
    /// sets the slot) has no detail to hand over.
    fn take_trap_slot(&mut self) -> Option<TrapSlot> {
        None
    }

    /// The [`StopHandle`] for this thread, taken before a parallel
    /// resume moves the thread to a worker. `None` from an engine
    /// that cannot interrupt a resume: collecting it then waits out
    /// its quantum, as the loop always did.
    fn stop_handle(&self) -> Option<StopHandle> {
        None
    }
}

/// A guest thread the scheduler can resume *synchronously* to its next switch point.
/// The native host wraps a Dynarmic thread it can drive to the next switch point
/// in one call. (The retired browser host could not implement this - JSPI
/// resumption is asynchronous - so it drove [`SchedCore`] from its own async
/// loop instead.)
pub trait GuestThread: ThreadHandle {
    /// Run the thread until it suspends at a switch point or finishes. Any number of
    /// non-blocking host calls may be serviced within one resume; it returns only at
    /// a block, a frame flip, a preemption slice, or the thread's end.
    fn resume(&mut self) -> ThreadStep;
}

/// Stands up guest threads and reaches shared guest memory for the scheduler. The
/// one object that must cross the per-thread boundary (each thread having its own
/// register file) is the shared memory, which the engine owns.
pub trait GuestEngine {
    /// The concrete thread type this engine produces. It must expose its identity
    /// ([`ThreadHandle`]); a synchronous engine additionally implements
    /// [`GuestThread`] so it can be driven by [`Scheduler`].
    type Thread: ThreadHandle;
    /// Instantiate a new guest thread for `reentry` (entry address, args, own stack,
    /// thid, priority), ready to resume from its entry. `Err` if the entry was not
    /// translated (the caller records the thread as immediately finished so a join
    /// does not hang).
    #[allow(clippy::result_unit_err)] // the failure has no detail worth carrying: it either spawned or it did not
    fn spawn(&mut self, reentry: &Reentry) -> Result<Self::Thread, ()>;
    /// Write `bytes` into shared guest memory at guest address `addr`. Out-of-range
    /// writes are dropped. Used to deliver exit codes owed to a woken joiner's `stat`
    /// out-parameter while no thread is live.
    fn write_mem(&mut self, addr: u32, bytes: &[u8]);

    /// Fill `out` from shared guest memory at guest address `addr`. False if the range is
    /// not mapped.
    ///
    /// The symmetric partner of [`write_mem`](Self::write_mem), and what lets a session
    /// watch be sampled by the SHARED reader on either engine. It returns a bool
    /// rather than zero-filling because "this address is not mapped" and "this address
    /// holds zero" are different findings and only one of them means the watch is wrong.
    fn read_mem(&self, addr: u32, out: &mut [u8]) -> bool;

    /// SeqCst load of the word at `addr` (zero unmapped): the
    /// deferred settle's waiter/count/owner reads, which a
    /// parallel fast form may be writing beside. The default
    /// plain read is exact only for a single-baton engine,
    /// where no guest code runs between resumes; an engine
    /// whose guest code can run in parallel MUST override
    /// this and its two partners with real atomic forms, or
    /// the deferred handoff races the fast forms it settles
    /// behind.
    fn word_seqcst(&self, addr: u32) -> u32 {
        let mut b = [0u8; 4];
        if self.read_mem(addr, &mut b) {
            u32::from_le_bytes(b)
        } else {
            0
        }
    }

    /// SeqCst store of `value` at `addr` (dropped unmapped):
    /// the deferred settle's waiter publication and the
    /// count/owner stores paired with it. See
    /// [`word_seqcst`](Self::word_seqcst).
    fn set_word_seqcst(&mut self, addr: u32, value: u32) {
        self.write_mem(addr, &value.to_le_bytes());
    }

    /// Store `new` at `addr` if it reads `expect`; return
    /// what it read (zero unmapped, storing nothing). The
    /// deferred settle's count claim. See
    /// [`word_seqcst`](Self::word_seqcst).
    fn cas_word(&mut self, addr: u32, expect: u32, new: u32) -> u32 {
        let cur = self.word_seqcst(addr);
        if cur == expect {
            self.set_word_seqcst(addr, new);
        }
        cur
    }

    /// Called once per display frame boundary, with the new frame count. The default
    /// ignores it; an engine that supports frame-armed diagnostics
    /// (`VITARS_ARM_AT_FRAME`) uses it to arm them at the requested frame, which is
    /// what lets a first-hit trap fire deep inside a run instead of during boot.
    fn on_frame(&mut self, _frames: u64) {}

    /// Guest address of the HOST MIRROR block, when the engine reserved one for the
    /// mirrored values. `None` when it reserved no block.
    ///
    /// An engine that reserves a mirror block MUST report it here. Failing to is not a
    /// lost optimisation, it is a consumer reading a word nobody ever writes - so
    /// [`SchedCore::new`] checks that the block is actually being filled and refuses to
    /// start otherwise.
    fn mirror_base(&self) -> Option<u32> {
        None
    }
}

/// Guest WORDS through an engine, for the scheduler's own use between resumes.
///
/// [`crate::host_calls::GuestCtx`] is the ordinary way to touch guest memory, but it exists only
/// while a host call is in flight. The scheduler sometimes has to settle guest-resident
/// state with no call in flight at all - see [`crate::host_calls::ImportDispatch::resolve_deferred`]
/// - and the engine's byte read/write is all that is available there.
///
/// An unmapped address reads zero and swallows its write, which matches what a host call
/// would do with the same address. The SeqCst and CAS forms
/// forward to the engine's own, never the plain defaults:
/// the deferred settle publishes waiters and claims counts
/// beside parallel fast forms, and a plain read-check-write
/// there would clobber a barging holder exactly as the
/// fast restore once did.
struct EngineWords<'a, E: GuestEngine>(&'a mut E);

impl<E: GuestEngine> crate::host_calls::GuestWords for EngineWords<'_, E> {
    fn word(&self, addr: u32) -> u32 {
        let mut b = [0u8; 4];
        if self.0.read_mem(addr, &mut b) {
            u32::from_le_bytes(b)
        } else {
            0
        }
    }
    fn set_word(&mut self, addr: u32, value: u32) {
        self.0.write_mem(addr, &value.to_le_bytes());
    }
    fn word_seqcst(&self, addr: u32) -> u32 {
        self.0.word_seqcst(addr)
    }
    fn set_word_seqcst(&mut self, addr: u32, value: u32) {
        self.0.set_word_seqcst(addr, value);
    }
    fn cas_word(&mut self, addr: u32, expect: u32, new: u32) -> u32 {
        self.0.cas_word(addr, expect, new)
    }
}

/// One entry in the live thread table: the engine's thread plus the policy's state.
struct Slot<T> {
    /// The engine thread, `None` only while a parallel worker holds
    /// it mid-resume. Identity lives in the two fields below so the
    /// coordinator never needs the thread itself to pick, wake,
    /// terminate or report on the slot while it runs.
    thread: Option<T>,
    thid: i32,
    priority: i32,
    /// CPU affinity mask as the host last reported it (0 =
    /// every core), refreshed at the pick beside the priority.
    affinity: i32,
    /// The core this slot was last picked on.
    cpu: usize,
    /// Its last resume panicked: the backend is discarded,
    /// never released for reuse.
    panicked: bool,
    state: ThreadState,
    /// Anti-starvation cooldown. Set when this thread was preempted by exhausting a
    /// full quantum WITHOUT ever blocking - i.e. it is CPU-bound (a busy spin), not
    /// cooperatively yielding. A cooled thread steps aside so every other runnable
    /// thread gets a turn before it runs again (see [`SchedCore::pick_next`]). This
    /// models real multicore hardware, where a lower-priority worker on another core
    /// keeps making progress while a higher-priority thread spins - without it, a
    /// spin-wait on a lower-priority worker's result deadlocks the single baton.
    /// Only [`Stop::Quantum`] sets it, so purely cooperative threads (which yield via
    /// a host call long before a full quantum) are never cooled and their interleave
    /// is unchanged.
    cooled: bool,
    /// How many times this thread has been picked to run, and of those how many ended
    /// by burning a WHOLE quantum rather than blocking or flipping. Together they are
    /// this thread's share of the single baton - see [`SchedCore::cpu_share_report`].
    picks: u64,
    quanta: u64,
    /// Clock divisor sampled at the pick that resumed this thread
    /// in parallel mode (0 = none sampled, so the fold counts for
    /// itself - always the case on the baton). Sampled at the
    /// pick, not the fold: work retired beside peers that have
    /// since blocked was still retired beside them, and dividing
    /// it by whoever remains at the fold overcharges it up to the
    /// core count. The baton samples nothing: its fold count is
    /// the arithmetic it always charged, a peer woken mid-resume
    /// included.
    charge_divisor: usize,
    /// Cumulative [`GuestThread::fuel_used`] as of this thread's last suspend, so the
    /// next one can be charged for the DIFFERENCE - the work this resume actually did.
    fuel_seen: u64,
    /// Cumulative [`ThreadHandle::arm_retired`] as of this thread's last suspend. The
    /// GAME CLOCK is charged for the difference; `fuel_seen` above now only feeds the fuel
    /// report and the preemption accounting.
    arm_seen: u64,
    /// GUEST INSTRUCTIONS this thread retired, summed over its whole life - its share of the
    /// emulated CPU, which `cpu_share_report` ranks by. `picks` says how often a thread ran;
    /// this says how much it did, and a thread busy-polling a flag is exactly the one whose
    /// two answers disagree.
    retired_total: u64,
    /// The census window's share of the above: retired, picks and stop
    /// split since the last `census_take`, reset by it. Lifetime
    /// counters say who ever ran; these say who ran lately.
    retired_window: u64,
    picks_window: u64,
    stops_window: [u64; 4],
}

/// One gathered host-mirror snapshot: the contiguous slots
/// in `buf` (gaps named by `seen`), any past the cap in
/// `overflow`, and how many slots the host wrote.
struct MirrorGather {
    buf: [u8; 64 * 4],
    seen: [bool; 64],
    top: usize,
    overflow: Vec<(u32, u32)>,
    written: usize,
}

/// Whether affinity `mask` lets a thread run on `core`. The
/// kernel names user cores in bits 16..18; a mask with none of
/// those bits is read as its low bits naming the cores (the
/// reading `main_thread_request` already applies), and a mask
/// naming no core at all is every core. A core past the user
/// set (a knob asking for more workers than the console has
/// user cores) is unpinned rather than unreachable.
fn affinity_allows(mask: i32, core: usize) -> bool {
    if core >= 3 {
        return true;
    }
    let mut m = mask as u32;
    if m & 0x0007_0000 == 0 {
        m = (m & 0x7) << 16;
    }
    m == 0 || m & (1 << (16 + core)) != 0
}

impl<T: ThreadHandle> Slot<T> {
    fn new(thread: T, state: ThreadState) -> Slot<T> {
        Slot {
            thid: thread.thid(),
            priority: thread.priority(),
            affinity: 0,
            cpu: 0,
            panicked: false,
            thread: Some(thread),
            state,
            cooled: false,
            picks: 0,
            quanta: 0,
            charge_divisor: 0,
            fuel_seen: 0,
            arm_seen: 0,
            retired_total: 0,
            retired_window: 0,
            picks_window: 0,
            stops_window: [0; 4],
        }
    }

    /// The engine thread. Coordinator paths that read fuel, trap
    /// detail or release state call this only with the thread back
    /// in its slot (never mid-resume), so absence is a scheduler bug,
    /// not a guest state.
    fn thread_mut(&mut self) -> &mut T {
        self.thread.as_mut().expect("thread in slot")
    }
}

/// What to do when no thread is runnable (see [`SchedCore::handle_idle`]).
pub enum IdleStep {
    /// The run is over; report the verdict.
    Done(RunReport),
    /// A timed wait was advanced (virtual clock jumped, expiries woken); the loop
    /// should pick again.
    Continue,
}

/// The engine-agnostic scheduler *core*: the live thread table, the shared host, and
/// every scheduling decision that does not depend on HOW a thread is resumed. Both
/// the synchronous [`Scheduler`] (native) and the browser's asynchronous loop compose
/// it - each owns only the tiny resume step, and defers priority, frame counting,
/// spawn/wake draining, deadlock/timed-wait, and the verdict to these methods.
/// The display frame the run has reached, stamped by [`SchedCore`] at every flip.
///
/// It exists BESIDE the scheduler's own `frames` field because the readers are diagnostics in
/// other crates - the browser's block tracer among them - that have no `&SchedCore` to ask and
/// run on the guest's own stack, under a host import, where nothing is borrowable.
static CURRENT_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stamp the engine-agnostic frame counter - for a scheduler that is not [`SchedCore`] (the
/// browser's parallel one), which reaches the same frame boundary by its own path.
pub fn set_current_frame(frame: u64) {
    CURRENT_FRAME.store(frame, std::sync::atomic::Ordering::Relaxed);
}

/// The display frame the run has reached (0 before the first flip), for a diagnostic with no
/// scheduler in hand. See [`CURRENT_FRAME`].
pub fn current_frame() -> u64 {
    CURRENT_FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

pub struct SchedCore<E: GuestEngine, H: ImportDispatch> {
    engine: E,
    host: Arc<Mutex<H>>,
    threads: Vec<Slot<E::Thread>>,
    /// Wakes that arrived for a thread which was not blocked YET.
    ///
    /// # The lost wakeup this exists to stop
    /// A wake is applied by matching a thread id against the threads currently in
    /// [`ThreadState::Blocked`]. A wake for a thread in any other state used to be dropped
    /// on the floor - and there is a real ordering in which that happens every time: a host
    /// call parks the caller (`pace_flip` registers a sleep waiter with a deadline that has
    /// ALREADY passed, because the guest is late), the expiry runs and pushes the wake while
    /// the thread is still RUNNABLE, the wake is discarded, and only then does the scheduler
    /// mark the thread blocked. Nothing is left to wake it.
    ///
    /// MEASURED: a retail headless run ends at frame 1 with eight "blocked" threads, and
    /// the eighth is its `Graphics::RenderThread`, parked on nothing - no semaphore, no
    /// lwcond, no sleep waiter. It was written up in the notes as a frame-clock trap and
    /// worked around with a knob for several sessions.
    ///
    /// So a wake with nobody to deliver it to is REMEMBERED, and the next block by that
    /// thread consumes the token instead of parking. That is the same contract a condition
    /// variable's wakeup token has, and for the same reason.
    wake_tokens: std::collections::HashSet<i32>,
    /// Terminations the host asked for while the thread was mid-resume
    /// on a parallel worker; applied by `fold_step` when the step
    /// returns. Empty on the baton, where a drain never meets a
    /// running thread.
    deferred_terminations: Vec<i32>,
    /// True only inside [`Scheduler::run_frames_parallel`]: picks are
    /// strict-priority (see `pick_next`), because the workers ARE the
    /// cores the baton's spin cooldown was modelling.
    parallel: bool,
    /// THE SLOTS THAT ARE NOT FINISHED, ASCENDING. Every scheduler pass iterates THIS,
    /// never `threads`.
    ///
    /// A finished thread keeps its slot for the whole run - the index is stable and the exit
    /// code outlives the thread ([[vitars-finished-threads-must-be-released]]) - so the
    /// table only ever grows. A title that spawns a short-lived worker per frame therefore
    /// arrives at a gameplay frame with THOUSANDS of dead slots, and a pick that scans
    /// `0..threads.len()` four times pays for every one of them.
    ///
    /// MEASURED on a retail racer's race, `bench --at 9700`: the table is **8,420 slots with
    /// 13 live**, and `scheduler: pick` cost **17.3 us per pick** - 5.2% of a frame, growing
    /// linearly with how long the title has been played. It is not a fixed overhead and it
    /// cannot be seen in a short run.
    ///
    /// Kept ASCENDING so the round-robin rotation over it visits the same slots in the same
    /// order the old `(cursor + k) % n` walk did: a finished slot is never runnable, so
    /// skipping it changes nothing about WHICH thread is picked. That equality is the whole
    /// safety argument - a scheduler that picks differently re-times every scripted run in the tree.
    live: Vec<usize>,
    /// Round-robin cursor: the index after the last thread resumed.
    cursor: usize,
    /// Frame boundaries (display flips) observed so far.
    frames: u64,
    /// How many threads were RUNNABLE at each quantum boundary, bucketed by count -
    /// `runnable_hist[n]` is the number of quanta at which `n` threads were ready.
    /// Index 0 is unused (the thread that just stopped is itself runnable).
    ///
    /// This is the measurement behind the core model: the clock divides a quantum's
    /// wall time by `min(runnable, GUEST_CORES)`, and whether that matters at all is
    /// entirely a question of this distribution. A run that is almost always at 1 has
    /// nothing to divide - which is a real answer, and not one to assume either way.
    /// See [`SchedCore::runnable_report`].
    runnable_hist: Vec<u64>,
    /// Fuel accounting totals - see [`SchedCore::fuel_report`].
    fuel_total: u64,
    fuel_samples: u64,
    fuel_max: u64,
    /// Total GUEST ARM INSTRUCTIONS retired, summed over every charged suspension - see
    /// [`SchedCore::arm_report`]. This is the numerator of the only ABSOLUTE throughput
    /// number the project has: retired instructions divided by wall time is our effective
    /// guest MIPS, which a relative operator-count A/B can never produce.
    arm_total: u64,
    /// Suspensions the clock was NOT charged for, split by why: the engine reported no fuel
    /// counter at all, or it reported that the resume did no work.
    ///
    /// A suspension that bills nothing is invisible in every total - it does not move the
    /// clock, and it does not even count as a SAMPLE - so a thread suspending thousands of
    /// times for nothing looks exactly like a quiet frame from the outside. It is not: each
    /// one is a full JSPI suspend and resume, and on the browser that is the most expensive
    /// thing a scheduler round can do.
    fuel_unreported: u64,
    fuel_idle: u64,
    /// Census window counters since the last `census_take`: charged
    /// suspensions by runnable count (1/2/3/4/5+), the work those
    /// suspensions retired by the same buckets, resume ends by stop
    /// bucket, parks by block-reason bucket. See `crate::census`.
    census_runnable: [u64; 5],
    census_runnable_retired: [u64; 5],
    census_stops: [u64; 4],
    census_blocks: [u64; census::BLOCK_REASONS.len()],
    /// Census-window pick refreshes paid and skipped by the
    /// generation gate (see [`ImportDispatch::thread_sched_generation`]).
    census_pick_refreshes: u64,
    census_pick_refresh_skips: u64,
    /// Census-window wake preemptions (see
    /// [`census::CensusWindow::preempts`]).
    census_preempts: u64,
    /// The host's priority/affinity generation, read lock-free
    /// at the pick; `None` for a host that does not promise
    /// the bump, whose picks refresh every time.
    sched_gen: Option<Arc<std::sync::atomic::AtomicU64>>,
    /// The generation the slots were last seeded/refreshed at.
    sched_gen_seen: u64,
    /// Trap/host faults recorded at thread end (see [`on_finished`](Self::on_finished)).
    /// Host-side faults (a guest abort) live on the host state instead - the scheduler
    /// cannot reach it, so the run-end summary merges both logs.
    faults: FaultLog,
}

impl<E: GuestEngine, H: ImportDispatch> SchedCore<E, H> {
    /// A core seeded with its `main` thread. `host` is shared with the engine (its
    /// clones ride into each thread), so pass the same `Arc` the engine was built with.
    pub fn new(engine: E, host: Arc<Mutex<H>>, main: E::Thread) -> Self {
        let mut core = SchedCore {
            wake_tokens: std::collections::HashSet::new(),
            deferred_terminations: Vec::new(),
            parallel: false,
            engine,
            host,
            threads: vec![Slot::new(main, ThreadState::Runnable)],
            live: vec![0],
            cursor: 0,
            frames: 0,
            runnable_hist: Vec::new(),
            fuel_total: 0,
            fuel_samples: 0,
            fuel_max: 0,
            arm_total: 0,
            fuel_unreported: 0,
            fuel_idle: 0,
            census_runnable: [0; 5],
            census_runnable_retired: [0; 5],
            census_stops: [0; 4],
            census_blocks: [0; census::BLOCK_REASONS.len()],
            census_pick_refreshes: 0,
            census_pick_refresh_skips: 0,
            census_preempts: 0,
            sched_gen: None,
            sched_gen_seen: 0,
            faults: FaultLog::new(),
        };
        // Seed the main slot from the host record and take the
        // generation handle, in one lock at construction: the
        // pick gate may then skip its first refresh exactly as
        // it skips later ones, because the slot already holds
        // what that refresh would read (the drain seeds every
        // spawned slot the same way).
        {
            let host_arc = core.host.clone();
            let host = host_arc.lock().unwrap_or_else(|e| e.into_inner());
            core.sched_gen = host.thread_sched_generation();
            if let Some(generation) = &core.sched_gen {
                core.sched_gen_seen = generation.load(Ordering::Acquire);
            }
            let (priority, affinity) = host.thread_sched(core.threads[0].thid);
            if let Some(priority) = priority {
                core.threads[0].priority = priority;
            }
            if let Some(affinity) = affinity {
                core.threads[0].affinity = affinity;
            }
        }
        // If this build inlined any host-mirror read, the host must actually be filling
        // the block. Check it once, here, while the failure is still one line from its
        // cause: an unfilled mirror means every inlined read returns a word that never
        // changes, and for the clock that is a vblank spin that can never be satisfied -
        // a livelock thousands of frames away with nothing pointing back here.
        if let Some(base) = core.engine.mirror_base() {
            // Where the block IS, told to the host once: everything behind the mirrored slots
            // is shared state the host reads and writes directly - today the kernel mutex
            // table - and it needs the address, not the slot writer.
            core.lock_host().set_mirror_base(base);
            // THE BLOCK EXISTING IS NOT EVIDENCE THAT A READ WAS INLINED, and a host
            // with no mirror writer is an ordinary build - a mock in a scheduler test -
            // not the defect this used to guard, so the assertion that every such build
            // fills a slot would be false.
            let _written = core.refresh_mirror();
        }
        core
    }

    /// Bring the host-mirror block in guest memory up to date, and report how many
    /// slots the host wrote. A no-op when this build reserved no block.
    ///
    /// Called before every resume: that is the whole contract that makes a mirror read
    /// equal to the host call it stands in for (see [`crate::vita::mirror`]).
    fn refresh_mirror(&mut self) -> usize {
        let Some(base) = self.engine.mirror_base() else {
            return 0;
        };
        let gather = {
            let mut host = self.lock_host();
            Self::gather_mirror(&mut host)
        };
        self.write_mirror(base, gather)
    }

    /// The mirror snapshot gathered under a host lock the
    /// caller already holds, so the pick's notes and the
    /// mirror share one acquisition instead of queueing twice
    /// behind a peer's host call. The write stays outside:
    /// guest memory is not the host lock's to hold.
    fn gather_mirror(host: &mut H) -> MirrorGather {
        // GATHER, THEN WRITE ONCE. This runs before EVERY resume, and a resume is the
        // scheduler's unit of work - MEASURED at 544-789 rounds a frame on one title.
        //
        // Writing the slots one at a time was one `write_mem` per slot, and on the browser
        // a `write_mem` is TWO JS calls (`subarray` to make a view, then `copy_from`) plus
        // a dirty stamp. Six slots by ~700 rounds is about 8,400 boundary crossings a frame
        // to move twenty-four bytes. The bytes were never the cost; the calls were - the
        // same thing that made `texture_bindings` 13.7% of a browser frame.
        //
        // The block is contiguous from slot 0 by construction (`vita::mirror::snapshot`
        // fills every slot), so the gathered bytes are one range. A host that ever writes a
        // SPARSE set falls back to per-slot writes rather than having the gaps clobbered
        // with zeros - that would be a silent wrong answer, and this is a cache the guest
        // reads as truth.
        const CAP_SLOTS: usize = 64;
        let mut gather = MirrorGather {
            buf: [0u8; CAP_SLOTS * 4],
            seen: [false; CAP_SLOTS],
            top: 0,
            overflow: Vec::new(),
            written: 0,
        };
        gather.written = host.refresh_mirror(&mut |slot, value| {
            let at = slot as usize;
            if at < CAP_SLOTS {
                gather.buf[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
                gather.seen[at] = true;
                gather.top = gather.top.max(at + 1);
            } else {
                // A block this big means the "only values that cannot change while guest
                // code runs" rule was abandoned; carry it correctly and let the size show.
                gather.overflow.push((slot, value));
            }
        });
        gather
    }

    /// Write a gathered mirror snapshot into guest memory.
    fn write_mirror(&mut self, base: u32, gather: MirrorGather) -> usize {
        if gather.seen[..gather.top].iter().all(|&seen| seen) {
            self.engine.write_mem(base, &gather.buf[..gather.top * 4]);
        } else {
            for (at, _) in gather.seen[..gather.top]
                .iter()
                .enumerate()
                .filter(|(_, seen)| **seen)
            {
                self.engine.write_mem(
                    base.wrapping_add(at as u32 * 4),
                    &gather.buf[at * 4..at * 4 + 4],
                );
            }
        }
        for (slot, value) in gather.overflow {
            self.engine
                .write_mem(base.wrapping_add(slot * 4), &value.to_le_bytes());
        }
        gather.written
    }

    /// Borrow the engine (e.g. to read guest memory or the shared host after a run).
    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// Who actually got the CPU: one line per thread, most-scheduled first, with its
    /// share of all resumes and how many of its turns ended by burning a WHOLE quantum
    /// (a thread that never blocks) rather than blocking or flipping.
    ///
    /// This exists because the console has SEVERAL CPU cores and this scheduler has ONE
    /// baton. On hardware a high-priority thread that busy-waits occupies one core while
    /// a low-priority background worker keeps running on another; here the busy-wait
    /// takes the whole machine, and a title whose loader runs at a low priority can be
    /// starved into taking tens of thousands of frames to do a few seconds of work. That
    /// failure looks exactly like "loading is slow" from the outside, and nothing else
    /// in the system distinguishes it from a title that is genuinely busy - so the share
    /// has to be measurable.
    ///
    /// `quanta/picks` is the tell: a thread whose turns nearly all end in `Quantum` is
    /// spinning, not working through host calls.
    pub fn cpu_share_report(&self) -> String {
        use std::fmt::Write;
        let total: u64 = self.threads.iter().map(|t| t.picks).sum();
        let retired: u64 = self.threads.iter().map(|t| t.retired_total).sum();
        let mut rows: Vec<(i32, i32, u64, u64, u64, ThreadState)> = self
            .threads
            .iter()
            .map(|t| {
                (
                    t.thid,
                    t.priority,
                    t.picks,
                    t.quanta,
                    t.retired_total,
                    t.state,
                )
            })
            .collect();
        // By WORK, not by resumes - see `Slot::retired_total`.
        rows.sort_by_key(|r| std::cmp::Reverse(r.4));
        let mut s = format!(
            "--- scheduler CPU share: {total} resumes, {retired} guest instructions over {} threads ---\n",
            rows.len()
        );
        for (thid, prio, picks, quanta, work, state) in rows {
            let pct = if total == 0 {
                0.0
            } else {
                picks as f64 * 100.0 / total as f64
            };
            let wpct = if retired == 0 {
                0.0
            } else {
                work as f64 * 100.0 / retired as f64
            };
            let _ = writeln!(
                s,
                "  thid={thid:#x} prio={prio:#x} work {wpct:6.2}%  resumes {pct:6.2}%  picks={picks} whole-quanta={quanta} {state:?}"
            );
        }
        s
    }

    /// How many threads were ready to run at each quantum boundary, as a distribution.
    ///
    /// The companion to [`cpu_share_report`](Self::cpu_share_report), and the thing that
    /// says whether the one-baton scheduler is misrepresenting a MULTI-CORE device or
    /// faithfully representing a single busy thread. `picks` and `resumes` cannot answer
    /// it: a title can resume eighteen threads a frame and still never have two ready at
    /// the same instant, and in that case there is no parallelism for the clock to
    /// divide by. The mean is the number the clock actually divides by, capped at the
    /// device's core count.
    pub fn runnable_report(&self, cores: usize) -> String {
        use std::fmt::Write;
        let total: u64 = self.runnable_hist.iter().sum();
        if total == 0 {
            return "--- runnable at a quantum: no quanta observed ---\n".to_string();
        }
        let weighted: u64 = self
            .runnable_hist
            .iter()
            .enumerate()
            .map(|(n, c)| n as u64 * c)
            .sum();
        let capped: u64 = self
            .runnable_hist
            .iter()
            .enumerate()
            .map(|(n, c)| (n.min(cores)) as u64 * c)
            .sum();
        let mut s = format!(
            "--- runnable threads at a quantum boundary: {total} quanta, mean {:.2}, \
             mean capped at {cores} cores {:.2} (the clock divisor) ---\n",
            weighted as f64 / total as f64,
            capped as f64 / total as f64,
        );
        for (n, count) in self.runnable_hist.iter().enumerate() {
            if *count == 0 {
                continue;
            }
            let _ = writeln!(
                s,
                "  {n:3} runnable: {count:10} quanta ({:5.2}%)",
                *count as f64 * 100.0 / total as f64
            );
        }
        s
    }

    /// The shared host handle (the browser loop locks it directly to dispatch).
    pub fn host(&self) -> &Arc<Mutex<H>> {
        &self.host
    }

    /// The host, recovering a poisoned lock: a resume that
    /// panicked inside a host call held this lock, and the
    /// coordinator folding its trap must not panic on the
    /// poison and strand every peer in flight. The state
    /// behind it may be mid-update, which is why the panic is
    /// the run's verdict - but collecting the run comes first.
    fn lock_host(&self) -> std::sync::MutexGuard<'_, H> {
        self.host.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Run `f` against the host WITH guest memory in hand, between resumes.
    ///
    /// The accessor for anything that has to reach guest-resident state from outside a host
    /// call - a lightweight mutex handed over, a diagnostic that signals a cond from the
    /// harness. Locking [`host`](Self::host) alone is not enough for those: the state they
    /// touch lives in the guest, and a host that writes it nowhere leaves a woken thread
    /// believing it holds a mutex the work area says is free.
    pub fn with_host_words<R>(
        &mut self,
        f: impl FnOnce(&mut H, &mut dyn crate::host_calls::GuestWords) -> R,
    ) -> R {
        let host = self.host.clone();
        let mut words = EngineWords(&mut self.engine);
        let mut host = host.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut host, &mut words)
    }

    /// Frame boundaries observed so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Scheduler-side faults (traps recorded at thread end). Host-side faults live
    /// on the host state; the run-end summary merges both logs.
    pub fn faults(&self) -> &FaultLog {
        &self.faults
    }

    /// `(live, finished)` guest threads: how many the title is still running, and how
    /// many have ended and are held only as a slot with an exit code.
    ///
    /// Reported per frame in the browser because "threads created" and "threads still
    /// alive" are different numbers, and a run whose process grows steadily is asking
    /// which of the two is climbing. A title that spawns and joins short-lived workers
    /// looks identical to one that leaks them if only the creation count is visible -
    /// which is exactly how a per-thread engine allocation went unattributed.
    pub fn thread_census(&self) -> (usize, usize) {
        (self.live.len(), self.threads.len() - self.live.len())
    }

    /// Take the retired census window since the last take and reset
    /// it: per-thread retired/picks/stop split for every slot that
    /// ran (finished ones included - a worker that lived and died
    /// inside the window still retired its share), the runnable
    /// distribution at charged suspensions, the stop split, and the
    /// block reasons. Lifetime counters are untouched.
    pub fn census_take(&mut self) -> CensusWindow {
        let mut rows = Vec::new();
        {
            let host = self.host.clone();
            let host = host.lock().unwrap_or_else(|e| e.into_inner());
            for slot in self.threads.iter_mut() {
                if slot.retired_window > 0 || slot.picks_window > 0 {
                    let (name, affinity) = host.thread_identity(slot.thid);
                    rows.push(CensusRow {
                        thid: slot.thid,
                        name,
                        priority: slot.priority,
                        affinity,
                        retired: slot.retired_window,
                        picks: slot.picks_window,
                        stops: slot.stops_window,
                    });
                }
                slot.retired_window = 0;
                slot.picks_window = 0;
                slot.stops_window = [0; 4];
            }
        }
        CensusWindow {
            retired: rows.iter().map(|r| r.retired).sum(),
            rows,
            runnable: std::mem::take(&mut self.census_runnable),
            runnable_retired: std::mem::take(&mut self.census_runnable_retired),
            stops: std::mem::take(&mut self.census_stops),
            block_reasons: std::mem::take(&mut self.census_blocks),
            pick_refreshes: std::mem::take(&mut self.census_pick_refreshes),
            pick_refresh_skips: std::mem::take(&mut self.census_pick_refresh_skips),
            preempts: std::mem::take(&mut self.census_preempts),
        }
    }

    /// Read shared guest memory at guest address `addr`; false if it is not mapped.
    /// The seam a watch or a playbook cue is sampled through on either engine.
    pub fn read_guest(&self, addr: u32, out: &mut [u8]) -> bool {
        self.engine.read_mem(addr, out)
    }

    /// Write shared guest memory at guest address `addr`. The seam a render target's
    /// pixels are put back through on either engine (`rtt_writeback`).
    pub fn write_guest(&mut self, addr: u32, bytes: &[u8]) {
        self.engine.write_mem(addr, bytes)
    }

    /// Mutable access to thread `idx`, for an engine whose resume is driven externally
    /// (the browser async loop resumes `thread_mut(idx)` itself, then folds the result
    /// back with [`on_suspended`](Self::on_suspended)/[`on_finished`](Self::on_finished)).
    pub fn thread_mut(&mut self, idx: usize) -> &mut E::Thread {
        self.threads[idx].thread_mut()
    }

    /// `VITARS_SCHED_CORES=<n>`: cap the baton to the top `n` runnable PRIORITIES, as the
    /// console's core count would. `None` (the default) keeps the current discipline.
    ///
    /// A DIAGNOSTIC, deliberately not a default - see the knob's entry in
    /// `vitars_platform::knobs::OVERRIDABLE` for the livelock it can cause. Read once.
    fn sched_cores() -> Option<usize> {
        use std::sync::OnceLock;
        static CELL: OnceLock<Option<usize>> = OnceLock::new();
        *CELL.get_or_init(|| {
            vitars_platform::knobs::var("VITARS_SCHED_CORES")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
        })
    }

    /// `VITARS_SCHED_RR=1`: round-robin every runnable thread, ignoring priority. A
    /// DIAGNOSTIC for the ordering question only - see the use site in [`Self::pick_next`].
    fn sched_rr() -> bool {
        use std::sync::OnceLock;
        static CELL: OnceLock<bool> = OnceLock::new();
        *CELL.get_or_init(|| {
            vitars_platform::knobs::var("VITARS_SCHED_RR").is_ok_and(|s| s.trim() == "1")
        })
    }

    /// `VITARS_SCHED_TRACE=<from>-<to>` (display frames, inclusive): print one line per
    /// scheduling transition inside that window - every pick, every block WITH WHAT IT IS
    /// WAITING ON, every wake, and every idle clock jump, each stamped with the frame and
    /// the virtual clock.
    ///
    /// # Why the scheduler needs its own timeline
    /// A guest-side block trace answers "in what order did these functions run". It cannot
    /// answer WHY that was the order, and for a defect that turns on two threads' relative
    /// progress inside one frame, the why is the whole question: a thread that runs late
    /// because it was descheduled and a thread that runs late because it was parked on a
    /// semaphore until another thread signalled it are the same picture from the guest's
    /// side and different bugs. Reconstructing this by A/B-ing scheduler policies costs a
    /// three-minute run per guess and confounds every guess with the timing it perturbs.
    fn sched_trace_window() -> &'static Option<(u64, u64)> {
        use std::sync::OnceLock;
        static CELL: OnceLock<Option<(u64, u64)>> = OnceLock::new();
        CELL.get_or_init(|| {
            let s = vitars_platform::knobs::var("VITARS_SCHED_TRACE").ok()?;
            let (from, to) = s.split_once('-').unwrap_or_else(|| {
                panic!("VITARS_SCHED_TRACE: {s:?} is not <from>-<to> (decimal frames)")
            });
            match (from.trim().parse::<u64>(), to.trim().parse::<u64>()) {
                (Ok(from), Ok(to)) if from <= to => Some((from, to)),
                _ => panic!("VITARS_SCHED_TRACE: {s:?} is not a valid frame window"),
            }
        })
    }

    /// Emit one [`sched_trace_window`] line, if the run is inside the window.
    fn sched_trace(&self, what: &str) {
        let Some((from, to)) = *Self::sched_trace_window() else {
            return;
        };
        if self.frames < from || self.frames > to {
            return;
        }
        let now = self.lock_host().clock_us();
        eprintln!("[sched] frame={} us={now} {what}", self.frames);
    }

    /// Is the scheduler timeline live right now? Lets a caller skip building a line's
    /// text (which locks the host) when nothing would print it.
    fn sched_trace_on(&self) -> bool {
        match *Self::sched_trace_window() {
            Some((from, to)) => self.frames >= from && self.frames <= to,
            None => false,
        }
    }

    /// How many runnable peers of the pick `picked` the
    /// coordinator's next picks place on the `cores_beside` left
    /// free beside it, simulated pick by pick rather than
    /// matched: the coordinator takes strict priority first and
    /// puts each pick on its lowest allowed core, so with cores
    /// {1, 2} free a high peer allowed both takes core 1 and a
    /// low peer allowed only core 1 waits - a maximum matching
    /// seats both and would call nobody waiting. The simulation
    /// replays [`Self::pick_next_on`]'s own rules for each
    /// simulated pick - admission cap, placeability on the cores
    /// still free, cooldown gating, priority level, rotation
    /// order, lowest allowed core - over a snapshot of the
    /// peers, mutating nothing. The ignore-affinity progress
    /// fallback is not replayed in parallel mode: it needs
    /// nothing running, and the pick itself is about to run, so
    /// a peer pinned past the worker count waits beside it
    /// however the pick was seated.
    fn peers_the_coordinator_places_beside(&self, picked: usize, cores_beside: &[usize]) -> usize {
        struct Peer {
            idx: usize,
            priority: i32,
            affinity: i32,
            cooled: bool,
            placed: bool,
        }
        fn placeable(peer: &Peer, free: &[usize], ignore_affinity: bool) -> bool {
            ignore_affinity
                || free
                    .iter()
                    .any(|&core| affinity_allows(peer.affinity, core))
        }
        let mut peers: Vec<Peer> = self
            .live
            .iter()
            .filter(|&&i| i != picked && self.threads[i].state == ThreadState::Runnable)
            .map(|&i| Peer {
                idx: i,
                priority: self.threads[i].priority,
                affinity: self.threads[i].affinity,
                cooled: self.threads[i].cooled,
                placed: false,
            })
            .collect();
        let ignore_affinity = !self.parallel;
        let mut free: Vec<usize> = cores_beside.to_vec();
        let mut cursor = self.cursor;
        let mut placed = 0;
        while !free.is_empty() {
            // Admission, recomputed as each simulated pick
            // recomputes it: the placed peers leave the runnable
            // set, so a peer capped out beside the pick can be
            // admitted beside the next one.
            let admitted: Option<Vec<usize>> = Self::sched_cores().map(|cap| {
                let mut order: Vec<usize> = Self::rotation(&self.live, cursor)
                    .filter(|&i| {
                        peers.iter().any(|peer| {
                            peer.idx == i && !peer.placed && placeable(peer, &free, ignore_affinity)
                        })
                    })
                    .collect();
                order.sort_by_key(|&i| {
                    peers
                        .iter()
                        .find(|peer| peer.idx == i)
                        .map_or(i32::MAX, |peer| peer.priority)
                });
                order.truncate(cap);
                order
            });
            let mut admitted_uncooled = false;
            let mut best_uncooled: Option<i32> = None;
            let mut best_admitted: Option<i32> = None;
            for peer in peers.iter().filter(|peer| {
                !peer.placed
                    && placeable(peer, &free, ignore_affinity)
                    && admitted.as_ref().is_none_or(|a| a.contains(&peer.idx))
            }) {
                best_admitted =
                    Some(best_admitted.map_or(peer.priority, |best| best.min(peer.priority)));
                if !peer.cooled {
                    admitted_uncooled = true;
                    best_uncooled =
                        Some(best_uncooled.map_or(peer.priority, |best| best.min(peer.priority)));
                }
            }
            let Some(best_admitted) = best_admitted else {
                break;
            };
            if !admitted_uncooled {
                for peer in &mut peers {
                    peer.cooled = false;
                }
            }
            let uncooled_at_best = self.parallel
                && peers.iter().any(|peer| {
                    !peer.placed
                        && placeable(peer, &free, ignore_affinity)
                        && admitted.as_ref().is_none_or(|a| a.contains(&peer.idx))
                        && !peer.cooled
                        && peer.priority == best_admitted
                });
            let best = if self.parallel {
                best_admitted
            } else if admitted_uncooled {
                best_uncooled.unwrap_or(best_admitted)
            } else {
                best_admitted
            };
            let best = if Self::sched_rr() { i32::MIN } else { best };
            let Some(next) = Self::rotation(&self.live, cursor).find(|&i| {
                peers.iter().find(|peer| peer.idx == i).is_some_and(|peer| {
                    !peer.placed
                        && placeable(peer, &free, ignore_affinity)
                        && admitted.as_ref().is_none_or(|a| a.contains(&i))
                        && if self.parallel {
                            !peer.cooled || !uncooled_at_best
                        } else {
                            !peer.cooled
                        }
                        && (best == i32::MIN || peer.priority == best)
                })
            }) else {
                break;
            };
            let affinity = peers
                .iter()
                .find(|peer| peer.idx == next)
                .map_or(0, |peer| peer.affinity);
            let core = free
                .iter()
                .copied()
                .filter(|&core| ignore_affinity || affinity_allows(affinity, core))
                .min()
                .unwrap_or(0);
            free.retain(|&c| c != core);
            if let Some(peer) = peers.iter_mut().find(|peer| peer.idx == next) {
                peer.placed = true;
            }
            cursor = next + 1;
            placed += 1;
        }
        placed
    }

    /// The next thread to run, advancing the round-robin cursor past it: the
    /// highest-priority runnable thread (lowest priority number), round-robin among
    /// threads sharing that priority. This is the real SceKernel discipline - a strict
    /// priority scheduler with round-robin within a level - and the ordering titles
    /// The live slots in round-robin order: ascending from `cursor`, then wrapping to the
    /// ones before it.
    ///
    /// Exactly the sequence `(0..n).map(|k| (cursor + k) % n)` produced, with the finished
    /// slots - which are never runnable, so no filter downstream could have picked one -
    /// left out. `live` is ascending, so the split point is a binary search.
    fn rotation(live: &[usize], cursor: usize) -> impl Iterator<Item = usize> + '_ {
        let start = live.partition_point(|&i| i < cursor);
        live[start..].iter().chain(&live[..start]).copied()
    }

    /// Drop slot `idx` from the live list. Called the moment a thread is marked finished:
    /// nothing brings it back, and every scheduler pass is shorter for it.
    fn retire_slot(&mut self, idx: usize) {
        if let Ok(at) = self.live.binary_search(&idx) {
            self.live.remove(at);
        }
    }

    /// The runtime ENDED thread `thid` while it was parked (see
    /// [`ImportDispatch::take_terminations`]): drop it exactly as a `ThreadExit` would - its
    /// slot finished and off the live list, its engine state handed back - without resuming
    /// it. The host already recorded its end, so nothing is reported back.
    ///
    /// No thread runs during a drain on this one-baton core, so a terminated thread is never
    /// mid-resume here: it is blocked in the svc that parked it. Any other live state is
    /// dropped the same way rather than trusted - a thread nothing can name must not be picked.
    fn terminate(&mut self, thid: i32) {
        let Some(idx) = self
            .live
            .iter()
            .copied()
            .find(|&i| self.threads[i].thid == thid)
        else {
            return;
        };
        // A thread mid-resume on a parallel worker cannot be dropped
        // under its own stack: remember the termination and apply it
        // when its step comes back (`fold_step`), exactly as hardware
        // ends a running thread asynchronously. The baton never has
        // a running slot at a drain, so its path is unchanged.
        if self.threads[idx].state == ThreadState::Running {
            if !self.deferred_terminations.contains(&thid) {
                self.deferred_terminations.push(thid);
            }
            return;
        }
        if self.sched_trace_on() {
            self.sched_trace(&format!("TERMINATE t{thid:#x} (parked; ended by the runtime)"));
        }
        tracing::debug!(
            target: "vitars::thread",
            "thread {thid:#x} TERMINATED at frame {} while parked",
            self.frames
        );
        self.threads[idx].state = ThreadState::Finished(0);
        self.retire_slot(idx);
        self.wake_tokens.remove(&thid);
        self.threads[idx].thread_mut().terminate();
    }

    /// Live priorities first: a slot's priority was captured
    /// at spawn, and a guest priority change since then moved
    /// only the host's record. Refresh every live slot from
    /// the host so a pick - and the census and dumps that
    /// read the slot - order by the priority the title last
    /// asked for. The refresh is generation-gated: the host
    /// bumps a lock-free generation only when a priority or
    /// affinity actually changes, slots are seeded from the
    /// record as they spawn, so while the generation stands
    /// the slots already hold what the refresh would read
    /// and the check pays neither the host lock - one queue
    /// behind a peer's host call per pick under parallel
    /// resumes, with a worker idle behind it - nor a probe
    /// per live slot. A host with no generation refreshes
    /// every check, as before. The generation is read BEFORE
    /// the lock and remembered as read, so a change landing
    /// between the read and the lock is refreshed once more
    /// at the next check, never skipped.
    fn refresh_sched(&mut self) {
        let generation = self
            .sched_gen
            .as_ref()
            .map(|generation| generation.load(Ordering::Acquire));
        if generation.is_some_and(|generation| generation == self.sched_gen_seen) {
            self.census_pick_refresh_skips += 1;
        } else {
            self.census_pick_refreshes += 1;
            let host = self.host.lock().unwrap_or_else(|e| e.into_inner());
            for &i in &self.live {
                let (priority, affinity) = host.thread_sched(self.threads[i].thid);
                if let Some(priority) = priority {
                    self.threads[i].priority = priority;
                }
                if let Some(affinity) = affinity {
                    self.threads[i].affinity = affinity;
                }
            }
            drop(host);
            if let Some(generation) = generation {
                self.sched_gen_seen = generation;
            }
        }
    }

    /// The running slots a drain's newly runnable threads
    /// preempt: every waiting thread the free cores cannot
    /// seat, in strict-priority order, claims the
    /// lowest-priority resume in flight on a core its
    /// affinity names, when it outranks that resume. This is
    /// the console's wake preemption - a woken thread that
    /// outranks a running one takes its core at once, where
    /// waiting for the next worker to free costs up to the
    /// rest of a quantum (506,586 guest instructions) of
    /// critical-path latency per handoff. Equal priority
    /// preempts nobody, as on hardware. The free-core seating
    /// is simulated pick by pick (strict priority onto the
    /// lowest allowed core), so a thread a free core is
    /// about to seat claims no victim, and a pinned thread
    /// claims only a resume on its own core. A victim an
    /// earlier drain already claimed - stopped, but not yet
    /// folded, so its core is not free - seats a waiting
    /// thread in the simulation the same way, in priority
    /// order, and is never claimed again: without that, a
    /// drain beside the still-stopping victim (a peer host
    /// call notifying work while the victim finishes its
    /// own) sees the waiter still unseatable and claims
    /// afresh for the one wake. The diagnostic disciplines
    /// keep their exact schedule: no preemption under the
    /// round-robin or core-cap knobs. Parallel mode only -
    /// the baton never calls this, so its order is unchanged.
    fn wake_preempt_victims(
        &mut self,
        free_cores: &[usize],
        running: &[usize],
        claimed: &[(usize, usize)],
    ) -> Vec<usize> {
        if running.is_empty() || Self::sched_rr() || Self::sched_cores().is_some() {
            return Vec::new();
        }
        if !self
            .live
            .iter()
            .any(|&i| self.threads[i].state == ThreadState::Runnable)
        {
            return Vec::new();
        }
        self.refresh_sched();
        let mut waiting: Vec<usize> = self
            .live
            .iter()
            .copied()
            .filter(|&i| self.threads[i].state == ThreadState::Runnable)
            .collect();
        waiting.sort_by_key(|&i| self.threads[i].priority);
        // Free cores and claimed cores seat alike: a claimed
        // core frees at its victim's fold, which is the seat
        // the waiter that claimed it is already owed.
        let mut free: Vec<usize> = free_cores.to_vec();
        free.extend(claimed.iter().map(|&(_, core)| core));
        free.sort_unstable();
        free.dedup();
        let mut victims: Vec<usize> = Vec::new();
        for idx in waiting {
            let affinity = self.threads[idx].affinity;
            if let Some(at) = free
                .iter()
                .position(|&core| affinity_allows(affinity, core))
            {
                free.remove(at);
                continue;
            }
            let priority = self.threads[idx].priority;
            let victim = running
                .iter()
                .copied()
                .filter(|&r| {
                    !victims.contains(&r)
                        && !claimed.iter().any(|&(slot, _)| slot == r)
                        && self.threads[r].priority > priority
                        && affinity_allows(affinity, self.threads[r].cpu)
                })
                .max_by_key(|&r| self.threads[r].priority);
            if let Some(victim) = victim {
                victims.push(victim);
            }
        }
        victims
    }

    /// The next thread to run, advancing the round-robin cursor past it: the
    /// highest-priority runnable thread (lowest priority number), round-robin among
    /// threads sharing that priority. This is the real SceKernel discipline - a strict
    /// priority scheduler with round-robin within a level - and the ordering titles
    /// rely on (a higher-priority worker started by a lower-priority thread runs to its
    /// first block before the starter continues). `None` if nothing is runnable.
    pub fn pick_next(&mut self) -> Option<usize> {
        self.pick_next_on(&[0]).map(|(idx, _core)| idx)
    }

    /// [`Self::pick_next`] for a caller with named free cores:
    /// also answers the core the pick runs on. In parallel mode
    /// a thread is only pickable onto a free core its affinity
    /// mask names, so two threads pinned to one core never run
    /// at once however many workers are free; a higher-priority
    /// thread pinned to a busy core does not hold a free core
    /// idle. When nothing runnable is placeable and nothing is
    /// running - every runnable thread pinned past the worker
    /// count - placement falls back to ignoring the mask, so
    /// progress never waits on a core that does not exist.
    pub fn pick_next_on(&mut self, free_cores: &[usize]) -> Option<(usize, usize)> {
        self.refresh_sched();
        // Strict priority, but only among threads not on the spin cooldown: a CPU-bound
        // thread that just burned a whole quantum steps aside so peers get a turn. When
        // every runnable thread is cooled (all spinning), the cycle is complete - clear
        // the cooldowns and start a fresh round. This keeps strict priority for the
        // normal case (cooperative threads never cool) while guaranteeing every runnable
        // thread makes progress, the way separate cores do on real hardware.
        // Every pass below walks [`SchedCore::live`], never `0..threads.len()`: the two visit
        // the same slots in the same order, because a finished slot is never runnable, and the
        // difference at a gameplay frame is 13 entries against 8,420.
        // DIAGNOSTIC (`VITARS_SCHED_CORES=<n>`): the cooldown below eventually admits EVERY
        // runnable thread regardless of priority, so a low-priority thread can hold the baton in
        // a quantum the hardware would never have given it - measured at 13.2% of quanta with
        // more than three runnable threads on one title. This cap answers "does a bug depend on
        // that". Unset, it costs nothing and changes nothing.
        //
        // **The cap is on THREADS, not on priority LEVELS**, and getting that wrong wastes a
        // whole experiment: a three-core console runs three THREADS at once, while capping
        // distinct priorities is no restriction at all when several threads share one. This
        // title has FOUR threads at `0xa0`, and a priority-level cap reproduced the uncapped
        // schedule to the digit - 483,268 resumes and identical per-thread picks.
        //
        // Ties are broken by the round-robin cursor, so which of several equal-priority threads
        // is the one left out ROTATES, rather than one being starved for the whole run.
        // Placement: which runnable slots a free core may take.
        let parallel = self.parallel;
        let any_running = self
            .live
            .iter()
            .any(|&i| self.threads[i].state == ThreadState::Running);
        let any_placeable = self.live.iter().any(|&i| {
            let slot = &self.threads[i];
            slot.state == ThreadState::Runnable
                && free_cores
                    .iter()
                    .any(|&core| affinity_allows(slot.affinity, core))
        });
        let ignore_affinity = !parallel || (!any_placeable && !any_running);
        let placeable = |t: &Slot<E::Thread>| {
            ignore_affinity
                || free_cores
                    .iter()
                    .any(|&core| affinity_allows(t.affinity, core))
        };
        let admitted: Option<Vec<usize>> = Self::sched_cores().map(|cores| {
            let mut order: Vec<usize> = Self::rotation(&self.live, self.cursor)
                .filter(|&i| {
                    self.threads[i].state == ThreadState::Runnable
                        && placeable(&self.threads[i])
                })
                .collect();
            order.sort_by_key(|&i| self.threads[i].priority);
            order.truncate(cores);
            order
        });
        // The cooldown clear has to look at the ADMITTED set, not at every runnable thread: a
        // capped-out thread that is uncooled would otherwise hold the clear off for ever, and
        // every admitted thread being cooled would then leave nothing pickable at all.
        // One scan answers the clear, the best priority either way the clear falls, and
        // the runnable count the host is told below: this runs every scheduler round,
        // and the four walks it replaces each re-read the same live slots.
        let mut admitted_uncooled = false;
        let mut best_uncooled: Option<i32> = None;
        let mut best_admitted: Option<i32> = None;
        let mut runnable_total = 0usize;
        let mut running_total = 0usize;
        for &i in &self.live {
            let slot = &self.threads[i];
            if slot.state == ThreadState::Running {
                // Mid-resume on a parallel worker: not pickable and
                // not a yield target - it already has a core - but
                // it retires work beside this pick, so it widens
                // the clock divisor sampled below. The baton never
                // has one, so its counts are unchanged.
                running_total += 1;
                continue;
            }
            if slot.state != ThreadState::Runnable {
                continue;
            }
            runnable_total += 1;
            if !placeable(slot) {
                continue;
            }
            if admitted.as_ref().is_some_and(|a| !a.contains(&i)) {
                continue;
            }
            let priority = slot.priority;
            best_admitted = Some(best_admitted.map_or(priority, |best| best.min(priority)));
            if !slot.cooled {
                admitted_uncooled = true;
                best_uncooled = Some(best_uncooled.map_or(priority, |best| best.min(priority)));
            }
        }
        if !admitted_uncooled {
            // Only the live slots: a finished thread's cooldown is never read again, since
            // it can never become runnable.
            for k in 0..self.live.len() {
                self.threads[self.live[k]].cooled = false;
            }
        }
        // On the baton the cooldown steps a CPU-bound thread aside
        // for EVERY peer: that models a lower-priority worker making
        // progress on another core while this one spins. In parallel
        // mode the workers are those cores, and the same rule would
        // admit a low-priority thread over cooled higher ones the
        // hardware would keep running - so there the pick is strict
        // priority, and the cooldown only rotates within the best
        // level (an uncooled peer at that level goes first).
        let uncooled_at_best = parallel
            && best_admitted.is_some_and(|best| {
                self.live.iter().any(|&i| {
                    let slot = &self.threads[i];
                    slot.state == ThreadState::Runnable
                        && placeable(slot)
                        && !slot.cooled
                        && slot.priority == best
                        && admitted.as_ref().is_none_or(|a| a.contains(&i))
                })
            });
        let runnable = |i: usize, t: &Slot<E::Thread>| {
            t.state == ThreadState::Runnable
                && placeable(t)
                && admitted.as_ref().is_none_or(|a| a.contains(&i))
                && if parallel {
                    !t.cooled || !uncooled_at_best
                } else {
                    !t.cooled
                }
        };
        // EXPERIMENT (`VITARS_SCHED_RR=1`): ignore priority entirely and round-robin every
        // runnable thread. Not a model of anything - it exists to answer whether a defect
        // depends on strict priority placing a whole frame of the top thread's work ahead of
        // the first instruction of a lower-priority thread woken by the SAME event.
        let best = if parallel {
            best_admitted
        } else if admitted_uncooled {
            best_uncooled
        } else {
            best_admitted
        }?;
        let best = if Self::sched_rr() { i32::MIN } else { best };
        let idx = Self::rotation(&self.live, self.cursor).find(|&i| {
            runnable(i, &self.threads[i])
                && (best == i32::MIN || self.threads[i].priority == best)
        })?;
        self.cursor = idx + 1;
        self.threads[idx].picks += 1;
        self.threads[idx].picks_window += 1;
        if self.sched_trace_on() {
            let runnable_now: Vec<i32> = self
                .live
                .iter()
                .filter(|&&i| self.threads[i].state == ThreadState::Runnable)
                .map(|&i| self.threads[i].thid)
                .collect();
            self.sched_trace(&format!(
                "PICK t{:#x} prio={:#x} (runnable {runnable_now:x?})",
                self.threads[idx].thid,
                self.threads[idx].priority
            ));
        }
        // The host's idea of the current thread is now a PROPERTY OF THE PICK, not of the
        // next dispatch. It is mirrored into guest memory below, for the inlined
        // lightweight-mutex take, and a resumed thread must read its own id from the first
        // instruction - not the previous thread's until it happens to call the host.
        let thid = self.threads[idx].thid;
        // The core this pick runs on: the lowest free core the
        // mask names, or the lowest free core under the
        // progress fallback (and on the baton, core 0).
        let core = free_cores
            .iter()
            .copied()
            .filter(|&core| ignore_affinity || affinity_allows(self.threads[idx].affinity, core))
            .min()
            .unwrap_or(0);
        self.threads[idx].cpu = core;
        // WHO IS WAITING FOR A CORE, AND HOW WIDE THIS RESUME RUNS,
        // both sampled AT THE PICK.
        //
        // A `sceKernelDelayThread(0)` is "give someone else the CPU", and with nobody to give
        // it to the kernel returns to the caller. This scheduler could not say that: every
        // such call took a full suspend and resume, and the scheduler then re-picked the same
        // thread. On one football title that is **2,377 QUANTUM suspends a frame** against a
        // baseball title's 4, from ONE guest spin, and a suspend is the most expensive thing a
        // scheduler round does on the browser. The host cannot see the runnable set, so the
        // pick - the one place both schedulers pass through - hands it the count.
        //
        // The count is the runnable peers left WAITING once the
        // coordinator's next picks have placed the peers they
        // place on the free cores beside this pick - simulated
        // as the coordinator actually places them, strict
        // priority onto the lowest allowed core, not matched
        // for the most seats (see
        // `peers_the_coordinator_places_beside`). A peer already
        // running has a core, and a peer about to be placed is
        // getting a core without this thread yielding its own,
        // so neither is a yield target; counting them (as the
        // runnable total does) suspends a `delay(0)`
        // pointlessly beside peers that are running anyway. A
        // peer pinned to this core, past the last free core, or
        // left waiting by the placement is waiting and counts.
        // On the baton no core is free beside the pick, so every
        // runnable peer counts - the old arithmetic exactly.
        //
        // In parallel mode the same placement samples the clock
        // divisor this resume will be charged at
        // (`Slot::charge_divisor`): itself, the peers already
        // running, and the peers about to be placed beside it
        // are the cohort retiring work at once. Sampling it
        // here rather than at the fold is the correction - a
        // resume that ran beside two peers and folds after both
        // blocked was charged whole, up to three times its
        // share, so the same retired work cost different game
        // time depending on fold order. On the baton nothing is
        // sampled and the fold counts for itself, as it always
        // did: a peer this resume wakes mid-resume is runnable
        // at the fold and divides the charge, where the
        // runnable total at the pick would charge it whole.
        //
        // Both answers are exact at the pick. A peer made
        // runnable later - by this thread's own host calls,
        // which the host sees as pending wakes, or beside it
        // by a parallel peer, which it cannot - is deferred at
        // most to the elide cap or the engine's preemption,
        // and a waiting peer that takes a core a peer frees
        // mid-resume costs this thread one needless suspend.
        // No core free beside the pick (the baton always, the
        // last parallel worker often): nothing can be placed,
        // and the waiting count is the runnable peers whole -
        // no simulation, and no allocation on the baton's pick.
        let (others, placed) = if free_cores.len() <= 1 {
            (runnable_total - 1, 0)
        } else {
            let mut cores_beside: Vec<usize> = free_cores.to_vec();
            if let Some(at) = cores_beside.iter().position(|&c| c == core) {
                cores_beside.remove(at);
            }
            let placed = self.peers_the_coordinator_places_beside(idx, &cores_beside);
            (runnable_total - 1 - placed, placed)
        };
        self.threads[idx].charge_divisor = if parallel {
            1 + running_total + placed
        } else {
            0
        };
        // Guest code is about to run, so the host-mirror block has to be current. This
        // is the one place both schedulers (native and browser) pass through on their
        // way to a resume, which is why the refresh lives here rather than in either
        // loop - a resume path that skipped it would serve a stale clock. The notes
        // and the mirror gather share one host lock, in the order they always ran:
        // a second acquisition here is a second queue behind a peer's host call
        // with the picked worker idle. The mirror write stays outside the lock.
        let mirror = {
            let mut h = self.host.lock().unwrap_or_else(|e| e.into_inner());
            h.note_runnable_others(thid, others);
            h.set_current_thread(thid);
            h.note_thread_cpu(thid, crate::vita::threadmgr::cpu_id(core));
            self.engine.mirror_base().map(|base| {
                let _m = crate::perf::scope(crate::perf::Phase::SchedMirror);
                (base, Self::gather_mirror(&mut h))
            })
        };
        if let Some((base, gather)) = mirror {
            let _m = crate::perf::scope(crate::perf::Phase::SchedMirror);
            self.write_mirror(base, gather);
        }
        Some((idx, core))
    }

    /// A resumed thread (thread `idx`) suspended at `stop`. Updates its state and, for
    /// a frame flip, counts the frame and advances frame-keyed input; returns
    /// `Some(report)` if the frame budget `max_frames` was reached.
    pub fn on_suspended(&mut self, idx: usize, stop: Stop, max_frames: u64) -> Option<RunReport> {
        // Charge the game clock for the guest work this resume actually did, WHATEVER it
        // stopped for. This is the whole correction: `Stop::Quantum` means either "burned a
        // whole preemption quantum" or "yielded voluntarily after almost nothing" - the
        // engine sets it as the DEFAULT before polling - and billing both a full quantum
        // while billing `Stop::Blocked` nothing is two errors in opposite directions, each
        // workload-dependent. Measured before this: the game clock ran 1.08x on one title
        // and 4.34x on another, same build, same day. No flat per-quantum constant can fit
        // both, because a quantum is not a unit of work. Fuel is.
        let charge = self.guest_work_charge(idx);
        let bucket = match stop {
            Stop::Quantum => census::STOP_QUANTUM,
            Stop::Blocked => census::STOP_BLOCKED,
            Stop::Flip => census::STOP_FLIP,
        };
        self.threads[idx].stops_window[bucket] += 1;
        self.census_stops[bucket] += 1;
        match stop {
            Stop::Blocked => {
                let owed = self.park_for_census(idx);
                self.fold_host_calls(charge, owed, None);
                None
            }
            Stop::Flip => {
                // A display frame ended. The thread BLOCKS: on hardware this call waits
                // for the scanout to latch the frame, and `VitaState::pace_flip` has
                // already parked it until the next vblank. Leaving it runnable here is
                // what let a title flip as fast as it could draw - 216 fps on a 60 Hz
                // panel - which stretched every frame-keyed timeline by that factor.
                //
                // The park may be zero (the guest is already late), in which case the
                // sleep waiter fires on the next scheduler pass and this costs one
                // reschedule - which is also what hardware does at a frame boundary.
                let owed = self.park_for_census(idx);
                // Count the frame and advance any frame-keyed input (a scripted input
                // timeline) in lockstep with the render loop.
                self.frames += 1;
                // `VITARS_CPU_SHARE_FROM=<frame>`: start the CPU-share counters (`picks`,
                // `quanta`, `retired_total`) afresh at that frame, so `cpu_share_report`
                // describes gameplay rather than the boot and loading screens before it.
                if Some(self.frames) == cpu_share_from() {
                    for t in self.threads.iter_mut() {
                        t.picks = 0;
                        t.quanta = 0;
                        t.retired_total = 0;
                        t.retired_window = 0;
                        t.picks_window = 0;
                        t.stops_window = [0; 4];
                    }
                    for h in self.runnable_hist.iter_mut() {
                        *h = 0;
                    }
                    self.census_runnable = [0; 5];
                    self.census_runnable_retired = [0; 5];
                    self.census_stops = [0; 4];
                    self.census_blocks = [0; census::BLOCK_REASONS.len()];
                    self.census_pick_refreshes = 0;
                    self.census_pick_refresh_skips = 0;
                    self.census_preempts = 0;
                }
                // Stamp the ENGINE-AGNOSTIC frame counter beside the scheduler's own, so a
                // diagnostic that lives outside this crate can put a frame number on its
                // lines. Native's block tracer has always been able to; the browser's could
                // not, and a control-flow trace with no frame number cannot be lined up with
                // a crash frame, a playbook cue, or another instrument's output - which is most
                // of what such a trace is for.
                CURRENT_FRAME.store(self.frames, std::sync::atomic::Ordering::Relaxed);
                // Diagnostic (`RUST_LOG=vitars::display=trace`): the frame boundary itself,
                // so the flip and scene traces either side of it can be attributed to a frame.
                // Without it those lines are an undivided stream and "which frame flipped what"
                // - the whole question behind a picture that strobes - cannot be read off them.
                tracing::trace!(target: "vitars::display", frame = self.frames, "frame boundary");
                self.fold_host_calls(charge, owed, Some(self.frames));
                // Let the engine arm anything keyed to a frame (see
                // [`GuestEngine::on_frame`]); a no-op in an ordinary build.
                self.engine.on_frame(self.frames);
                (self.frames >= max_frames).then_some(RunReport::FramesReached(self.frames))
            }
            // Either a preemption slice (the thread used a whole quantum without
            // blocking, so it is CPU-bound) or a voluntary non-frame yield. Both mean
            // the thread keeps running but should step aside: put it on the spin
            // cooldown so peers run before it does again (anti-starvation; see
            // [`Slot::cooled`]).
            Stop::Quantum => {
                self.threads[idx].state = ThreadState::Runnable;
                self.threads[idx].cooled = true;
                self.threads[idx].quanta += 1;
                self.fold_host_calls(charge, None, None);
                None
            }
        }
    }

    /// Charge the host's work-tracking clocks for the fuel thread `idx` burned since its
    /// last suspend.
    ///
    /// # Why the clock must advance for guest CPU at all
    /// Without it the game clock advances only on a display flip or on the scheduler's
    /// nothing-is-runnable idle path, so a guest busy-wait ON THE CLOCK ITSELF - the
    /// `do { v = sceDisplayGetVcount(); } while (v == last);` vblank spin that is ordinary,
    /// correct guest code - can never be satisfied, and two such threads livelock the title.
    ///
    /// # Why FUEL and not a per-quantum constant
    /// Fuel is deterministic and exactly proportional to executed wasm on both engines, so
    /// the same guest work costs the same game time whichever engine ran it. A per-suspend
    /// constant instead measures how OFTEN a title suspends, which is a property of its
    /// host-call density and its blocking pattern, not of its workload.
    ///
    /// # Why the cohort width divides it
    /// The device has three CPUs for the game, so up to three threads would have retired
    /// this work AT ONCE and only one span of wall time would have passed. In parallel
    /// mode the width is the divisor sampled at the pick (`Slot::charge_divisor`): the
    /// cohort that ran beside this resume, not whoever is still runnable at its fold.
    /// On the baton no divisor is sampled and the fold counts the runnable and running
    /// slots itself, exactly as this charge always did there. `cooled` is an
    /// anti-starvation nudge inside our one-baton rotation and says nothing about whether a
    /// thread could run on hardware, so it is not consulted.
    /// The charge for thread `idx`'s resume, computed without
    /// the host lock: `(divisor, fuel, retired)` for
    /// [`ImportDispatch::on_guest_work`], or `None` when the
    /// resume billed nothing. Split from applying it so a
    /// fold's host calls - charge, wait bucket, frame
    /// boundary, thread exit - share one lock acquisition in
    /// their old order instead of queueing once per call
    /// behind a peer's host call.
    fn guest_work_charge(&mut self, idx: usize) -> Option<(usize, u64, Option<u64>)> {
        // The pick's divisor, taken so no later fold can spend it
        // twice; 0 when none was sampled (the baton, or a fold
        // driven without a pick), and the fold then counts for
        // itself.
        let sampled = std::mem::replace(&mut self.threads[idx].charge_divisor, 0);
        // Fuel and retired are differenced independently: an engine
        // reporting only one still gets that one billed. Returning on
        // absent fuel used to discard a reported retired count whole.
        let fuel = self.threads[idx].thread_mut().fuel_used();
        if fuel.is_none() && self.threads[idx].thread_mut().arm_retired().is_none() {
            self.fuel_unreported += 1;
            return None;
        }
        // Saturating, not wrapping: an engine that reports a cumulative counter which ever
        // goes backwards is one whose accounting is wrong, and a huge bogus charge would
        // jump the game clock by hours rather than showing up as a small drift.
        let burned = match fuel {
            Some(total) => {
                let burned = total.saturating_sub(self.threads[idx].fuel_seen);
                self.threads[idx].fuel_seen = total;
                burned
            }
            None => 0,
        };
        // The GUEST INSTRUCTIONS this resume retired, which is what the emulated CPU clock
        // is billed in. Differenced exactly as fuel is. An engine with no such counter
        // falls back to fuel below, which is the pre-2026-08-16 behaviour.
        let retired = match self.threads[idx].thread_mut().arm_retired() {
            Some(t) => {
                let d = t.saturating_sub(self.threads[idx].arm_seen);
                self.threads[idx].arm_seen = t;
                self.threads[idx].retired_total = self.threads[idx].retired_total.saturating_add(d);
                self.threads[idx].retired_window =
                    self.threads[idx].retired_window.saturating_add(d);
                Some(d)
            }
            None => None,
        };
        if burned == 0 && retired.unwrap_or(0) == 0 {
            self.fuel_idle += 1;
            return None;
        }
        // The divisor the pick sampled in parallel mode. The
        // fallback counts the LIVE slots at the fold - Runnable
        // and Running beside each other, as this charge always
        // did on the baton - for a baton fold, or one no pick
        // preceded.
        let divisor = if sampled > 0 {
            sampled
        } else {
            self.live
                .iter()
                .filter(|&&i| {
                    matches!(
                        self.threads[i].state,
                        ThreadState::Runnable | ThreadState::Running
                    )
                })
                .count()
                .max(1)
        };
        if self.runnable_hist.len() <= divisor {
            self.runnable_hist.resize(divisor + 1, 0);
        }
        self.runnable_hist[divisor] += 1;
        // The census window's runnable bucket, taken from this same
        // divisor so its cap-3 mean is the clock divisor.
        // The work-weighted twin beside it: this suspension's retired
        // (fuel where no retired count exists, as the clock charge
        // falls back), so the window can say how parallel the WORK
        // was, not only how the suspensions sampled.
        let bucket = divisor.clamp(1, 5) - 1;
        self.census_runnable[bucket] += 1;
        self.census_runnable_retired[bucket] =
            self.census_runnable_retired[bucket].saturating_add(retired.unwrap_or(burned));
        // The fuel accounting's own totals, which are what say whether a clock built on them
        // is measuring guest work or measuring a bug. A per-suspend burn above the preemption
        // interval is impossible (the engine preempts AT it), so seeing one means the reading
        // is wrong rather than the title being busy - and that distinction cannot be made
        // from the clock alone, because a wrong clock looks exactly like a slow title.
        if fuel.is_some() {
            self.fuel_total = self.fuel_total.saturating_add(burned);
            self.fuel_samples += 1;
            self.fuel_max = self.fuel_max.max(burned);
        }
        self.arm_total = self.arm_total.saturating_add(retired.unwrap_or(0));
        Some((divisor, burned, retired))
    }

    /// Apply a computed charge under a host lock the caller
    /// already holds.
    fn apply_guest_work(host: &mut H, charge: Option<(usize, u64, Option<u64>)>) {
        if let Some((divisor, burned, retired)) = charge {
            host.on_guest_work(divisor, burned, retired);
        }
    }

    /// A fold's host calls under ONE lock acquisition, in the
    /// order they always ran: the work charge, the parked
    /// thread's wait bucket, the frame boundary.
    fn fold_host_calls(
        &mut self,
        charge: Option<(usize, u64, Option<u64>)>,
        bucket_thid: Option<i32>,
        frame: Option<u64>,
    ) {
        if charge.is_none() && bucket_thid.is_none() && frame.is_none() {
            return;
        }
        let host = self.host.clone();
        let mut host = host.lock().unwrap_or_else(|e| e.into_inner());
        Self::apply_guest_work(&mut host, charge);
        if let Some(thid) = bucket_thid {
            let bucket = host.thread_wait_bucket(thid);
            self.census_blocks[bucket] += 1;
        }
        if let Some(frame) = frame {
            let _f = crate::perf::scope(crate::perf::Phase::FrameBoundary);
            host.on_frame_boundary(frame);
        }
    }

    /// `(total fuel burned, samples, largest single burn)`.
    ///
    /// Reported unconditionally at the end of a headless run, for the same reason every
    /// approximation here reports itself: the largest single burn is the one number that can
    /// FALSIFY the clock's calibration, and it is worthless behind a flag nobody sets when the
    /// surprising timing is already in front of them.
    pub fn fuel_report(&self) -> (u64, u64, u64) {
        (self.fuel_total, self.fuel_samples, self.fuel_max)
    }

    /// Total GUEST ARM INSTRUCTIONS retired so far, or 0 from an engine with no such
    /// counter. Cumulative, so a caller measuring a window differences it.
    pub fn arm_report(&self) -> u64 {
        self.arm_total
    }

    /// `(suspensions the engine reported no fuel for, suspensions that did no work)` - the two
    /// ways a scheduler round can cost a full suspend and bill the clock nothing. See the
    /// fields for why a silent one is worse than a slow one.
    pub fn unbilled_report(&self) -> (u64, u64) {
        (self.fuel_unreported, self.fuel_idle)
    }

    /// Record the fault behind a thread's [`FiberEnd::Error`], exactly once.
    ///
    /// A set trap slot means a genuine trap: the engine ran the trap detail and the
    /// slot carries its block, gap verdict and function. No slot means the error is
    /// a fatal pass-through - an abort (already recorded by its handler, recognised
    /// by its message and skipped here) or another host refusal, recorded as a host
    /// fault with no known location.
    fn record_error_fault(&mut self, idx: usize, thid: i32, message: &str) {
        let first = message.lines().next().unwrap_or(message);
        match self.threads[idx].thread_mut().take_trap_slot() {
            Some(slot) => {
                let location = slot.guest_block.map_or_else(
                    || "?".to_string(),
                    |block| format!("{block:#010x}"),
                );
                let mut text = first.to_string();
                if let Some(start) = slot.function_start {
                    text.push_str(&format!(" (function {start:#010x})"));
                }
                if slot.in_decode_gap {
                    text.push_str(" (decode gap)");
                }
                self.faults.record(
                    FaultKind::Trap,
                    thid as u32,
                    Some(self.frames),
                    location,
                    text,
                );
            }
            None if message.starts_with(crate::fault::ABORT_MESSAGE_PREFIX)
                || message.starts_with(crate::fault::CLIB_ABORT_MESSAGE_PREFIX) => {}
            None => {
                self.faults.record(
                    FaultKind::Host,
                    thid as u32,
                    Some(self.frames),
                    "?".to_string(),
                    first.to_string(),
                );
            }
        }
    }

    /// A resumed thread (thread `idx`) finished with `end`; returns `Some(report)` if
    /// the whole run must stop (a process halt or a trap).
    pub fn on_finished(&mut self, idx: usize, end: FiberEnd) -> Option<RunReport> {
        // Charge the finishing resume exactly as a suspending one,
        // BEFORE release pools the backend and its counters read as
        // absent. Uncharged, every thread's last resume vanished from
        // the clock, the retired total and the census alike.
        let charge = self.guest_work_charge(idx);
        self.threads[idx].stops_window[census::STOP_FINISHED] += 1;
        self.census_stops[census::STOP_FINISHED] += 1;
        let thid = self.threads[idx].thid;
        // A thread ending is reported UNCONDITIONALLY, on both engines, in one place.
        // It used to be silent, and that is how "the browser's threads all finish, one
        // per frame" could only be seen as a live/finished COUNT in a per-frame telemetry
        // line - a count says a thread went, never which one or why. The two engines run
        // the same guest, so a divergence here is only legible if both say the same thing
        // in the same words.
        let (kind, code) = match &end {
            FiberEnd::Returned(c) => ("returned from its entry", *c),
            FiberEnd::ThreadExit(c) => ("sceKernelExitThread", *c),
            FiberEnd::ProcessHalt(c) => ("halted the process", *c),
            FiberEnd::Error(_) => ("TRAPPED", 0),
        };
        let finished = self.threads.len() - self.live.len();
        tracing::info!(
            target: "vitars::thread",
            "thread {thid:#x} FINISHED at frame {}: {kind} (code {code:#x}) - {} of {} \
             threads finished",
            self.frames,
            finished + 1,
            self.threads.len(),
        );
        match end {
            FiberEnd::Returned(code) | FiberEnd::ThreadExit(code) => {
                self.threads[idx].state = ThreadState::Finished(code);
                self.retire_slot(idx);
                // Hand the engine's per-thread state back the moment the thread is
                // recorded as finished. See [`ThreadHandle::release`]: on the browser
                // this is a whole module instance, and holding one per thread for the
                // rest of the run is a leak measured in gigabytes.
                self.threads[idx].thread_mut().release();
                // Tell the host this thread ended, so any sibling waiting on it can be
                // woken (the wake is drained right after, by the caller). The charge
                // rides the same lock acquisition, ahead of the exit as it always ran.
                let mut host = self.lock_host();
                Self::apply_guest_work(&mut host, charge);
                host.set_thread_exit(thid, code);
                None
            }
            FiberEnd::ProcessHalt(code) => {
                Self::apply_guest_work(&mut self.lock_host(), charge);
                self.threads[idx].state = ThreadState::Finished(code);
                // The process is over: mark every other live thread finished too.
                for t in self.threads.iter_mut() {
                    if let ThreadState::Runnable | ThreadState::Running | ThreadState::Blocked =
                        t.state
                    {
                        t.state = ThreadState::Finished(code);
                    }
                }
                self.live.clear();
                // Every thread is finished now, so every engine allocation can go.
                // A peer still mid-resume on a parallel worker has no
                // thread in its slot; `fold_step` releases it when the
                // step comes back.
                for t in self.threads.iter_mut() {
                    if let Some(thread) = t.thread.as_mut() {
                        if t.panicked {
                            thread.discard();
                        } else {
                            thread.release();
                        }
                    }
                }
                Some(RunReport::Finished(code))
            }
            FiberEnd::Error(e) => {
                Self::apply_guest_work(&mut self.lock_host(), charge);
                self.record_error_fault(idx, thid, &e);
                // The trapped thread is dead even though its peers
                // are not: mark and retire its slot and release its
                // engine state, as a clean finish does. Left live it
                // stays `Running` under the parallel loop, and a
                // later run call would resume a trapped thread.
                self.threads[idx].state = ThreadState::Finished(0);
                self.retire_slot(idx);
                if self.threads[idx].panicked {
                    self.threads[idx].thread_mut().discard();
                } else {
                    self.threads[idx].thread_mut().release();
                }
                Some(RunReport::Error(format!("thread {thid:#x}: {e}")))
            }
        }
    }

    /// Called when [`pick_next`](Self::pick_next) found nothing runnable. Either the
    /// run is finished/deadlocked ([`IdleStep::Done`]), or a timed wait was advanced
    /// and the loop should pick again ([`IdleStep::Continue`]). Before declaring a
    /// deadlock, honor any timed wait: jump the virtual clock to the earliest deadline
    /// and wake what expires - how a frame-pacing / timed condition wait makes progress
    /// without a real signaller. Only purely infinite waits with no timer deadlock.
    pub fn handle_idle(&mut self) -> IdleStep {
        // DELIVER WHAT IS ALREADY OWED BEFORE CONCLUDING NOTHING CAN RUN.
        //
        // A wake is produced by the host (a timer expiring, a signal, an I/O completion)
        // and APPLIED by `drain`. Those are separate steps, and a wake produced after the
        // last drain sits in the host's pending list until the next one. Reaching this
        // function without draining therefore asks "is anything runnable?" while holding
        // the very wake that would make something runnable - and answering "no" to that is
        // a deadlock report for a run that was fine.
        //
        // MEASURED on a retail title, which stops at frame 1 and has been written up as a
        // frame-clock trap for several sessions. The order is exactly:
        //   PARK thid=0x11a us=714      (pace_flip parks the render thread)
        //   PARK-EXPIRE thid=0x11a      (the deadline passes; a wake is pushed)
        //   BLOCK thid=0x11a            (only NOW is the thread marked blocked)
        //   ...deadlock, with that wake still undelivered.
        // The thread is parked on nothing, no timer names it, and the run ends one frame
        // into a title that was about to render its title screen.
        self.drain();
        if self
            .live
            .iter()
            .any(|&i| self.threads[i].state == ThreadState::Runnable)
        {
            return IdleStep::Continue;
        }
        let blocked: Vec<i32> = self
            .live
            .iter()
            .filter(|&&i| self.threads[i].state == ThreadState::Blocked)
            .map(|&i| self.threads[i].thid)
            .collect();
        if blocked.is_empty() {
            return IdleStep::Done(RunReport::Finished(self.main_exit_code()));
        }
        let (deadline, io_remaining, now) = {
            let h = self.lock_host();
            (
                h.earliest_deadline(),
                h.earliest_io_remaining_us(),
                h.clock_us(),
            )
        };
        // AN OUTSTANDING TRANSFER AND A PENDING TIMED WAIT ARE HONOURED IN TIME ORDER.
        //
        // Both are things that complete on their own while no guest code runs, and both
        // are counted in microseconds at the same rate - one display frame of game time
        // buys one display frame of storage time - so the next thing that happens is
        // simply whichever of the two is nearer.
        //
        // The rule used to be "the transfer comes FIRST, before any timed wait", on the
        // reasoning that nothing the guest can observe is lost because no guest code can
        // run until something completes. What that misses is the DISPLAY: the render
        // thread's vblank wait is a timed wait, so a transfer always beat the next flip
        // however large it was modelled to be, and the storage clock only advances on
        // flips and quanta - so its size bought nothing. A 250x bandwidth sweep on a
        // retail racer's course load moved the modelled cost of the read and left the
        // frame it landed on unchanged to the digit, which is the measurement that says
        // the model was not reaching the guest at all.
        //
        // The two hazards the old ordering was written against both survive this: a
        // zero-length poll cannot livelock the storage clock, because a spinning thread is
        // charged through `charge_io_quantum` and an idle jump now through
        // `charge_io_idle` - the clock the original livelock had no sources for at all;
        // and the game clock can no longer LEAP over a load, because a far-away timeout
        // does not win against a nearer transfer.
        if storage_completes_first(io_remaining, deadline, now)
            && self.lock_host().release_earliest_io()
        {
            self.drain();
            return IdleStep::Continue;
        }
        match deadline {
            Some(t) => {
                // Diagnostic (VITARS_CLOCK_TRACE=<us>): report every idle jump at least
                // that large. A title derives its own timers from this clock, so a jump
                // bigger than a frame is game time passing that the rendered frames never
                // accounted for - the game's race clock runs ahead of its own simulation,
                // and the symptom is a rule (a race that always times out), not anything
                // that looks like a clock bug. The size and frequency of these jumps is the
                // only thing that says whether the leap is the cause or a bystander.
                if let Ok(min) = std::env::var("VITARS_CLOCK_TRACE") {
                    let min: u64 = min.parse().unwrap_or(16_667);
                    let now = self.lock_host().clock_us();
                    if t.saturating_sub(now) >= min {
                        eprintln!(
                            "CLOCKJUMP +{}us (now {}us, {} blocked)",
                            t - now,
                            now,
                            blocked.len()
                        );
                    }
                }
                if self.sched_trace_on() {
                    let now = self.lock_host().clock_us();
                    self.sched_trace(&format!("IDLE-JUMP to {t} (+{}us)", t.saturating_sub(now)));
                }
                {
                    let mut h = self.lock_host();
                    // The device was reading across this idle interval too. Without this
                    // the storage clock advances only on flips and quanta, so a title
                    // waiting on a load - which is idle by definition - never pays the
                    // transfer down and the model's own units stop meaning anything.
                    h.charge_io_idle(t.saturating_sub(now));
                    h.advance_time_to(t);
                }
                self.drain();
                IdleStep::Continue
            }
            None => {
                // A DEADLOCK IS THE ONE MOMENT THE WAIT STATE IS THE WHOLE ANSWER, and
                // it used to be the one moment nothing printed it. `Deadlock([..])` names the
                // blocked THREADS and not what any of them is waiting ON, so the report is a
                // list of numbers - and a run that stops this way looks, from the outside,
                // exactly like a clock pathology. MEASURED cost: a retail headless run
                // has stopped at frame 1 for several sessions, was written up in the notes as a
                // frame-clock trap, and was worked around with `VITARS_FRAME_TOPUP=0` rather
                // than diagnosed. It is a deadlock of eight threads.
                //
                // `debug_sync_dump` already builds exactly the right text and was only ever
                // reachable from a debugger command and a browser stall path.
                // Split the blocked threads by whether the host is actually waiting on
                // them. A thread with NO wait record cannot be woken by anything - that is
                // a lost wakeup in this emulator, not a guest deadlock, and calling it a
                // deadlock has sent several sessions looking at the guest's locking.
                let (dump, orphans) = {
                    let h = self.lock_host();
                    let orphans: Vec<i32> = blocked
                        .iter()
                        .copied()
                        .filter(|&t| !h.thread_has_wait_record(t))
                        .collect();
                    (h.sync_dump(), orphans)
                };
                // Through tracing, not stderr: on Android stderr reaches no log the
                // person can share, so this dump - the whole diagnosis - was lost
                // exactly where it was needed.
                if orphans.is_empty() {
                    tracing::error!(
                        target: "vitars::fault",
                        "DEADLOCK: {} thread(s) blocked with no timeout and no pending I/O, \
                         so nothing can wake them: {blocked:?}\n{dump}",
                        blocked.len()
                    );
                } else {
                    tracing::error!(
                        target: "vitars::fault",
                        "LOST WAKEUP (reported as a deadlock): {} of {} blocked thread(s) have \
                         NO wait record in the host - nothing is waiting on them, so no signal, \
                         timeout or I/O completion can ever name them. This is an emulator bug, \
                         not a guest deadlock. Orphaned: {orphans:x?}; all blocked: \
                         {blocked:?}\n{dump}",
                        orphans.len(),
                        blocked.len()
                    );
                }
                IdleStep::Done(RunReport::Deadlock(blocked))
            }
        }
    }

    /// Start any threads the last host call requested, and wake any it released. Call
    /// after every resume and after a clock advance.
    pub fn drain(&mut self) {
        // FIRST, and before the wakes are taken: settle anything the host decided where it
        // had no guest memory to decide it with (a lightweight mutex owed to a cond wait
        // that timed out - see `ImportDispatch::resolve_deferred`). It can push wakes of
        // its own, so it has to run ahead of the take below or they would sit until the
        // next drain, one whole scheduling round late.
        let (spawns, wakes, terminations, stat_writes) = self.with_host_words(|host, words| {
            host.resolve_deferred(words);
            // Each spawn's priority/affinity as the host
            // record holds them NOW, read inside this lock:
            // the new slot is seeded from them, so its first
            // pick needs no refresh to order or place it -
            // which is what lets the pick gate skip refreshes
            // across spawns. A change after this drain bumps
            // the generation and the next pick refreshes.
            let spawns = host
                .take_spawns()
                .into_iter()
                .map(|sp| {
                    let sched = host.thread_sched(sp.thid);
                    (sp, sched)
                })
                .collect::<Vec<_>>();
            (
                spawns,
                host.take_wakes(),
                host.take_terminations(),
                host.take_stat_writes(),
            )
        });
        for thid in terminations {
            self.terminate(thid);
        }
        // Deliver any exit codes owed to a blocked `sceKernelWaitThreadEnd` joiner's
        // `stat` out-parameter. Done here, before the wakes below are applied, so the
        // woken joiner cannot resume ahead of its exit code. Peers may be mid-resume
        // on parallel workers while this writes, as they may while the kernel writes
        // it on hardware; the joiner itself is still blocked.
        for (addr, value) in stat_writes {
            self.engine.write_mem(addr, &value.to_le_bytes());
        }
        for (sp, (priority, affinity)) in spawns {
            let spawned =
                crate::perf::time(crate::perf::Phase::ThreadSpawn, || self.engine.spawn(&sp));
            match spawned {
                Ok(thread) => {
                    if self.sched_trace_on() {
                        self.sched_trace(&format!(
                            "SPAWN t{:#x} prio={:#x} entry={:#010x}",
                            thread.thid(),
                            thread.priority(),
                            sp.entry
                        ));
                    }
                    // A new slot is appended, so pushing its index keeps `live` ascending.
                    self.live.push(self.threads.len());
                    let mut slot = Slot::new(thread, ThreadState::Runnable);
                    if let Some(priority) = priority {
                        slot.priority = priority;
                    }
                    if let Some(affinity) = affinity {
                        slot.affinity = affinity;
                    }
                    self.threads.push(slot)
                }
                // A spawn whose entry was not translated: record it as finished with
                // code 0 so a later join does not hang.
                Err(()) => self.lock_host().set_thread_exit(sp.thid, 0),
            }
        }
        for thid in wakes {
            // The LIVE slots only, and by index rather than by iterator: a wake is matched by
            // thread id, and searching the whole table meant walking every thread the title
            // has ever spawned to find one of the thirteen that still exist.
            let found = self.live.iter().copied().find(|&i| {
                self.threads[i].thid == thid
                    && self.threads[i].state == ThreadState::Blocked
            });
            let trace_on = self.sched_trace_on();
            match found.map(|i| &mut self.threads[i]) {
                Some(t) => {
                    t.state = ThreadState::Runnable;
                    // A freshly woken thread is immediately eligible: it did cooperative
                    // work (it blocked), so it must not inherit a stale spin cooldown.
                    t.cooled = false;
                    if trace_on {
                        let prio = t.priority;
                        self.sched_trace(&format!("WAKE  t{thid:#x} prio={prio:#x}"));
                    }
                }
                // Not blocked yet - the wake raced ahead of the block. Keep it; the block
                // that follows will consume it instead of parking. See `wake_tokens`.
                None => {
                    // `live` IS "not finished", so this is the same test over 13 entries.
                    if self
                        .live
                        .iter()
                        .any(|&i| self.threads[i].thid == thid)
                    {
                        self.wake_tokens.insert(thid);
                    }
                }
            }
        }
    }

    /// Park thread `idx`, UNLESS a wake for it already arrived while it was still
    /// runnable - in which case consume that token and leave it eligible.
    ///
    /// Blocking on a wait that has already been satisfied is the lost wakeup this whole
    /// mechanism exists to prevent; see [`SchedCore::wake_tokens`] for the ordering that
    /// produces it and the run it stopped dead.
    /// Park thread `idx` for a Blocked/Flip stop. Returns the
    /// thid whose host wait bucket the fold still owes the
    /// census window (read under the fold's one host lock, at
    /// the park - the one moment it is certainly current), or
    /// `None` when a banked wake consumed the block before it
    /// parked and the token bucket is counted here.
    fn park_for_census(&mut self, idx: usize) -> Option<i32> {
        if self.block_or_consume_token(idx) {
            Some(self.threads[idx].thid)
        } else {
            self.census_blocks[census::BLOCK_TOKEN] += 1;
            None
        }
    }

    /// True when the thread actually parked, false when a banked wake
    /// token consumed the block.
    fn block_or_consume_token(&mut self, idx: usize) -> bool {
        let thid = self.threads[idx].thid;
        if self.wake_tokens.remove(&thid) {
            self.threads[idx].state = ThreadState::Runnable;
            self.threads[idx].cooled = false;
            if self.sched_trace_on() {
                self.sched_trace(&format!(
                    "BLOCK t{thid:#x} SKIPPED (wake token already owed)"
                ));
            }
            return false;
        }
        self.threads[idx].state = ThreadState::Blocked;
        if self.sched_trace_on() {
            let why = self.lock_host().thread_wait_reason(thid);
            self.sched_trace(&format!("BLOCK t{thid:#x} on {why}"));
        }
        true
    }

    /// The process exit code: the main thread's finished code if it has one, else 0.
    pub fn main_exit_code(&self) -> u32 {
        self.threads
            .first()
            .and_then(|t| match t.state {
                ThreadState::Finished(c) => Some(c),
                _ => None,
            })
            .unwrap_or(0)
    }
}

impl<E, H> SchedCore<E, H>
where
    E: GuestEngine,
    E::Thread: GuestThread,
    H: ImportDispatch,
{
    /// Resume thread `idx` synchronously and fold its step back into the table,
    /// returning `Some(report)` if the run must stop. Only available when the engine's
    /// threads implement the synchronous [`GuestThread`] (native); the browser's async
    /// loop calls [`on_suspended`](Self::on_suspended)/[`on_finished`](Self::on_finished)
    /// itself after awaiting its own resume.
    fn resume_sync(&mut self, idx: usize, max_frames: u64) -> Option<RunReport> {
        let step = self.threads[idx].thread_mut().resume();
        self.fold_step(idx, step, max_frames)
    }

    /// Fold one completed resume of slot `idx` back into the table.
    /// The thread must be back in its slot. Two parallel-only cases
    /// land here beside the ordinary suspend/finish fold:
    ///
    /// - The slot is already finished: a peer halted the process
    ///   while this thread was mid-resume, and `on_finished`
    ///   marked every live slot finished without it. Its step is
    ///   discarded, its work still charged, its engine state
    ///   released - the process verdict already stands. A peer
    ///   trap does not do this: it retires only its own slot, so
    ///   peers collected past it fold normally.
    /// - A termination was deferred while it ran: charge the work,
    ///   then end it as `terminate` would have, discarding the step
    ///   (a process halt or trap it reached on its own still wins,
    ///   since that verdict is the run's).
    ///
    /// Either way the deferred entry is taken out up front: this
    /// step returning is the moment it was deferred to, so every
    /// exit applies it or is superseded by a verdict or an
    /// already-finished slot - none may leave it queued against a
    /// later thread that reuses the id.
    fn fold_step(&mut self, idx: usize, step: ThreadStep, max_frames: u64) -> Option<RunReport> {
        let thid = self.threads[idx].thid;
        let deferred = self
            .deferred_terminations
            .iter()
            .position(|&t| t == thid)
            .map(|at| self.deferred_terminations.remove(at))
            .is_some();
        if matches!(self.threads[idx].state, ThreadState::Finished(_)) {
            let charge = self.guest_work_charge(idx);
            Self::apply_guest_work(&mut self.lock_host(), charge);
            self.threads[idx].thread_mut().release();
            return None;
        }
        let run_verdict = matches!(
            step,
            ThreadStep::Finished(FiberEnd::ProcessHalt(_))
                | ThreadStep::Finished(FiberEnd::Error(_))
        );
        if deferred && !run_verdict {
            let charge = self.guest_work_charge(idx);
            Self::apply_guest_work(&mut self.lock_host(), charge);
            // Back to runnable so `terminate` applies it now instead
            // of deferring it a second time.
            self.threads[idx].state = ThreadState::Runnable;
            self.terminate(thid);
            return None;
        }
        match step {
            ThreadStep::Finished(end) => self.on_finished(idx, end),
            ThreadStep::Suspended(stop) => self.on_suspended(idx, stop, max_frames),
        }
    }
}

/// A preemptive multi-thread guest run driven *synchronously* - the native front over
/// [`SchedCore`], for an engine whose threads implement [`GuestThread`]. The loop here
/// is deliberately tiny; all the discipline lives in `SchedCore` and is shared with
/// the browser's async loop.
pub struct Scheduler<E: GuestEngine, H: ImportDispatch> {
    core: SchedCore<E, H>,
    /// The parallel loop's worker pool, stood up on its first use
    /// and kept across `run_frames` calls: a front-end steps one
    /// frame at a time, and respawning the workers per frame would
    /// charge thread creation to every present. `None` on the baton,
    /// which never pays for it.
    pool: Option<WorkerPool<E::Thread>>,
    /// Thread resumes over the scheduler's whole life. One round is a pick plus a
    /// fiber switch plus a drain, so rounds-per-frame is the scheduler's own share of
    /// a frame - the part of "guest CPU" that is not the guest at all.
    rounds_total: u64,
}

impl<E, H> Scheduler<E, H>
where
    E: GuestEngine,
    E::Thread: GuestThread,
    H: ImportDispatch,
{
    /// A scheduler seeded with its `main` thread, ready to run.
    pub fn new(engine: E, host: Arc<Mutex<H>>, main: E::Thread) -> Self {
        Scheduler {
            core: SchedCore::new(engine, host, main),
            pool: None,
            rounds_total: 0,
        }
    }

    /// The scheduling core, for the few things that need both the host and the engine at
    /// once (see [`SchedCore::with_host_words`]).
    pub fn core_mut(&mut self) -> &mut SchedCore<E, H> {
        &mut self.core
    }

    /// The scheduling core, read-only (e.g. its fault log).
    pub fn core(&self) -> &SchedCore<E, H> {
        &self.core
    }

    /// Thread resumes so far. See [`rounds_total`](Self::rounds_total)'s field docs.
    pub fn rounds_total(&self) -> u64 {
        self.rounds_total
    }

    /// Borrow the engine (e.g. to read guest memory or the shared host after a run).
    pub fn engine(&self) -> &E {
        self.core.engine()
    }

    /// Display frame boundaries (flips) observed so far. A live front-end steps one
    /// frame at a time by calling `run_frames(frames() + 1, ..)` each redraw.
    pub fn frames(&self) -> u64 {
        self.core.frames()
    }

    /// `(live, finished)` guest threads - see [`SchedCore::thread_census`].
    pub fn thread_census(&self) -> (usize, usize) {
        self.core.thread_census()
    }

    /// Take the retired census window - see [`SchedCore::census_take`].
    pub fn census_take(&mut self) -> CensusWindow {
        self.core.census_take()
    }

    /// Who actually got the CPU - see [`SchedCore::cpu_share_report`].
    pub fn cpu_share_report(&self) -> String {
        self.core.cpu_share_report()
    }

    /// How much of the device's parallelism the run actually used - see
    /// [`SchedCore::runnable_report`].
    pub fn runnable_report(&self, cores: usize) -> String {
        self.core.runnable_report(cores)
    }

    /// The fuel accounting's own totals - see [`SchedCore::fuel_report`].
    pub fn fuel_report(&self) -> (u64, u64, u64) {
        self.core.fuel_report()
    }

    /// Cumulative retired guest ARM instructions - see [`SchedCore::arm_report`].
    pub fn arm_report(&self) -> u64 {
        self.core.arm_report()
    }

    /// Run cooperatively until the process halts, every thread finishes, or the run
    /// deadlocks / errors. Returns the verdict.
    pub fn run(&mut self) -> RunReport {
        self.run_frames(u64::MAX, MAX_ROUNDS)
    }

    /// Like [`run`](Self::run) but stop after `max_frames` frame boundaries (display
    /// flips) even if threads are still running - the way to bound a real title whose
    /// render loop never returns and capture a fixed number of frames. `max_rounds`
    /// caps the number of thread resumes so a busy-waiting guest cannot run unbounded.
    pub fn run_frames(&mut self, max_frames: u64, max_rounds: u64) -> RunReport {
        self.run_frames_interruptible(max_frames, max_rounds, || false)
    }

    /// Like [`run_frames`](Self::run_frames), checking `interrupt` between rounds.
    pub fn run_frames_interruptible(
        &mut self,
        max_frames: u64,
        max_rounds: u64,
        interrupt: impl Fn() -> bool,
    ) -> RunReport {
        let mut rounds = 0u64;
        loop {
            if interrupt() {
                return RunReport::RoundLimit;
            }
            if rounds >= max_rounds {
                return RunReport::RoundLimit;
            }
            rounds += 1;
            self.rounds_total += 1;

            // The scheduler's own work is timed; the RESUME between them is not,
            // because resuming runs the guest (see `Phase::SchedOverhead`).
            //
            // THE THREE PARTS ARE CHARGED SEPARATELY, AND THE BROWSER ALREADY DID IT THIS
            // WAY. This loop used to charge the pick, the IDLE STEP and the DRAIN all to
            // `SchedOverhead`, so the native "scheduler: pick" line was three unrelated costs
            // added together - an idle round jumps the clock and wakes waiters, a drain takes
            // two host locks and applies a wake queue, and a pick scans a thread table. The
            // browser splits them (`SchedIdle`, `SchedBook`), so the two engines' rows did not
            // mean the same thing either.
            let pick = crate::perf::scope(crate::perf::Phase::SchedOverhead);
            let picked = self.core.pick_next();
            drop(pick);
            let Some(idx) = picked else {
                let idle = crate::perf::scope(crate::perf::Phase::SchedIdle);
                let step = self.core.handle_idle();
                drop(idle);
                match step {
                    IdleStep::Done(report) => return report,
                    IdleStep::Continue => continue,
                }
            };

            if let Some(report) = self.core.resume_sync(idx, max_frames) {
                return report;
            }
            // A host call in this resume may have asked to start threads or woken
            // parked ones; act on both before the next round.
            let drain = crate::perf::scope(crate::perf::Phase::SchedBook);
            self.core.drain();
            drop(drain);
        }
    }
}

impl<E, H> Scheduler<E, H>
where
    E: GuestEngine,
    E::Thread: GuestThread + Send + 'static,
    H: ImportDispatch,
{
    /// Run with up to `cores` guest threads resumed AT ONCE on worker
    /// threads - the console's shape, against the baton's one. The
    /// coordinator keeps every scheduling decision: picks, folds,
    /// drains, frame counting, idle clock jumps and the verdict all
    /// stay on this thread in the same order the baton makes them,
    /// and a worker does exactly one thing - resume the thread it was
    /// handed to its next switch point and hand it back. Host calls
    /// still serialize on the host lock inside each resume, and guest
    /// memory is the engine's shared allocation, so what overlaps is
    /// guest execution between host calls - which is the whole guest
    /// cost the baton serializes.
    ///
    /// Scheduling discipline is the console's: each free worker
    /// takes [`SchedCore::pick_next`]'s choice among the threads not
    /// already running, so the running set is the top `cores` by
    /// strict priority, round-robin within a level, and a woken
    /// higher-priority thread preempts the lowest-priority
    /// resume in flight on a core its affinity names, as on
    /// hardware, instead of waiting out the rest of that
    /// resume's quantum. Work a dispatch queues mid-resume - a wake,
    /// a spawn, a termination - does not wait for a resume to end:
    /// the host notifies the coordinator (see [`WorkNotifier`]),
    /// which drains and picks beside the still-running producer,
    /// so a thread woken with a core idle starts at once. Every
    /// drain, pick and fold stays on the coordinator in the same
    /// order; a wake for a thread still running banks as a token,
    /// exactly as a drain after a fold banks it.
    ///
    /// A stop - the frame budget, a halt or trap, the round budget,
    /// an interrupt - stops every resume still in flight through its
    /// [`StopHandle`] before collecting it, so the collect costs a
    /// switch point rather than the rest of each peer's quantum, and
    /// no peer keeps running guest or host code after a halt. A peer
    /// inside a host call finishes that call first; the stop lands
    /// before its next guest instruction.
    ///
    /// Interleaving is NOT deterministic - that is the point of the
    /// mode, and why it is opt-in: scripted runs, capsules and tests
    /// that depend on the baton's exact order stay on
    /// [`run_frames`](Self::run_frames). A run that stops (frame
    /// budget, round budget, interrupt, halt, trap) first collects
    /// every in-flight resume and folds it, so no guest thread is
    /// live when this returns and the next call - baton or parallel -
    /// starts from the same table either way. Peers in flight past a
    /// frame boundary may flip again before they are collected; those
    /// frames are counted, because the guest really presented them,
    /// and a peer that halts or traps past a softer stop makes that
    /// the verdict instead of the stop it was collected past.
    ///
    /// An engine reporting a host-mirror block falls back to the
    /// baton whole: the mirror's contract is one live thread (its
    /// current-thread and exclusive-monitor slots are single words),
    /// and no parallel loop may break it silently.
    pub fn run_frames_parallel(
        &mut self,
        max_frames: u64,
        max_rounds: u64,
        cores: usize,
        interrupt: impl Fn() -> bool,
    ) -> RunReport {
        let cores = cores.max(1);
        if cores == 1 || self.core.engine().mirror_base().is_some() {
            return self.run_frames_interruptible(max_frames, max_rounds, interrupt);
        }
        if self.pool.as_ref().is_none_or(|pool| pool.cores != cores) {
            self.pool = Some(WorkerPool::new(cores));
        }
        self.core.parallel = true;
        // Peers may store beside a draw from here until the loop
        // has collected every resume: the host's scene-scoped
        // snapshot shortcuts are off for exactly that span. The
        // work notifier is installed for the same span and no
        // longer, so a baton dispatch never notifies.
        let notifier = self
            .pool
            .as_ref()
            .expect("pool stood up above")
            .work_notifier();
        {
            let mut host = self.core.lock_host();
            host.note_parallel_resumes(true);
            host.set_work_notifier(Some(notifier));
        }
        let report = self.run_parallel_loop(max_frames, max_rounds, cores, &interrupt);
        {
            let mut host = self.core.lock_host();
            host.set_work_notifier(None);
            host.note_parallel_resumes(false);
        }
        self.core.parallel = false;
        report
    }

    fn run_parallel_loop(
        &mut self,
        max_frames: u64,
        max_rounds: u64,
        cores: usize,
        interrupt: &impl Fn() -> bool,
    ) -> RunReport {
        let mut rounds = 0u64;
        let mut in_flight = 0usize;
        // The stop handle of every resume in flight, by slot: the
        // thread itself is on a worker, so this is the coordinator's
        // only way to cut its quantum short at a stop.
        let mut stoppers: Vec<(usize, Option<StopHandle>)> = Vec::new();
        let halt_in_flight = |stoppers: &[(usize, Option<StopHandle>)]| {
            for (_, stop) in stoppers {
                if let Some(stop) = stop {
                    stop();
                }
            }
        };
        // The cores no resume is running on, for affinity
        // placement: a pick names its core and that core's
        // worker takes the job.
        let mut free_cores: Vec<usize> = (0..cores).collect();
        // Victims a wake preemption already claimed, slot and
        // core: stopped, but still in flight until their step
        // folds, so their cores are owed to the waiters that
        // claimed them and no later drain claims afresh for
        // the same wake. An entry leaves at its Done.
        let mut claimed: Vec<(usize, usize)> = Vec::new();
        let mut terminal: Option<RunReport> = None;
        let mut stopped = false;
        // Work queued before the loop - by the baton span or a
        // previous call's last folds - applies before the first
        // pick, not after the first completion. The dedupe flag
        // clears first, as it does for a notified drain.
        self.pool
            .as_ref()
            .expect("pool stood up above")
            .clear_work();
        let drain = crate::perf::scope(crate::perf::Phase::SchedBook);
        self.core.drain();
        drop(drain);
        loop {
            // Fill every free worker before waiting: a completion is
            // folded and drained below, then the loop comes back here
            // and the freed worker takes the next pick - which is how
            // a thread a drain just woke starts within one fold of
            // its wake instead of at the next frame.
            while terminal.is_none() && !stopped && in_flight < cores {
                if interrupt() || rounds >= max_rounds {
                    stopped = true;
                    halt_in_flight(&stoppers);
                    break;
                }
                let Some((idx, core)) = self.core.pick_next_on(&free_cores) else {
                    break;
                };
                free_cores.retain(|&c| c != core);
                rounds += 1;
                self.rounds_total += 1;
                self.core.threads[idx].state = ThreadState::Running;
                stoppers.push((
                    idx,
                    self.core.threads[idx]
                        .thread
                        .as_ref()
                        .and_then(|t| t.stop_handle()),
                ));
                let thread = self.core.threads[idx]
                    .thread
                    .take()
                    .expect("picked thread in slot");
                self.pool
                    .as_ref()
                    .expect("pool stood up above")
                    .dispatch(core, idx, thread);
                in_flight += 1;
            }
            if in_flight == 0 {
                if let Some(report) = terminal {
                    return match report {
                        // Peers collected past the boundary may have
                        // flipped again; the count is the truth. The
                        // final drain applies the wakes and spawns
                        // their folds queued, so the next call picks
                        // from the table the baton would have left.
                        RunReport::FramesReached(_) => {
                            self.core.drain();
                            RunReport::FramesReached(self.core.frames())
                        }
                        other => other,
                    };
                }
                if stopped {
                    self.core.drain();
                    return RunReport::RoundLimit;
                }
                let idle = crate::perf::scope(crate::perf::Phase::SchedIdle);
                let step = self.core.handle_idle();
                drop(idle);
                match step {
                    IdleStep::Done(report) => return report,
                    IdleStep::Continue => continue,
                }
            }
            let event = self
                .pool
                .as_ref()
                .expect("pool stood up above")
                .collect();
            let (core, idx, thread, step, panicked) = match event {
                PoolEvent::Work => {
                    // A dispatch queued scheduler work mid-resume.
                    // Clear the dedupe flag before the drain, so
                    // work pushed from here on re-notifies instead
                    // of riding a drain that may already have taken
                    // its queue. Past a stop nothing new spawns or
                    // wakes: the queued work rides the final drain
                    // exactly as a fold's would.
                    self.pool
                        .as_ref()
                        .expect("pool stood up above")
                        .clear_work();
                    if terminal.is_none() && !stopped {
                        let drain = crate::perf::scope(crate::perf::Phase::SchedBook);
                        self.core.drain();
                        drop(drain);
                        self.stop_deferred(&stoppers);
                        self.preempt_for_woken(&stoppers, &free_cores, &mut claimed);
                    }
                    continue;
                }
                PoolEvent::Done(core, idx, thread, step, panicked) => {
                    (core, idx, thread, step, panicked)
                }
            };
            in_flight -= 1;
            stoppers.retain(|&(i, _)| i != idx);
            claimed.retain(|&(slot, _)| slot != idx);
            free_cores.push(core);
            debug_assert!(self.core.threads[idx].thread.is_none());
            self.core.threads[idx].thread = Some(thread);
            self.core.threads[idx].panicked = panicked;
            if terminal.is_some() || stopped {
                // Collecting past the stop: fold for charge and
                // release, but spawn and wake nothing new - the run
                // is over, and a drain here could start a thread
                // after a process halt. A halt or trap reached in
                // this resume still happened, so it outranks the
                // softer stop being collected past (a frame
                // boundary, the round budget, an interrupt); a halt
                // or trap already standing is not replaced by a
                // peer's later one - fold order decides.
                if let Some(report) = self.core.fold_step(idx, step, max_frames)
                    && matches!(report, RunReport::Finished(_) | RunReport::Error(_))
                    && !matches!(terminal, Some(RunReport::Finished(_) | RunReport::Error(_)))
                {
                    terminal = Some(report);
                }
                continue;
            }
            if let Some(report) = self.core.fold_step(idx, step, max_frames) {
                terminal = Some(report);
                halt_in_flight(&stoppers);
                continue;
            }
            let drain = crate::perf::scope(crate::perf::Phase::SchedBook);
            self.core.drain();
            drop(drain);
            self.stop_deferred(&stoppers);
            self.preempt_for_woken(&stoppers, &free_cores, &mut claimed);
        }
    }

    /// A drain made a thread runnable that outranks a resume
    /// in flight with no free core to seat it: stop that
    /// resume now, through the same handle a stop collects
    /// with, so the woken thread takes its core at the fold
    /// instead of at the quantum's end. The stopped resume
    /// surfaces as a quantum stop and re-picks behind the
    /// thread that preempted it, exactly as a hardware
    /// preemption leaves it. Runs after every drain, whether
    /// a fold or a mid-resume notification asked for it; a
    /// victim with no stop handle keeps its quantum, as it
    /// does at a run stop. A stopped victim is recorded in
    /// `claimed` until its step folds, so a drain beside the
    /// still-stopping resume seats the waiter on its core in
    /// the simulation instead of claiming again.
    fn preempt_for_woken(
        &mut self,
        stoppers: &[(usize, Option<StopHandle>)],
        free_cores: &[usize],
        claimed: &mut Vec<(usize, usize)>,
    ) {
        if stoppers.is_empty() {
            return;
        }
        let running: Vec<usize> = stoppers.iter().map(|&(idx, _)| idx).collect();
        for victim in self.core.wake_preempt_victims(free_cores, &running, claimed) {
            if let Some((_, Some(stop))) = stoppers.iter().find(|&&(idx, _)| idx == victim) {
                stop();
                self.core.census_preempts += 1;
                claimed.push((victim, self.core.threads[victim].cpu));
            }
        }
    }

    /// A termination a drain deferred against a resume in flight
    /// stops that resume now: the guest has ended the thread, and
    /// letting it run out its quantum is guest and host work after
    /// its death. The deferred entry applies when the stopped step
    /// is folded. Runs after every drain, whether a fold or a
    /// mid-resume notification asked for it.
    fn stop_deferred(&mut self, stoppers: &[(usize, Option<StopHandle>)]) {
        if self.core.deferred_terminations.is_empty() {
            return;
        }
        for &(idx, ref stop) in stoppers {
            if self
                .core
                .deferred_terminations
                .contains(&self.core.threads[idx].thid)
                && let Some(stop) = stop
            {
                stop();
            }
        }
    }
}

/// One resume handed to a worker: the slot it came from and the
/// engine thread itself, moved so the worker owns it for the resume.
struct ResumeJob<T> {
    idx: usize,
    thread: T,
}

/// What the coordinator waits on: a resume's completion, or a
/// dispatch's word that scheduler work is queued mid-resume (see
/// [`WorkNotifier`]). One channel for both, so the coordinator's
/// wait is a single receive and a notification can never be
/// stranded behind a completion it preceded.
enum PoolEvent<T> {
    Done(usize, usize, T, ThreadStep, bool),
    Work,
}

/// Persistent workers for [`Scheduler::run_frames_parallel`]. One
/// worker per guest core, each with its own job queue: affinity
/// placement names the core a pick runs on, and that core's
/// worker is the one that resumes it, so the CPU a thread is
/// told it runs on is the worker actually running it. The
/// coordinator is the only job sender and the only collector, so
/// a completion always names a slot whose thread is out.
struct WorkerPool<T> {
    cores: usize,
    jobs: Vec<std::sync::mpsc::Sender<ResumeJob<T>>>,
    done: std::sync::mpsc::Receiver<PoolEvent<T>>,
    /// A sender clone for [`WorkNotifier`]s, and the dedupe flag
    /// they swap: at most one `Work` event is ever queued.
    work_tx: std::sync::mpsc::Sender<PoolEvent<T>>,
    work_pending: Arc<AtomicBool>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl<T: GuestThread + Send + 'static> WorkerPool<T> {
    fn new(cores: usize) -> WorkerPool<T> {
        let (done_tx, done_rx) = std::sync::mpsc::channel::<PoolEvent<T>>();
        let mut jobs = Vec::with_capacity(cores);
        let workers = (0..cores)
            .map(|core| {
                let (job_tx, job_rx) = std::sync::mpsc::channel::<ResumeJob<T>>();
                jobs.push(job_tx);
                let done = done_tx.clone();
                std::thread::spawn(move || loop {
                    let job = job_rx.recv();
                    let Ok(mut job) = job else {
                        return; // queue closed: the pool is dropping
                    };
                    // A panicking resume must not take the worker (and
                    // with it the coordinator's collect) down: the
                    // baton propagates the panic, but here the thread
                    // object has to come back for the table to stay
                    // whole, so the panic becomes the thread's trap.
                    let (step, panicked) =
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            job.thread.resume()
                        })) {
                            Ok(step) => (step, false),
                            Err(_) => (
                                ThreadStep::Finished(FiberEnd::Error(
                                    "guest thread panicked mid-resume".to_string(),
                                )),
                                true,
                            ),
                        };
                    if done
                        .send(PoolEvent::Done(core, job.idx, job.thread, step, panicked))
                        .is_err()
                    {
                        return;
                    }
                })
            })
            .collect();
        WorkerPool {
            cores,
            jobs,
            done: done_rx,
            work_tx: done_tx,
            work_pending: Arc::new(AtomicBool::new(false)),
            workers,
        }
    }

    fn dispatch(&self, core: usize, idx: usize, thread: T) {
        self.jobs[core]
            .send(ResumeJob { idx, thread })
            .expect("worker pool alive while scheduler runs");
    }

    /// The notifier a host holds while the parallel loop is live.
    fn work_notifier(&self) -> WorkNotifier {
        let pending = self.work_pending.clone();
        let tx = self.work_tx.clone();
        WorkNotifier {
            notify: Arc::new(move || {
                if !pending.swap(true, Ordering::SeqCst) {
                    let _ = tx.send(PoolEvent::Work);
                }
            }),
        }
    }

    /// Clear the dedupe flag: called by the coordinator BEFORE
    /// the drain a notification asked for (and once at loop
    /// entry), so work pushed from that point re-notifies.
    fn clear_work(&self) {
        self.work_pending.store(false, Ordering::SeqCst);
    }

    fn collect(&self) -> PoolEvent<T> {
        self.done
            .recv()
            .expect("a dispatched resume always completes or work notifies")
    }
}

impl<T> Drop for WorkerPool<T> {
    fn drop(&mut self) {
        // Close every job queue, then join: workers exit on
        // their closed queue. The pool only drops between runs
        // (or with the scheduler), when no resume is in flight,
        // so no job is stranded.
        self.jobs.clear();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Whether the modelled storage device completes its earliest outstanding transfer
/// BEFORE the next timed wait expires, given the game clock reads `now_us`.
///
/// Both quantities are microseconds and both advance at the same rate through an idle
/// interval, so this is a plain comparison of what happens next. It is a free function
/// so the rule can be tested without a scheduler: it is the whole of the ordering that a
/// retail racer's course load depends on, and it used to be the constant `true`.
///
/// A deadline that has already passed expired before any transfer can complete, so it
/// goes first. That cannot starve the device: a woken poller burning its quantum charges
/// the storage clock, as does the idle jump itself.
pub fn storage_completes_first(
    io_remaining_us: Option<u64>,
    next_deadline_us: Option<u64>,
    now_us: u64,
) -> bool {
    match (io_remaining_us, next_deadline_us) {
        (None, _) => false,
        (Some(_), None) => true,
        (Some(io), Some(t)) => io <= t.saturating_sub(now_us),
    }
}

#[cfg(test)]
#[path = "sched_parallel_tests.rs"]
mod sched_parallel_tests;

#[cfg(test)]
mod idle_order_tests {
    use super::storage_completes_first;

    const FRAME_US: u64 = 1_000_000 / 60;

    #[test]
    fn nothing_in_flight_never_takes_the_storage_branch() {
        assert!(!storage_completes_first(None, Some(1_000), 0));
        assert!(!storage_completes_first(None, None, 0));
    }

    #[test]
    fn a_transfer_with_no_timed_wait_against_it_completes() {
        assert!(storage_completes_first(Some(40_000), None, 0));
    }

    #[test]
    fn the_vblank_beats_a_transfer_that_is_worth_more_than_a_frame() {
        // The defect this exists to prevent: a 2 MB read modelled at ~38 ms used to
        // complete ahead of a vblank 3 ms away, so it cost the guest no display frames
        // at all and its modelled size meant nothing.
        assert!(!storage_completes_first(Some(38_286), Some(3_000), 0));
        // One frame of it paid down still leaves more than a frame owed, so the next
        // vblank goes first again; after two, what is left fits inside a frame and the
        // transfer completes. That is 2 MB costing three display frames, which is the
        // whole point of modelling it.
        assert!(!storage_completes_first(
            Some(38_286 - FRAME_US),
            Some(FRAME_US),
            0
        ));
        assert!(storage_completes_first(
            Some(38_286 - 2 * FRAME_US),
            Some(FRAME_US),
            0
        ));
    }

    #[test]
    fn a_short_transfer_beats_a_distant_timeout() {
        // The other half of the rule, and the reason the game clock cannot LEAP a load:
        // a timeout a second away does not get to run before a 200 us read completes.
        assert!(storage_completes_first(Some(200), Some(1_000_000), 0));
    }

    #[test]
    fn an_already_expired_deadline_runs_before_any_transfer() {
        // A zero-length poll re-armed every iteration names a deadline behind the clock.
        // It expired before the transfer will complete, so it goes first - and that
        // cannot starve the device the way it once could, because the woken thread
        // burning its quantum charges the storage clock (`charge_io_quantum`) and an idle
        // jump charges it too (`charge_io_idle`). The livelock this ordering was
        // originally written against was a storage clock with no such sources at all.
        assert!(!storage_completes_first(Some(5_000), Some(100), 200));
    }

    #[test]
    fn the_comparison_is_against_the_clock_now_not_the_raw_deadline() {
        // 5 ms of transfer left against a deadline 1 ms away: the deadline is at
        // 101_000 on a clock reading 100_000, so the transfer must NOT win.
        assert!(!storage_completes_first(
            Some(5_000),
            Some(101_000),
            100_000
        ));
    }
}

/// `VITARS_CPU_SHARE_FROM=<frame>` - see the reset in `SchedCore::on_suspended`.
pub fn cpu_share_from() -> Option<u64> {
    use std::sync::OnceLock;
    static AT: OnceLock<Option<u64>> = OnceLock::new();
    *AT.get_or_init(|| {
        crate::knobs::var("VITARS_CPU_SHARE_FROM")
            .ok()
            .and_then(|v| v.trim().parse().ok())
    })
}

/// For the parallel browser scheduler (`vitars-web`'s `smp`): the last [`SpinHistory::N`]
/// MID-FRAME waits of one guest worker (the gate open: the guest is
/// between flips, so a thread of this worker is blocked on another's work rather than on the
/// next frame), as "did it end by a ring within the cap". Spin when at least half did.
pub struct SpinHistory {
    bits: u32,
    seen: u32,
}

impl SpinHistory {
    const N: u32 = 32;

    pub fn new() -> Self {
        SpinHistory { bits: 0, seen: 0 }
    }

    pub fn record(&mut self, short: bool) {
        self.bits = (self.bits << 1) | short as u32;
        self.seen = (self.seen + 1).min(Self::N);
    }

    /// Spin only on evidence: 8 waits recorded, at least half of them short.
    pub fn should_spin(&self) -> bool {
        let mask = if self.seen >= 32 {
            u32::MAX
        } else {
            (1u32 << self.seen) - 1
        };
        self.seen >= 8 && (self.bits & mask).count_ones() * 2 >= self.seen
    }
}

impl Default for SpinHistory {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod spin_history_tests {
    use super::SpinHistory;

    #[test]
    fn spins_only_on_evidence_that_half_the_mid_frame_waits_were_short() {
        let mut h = SpinHistory::new();
        for _ in 0..7 {
            h.record(true);
        }
        assert!(!h.should_spin(), "seven waits are not evidence");
        h.record(true);
        assert!(h.should_spin(), "eight short waits are");
        // A worker whose waits turn long stops spinning once they are the majority of the window.
        for _ in 0..17 {
            h.record(false);
        }
        assert!(
            !h.should_spin(),
            "17 long of the last 25 is a worker that mostly sleeps"
        );
        let mut long = SpinHistory::new();
        for _ in 0..100 {
            long.record(false);
        }
        assert!(
            !long.should_spin(),
            "a storage worker idle for whole frames never spins"
        );
        for _ in 0..16 {
            long.record(true);
        }
        assert!(
            long.should_spin(),
            "16 of the last 32 short is exactly half - spin"
        );
    }
}

/// For an engine that runs a thread's EXIT event handlers as further entries of that thread
/// (the browser's): the handlers owed once its final entry returned
/// ([`ImportDispatch::thread_return_calls`]), run one after another ON it.
///
/// It belongs to the THREAD, not to the instance running it: an engine that lends a finished
/// thread's instance to the next must [`reset`](Self::reset) it, or that thread starts out
/// "running EXIT handlers" - it then skips its own and ends with the previous thread's code.
#[derive(Default, Debug)]
pub struct ExitHandlerRun {
    /// The code the thread's entry returned, while its handlers run: the code it ends with,
    /// whatever they return.
    code: Option<u32>,
    /// The handlers still to run after the current one, in order.
    calls: std::collections::VecDeque<crate::host_calls::GuestCall>,
    /// The handler the next entry start runs: seeded from its arguments, not the launch
    /// registers.
    seed: Option<crate::host_calls::GuestCall>,
}

impl ExitHandlerRun {
    /// The thread returned with `code` and owes `calls`. False, beginning nothing, when it
    /// owes none.
    pub fn begin(&mut self, code: u32, calls: Vec<crate::host_calls::GuestCall>) -> bool {
        if calls.is_empty() {
            return false;
        }
        self.code = Some(code);
        self.calls = calls.into();
        true
    }

    /// The code the thread ends with when its handlers are running, else `None`.
    pub fn code(&self) -> Option<u32> {
        self.code
    }

    /// Make the next handler the one the next entry start runs; its address, or `None` when
    /// none is left.
    pub fn advance(&mut self) -> Option<u32> {
        let call = self.calls.pop_front()?;
        let entry = call.entry;
        self.seed = Some(call);
        Some(entry)
    }

    /// The handler an entry start is to seed, if it is one.
    pub fn take_seed(&mut self) -> Option<crate::host_calls::GuestCall> {
        self.seed.take()
    }

    /// Forget the thread: back to owing nothing.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod exit_handler_run_tests {
    use super::ExitHandlerRun;
    use crate::host_calls::GuestCall;

    fn call(entry: u32) -> GuestCall {
        GuestCall {
            entry,
            args: vec![8, 0x101, 5, 0],
        }
    }

    #[test]
    fn one_instance_reused_for_two_threads_starts_the_second_clean() {
        let mut run = ExitHandlerRun::default();
        // Thread one returns 5 owing two handlers; the first calls `sceKernelExitThread`,
        // ending the thread with the second still queued and nothing taken.
        assert!(run.begin(5, vec![call(0x100), call(0x200)]));
        assert_eq!(run.advance(), Some(0x100));
        assert_eq!(run.take_seed().map(|c| c.entry), Some(0x100));
        assert_eq!(run.code(), Some(5));
        // Its instance is released and lent to thread two.
        run.reset();
        // Thread two's own return is not mistaken for a handler's: nothing is running...
        assert_eq!(run.code(), None);
        assert!(run.take_seed().is_none());
        assert_eq!(
            run.advance(),
            None,
            "thread one's leftover handler must not run on thread two"
        );
        // ...and it gets its own handlers with its own code.
        assert!(run.begin(9, vec![call(0x300)]));
        assert_eq!(run.code(), Some(9));
        assert_eq!(run.advance(), Some(0x300));
        assert_eq!(run.advance(), None);
    }

    #[test]
    fn owing_no_handlers_begins_nothing() {
        let mut run = ExitHandlerRun::default();
        assert!(!run.begin(7, Vec::new()));
        assert_eq!(run.code(), None);
    }
}

#[cfg(test)]
mod termination_tests {
    //! A thread the runtime ENDS while it is parked (`ImportDispatch::take_terminations`) is
    //! dropped by the core like a `ThreadExit`, without being resumed.
    use super::*;
    use crate::host_calls::{GuestMemory, VFP_ARG_COUNT};
    use crate::SvcOutcome;
    use std::cell::Cell;
    use std::rc::Rc;
    use crate::REG_COUNT;

    struct MockThread {
        thid: i32,
        /// Set by `terminate` - shared with the test, which no longer owns the thread.
        terminated: Rc<Cell<bool>>,
    }

    impl ThreadHandle for MockThread {
        fn thid(&self) -> i32 {
            self.thid
        }
        fn priority(&self) -> i32 {
            0x40
        }
        fn terminate(&mut self) {
            self.terminated.set(true);
        }
    }

    struct MockEngine {
        terminated: Rc<Cell<bool>>,
    }

    impl GuestEngine for MockEngine {
        type Thread = MockThread;
        fn spawn(&mut self, r: &Reentry) -> Result<MockThread, ()> {
            Ok(MockThread { thid: r.thid, terminated: self.terminated.clone() })
        }
        fn write_mem(&mut self, _addr: u32, _bytes: &[u8]) {}
        fn read_mem(&self, _addr: u32, _out: &mut [u8]) -> bool {
            false
        }
    }

    #[derive(Default)]
    struct MockHost {
        spawns: Vec<Reentry>,
        wakes: Vec<i32>,
        terminations: Vec<i32>,
        exits: Vec<i32>,
    }

    impl ImportDispatch for MockHost {
        fn dispatch(
            &mut self,
            _index: u32,
            _regs: &mut [u32; REG_COUNT],
            _vfp: &mut [u32; VFP_ARG_COUNT],
            _mem: &mut dyn GuestMemory,
            _base: u32,
        ) -> SvcOutcome {
            SvcOutcome::Continue
        }
        fn take_spawns(&mut self) -> Vec<Reentry> {
            std::mem::take(&mut self.spawns)
        }
        fn take_wakes(&mut self) -> Vec<i32> {
            std::mem::take(&mut self.wakes)
        }
        fn take_terminations(&mut self) -> Vec<i32> {
            std::mem::take(&mut self.terminations)
        }
        fn set_thread_exit(&mut self, thid: i32, _code: u32) {
            self.exits.push(thid);
        }
    }

    #[test]
    fn a_parked_thread_the_runtime_ends_is_dropped_and_never_picked() {
        const FIBER: i32 = 0x40_0010;
        let terminated = Rc::new(Cell::new(false));
        let host = Arc::new(Mutex::new(MockHost::default()));
        let main = MockThread { thid: 0, terminated: Rc::new(Cell::new(false)) };
        let mut core = SchedCore::new(MockEngine { terminated: terminated.clone() }, host.clone(), main);
        host.lock().unwrap().spawns.push(Reentry {
            entry: 0x8100_0000,
            arg_len: 0,
            arg_ptr: 0,
            r2: 0,
            r3: 0,
            stack_top: 0x8400_4000,
            thid: FIBER,
            priority: 0x40,
        });
        core.drain();
        assert_eq!(core.thread_census(), (2, 0));
        // The fiber runs and parks (its svc returned Block).
        let idx = core.threads.iter().position(|s| s.thid == FIBER).unwrap();
        assert_eq!(core.on_suspended(idx, Stop::Blocked, u64::MAX), None);

        // The runtime ends it - and a wake for it that raced in must not resurrect it.
        host.lock().unwrap().terminations.push(FIBER);
        host.lock().unwrap().wakes.push(FIBER);
        core.drain();
        assert!(terminated.get(), "its engine state is handed back");
        assert_eq!(core.thread_census(), (1, 1), "finished, off the live list");
        assert!(!core.wake_tokens.contains(&FIBER), "no token is banked for a dead thread");
        assert!(host.lock().unwrap().exits.is_empty(), "the host already recorded its end");
        // Only the main thread is ever picked from here on.
        for _ in 0..4 {
            assert_eq!(core.pick_next(), Some(0));
            assert_eq!(core.on_suspended(0, Stop::Quantum, u64::MAX), None);
        }
        // A second termination of the same id is a no-op.
        host.lock().unwrap().terminations.push(FIBER);
        core.drain();
        assert_eq!(core.thread_census(), (1, 1));
    }
}

#[cfg(test)]
mod census_tests {
    use super::*;
    use crate::host_calls::{GuestMemory, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SvcOutcome};
    use std::cell::Cell;
    use std::rc::Rc;

    struct MockThread {
        thid: i32,
        priority: i32,
        ticks: Rc<Cell<u64>>,
        released: Rc<Cell<bool>>,
    }

    impl ThreadHandle for MockThread {
        fn thid(&self) -> i32 {
            self.thid
        }
        fn priority(&self) -> i32 {
            self.priority
        }
        fn release(&mut self) {
            // The pooled backend leaves with release: after it the
            // counters read as absent, exactly as DynarmicThread.
            self.released.set(true);
        }
        fn fuel_used(&mut self) -> Option<u64> {
            (!self.released.get()).then(|| self.ticks.get())
        }
        fn arm_retired(&mut self) -> Option<u64> {
            (!self.released.get()).then(|| self.ticks.get())
        }
    }

    struct MockEngine;

    impl GuestEngine for MockEngine {
        type Thread = MockThread;
        fn spawn(&mut self, _r: &Reentry) -> Result<MockThread, ()> {
            Err(())
        }
        fn write_mem(&mut self, _addr: u32, _bytes: &[u8]) {}
        fn read_mem(&self, _addr: u32, _out: &mut [u8]) -> bool {
            false
        }
    }

    #[derive(Default)]
    struct MockHost {
        charges: Arc<Mutex<Vec<(usize, u64, Option<u64>)>>>,
        others: Arc<Mutex<Vec<(i32, usize)>>>,
        waits: std::collections::HashMap<i32, String>,
        identities: std::collections::HashMap<i32, (String, i32)>,
    }

    impl ImportDispatch for MockHost {
        fn dispatch(
            &mut self,
            _index: u32,
            _regs: &mut [u32; REG_COUNT],
            _vfp: &mut [u32; VFP_ARG_COUNT],
            _mem: &mut dyn GuestMemory,
            _base: u32,
        ) -> SvcOutcome {
            SvcOutcome::Continue
        }
        fn on_guest_work(&mut self, divisor: usize, fuel: u64, retired: Option<u64>) {
            self.charges.lock().unwrap().push((divisor, fuel, retired));
        }
        fn note_runnable_others(&mut self, thid: i32, n: usize) {
            self.others.lock().unwrap().push((thid, n));
        }
        fn thread_wait_reason(&self, thid: i32) -> String {
            self.waits.get(&thid).cloned().unwrap_or_default()
        }
        fn thread_identity(&self, thid: i32) -> (String, i32) {
            self.identities
                .get(&thid)
                .cloned()
                .unwrap_or_else(|| ("-".to_string(), 0))
        }
    }

    fn thread(thid: i32, priority: i32) -> (MockThread, Rc<Cell<u64>>) {
        let ticks = Rc::new(Cell::new(0));
        (
            MockThread {
                thid,
                priority,
                ticks: ticks.clone(),
                released: Rc::new(Cell::new(false)),
            },
            ticks,
        )
    }

    fn core_with(
        main: MockThread,
        host: &Arc<Mutex<MockHost>>,
        extra: Vec<MockThread>,
    ) -> SchedCore<MockEngine, MockHost> {
        let mut core = SchedCore::new(MockEngine, host.clone(), main);
        for t in extra {
            core.live.push(core.threads.len());
            core.threads.push(Slot::new(t, ThreadState::Runnable));
        }
        core
    }

    #[test]
    fn a_finishing_resume_is_charged_before_release() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let charges = host.lock().unwrap().charges.clone();
        let (main, ticks) = thread(0x40, 0x40);
        let mut core = core_with(main, &host, Vec::new());
        ticks.set(300);
        assert_eq!(core.on_suspended(0, Stop::Quantum, u64::MAX), None);
        // The final resume retires 700 more, then the thread ends.
        ticks.set(1_000);
        assert_eq!(core.on_finished(0, FiberEnd::Returned(0)), None);
        assert_eq!(core.arm_report(), 1_000, "the finishing resume is billed");
        assert_eq!(
            *charges.lock().unwrap(),
            vec![(1, 300, Some(300)), (1, 700, Some(700))],
            "the game clock is charged for the last resume too"
        );
        assert!(
            core.cpu_share_report().contains("1000 guest instructions"),
            "{}",
            core.cpu_share_report()
        );
    }

    /// Three threads resumed beside each other retire equal quanta
    /// and block in stagger: the clock is charged ONE quantum-time
    /// for the cohort, each resume divided by the three cores that
    /// were busy while it ran - not by whoever is still runnable
    /// when its fold happens to land. And none of the three has a
    /// yield target: every peer either runs beside it or takes a
    /// free core, so a `delay(0)` from any of them elides.
    #[test]
    fn a_staggered_parallel_cohort_charges_one_quantum_time() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let (charges, others) = {
            let h = host.lock().unwrap();
            (h.charges.clone(), h.others.clone())
        };
        let (a, a_ticks) = thread(0x40, 0x40);
        let (b, b_ticks) = thread(0x41, 0x40);
        let (c, c_ticks) = thread(0x42, 0x40);
        let mut core = core_with(a, &host, vec![b, c]);
        core.parallel = true;
        // The coordinator fills the three workers in pick order.
        for (free, want) in [(&[0, 1, 2][..], 0), (&[1, 2][..], 1), (&[2][..], 2)] {
            assert_eq!(core.pick_next_on(free), Some((want, free[0])));
            core.threads[want].state = ThreadState::Running;
        }
        assert_eq!(
            *others.lock().unwrap(),
            vec![(0x40, 0), (0x41, 0), (0x42, 0)],
            "no runnable peer is left waiting for a core"
        );
        // Equal quanta, staggered blocks.
        for ticks in [&a_ticks, &b_ticks, &c_ticks] {
            ticks.set(900);
        }
        for idx in 0..3 {
            assert_eq!(core.on_suspended(idx, Stop::Blocked, u64::MAX), None);
        }
        let charges = charges.lock().unwrap().clone();
        assert_eq!(
            charges,
            vec![
                (3, 900, Some(900)),
                (3, 900, Some(900)),
                (3, 900, Some(900))
            ],
            "each resume divides by the cohort it ran in"
        );
        let quantum_time: u64 = charges
            .iter()
            .map(|(divisor, _, retired)| retired.unwrap() / *divisor as u64)
            .sum();
        assert_eq!(quantum_time, 900, "one quantum-time for three quanta");
    }

    /// The baton is unchanged: three runnable threads, one pick,
    /// two yield targets, and the resume charged at divisor three
    /// (the cores hardware would have run the peers on).
    #[test]
    fn the_baton_pick_and_charge_are_unchanged() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let (charges, others) = {
            let h = host.lock().unwrap();
            (h.charges.clone(), h.others.clone())
        };
        let (a, a_ticks) = thread(0x40, 0x40);
        let (b, _b_ticks) = thread(0x41, 0x40);
        let (c, _c_ticks) = thread(0x42, 0x40);
        let mut core = core_with(a, &host, vec![b, c]);
        assert_eq!(core.pick_next(), Some(0));
        assert_eq!(*others.lock().unwrap(), vec![(0x40, 2)]);
        a_ticks.set(900);
        assert_eq!(core.on_suspended(0, Stop::Quantum, u64::MAX), None);
        assert_eq!(*charges.lock().unwrap(), vec![(3, 900, Some(900))]);
    }

    /// A runnable peer pinned to the picked thread's own core has
    /// no free core to take however idle the others are: it IS a
    /// yield target, and it does not widen the clock divisor.
    #[test]
    fn a_peer_pinned_to_the_picked_core_is_a_yield_target() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let (charges, others) = {
            let h = host.lock().unwrap();
            (h.charges.clone(), h.others.clone())
        };
        let (a, a_ticks) = thread(0x40, 0x40);
        let (b, _b_ticks) = thread(0x41, 0x40);
        let mut core = core_with(a, &host, vec![b]);
        core.parallel = true;
        // Both pinned to core 0 (bit 16 names the first user core).
        core.threads[0].affinity = 1 << 16;
        core.threads[1].affinity = 1 << 16;
        assert_eq!(core.pick_next_on(&[0, 1, 2]), Some((0, 0)));
        assert_eq!(*others.lock().unwrap(), vec![(0x40, 1)]);
        core.threads[0].state = ThreadState::Running;
        a_ticks.set(900);
        assert_eq!(core.on_suspended(0, Stop::Blocked, u64::MAX), None);
        assert_eq!(*charges.lock().unwrap(), vec![(1, 900, Some(900))]);
    }

    /// The baton divisor is counted at the fold, as it always was:
    /// a peer the picked thread wakes mid-resume (a mutex unlock)
    /// is runnable at the fold and divides the charge, even
    /// though nobody was runnable beside the pick. Sampling the
    /// runnable total at the pick would charge this resume whole.
    #[test]
    fn a_baton_peer_woken_mid_resume_still_divides_the_charge() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let (charges, others) = {
            let h = host.lock().unwrap();
            (h.charges.clone(), h.others.clone())
        };
        let (a, a_ticks) = thread(0x40, 0x40);
        let (b, _b_ticks) = thread(0x41, 0x40);
        let mut core = core_with(a, &host, vec![b]);
        core.threads[1].state = ThreadState::Blocked;
        assert_eq!(core.pick_next(), Some(0));
        assert_eq!(*others.lock().unwrap(), vec![(0x40, 0)]);
        // The resume unlocks the mutex B was parked on.
        core.threads[1].state = ThreadState::Runnable;
        a_ticks.set(900);
        assert_eq!(core.on_suspended(0, Stop::Quantum, u64::MAX), None);
        assert_eq!(
            *charges.lock().unwrap(),
            vec![(2, 900, Some(900))],
            "the fold counts the woken peer, as the baton always did"
        );
    }

    /// The waiting count and the divisor follow the coordinator's
    /// actual placement, not a maximum matching: beside the pick
    /// the free cores are {1, 2}, the higher-priority peer H may
    /// take either and the lower L only core 1. A matching seats
    /// both (H on 2, L on 1), but the coordinator picks H first
    /// and puts it on its lowest allowed core, 1 - so L is left
    /// waiting: it is a yield target and does not widen the
    /// divisor.
    #[test]
    fn a_peer_the_coordinator_leaves_waiting_counts_as_waiting() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let (charges, others) = {
            let h = host.lock().unwrap();
            (h.charges.clone(), h.others.clone())
        };
        let (p, p_ticks) = thread(0x40, 0x40);
        let (h, _h_ticks) = thread(0x41, 0x50);
        let (l, _l_ticks) = thread(0x42, 0x60);
        let mut core = core_with(p, &host, vec![h, l]);
        core.parallel = true;
        core.threads[0].affinity = 1 << 16;
        core.threads[1].affinity = (1 << 17) | (1 << 18);
        core.threads[2].affinity = 1 << 17;
        assert_eq!(core.pick_next_on(&[0, 1, 2]), Some((0, 0)));
        assert_eq!(
            *others.lock().unwrap(),
            vec![(0x40, 1)],
            "L is left waiting for a core"
        );
        // The coordinator's own next picks prove the placement
        // the count assumed: H takes core 1, then L cannot take
        // the core that is left.
        core.threads[0].state = ThreadState::Running;
        assert_eq!(core.pick_next_on(&[1, 2]), Some((1, 1)));
        core.threads[1].state = ThreadState::Running;
        assert_eq!(core.pick_next_on(&[2]), None);
        p_ticks.set(900);
        assert_eq!(core.on_suspended(0, Stop::Blocked, u64::MAX), None);
        assert_eq!(
            *charges.lock().unwrap(),
            vec![(2, 900, Some(900))],
            "the divisor is the pick and H; L never ran beside it"
        );
    }

    /// The ignore-affinity progress fallback seats the pick when
    /// nothing runnable can take a free core and nothing is
    /// running - with fewer workers than user cores, every
    /// runnable thread pinned past them. It does not seat the
    /// peer beside the pick: once the pick is running the
    /// fallback is gone, so the peer waits and counts.
    #[test]
    fn the_affinity_fallback_does_not_place_the_peer_beside_the_pick() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        let (charges, others) = {
            let h = host.lock().unwrap();
            (h.charges.clone(), h.others.clone())
        };
        let (a, a_ticks) = thread(0x40, 0x40);
        let (b, _b_ticks) = thread(0x41, 0x40);
        let mut core = core_with(a, &host, vec![b]);
        core.parallel = true;
        // Both pinned to core 2; only cores 0 and 1 are free.
        core.threads[0].affinity = 1 << 18;
        core.threads[1].affinity = 1 << 18;
        assert_eq!(core.pick_next_on(&[0, 1]), Some((0, 0)));
        assert_eq!(*others.lock().unwrap(), vec![(0x40, 1)]);
        core.threads[0].state = ThreadState::Running;
        assert_eq!(core.pick_next_on(&[1]), None, "the fallback is gone");
        a_ticks.set(900);
        assert_eq!(core.on_suspended(0, Stop::Blocked, u64::MAX), None);
        assert_eq!(*charges.lock().unwrap(), vec![(1, 900, Some(900))]);
    }

    #[test]
    fn census_window_counts_rows_runnable_stops_and_blocks_then_resets() {
        let host = Arc::new(Mutex::new(MockHost::default()));
        {
            let mut h = host.lock().unwrap();
            h.waits
                .insert(0x41, "blocked on sema uid=0x1 need=1".into());
            h.waits.insert(0x42, "sleeping until_us=9 (now 1)".into());
            h.identities.insert(0x40, ("main".into(), 0x7));
            h.identities.insert(0x41, ("loader".into(), 0x4));
        }
        let (main, main_ticks) = thread(0x40, 0x40);
        let (loader, loader_ticks) = thread(0x41, 0x80);
        let (render, render_ticks) = thread(0x42, 0x60);
        let mut core = core_with(main, &host, vec![loader, render]);

        assert_eq!(core.pick_next(), Some(0));
        main_ticks.set(600);
        assert_eq!(core.on_suspended(0, Stop::Quantum, u64::MAX), None);
        loader_ticks.set(300);
        assert_eq!(core.on_suspended(1, Stop::Blocked, u64::MAX), None);
        render_ticks.set(100);
        assert_eq!(core.on_suspended(2, Stop::Flip, u64::MAX), None);

        let window = core.census_take();
        assert_eq!(window.retired, 1_000);
        assert_eq!(window.rows.len(), 3);
        let main_row = &window.rows[0];
        assert_eq!(
            (main_row.thid, main_row.name.as_str(), main_row.affinity),
            (0x40, "main", 0x7)
        );
        assert_eq!((main_row.retired, main_row.picks), (600, 1));
        assert_eq!(main_row.stops, [1, 0, 0, 0]);
        assert_eq!(window.rows[1].name, "loader");
        assert_eq!(window.rows[1].stops, [0, 1, 0, 0]);
        assert_eq!(window.rows[2].stops, [0, 0, 1, 0]);
        // Charged at 3, 3, then 2 runnable (the loader had parked).
        assert_eq!(window.runnable, [0, 1, 2, 0, 0]);
        assert!((window.cap3_mean() - 8.0 / 3.0).abs() < 1e-9);
        // The same suspensions weighted by their retired: 600 and
        // 300 at three runnable, 100 at two.
        assert_eq!(window.runnable_retired, [0, 100, 900, 0, 0]);
        assert!((window.cap3_weighted() - 1000.0 / 350.0).abs() < 1e-9);
        assert_eq!(window.stops, [1, 1, 1, 0]);
        assert_eq!(window.block_reasons[census::classify_block("sema")], 1);
        assert_eq!(window.block_reasons[census::classify_block("sleeping")], 1);
        assert_eq!(window.coverage_top(2), 90.0);

        // The take reset the window; lifetime totals stand.
        let empty = core.census_take();
        assert_eq!(empty.retired, 0);
        assert!(empty.rows.is_empty());
        assert_eq!(core.arm_report(), 1_000);

        // A thread finishing inside the next window keeps its row,
        // with the finishing resume's retired in it.
        render_ticks.set(250);
        assert_eq!(core.on_finished(2, FiberEnd::Returned(0)), None);
        main_ticks.set(1_600);
        assert_eq!(core.on_suspended(0, Stop::Quantum, u64::MAX), None);
        let window = core.census_take();
        assert_eq!(window.retired, 1_150);
        assert_eq!(window.stops, [1, 0, 0, 1]);
        let render_row = window.rows.iter().find(|r| r.thid == 0x42).unwrap();
        assert_eq!(render_row.retired, 150);
        assert_eq!(render_row.stops, [0, 0, 0, 1]);
    }
}

#[cfg(test)]
mod engine_words_tests {
    use super::*;
    use crate::host_calls::GuestWords;
    use std::cell::Cell;
    use std::rc::Rc;

    struct MockThread;
    impl ThreadHandle for MockThread {
        fn thid(&self) -> i32 {
            1
        }
        fn priority(&self) -> i32 {
            0x40
        }
    }

    /// An engine whose atomic forms record themselves: the
    /// deferred settle must reach these, never the plain
    /// read/write defaults a barging holder could slip past.
    struct AtomicEngine {
        word: u32,
        seqcst_loads: Rc<Cell<u32>>,
        seqcst_stores: Rc<Cell<u32>>,
        swaps: Rc<Cell<u32>>,
    }

    impl GuestEngine for AtomicEngine {
        type Thread = MockThread;
        fn spawn(&mut self, _r: &Reentry) -> Result<MockThread, ()> {
            Ok(MockThread)
        }
        fn write_mem(&mut self, _addr: u32, _bytes: &[u8]) {
            panic!("plain write reached the deferred settle");
        }
        fn read_mem(&self, _addr: u32, _out: &mut [u8]) -> bool {
            panic!("plain read reached the deferred settle");
        }
        fn word_seqcst(&self, _addr: u32) -> u32 {
            self.seqcst_loads.set(self.seqcst_loads.get() + 1);
            self.word
        }
        fn set_word_seqcst(&mut self, _addr: u32, value: u32) {
            self.seqcst_stores.set(self.seqcst_stores.get() + 1);
            self.word = value;
        }
        fn cas_word(&mut self, _addr: u32, expect: u32, new: u32) -> u32 {
            self.swaps.set(self.swaps.get() + 1);
            let cur = self.word;
            if cur == expect {
                self.word = new;
            }
            cur
        }
    }

    #[test]
    fn engine_words_forwards_the_atomic_forms() {
        let loads = Rc::new(Cell::new(0));
        let stores = Rc::new(Cell::new(0));
        let swaps = Rc::new(Cell::new(0));
        let mut engine = AtomicEngine {
            word: 3,
            seqcst_loads: loads.clone(),
            seqcst_stores: stores.clone(),
            swaps: swaps.clone(),
        };
        let mut words = EngineWords(&mut engine);
        assert_eq!(words.word_seqcst(0x1000), 3);
        words.set_word_seqcst(0x1000, 0);
        assert_eq!(words.cas_word(0x1000, 0, 1), 0, "the count claim swaps");
        assert_eq!(words.cas_word(0x1000, 0, 1), 1, "a lost claim touches nothing");
        assert_eq!((loads.get(), stores.get(), swaps.get()), (1, 1, 2));
    }
}
