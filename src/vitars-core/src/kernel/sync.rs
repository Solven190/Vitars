//! The kernel's synchronization objects - semaphores, mutexes, lightweight mutexes, condition
//! variables, lightweight condition variables, reader/writer locks, event flags, simple events
//! and message pipes - with every thread parked on them.
//!
//! [`SyncObjects`] OWNS that state: its fields are private to this file, so nothing else in the
//! host can reach past these methods into a waiter list. What an operation needs from the rest
//! of the host - the clock, the calling thread, and the queues a release feeds - it is handed
//! as a [`Sched`], built by `sched!` from `VitaState`'s own fields. The `VitaState` methods the
//! NID handlers call are thin forwarders in `state_sync.rs`.
use super::*;

/// `SCE_KERNEL_ERROR_WAIT_DELETE_COND`: a cond waiter released because its condition
/// variable was deleted (the cond family's own spelling of WAIT_DELETE).
pub(super) const SCE_KERNEL_ERROR_WAIT_DELETE_COND: u32 = 0x8002_81A4;

/// `SCE_KERNEL_ATTR_OPENABLE`: a sync object may be resolved by name through
/// `sceKernelOpen*`.
const SCE_KERNEL_ATTR_OPENABLE: u32 = 0x80;

/// The attribute bit an info report carries when it is asked through an
/// opened UID rather than the creating one.
const UID_ATTR_OPENED: u32 = 0x0008_0000;

/// `SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX`: a lightweight-mutex locker released
/// because the mutex was deleted.
const SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX: u32 = 0x8002_81C2;

/// `SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND`: a lightweight-cond waiter released
/// because the cond was deleted.
const SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND: u32 = 0x8002_81C3;

/// `SCE_KERNEL_ERROR_WAIT_CANCEL` (`psp2/kernel/error.h`): a parked wait was
/// cancelled by its object's cancel call.
pub(super) const SCE_KERNEL_ERROR_WAIT_CANCEL: u32 = 0x8002_8007;

/// Simple-event system bits: deletion is itself an event a wait can name,
/// and a wait ended by deletion reports the error bit as its result.
pub(super) const SCE_KERNEL_EVENT_DELETE: u32 = 0x0000_0008;
const SCE_KERNEL_EVENT_ERROR: u32 = 0x0000_0010;

/// `SCE_KERNEL_ERROR_ILLEGAL_COUNT`: a lock depth a non-recursive mutex cannot hold.
const SCE_KERNEL_ERROR_ILLEGAL_COUNT: u32 = 0x8002_000F;

/// `SCE_KERNEL_ERROR_INVALID_FLAGS` (`psp2/kernel/error.h`): a flag word outside the
/// values the call defines.
pub(super) const SCE_KERNEL_ERROR_INVALID_FLAGS: u32 = 0x8002_000A;

/// `SCE_KERNEL_MUTEX_ATTR_RECURSIVE`: the attribute bit a depth above one requires.
const SCE_KERNEL_MUTEX_ATTR_RECURSIVE: u32 = 0x02;

/// Unlock refusal codes (`psp2/kernel/error.h`): releasing a mutex the caller
/// does not own, and releasing more levels than the owner holds.
pub(super) const SCE_KERNEL_ERROR_MUTEX_UNLOCK_UDF: u32 = 0x8002_8144;
pub(super) const SCE_KERNEL_ERROR_MUTEX_NOT_OWNED: u32 = 0x8002_8146;
pub(super) const SCE_KERNEL_ERROR_LW_MUTEX_UNLOCK_UDF: u32 = 0x8002_8184;
pub(super) const SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED: u32 = 0x8002_8186;

/// What a sync operation needs from the scheduler: the clock, the calling thread, and the
/// queues a release feeds. Built per call by `sched!` from `VitaState`'s fields - borrows only,
/// so building one costs a few pointer copies.
pub(super) struct Sched<'a> {
    pub(super) now: u64,
    pub(super) current: i32,
    pub(super) wakes: &'a mut Vec<i32>,
    pub(super) causes: &'a mut Vec<(i32, i32, &'static str)>,
    pub(super) trace: bool,
    pub(super) resume_codes: &'a mut Vec<(i32, u32)>,
    pub(super) stat_writes: &'a mut Vec<(u32, u32)>,
}

impl Sched<'_> {
    /// Make `thid` runnable; with wake tracing on, note who released it and from where - the
    /// same record `push_wake!` keeps for the rest of the host.
    #[inline]
    fn wake(&mut self, thid: i32, site: &'static str) {
        if self.trace {
            self.causes.push((thid, self.current, site));
        }
        self.wakes.push(thid);
    }

    /// Owe `thid` an `r0` other than the pre-park one when it resumes.
    #[inline]
    fn resume_code(&mut self, thid: i32, code: u32) {
        self.resume_codes.push((thid, code));
    }

    /// Queue a guest word write to apply before the woken thread resumes.
    #[inline]
    fn stat_write(&mut self, addr: u32, value: u32) {
        self.stat_writes.push((addr, value));
    }

    /// Write a wait's remaining timeout through its timeout word.
    fn write_remaining(&mut self, addr: u32, deadline: Option<u64>) {
        if addr != 0
            && let Some(deadline) = deadline
        {
            let remaining = deadline.saturating_sub(self.now).min(u32::MAX as u64);
            self.stat_write(addr, remaining as u32);
        }
    }
}

/// [`Sched::wake`] at the call's own `file:line`.
macro_rules! wake {
    ($cx:expr, $thid:expr) => {
        $cx.wake($thid, *crate::site!())
    };
}

/// A live semaphore. The count is what the primitive runs on; the rest is what
/// `sceKernelGetSemaInfo` reports and what `sceKernelOpenSema` matches on, so it is
/// recorded at create time rather than reconstructed. `init`/`max` are the values the
/// guest asked for, not clamps we apply - the count is floored at 0 by the waiters and
/// the kernel does not police `max` on signal either.
struct SemaRec {
    uid: i32,
    /// The name passed to `sceKernelCreateSema`. Named semaphores are what
    /// `sceKernelOpenSema` resolves, so this is a lookup key, not just a label.
    name: String,
    attr: u32,
    init: i32,
    max: i32,
    count: i32,
}

/// A recursive mutex's state (preemptive mode only; the single-thread model needs none).
/// `waiters` are the threads parked in `sceKernelLockMutex`, in FIFO order.
///
/// # Ownership lives in the KERNEL MUTEX TABLE, not here - usually
/// Identity, owner and recursion depth are four words in the table
/// [`crate::vita::kmutex`] lays out inside the host-mirror block, so every reader sees
/// ONE copy. `owner`/`count` below are the fallback home for the mutexes that have no
/// entry: a run with no mirror block, and a uid that collides with a live entry is refused
/// one at create. Which
/// home applies is decided in one place, [`SyncObjects::mutex_in_table`], never guessed - two
/// homes that could both be live would be exactly the drift this table exists to end.
struct MutexRec {
    uid: i32,
    /// What the guest created it with, for `sceKernelGetMutexInfo` to hand back.
    name: String,
    attr: u32,
    init: i32,
    /// Owner while this mutex has no table entry; `None` if free. Unused otherwise.
    owner: Option<i32>,
    /// Recursion depth while this mutex has no table entry. Unused otherwise.
    count: i32,
    /// Parked lockers in FIFO order, each with its timed lock's deadline.
    waiters: Vec<MutexWaiter>,
}

/// One thread parked on a kernel mutex - see [`MutexRec::waiters`].
#[derive(Clone, Copy, Debug)]
struct MutexWaiter {
    thid: i32,
    deadline: Option<u64>,
    /// Recursion depth this waiter's lock asked for, granted whole on handoff.
    count: i32,
}

/// What the HOST still keeps for a lightweight mutex: the threads parked on it, in FIFO
/// order, and the work-area address that names it.
///
/// The ownership itself - identity, owner, recursion count - is NOT here. It lives in the
/// guest's own work area ([`crate::vita::lwwork`]), which is where the hardware keeps it
/// and what makes the uncontended take inlinable. Only the parked QUEUE stays host-side,
/// because a list of thread ids in arrival order is not something guest memory holds
/// usefully; its LENGTH is published into the work area so guest code can tell the case it
/// may serve itself from the case only the host can.
struct LwMutexRec {
    work: u32,
    /// Threads parked on this mutex in FIFO order, each with the virtual-clock deadline of
    /// its TIMED lock (`None` = wait forever).
    ///
    /// The deadline is not decoration: `sceKernelLockLwMutex(work, count, pTimeout)` takes a
    /// timeout, and a title that passes one has a path for the lock FAILING. Parking such a
    /// caller forever turns a lock it expected to give up on into a hang - measured on a
    /// retail title whose display thread holds this mutex while it idles, so the timed lock
    /// its main thread takes to post work is the only way either of them ever moves again.
    waiters: Vec<LwMutexWaiter>,
    /// What `sceKernelCreateLwMutex` was given - `(name, attr, initCount)` - for
    /// `sceKernelGetLwMutexInfo` to hand back. Empty/zero for an ADOPTED work area.
    meta: (String, u32, i32),
    /// Whether `meta` came from a create call. An adopted static work area has
    /// no known attr, so the recursive rule cannot be enforced against it.
    created: bool,
}

/// One thread parked on a lightweight mutex - see [`LwMutexRec::waiters`].
#[derive(Clone, Copy, Debug)]
struct LwMutexWaiter {
    thid: i32,
    deadline: Option<u64>,
    /// Recursion depth this waiter's lock asked for, granted whole on handoff.
    count: i32,
}

/// A condition variable's state (preemptive mode only). `mutex` is the associated
/// mutex it releases on wait and re-acquires on wake; `waiters` are the threads
/// parked in `sceKernelWaitCond` in FIFO order, each with an optional virtual-clock
/// `deadline` for a timed wait (`None` = wait forever). A condition variable has no
/// memory: a signal with no waiter is lost.
struct CondRec {
    uid: i32,
    /// Creation name and attributes, kept for `sceKernelOpenCond`.
    name: String,
    attr: u32,
    mutex: i32,
    waiters: Vec<CondWaiter>,
}

/// A thread parked in `sceKernelWaitCond`: which thread and an optional virtual-clock
/// deadline (`Some` for a timed wait, woken by a signal or when the clock reaches it;
/// `None` for an infinite wait). A timed-out cond wait still re-acquires the mutex
/// before it resumes (see [`VitaState::advance_time_to`]).
struct CondWaiter {
    thid: i32,
    deadline: Option<u64>,
    callback: bool,
    timeout_addr: u32,
}

/// A thread parked in `sceKernelWaitSema`: which semaphore, which thread, how many
/// signals it still needs, and an optional virtual-clock `deadline` for a timed wait
/// (`None` = wait forever). It is released (and the count consumed) when a signal
/// makes `need` available, or woken with `SCE_KERNEL_ERROR_WAIT_TIMEOUT` when the
/// deadline passes.
struct SemaWaiter {
    uid: i32,
    thid: i32,
    need: i32,
    deadline: Option<u64>,
    callback: bool,
    timeout_addr: u32,
    /// Clock and its sources `(clock, quanta, wall, idle)` when the wait began - so a wait that
    /// TIMES OUT can say what produced the guest time it waited through. See
    /// [`timed_out_waits`].
    began: (u64, u64, u64, u64),
}

/// A reader/writer lock (`sceKernelCreateRWLock`). Host-resident: there is no inline fast
/// path for it, so every take and release is a host call and this record is the one home of
/// its state.
struct RwLockRec {
    uid: i32,
    name: String,
    attr: u32,
    /// The thread holding it for WRITING and its recursion depth.
    writer: Option<i32>,
    write_count: u32,
    /// The threads holding it for READING, each with its own recursion depth.
    readers: Vec<(i32, u32)>,
    /// Parked lockers, FIFO. See [`SyncObjects::rwlock_grant`] for the order they are let in.
    waiters: Vec<RwWaiter>,
}

/// A thread parked in `sceKernelLockReadRWLock` / `sceKernelLockWriteRWLock`.
struct RwWaiter {
    thid: i32,
    write: bool,
    deadline: Option<u64>,
}

/// What a reader/writer lock operation answers, before the guest-facing error code is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RwLockResult {
    /// Taken (or released) now.
    Done,
    /// The lock is held in a way that excludes this caller: park it (or, for a try-lock, refuse).
    Busy,
    /// No reader/writer lock has this uid.
    Unknown,
    /// A NON-recursive lock re-taken by a thread that already holds it.
    Recursive,
    /// A release by a thread that does not hold it in that mode.
    NotOwned,
}

/// A thread parked in `sceKernelReceiveMsgPipe` until the pipe holds what it asked for.
/// `full`: the FULL mode wants all `size` bytes; otherwise (ASAP) any bytes will do. The
/// destination is the segment list the receive named - one segment for the plain form, the
/// caller's `{ message, size }` entries for the vector form - filled in order.
struct MsgPipeWaiter {
    uid: i32,
    thid: i32,
    segs: Vec<(u32, u32)>,
    size: u32,
    full: bool,
    result: u32,
    deadline: Option<u64>,
}

/// A thread parked in `sceKernelWaitEventFlag`: which flag, which thread, the bit
/// pattern and wait mode it asked for, the guest address of its `outBits`
/// out-parameter (0 = NULL), and an optional virtual-clock deadline for a timed
/// wait. Released when a `sceKernelSetEventFlag` satisfies the pattern (the match
/// pattern is then written through `out_addr` via the pending stat-write channel)
/// or the deadline passes.
#[derive(Clone, Copy)]
pub(super) struct EvfWaiter {
    pub(super) uid: i32,
    pub(super) thid: i32,
    pub(super) bits: u32,
    pub(super) mode: u32,
    pub(super) out_addr: u32,
    pub(super) deadline: Option<u64>,
    /// A SIMPLE EVENT wait's `SceUInt64 *pUserData`: the event's user data is written there
    /// at the match. Zero for an event-flag wait.
    pub(super) user_data_addr: u32,
    /// A `sceKernelWaitEvent` wait's `SceUInt32 *pTimeout`, which receives the
    /// remaining duration when the blocked wait returns. Zero otherwise.
    pub(super) timeout_addr: u32,
    /// A `sceKernelWaitEvent` wait, whose result is the matched bits only.
    /// An event-flag wait reports the pattern at match instead.
    pub(super) event_wait: bool,
    /// A `...CB` wait: a callback notification interrupts it, runs, and the
    /// wait then resumes instead of returning.
    pub(super) callback: bool,
}

/// Which wait a `...CB` delivery interrupted. The waiter leaves its queue
/// while the callback runs and the wait is re-examined afterward, so queue
/// position and transient signals are not preserved across delivery.
#[derive(Clone, Copy)]
pub(super) enum CbWaitKind {
    Event(EvfWaiter),
    Sema { uid: i32, need: i32, timeout_addr: u32 },
    Cond { uid: i32, mutex: i32, timeout_addr: u32 },
    Thread { target: i32, stat: u32, timeout_addr: u32 },
}

impl CbWaitKind {
    /// The sync object uid this wait names.
    pub(super) fn uid(&self) -> i32 {
        match *self {
            CbWaitKind::Event(w) => w.uid,
            CbWaitKind::Sema { uid, .. } | CbWaitKind::Cond { uid, .. } => uid,
            CbWaitKind::Thread { target, .. } => target,
        }
    }
}

/// A `...CB` wait interrupted for callback delivery, resumed when the
/// delivery thread ends. The waiter is off its object's queue during
/// delivery, so a set, pulse, signal, cancel or delete in that window
/// does not see it; one absolute `deadline` covers the whole call,
/// delivery included, and the object is re-examined afterward.
pub(super) struct CbWaitResume {
    pub(super) delivery: i32,
    pub(super) owner: i32,
    pub(super) kind: CbWaitKind,
    pub(super) deadline: Option<u64>,
    /// Pattern captured when an event flag is deleted during delivery.
    pub(super) deleted_pattern: Option<u32>,
}

/// A parked `...CB` wait taken out of its queue for callback interruption,
/// with its queue index so a delivery that cannot start restores it.
pub(super) enum CbParked {
    Event(EvfWaiter, usize),
    Sema { uid: i32, need: i32, timeout_addr: u32, deadline: Option<u64>, index: usize, began: (u64, u64, u64, u64) },
    Cond { uid: i32, mutex: i32, timeout_addr: u32, deadline: Option<u64>, index: usize },
}

/// A thread parked joining another (`sceKernelWaitThreadEnd`), or an owner
/// parked joining its callback delivery thread (`callback: false`).
#[derive(Clone, Copy)]
pub(super) struct JoinWaiter {
    pub(super) waiter: i32,
    pub(super) target: i32,
    pub(super) stat: u32,
    pub(super) callback: bool,
    pub(super) deadline: Option<u64>,
    pub(super) timeout_addr: u32,
}

/// Queue a blocked event wait's remaining timeout, if it gave one.
fn write_event_remaining(cx: &mut Sched, w: &EvfWaiter) {
    if w.timeout_addr != 0
        && let Some(deadline) = w.deadline
    {
        let remaining = u32::try_from(deadline.saturating_sub(cx.now)).unwrap_or(u32::MAX);
        cx.stat_write(w.timeout_addr, remaining);
    }
}

/// The result a waiter released by deletion reports: an event wait gets
/// `SCE_KERNEL_EVENT_ERROR`, an event-flag wait gets the pattern current
/// at deletion through `outBits`.
pub(super) fn event_delete_result(w: &EvfWaiter, pattern: u32) -> u32 {
    if w.event_wait {
        SCE_KERNEL_EVENT_ERROR
    } else {
        pattern
    }
}

/// Queue an event wait's error result and zeroed user data for its wake.
fn write_event_error_result(cx: &mut Sched, w: &EvfWaiter) {
    if w.out_addr != 0 {
        cx.stat_write(w.out_addr, SCE_KERNEL_EVENT_ERROR);
    }
    if w.user_data_addr != 0 {
        cx.stat_write(w.user_data_addr, 0);
        cx.stat_write(w.user_data_addr + 4, 0);
    }
}

/// Queue a deleted wait's result for its wake.
fn write_event_delete_result(cx: &mut Sched, w: &EvfWaiter, pattern: u32) {
    if w.event_wait {
        write_event_error_result(cx, w);
    } else if w.out_addr != 0 {
        cx.stat_write(w.out_addr, event_delete_result(w, pattern));
    }
}

/// The result pattern a satisfied waiter reports.
fn waiter_result(w: &EvfWaiter, pattern: u32) -> u32 {
    if w.event_wait {
        pattern & w.bits
    } else {
        pattern
    }
}

/// The expiry gate's resting value: no timed waiter, so no
/// sweep is owed until an insertion lowers it.
struct TimedWaitGate(u64);

impl Default for TimedWaitGate {
    fn default() -> Self {
        Self(u64::MAX)
    }
}

/// Every kernel synchronization object and every thread parked on one. See the module docs.
#[derive(Default)]
pub(super) struct SyncObjects {
    // Synchronization objects. Bring-up model: one thread of control (workers run
    // synchronously to completion), so nothing ever actually blocks; a semaphore's
    // count and an event flag's bit pattern are still tracked so their observable
    // state is faithful for single-thread use (guarding data, wait-then-read).
    semaphores: Vec<SemaRec>,
    event_flags: Vec<(i32, u32)>,
    /// The guest's own name for each event flag, for REPORTS only (see
    /// [`create_event_flag`](VitaState::create_event_flag)). Kept beside `event_flags` rather
    /// than in it so no waiter/set path pays for a string it never reads.
    event_flag_names: std::collections::BTreeMap<i32, String>,
    /// Each event flag's creation `(attr, initPattern)`, for `sceKernelGetEventFlagInfo`. Kept
    /// beside `event_flags` for the same reason as the names.
    event_flag_params: std::collections::BTreeMap<i32, (u32, u32)>,
    mutexes: Vec<MutexRec>,
    rwlocks: Vec<RwLockRec>,
    lwmutexes: Vec<LwMutexRec>,
    /// Work areas whose lightweight mutex was deleted. Deletion clears the
    /// identity stamp, which alone would read as a never-created static
    /// mutex and be re-adopted on the next lock; this record is what makes
    /// a deleted mutex report unknown until it is created again.
    deleted_lwmutexes: Vec<u32>,
    /// Lightweight-mutex handoffs decided where no guest memory was reachable, settled by
    /// [`resolve_deferred_lwmutex`](VitaState::resolve_deferred_lwmutex) before the next
    /// resume. `(work area, thread to give it to)`.
    pending_lwmutex_acquires: Vec<(u32, i32)>,
    /// The same deferral for HEAVYWEIGHT mutexes: `(mutex uid, thread)` pairs a timed-out
    /// `sceKernelWaitCond` owes, settled by
    /// [`resolve_deferred_lwmutex`](VitaState::resolve_deferred_lwmutex) before the next
    /// resume, because deciding them reads the kernel mutex table in guest memory.
    pending_mutex_acquires: Vec<(i32, i32)>,
    conds: Vec<CondRec>,
    sema_waiters: Vec<SemaWaiter>,
    evf_waiters: Vec<EvfWaiter>,
    /// Guest address of the KERNEL MUTEX TABLE - the run of words behind the mirrored slots
    /// in the host-mirror block, laid out by [`crate::vita::kmutex`]. Zero when this build
    /// reserved no block (nothing inlined a mirror read), and then every kernel mutex keeps
    /// its ownership on the host exactly as it did before the table existed.
    mutex_table: u32,
    /// Message pipes by uid: a byte FIFO each.
    msg_pipes: std::collections::BTreeMap<i32, std::collections::VecDeque<u8>>,
    /// Each message pipe's creation `(name, attr, bufSize)`, for open and info.
    msg_pipe_params: std::collections::BTreeMap<i32, (String, u32, u32)>,
    /// Simple events: `uid -> (attr, user data)`. The pattern and the waiters are the event
    /// flag's own (`event_flags`, `evf_waiters`) - see [`VitaState::create_simple_event`].
    simple_events: std::collections::HashMap<i32, (u32, u64)>,
    /// Receivers parked on a message pipe, FIFO. See [`MsgPipeWaiter`].
    msgpipe_waiters: Vec<MsgPipeWaiter>,
    /// Threads parked in `sceKernelWaitLwCond`, as `(thread id, cond work address,
    /// wake deadline)`. `deadline` is `Some(virtual_us)` for a timed wait (woken by
    /// a signal or when the clock reaches it) or `None` for an infinite wait (only a
    /// signal wakes it). Keyed by the cond's guest work pointer, since lightweight
    /// objects have no kernel handle. See the scheduler's idle-time advance.
    lwcond_waiters: Vec<(i32, u32, Option<u64>)>,
    /// Each lightweight condition variable's associated lightweight mutex, as `(cond
    /// work address, mutex work address)`, recorded at `sceKernelCreateLwCond` (which
    /// is handed the `SceKernelLwMutexWork*` it binds to). `sceKernelWaitLwCond`
    /// atomically releases this mutex as it parks and re-acquires it before the woken
    /// thread runs - exactly like the heavyweight cond/mutex pair. Without it a thread
    /// would hold the mutex across the wait and deadlock any thread that then locks it.
    lwcond_mutex: Vec<(u32, u32)>,
    /// Each lightweight cond's creation `(name, attr)`, for `sceKernelGetLwCondInfo`.
    /// Kept beside `lwcond_mutex` so no wait/signal path pays for a string it never reads.
    lwcond_meta: Vec<(u32, String, u32)>,
    /// Opened UIDs: `(alias, creating uid)` for every `sceKernelOpen*` on a
    /// sync object. Each open mints its own UID for the same object, as
    /// timers already do; records stay keyed by the creating uid and every
    /// entry point resolves an alias to it.
    uid_aliases: Vec<(i32, i32)>,
    /// Creating UIDs already deleted while opened UIDs keep the object live.
    /// The deleted UID itself is unknown to the guest from then on.
    closed_creating: Vec<i32>,
    /// Earliest deadline among timed waiters, gating the expiry
    /// sweeps: the clock advances on every scheduler resume, and
    /// sweeping every sync record each time costs in proportion
    /// to the objects ever created, not the waiters parked.
    /// Insertions only lower it; a sweep that runs recomputes
    /// it exactly, so a waiter released early leaves it stale
    /// low for one sweep and never stale high.
    next_timed_wait_us: TimedWaitGate,
    /// A `...CB` waiter may be parked: set by every callback
    /// waiter insertion, cleared by an owners scan that finds
    /// none. The poll runs on every clock advance; without
    /// this it scans every cond record and allocates the
    /// owners list to learn nobody is waiting.
    cb_waiters_maybe: std::cell::Cell<bool>,
}

/// The index of `uid` in a UID-sorted table (see the UID tables note
/// in [`SyncObjects`]), or `None` when no record carries it.
fn uid_index<T>(table: &[T], uid: i32, key: impl Fn(&T) -> i32) -> Option<usize> {
    table.binary_search_by_key(&uid, key).ok()
}

/// Insert `rec` keeping `table` sorted by its UID key. Creation is
/// rare next to the lookups this serves, and with monotonic UIDs the
/// insertion point is the end, so this is an append in production.
fn insert_sorted<T>(table: &mut Vec<T>, rec: T, key: impl Fn(&T) -> i32) {
    let at = table.partition_point(|r| key(r) <= key(&rec));
    table.insert(at, rec);
}

impl SyncObjects {
    /// `SCE_KERNEL_RW_LOCK_ATTR_RECURSIVE`. vitasdk names no RW-lock attribute bits; this is the
    /// mutex family's `SCE_KERNEL_MUTEX_ATTR_RECURSIVE`, which the kernel's attribute words share.
    const RWLOCK_ATTR_RECURSIVE: u32 = 0x02;

    /// SceEventFlagWaitTypes: OR (any requested bit) vs the default AND (all of
    /// them), plus the two clear-on-match ops.
    const EVF_WAITOR: u32 = 1;
    const EVF_WAITCLEAR: u32 = 2;
    const EVF_WAITCLEAR_PAT: u32 = 4;

    /// `attr` bit of a simple event read as AUTO-RESET. A fighting title creates its task events with
    /// exactly this bit and uses each as a one-shot wake between a producer and one waiter.
    pub(super) const SIMPLE_EVENT_AUTO_RESET: u32 = 0x100;

    // UID tables
    //
    // Every table keyed by a kernel UID - semaphores, mutexes, conds,
    // rwlocks, event flags, opened-UID aliases, and the closed-creating
    // set - is kept sorted by that UID, and creation inserts at the
    // sorted position. Production UIDs are handed out monotonically, so
    // the insertion is an append there; keeping the invariant at
    // creation rather than resting on the allocator is what lets every
    // lookup below binary-search instead of scanning. A dispatched sync
    // call used to walk its table once per question it asked (exists,
    // recursive, owner, depth, the take itself), so its cost grew with
    // every object the title had ever created; measured on the bench
    // harness, lock+unlock of the last of 200 mutexes cost five times
    // the same pair on the only mutex. Deletion removes one record and
    // keeps the rest sorted. Name lookups (`*_by_name`, at open time
    // only) still scan, as do the work-address-keyed lightweight tables.

    fn sema_index(&self, uid: i32) -> Option<usize> {
        uid_index(&self.semaphores, uid, |s| s.uid)
    }
    fn sema_rec(&self, uid: i32) -> Option<&SemaRec> {
        self.sema_index(uid).map(|i| &self.semaphores[i])
    }
    fn sema_rec_mut(&mut self, uid: i32) -> Option<&mut SemaRec> {
        let i = self.sema_index(uid)?;
        Some(&mut self.semaphores[i])
    }
    fn mutex_index(&self, uid: i32) -> Option<usize> {
        uid_index(&self.mutexes, uid, |m| m.uid)
    }
    fn mutex_rec(&self, uid: i32) -> Option<&MutexRec> {
        self.mutex_index(uid).map(|i| &self.mutexes[i])
    }
    fn mutex_rec_mut(&mut self, uid: i32) -> Option<&mut MutexRec> {
        let i = self.mutex_index(uid)?;
        Some(&mut self.mutexes[i])
    }
    fn cond_index(&self, uid: i32) -> Option<usize> {
        uid_index(&self.conds, uid, |c| c.uid)
    }
    fn cond_rec(&self, uid: i32) -> Option<&CondRec> {
        self.cond_index(uid).map(|i| &self.conds[i])
    }
    fn cond_rec_mut(&mut self, uid: i32) -> Option<&mut CondRec> {
        let i = self.cond_index(uid)?;
        Some(&mut self.conds[i])
    }
    fn rwlock_index(&self, uid: i32) -> Option<usize> {
        uid_index(&self.rwlocks, uid, |l| l.uid)
    }
    fn rwlock_rec(&self, uid: i32) -> Option<&RwLockRec> {
        self.rwlock_index(uid).map(|i| &self.rwlocks[i])
    }
    fn rwlock_rec_mut(&mut self, uid: i32) -> Option<&mut RwLockRec> {
        let i = self.rwlock_index(uid)?;
        Some(&mut self.rwlocks[i])
    }
    fn evf_index(&self, uid: i32) -> Option<usize> {
        uid_index(&self.event_flags, uid, |&(u, _)| u)
    }
    fn evf_rec(&self, uid: i32) -> Option<&(i32, u32)> {
        self.evf_index(uid).map(|i| &self.event_flags[i])
    }
    fn evf_rec_mut(&mut self, uid: i32) -> Option<&mut (i32, u32)> {
        let i = self.evf_index(uid)?;
        Some(&mut self.event_flags[i])
    }
    fn alias_index(&self, uid: i32) -> Option<usize> {
        uid_index(&self.uid_aliases, uid, |&(alias, _)| alias)
    }

    // UID references

    /// The creating uid an opened `uid` names; any other uid is itself.
    pub(super) fn resolve_uid(&self, uid: i32) -> i32 {
        self.alias_index(uid)
            .map_or(uid, |i| self.uid_aliases[i].1)
    }

    /// A guest-supplied uid as the object it names, or -1 when it is a
    /// creating uid already deleted under its opened UIDs.
    pub(super) fn guest_uid(&self, uid: i32) -> i32 {
        if self.closed_creating.binary_search(&uid).is_ok() {
            -1
        } else {
            self.resolve_uid(uid)
        }
    }

    /// The opened attribute bit `uid` contributes to an info report: set
    /// for an opened UID, clear for the creating one.
    fn uid_attr(&self, uid: i32) -> u32 {
        if self.alias_index(uid).is_some() {
            UID_ATTR_OPENED
        } else {
            0
        }
    }

    /// Whether `uid` is an opened UID. Delete ends the creating UID and
    /// close ends an opened one; each refuses the other kind.
    pub(super) fn is_opened_uid(&self, uid: i32) -> bool {
        self.alias_index(uid).is_some()
    }

    /// Whether `uid` is a creating UID still live: not opened, and not
    /// already deleted under its opened UIDs.
    pub(super) fn is_creator_uid(&self, uid: i32) -> bool {
        !self.is_opened_uid(uid) && !self.closed_creating.binary_search(&uid).is_ok()
    }

    /// Record `alias` as an opened UID of the object created as `canonical`.
    pub(super) fn register_alias(&mut self, canonical: i32, alias: i32) {
        insert_sorted(&mut self.uid_aliases, (alias, canonical), |&(a, _)| a);
    }

    /// Release the one reference `uid` is: `(creating uid, was it the last)`.
    /// The caller has already verified `uid` names a live object of its
    /// family; `None` when this UID was already ended.
    pub(super) fn take_reference(&mut self, uid: i32) -> Option<(i32, bool)> {
        if let Some(idx) = self.alias_index(uid) {
            let (_, canonical) = self.uid_aliases.remove(idx);
            let last = !self.uid_aliases.iter().any(|(_, c)| *c == canonical)
                && self.closed_creating.binary_search(&canonical).is_ok();
            return Some((canonical, last));
        }
        if self.closed_creating.binary_search(&uid).is_ok() {
            return None;
        }
        if self.uid_aliases.iter().any(|(_, c)| *c == uid) {
            insert_sorted(&mut self.closed_creating, uid, |&c| c);
            Some((uid, false))
        } else {
            Some((uid, true))
        }
    }

    /// Drop every reference record of a destroyed object.
    fn forget_references(&mut self, canonical: i32) {
        self.uid_aliases.retain(|(_, c)| *c != canonical);
        self.closed_creating.retain(|c| *c != canonical);
    }

    // semaphores

    pub(super) fn create_sema(&mut self, uid: i32, name: &str, attr: u32, init: i32, max: i32) {
        insert_sorted(
            &mut self.semaphores,
            SemaRec {
                uid,
                name: name.to_string(),
                attr,
                init,
                max,
                count: init,
            },
            |s| s.uid,
        );
    }

    pub(super) fn sema_exists(&self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.sema_index(uid).is_some()
    }

    pub(super) fn sema_by_name(&self, name: &str) -> Option<i32> {
        if name.is_empty() {
            return None;
        }
        self.semaphores
            .iter()
            .find(|s| s.name == name && s.attr & SCE_KERNEL_ATTR_OPENABLE != 0)
            .map(|s| s.uid)
    }

    pub(super) fn sema_info(&self, uid: i32) -> Option<(&str, u32, i32, i32, i32, i32)> {
        let opened = self.uid_attr(uid);
        let uid = self.resolve_uid(uid);
        let s = self.sema_rec(uid)?;
        let waiting = self.sema_waiters.iter().filter(|w| w.uid == uid).count() as i32;
        Some((
            s.name.as_str(),
            s.attr | opened,
            s.init,
            s.count,
            s.max,
            waiting,
        ))
    }

    pub(super) fn sema_signal_overflows(&self, uid: i32, n: i32) -> Option<bool> {
        let uid = self.resolve_uid(uid);
        let s = self.sema_rec(uid)?;
        Some(s.count.saturating_add(n) > s.max)
    }

    pub(super) fn sema_try_acquire(&mut self, uid: i32, need: i32) -> bool {
        let uid = self.resolve_uid(uid);
        if let Some(s) = self.sema_rec_mut(uid)
            && s.count >= need
        {
            s.count -= need;
            return true;
        }
        false
    }

    pub(super) fn sema_wait(&mut self, uid: i32, n: i32) {
        let uid = self.resolve_uid(uid);
        if let Some(s) = self.sema_rec_mut(uid) {
            s.count = (s.count - n).max(0);
        }
    }

    pub(super) fn sema_signal(&mut self, uid: i32, n: i32) {
        let uid = self.resolve_uid(uid);
        if let Some(s) = self.sema_rec_mut(uid) {
            s.count += n;
        }
    }

    /// Park `thid` for `need` signals on `uid`; `began` is the clock and its sources now.
    pub(super) fn sema_block(
        &mut self,
        uid: i32,
        thid: i32,
        need: i32,
        deadline: Option<u64>,
        began: (u64, u64, u64, u64),
        callback: bool,
        timeout_addr: u32,
    ) {
        let uid = self.resolve_uid(uid);
        self.note_parked_waiter(deadline, callback);
        self.sema_waiters.push(SemaWaiter {
            uid,
            thid,
            need,
            deadline,
            callback,
            timeout_addr,
            began,
        });
    }

    /// Reinsert a sema waiter at its old queue index (delivery rollback).
    pub(super) fn sema_reinsert(&mut self, thid: i32, index: usize, parked: CbParked) {
        if let CbParked::Sema { uid, need, timeout_addr, deadline, began, .. } = parked {
            self.note_parked_waiter(deadline, true);
            let index = index.min(self.sema_waiters.len());
            self.sema_waiters.insert(index, SemaWaiter {
                uid,
                thid,
                need,
                deadline,
                callback: true,
                timeout_addr,
                began,
                },
            );
        }
    }

    /// Signal and release satisfied waiters.
    pub(super) fn sema_signal_wake(&mut self, cx: &mut Sched, uid: i32, n: i32) {
        let uid = self.resolve_uid(uid);
        self.sema_signal(uid, n);
        loop {
            let count = self.sema_rec(uid)
                .map(|s| s.count)
                .unwrap_or(0);
            // The first waiter on this semaphore whose need the count can meet.
            let next = self
                .sema_waiters
                .iter()
                .position(|w| w.uid == uid && w.need <= count);
            let Some(idx) = next else { break };
            let w = self.sema_waiters.remove(idx);
            self.sema_signal(uid, -w.need); // consume the count for the woken waiter
            cx.write_remaining(w.timeout_addr, w.deadline);
            wake!(cx, w.thid);
        }
    }

    /// Cancel: release every waiter with `SCE_KERNEL_ERROR_WAIT_CANCEL` and
    /// reset the count (a negative `set_count` restores the initial count).
    /// Returns the waiter count, or `None` for an unknown uid.
    pub(super) fn sema_cancel(&mut self, cx: &mut Sched, uid: i32, set_count: i32) -> Option<i32> {
        let uid = self.resolve_uid(uid);
        let s = self.sema_rec_mut(uid)?;
        s.count = if set_count < 0 { s.init } else { set_count };
        let mut waiters = Vec::new();
        self.sema_waiters.retain(|w| {
            if w.uid == uid {
                waiters.push((w.thid, w.timeout_addr, w.deadline));
                false
            } else {
                true
            }
        });
        let count = waiters.len() as i32;
        for (thid, timeout_addr, deadline) in waiters {
            cx.write_remaining(timeout_addr, deadline);
            wake!(cx, thid);
            cx.resume_code(thid, SCE_KERNEL_ERROR_WAIT_CANCEL);
        }
        Some(count)
    }

    /// Destroy semaphore `uid`: drop the record (so the name no longer resolves and
    /// later operations report the id unknown) and release every parked waiter with
    /// `SCE_KERNEL_ERROR_WAIT_DELETE`. `false` for an unknown uid.
    pub(super) fn delete_sema(&mut self, cx: &mut Sched, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        let Some(idx) = self.sema_index(uid) else {
            return false;
        };
        self.semaphores.remove(idx);
        let mut waiters = Vec::new();
        self.sema_waiters.retain(|w| {
            if w.uid == uid {
                waiters.push((w.thid, w.timeout_addr, w.deadline));
                false
            } else {
                true
            }
        });
        for (thid, timeout_addr, deadline) in waiters {
            cx.write_remaining(timeout_addr, deadline);
            wake!(cx, thid);
            cx.resume_code(thid, SCE_KERNEL_ERROR_WAIT_DELETE);
        }
        self.forget_references(uid);
        true
    }

    // heavyweight mutexes

    pub(super) fn set_mutex_table(&mut self, addr: u32) {
        self.mutex_table = addr;
    }

    pub(super) fn mutex_table(&self) -> u32 {
        self.mutex_table
    }

    /// Where mutex `uid`'s ownership lives: `true` when the KERNEL MUTEX TABLE holds it,
    /// `false` when it is host-resident in its [`MutexRec`].
    ///
    /// Asked at the top of every operation and threaded through rather than re-derived: the two
    /// homes must never both be written for one mutex, and the way to guarantee that is for one
    /// question to decide it.
    fn mutex_in_table(&self, w: &dyn GuestWords, uid: i32) -> bool {
        crate::vita::kmutex::owns_entry(w, self.mutex_table, uid)
    }

    /// The owning thread of `uid`, or `None` while it is free.
    fn mutex_owner(&self, w: &dyn GuestWords, uid: i32) -> Option<i32> {
        if self.mutex_in_table(w, uid) {
            return crate::vita::kmutex::owner(w, self.mutex_table, uid);
        }
        self.mutex_rec(uid)
            .and_then(|m| m.owner)
    }

    /// Take `uid` for `thid`: claim the count, then name the
    /// owner, adding `count` recursion levels. One attempt,
    /// never a spin: false when held by another or a parallel
    /// take won the count first - the caller parks behind the
    /// holder that beat it. Callers validate `count >= 1`
    /// and that the depth cannot overflow.
    fn mutex_take(&mut self, w: &mut dyn GuestWords, uid: i32, thid: i32, count: i32) -> bool {
        use crate::vita::kmutex;
        if self.mutex_in_table(w, uid) {
            let n = kmutex::count(w, self.mutex_table, uid);
            if n == 0 {
                // CAS the free count, as the fast take does:
                // a plain store would clobber a parallel
                // fast take and leave two holders.
                if kmutex::cas_count(w, self.mutex_table, uid, 0, count) != 0 {
                    return false;
                }
                kmutex::set_owner(w, self.mutex_table, uid, thid);
                return true;
            }
            if kmutex::owner(w, self.mutex_table, uid) != Some(thid) {
                return false;
            }
            // Recursion: only the owner changes a held count.
            kmutex::set_count(w, self.mutex_table, uid, n + count);
            return true;
        }
        if let Some(m) = self.mutex_rec_mut(uid) {
            if m.count != 0 && m.owner != Some(thid) {
                return false;
            }
            m.owner = Some(thid);
            m.count += count;
        }
        true
    }

    /// Take `uid` for `thid`, or park it on the waiter queue:
    /// true when taken, false when parked (the caller blocks
    /// or defers the wake). Finite by construction - one take
    /// attempt, queue and publish, one more attempt, park -
    /// where the old publish-recheck loop could spin under
    /// the host lock for as long as barging holders kept
    /// flipping the count, republishing waiters=0 on every
    /// cycle and reopening the fast path over the queue.
    ///
    /// No lost wakeup: the publication is never reopened
    /// while the park decision stands. A release completing
    /// before the second attempt frees the count for it (or
    /// a barger claims it and holds, with the publication
    /// standing over it); a release after the publication
    /// either rechecks waiters nonzero and restores for the
    /// host handoff (the Dekker pair) or is itself the host
    /// unlock that hands to the queue head. The second
    /// attempt losing its CAS is itself proof a holder
    /// stands whose release must pass one of those two.
    fn mutex_take_or_park(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        thid: i32,
        count: i32,
        deadline: Option<u64>,
    ) -> bool {
        if self.mutex_take(w, uid, thid, count) {
            return true;
        }
        self.note_parked_waiter(deadline, false);
        if let Some(m) = self.mutex_rec_mut(uid) {
            m.waiters.push(MutexWaiter {
                thid,
                deadline,
                count,
            });
        }
        self.mutex_publish_waiters(w, uid);
        if !self.mutex_take(w, uid, thid, count) {
            return false;
        }
        // Taken over our own queue entry: drop it and publish
        // what remains, which is exact now that we hold it.
        if let Some(m) = self.mutex_rec_mut(uid)
            && let Some(pos) = m.waiters.iter().rposition(|x| x.thid == thid)
        {
            m.waiters.remove(pos);
        }
        self.mutex_publish_waiters(w, uid);
        true
    }

    /// Current recursion depth of `uid` in whichever home holds it.
    fn mutex_depth(&self, w: &dyn GuestWords, uid: i32) -> i32 {
        if self.mutex_in_table(w, uid) {
            return crate::vita::kmutex::count(w, self.mutex_table, uid);
        }
        self.mutex_rec(uid)
            .map_or(0, |m| m.count)
    }

    /// Publish `uid`'s parked-waiter COUNT into its table entry, so the emitted form can see
    /// that somebody is waiting and stay off its fast path. A no-op for a host-resident mutex.
    fn mutex_publish_waiters(&mut self, w: &mut dyn GuestWords, uid: i32) {
        if !self.mutex_in_table(w, uid) {
            return;
        }
        let n = self.mutex_rec(uid)
            .map_or(0, |m| m.waiters.len());
        crate::vita::kmutex::set_waiters(w, self.mutex_table, uid, n);
    }

    /// Move `uid`'s ownership home from its table entry to its
    /// record and free the entry. For a creating uid deleted
    /// under its opened uids: the entry names the dead uid, and
    /// the fast form reads that name at face value, so the
    /// mutex spends the rest of its life host-resident - the
    /// collision fallback shape. A no-op when already there.
    pub(super) fn mutex_evacuate_table(&mut self, w: &mut dyn GuestWords, uid: i32) {
        if !self.mutex_in_table(w, uid) {
            return;
        }
        let owner = crate::vita::kmutex::owner(w, self.mutex_table, uid);
        let count = crate::vita::kmutex::count(w, self.mutex_table, uid);
        if let Some(m) = self.mutex_rec_mut(uid) {
            m.owner = owner;
            m.count = count;
        }
        crate::vita::kmutex::release(w, self.mutex_table, uid);
    }

    pub(super) fn create_mutex(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        name: &str,
        attr: u32,
        init: i32,
        creator: Option<i32>,
    ) {
        // `initCount` is a depth the CREATING thread already holds, not a label:
        // a mutex created with it is contended for everyone else until the
        // creator releases that many levels. The handler refused a negative
        // count, and a depth above one without the recursive attribute.
        // `creator` is `None` in the single-thread model, where ownership is
        // not tracked and the depth must not be seeded.
        let held = if creator.is_some() { init.max(0) } else { 0 };
        crate::vita::kmutex::claim(w, self.mutex_table, uid);
        // Seed exactly one home: the table when claimed, the record otherwise.
        // Writing both would freeze the host copy at the creation depth while
        // every later take/release writes only the table.
        let in_table = crate::vita::kmutex::owns_entry(w, self.mutex_table, uid);
        if held > 0 && in_table {
            crate::vita::kmutex::set_owner(w, self.mutex_table, uid, creator.unwrap());
            crate::vita::kmutex::set_count(w, self.mutex_table, uid, held);
        }
        insert_sorted(&mut self.mutexes, MutexRec {
            uid,
            name: name.to_string(),
            attr,
            init,
            owner: if in_table {
                None
            } else {
                creator.filter(|_| held > 0)
            },
            count: if in_table { 0 } else { held },
            waiters: Vec::new(),
            },
            |m| m.uid,
        );
    }

    pub(super) fn mutex_info(
        &self,
        w: &dyn GuestWords,
        uid: i32,
    ) -> Option<(String, u32, i32, i32, i32, i32)> {
        let opened = self.uid_attr(uid);
        let uid = self.resolve_uid(uid);
        let m = self.mutex_rec(uid)?;
        let count = if self.mutex_in_table(w, uid) {
            crate::vita::kmutex::count(w, self.mutex_table, uid)
        } else {
            m.count
        };
        let owner = self.mutex_owner(w, uid).unwrap_or(0);
        Some((
            m.name.clone(),
            m.attr | opened,
            m.init,
            count,
            owner,
            m.waiters.len() as i32,
        ))
    }

    pub(super) fn mutex_exists(&self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.mutex_index(uid).is_some()
    }

    /// Whether mutex `uid` was created with the recursive attribute.
    pub(super) fn mutex_recursive(&self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.mutex_rec(uid)
            .is_some_and(|m| m.attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE != 0)
    }

    /// Whether `cur` currently owns mutex `uid`.
    pub(super) fn mutex_owned_by(&self, w: &dyn GuestWords, uid: i32, cur: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.mutex_owner(w, uid) == Some(cur)
    }

    pub(super) fn mutex_by_name(&self, name: &str) -> Option<i32> {
        if name.is_empty() {
            return None;
        }
        self.mutexes
            .iter()
            .find(|m| m.name == name && m.attr & SCE_KERNEL_ATTR_OPENABLE != 0)
            .map(|m| m.uid)
    }

    /// Destroy mutex `uid`: drop the record, free its kernel-mutex-table entry (so the
    /// emitted inline form refuses it and a later colliding uid can claim the entry),
    /// and release every parked locker with `SCE_KERNEL_ERROR_WAIT_DELETE`. `false`
    /// for an unknown uid.
    pub(super) fn delete_mutex(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        uid: i32,
    ) -> bool {
        let uid = self.resolve_uid(uid);
        let Some(idx) = self.mutex_index(uid) else {
            return false;
        };
        let m = self.mutexes.remove(idx);
        crate::vita::kmutex::release(w, self.mutex_table, uid);
        for waiter in m.waiters {
            wake!(cx, waiter.thid);
            // A cond waiter re-acquiring this mutex already carries its resume code
            // (WAIT_DELETE_COND / WAIT_TIMEOUT); a second code would stay pending and
            // corrupt that thread's next wait, so exactly one code remains.
            if !cx.resume_codes.iter().any(|&(t, _)| t == waiter.thid) {
                cx.resume_code(waiter.thid, SCE_KERNEL_ERROR_WAIT_DELETE);
            }
        }
        self.forget_references(uid);
        true
    }

    /// Cancel mutex `uid` (`sceKernelCancelMutex`): release every parked locker with
    /// `SCE_KERNEL_ERROR_WAIT_CANCEL`, then reset the lock to `new_count` - at or below
    /// zero it is left free, above zero the CALLER owns it at exactly that depth,
    /// replacing whoever held it. `owner` is the caller in the preemptive model and
    /// `None` in the single-thread one, where ownership is not tracked and seeding a
    /// depth would freeze it in the info report (the create rule). Returns how many
    /// waiters were released; `None` for an unknown uid, `Err` for a depth above one
    /// on a non-recursive mutex, and either refusal leaves the mutex untouched.
    pub(super) fn mutex_cancel(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        uid: i32,
        new_count: i32,
        owner: Option<i32>,
    ) -> Option<Result<i32, u32>> {
        let uid = self.resolve_uid(uid);
        let idx = self.mutex_index(uid)?;
        if new_count > 1 && self.mutexes[idx].attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE == 0 {
            return Some(Err(SCE_KERNEL_ERROR_ILLEGAL_COUNT));
        }
        let waiters = std::mem::take(&mut self.mutexes[idx].waiters);
        let released = waiters.len() as i32;
        // Reset exactly one home, the one `mutex_in_table` names.
        if self.mutex_in_table(w, uid) {
            use crate::vita::kmutex;
            if new_count > 0
                && let Some(owner) = owner
            {
                kmutex::set_owner(w, self.mutex_table, uid, owner);
                kmutex::set_count(w, self.mutex_table, uid, new_count);
            } else {
                kmutex::set_owner(w, self.mutex_table, uid, kmutex::NO_OWNER as i32);
                kmutex::set_count(w, self.mutex_table, uid, 0);
            }
            kmutex::set_waiters(w, self.mutex_table, uid, 0);
        } else if let Some(m) = self.mutex_rec_mut(uid) {
            match (new_count > 0).then_some(owner).flatten() {
                Some(owner) => {
                    m.owner = Some(owner);
                    m.count = new_count;
                }
                None => {
                    m.owner = None;
                    m.count = 0;
                }
            }
        }
        for waiter in waiters {
            wake!(cx, waiter.thid);
            // A cond waiter re-acquiring this mutex already carries its resume code;
            // a second code would stay pending and corrupt its next wait, as at delete.
            if !cx.resume_codes.iter().any(|&(t, _)| t == waiter.thid) {
                cx.resume_code(waiter.thid, SCE_KERNEL_ERROR_WAIT_CANCEL);
            }
        }
        Some(Ok(released))
    }

    pub(super) fn mutex_lock(
        &mut self,
        w: &mut dyn GuestWords,
        uid: i32,
        cur: i32,
        count: i32,
        deadline: Option<u64>,
    ) -> bool {
        let uid = self.resolve_uid(uid);
        if !self.mutex_index(uid).is_some() {
            // Unknown mutex: treat as uncontended success.
            return true;
        }
        self.mutex_take_or_park(w, uid, cur, count, deadline)
    }

    /// Whether adding `count` levels for owner `cur` would overflow the depth.
    /// Only the owner can deepen a held mutex, so a free or contended lock
    /// never overflows here.
    pub(super) fn mutex_lock_overflows(
        &self,
        w: &dyn GuestWords,
        uid: i32,
        cur: i32,
        count: i32,
    ) -> bool {
        let uid = self.resolve_uid(uid);
        self.mutex_owner(w, uid) == Some(cur)
            && self.mutex_depth(w, uid).checked_add(count).is_none()
    }

    pub(super) fn mutex_contended(&self, w: &dyn GuestWords, uid: i32, cur: i32) -> bool {
        let uid = self.resolve_uid(uid);
        if !self.mutex_index(uid).is_some() {
            return false;
        }
        matches!(self.mutex_owner(w, uid), Some(o) if o != cur)
    }

    /// Release `count` levels of `uid` for the current thread. `Err` is the
    /// kernel refusal code when the caller does not own it or asks to release
    /// more than it holds; the state is then untouched.
    pub(super) fn mutex_unlock(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        uid: i32,
        count: i32,
    ) -> Result<(), u32> {
        let uid = self.resolve_uid(uid);
        use crate::vita::kmutex;
        let mut wake = None;
        let in_table = self.mutex_in_table(w, uid);
        if self.mutex_index(uid).is_some() {
            if self.mutex_owner(w, uid) != Some(cx.current) {
                return Err(SCE_KERNEL_ERROR_MUTEX_NOT_OWNED);
            }
            if count > self.mutex_depth(w, uid) {
                return Err(SCE_KERNEL_ERROR_MUTEX_UNLOCK_UDF);
            }
            let remaining = (self.mutex_depth(w, uid) - count).max(0);
            if remaining != 0 {
                if in_table {
                    kmutex::set_count(w, self.mutex_table, uid, remaining);
                } else if let Some(m) = self.mutex_rec_mut(uid) {
                    m.count = remaining;
                }
            } else {
                let next = self.mutex_rec_mut(uid).and_then(|m| {
                    (!m.waiters.is_empty()).then(|| {
                        let waiter = m.waiters.remove(0);
                        (waiter.thid, waiter.count)
                    })
                });
                match next {
                    None => {
                        if in_table {
                            // Sentinel before the count store:
                            // a parallel take's window never
                            // reads as this owner's recursion.
                            kmutex::set_owner(w, self.mutex_table, uid, kmutex::NO_OWNER as i32);
                            kmutex::set_count(w, self.mutex_table, uid, 0);
                        } else if let Some(m) = self.mutex_rec_mut(uid) {
                            m.owner = None;
                            m.count = 0;
                        }
                        // Republish even with nobody to hand to: a timed waiter may
                        // have expired out of the queue since the count was written.
                        self.mutex_publish_waiters(w, uid);
                    }
                    Some((next, depth)) => {
                        // Hand over without a free window: the
                        // count goes straight to the waiter's
                        // depth, so no parallel take can slip
                        // between release and handoff.
                        if in_table {
                            kmutex::set_owner(w, self.mutex_table, uid, next);
                            kmutex::set_count(w, self.mutex_table, uid, depth);
                        } else if let Some(m) = self.mutex_rec_mut(uid) {
                            m.owner = Some(next);
                            m.count = depth;
                        }
                        self.mutex_publish_waiters(w, uid);
                        wake = Some(next);
                    }
                }
            }
        }
        if let Some(next) = wake {
            // Traced HERE and not at the lock site, because this is where a parked thread
            // actually becomes the owner. `lock_mutex` only ever sees the immediate acquire, so
            // counting acquisitions there undercounts every handoff - which on a two-thread
            // producer/consumer mutex means the log shows thousands of unlocks against a
            // handful of takes and reads like a thread unlocking something it never held.
            tracing::trace!(target: "vitars::sema", id = uid, thread = next, "mutex GRANTED on wake");
            wake!(cx, next);
        }
        Ok(())
    }

    /// Acquire mutex `uid` on behalf of thread `thid` (not the current thread).
    /// Used when a condition-variable signal transfers a waiter to its mutex: if
    /// the mutex is free the thread takes it and is woken now; otherwise it joins
    /// the mutex wait queue and is woken when the owner unlocks. An unknown mutex
    /// just wakes the thread.
    fn mutex_acquire_for(&mut self, cx: &mut Sched, w: &mut dyn GuestWords, uid: i32, thid: i32) {
        // Parked means woken later, when the owner unlocks;
        // taken (or unknown) wakes now.
        let wake = !self.mutex_index(uid).is_some()
            || self.mutex_take_or_park(w, uid, thid, 1, None);
        if wake {
            wake!(cx, thid);
        }
    }

    // reader/writer locks

    pub(super) fn create_rwlock(&mut self, uid: i32, name: &str, attr: u32) {
        insert_sorted(
            &mut self.rwlocks,
            RwLockRec {
                uid,
                name: name.to_string(),
                attr,
                writer: None,
                write_count: 0,
                readers: Vec::new(),
                waiters: Vec::new(),
            },
            |l| l.uid,
        );
    }

    pub(super) fn delete_rwlock(&mut self, cx: &mut Sched, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        let Some(idx) = self.rwlock_index(uid) else {
            return false;
        };
        let l = self.rwlocks.remove(idx);
        for w in l.waiters {
            wake!(cx, w.thid);
            cx.resume_code(w.thid, SCE_KERNEL_ERROR_WAIT_DELETE);
        }
        self.forget_references(uid);
        true
    }

    /// Whether `uid` names any live synchronization object, of whatever family.
    /// A cancel call checks its flag only once the uid names an object and before
    /// it checks the object's class, so a wrong-family uid with a bad flag reports
    /// the flag, while a uid naming nothing reports itself unknown.
    pub(super) fn sync_object_exists(&self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.sema_exists(uid)
            || self.mutex_exists(uid)
            || self.cond_exists(uid)
            || self.evf_exists(uid)
            || self.rwlock_index(uid).is_some()
            || self.msg_pipe_params.contains_key(&uid)
    }

    /// Cancel reader/writer lock `uid` (`sceKernelCancelRWLock`): release every
    /// parked locker with `SCE_KERNEL_ERROR_WAIT_CANCEL` - the writers first, then
    /// the readers - and reset the lock, dropping every current holder. `flag` 1
    /// (`SCE_KERNEL_RW_LOCK_CANCEL_WITH_WRITE_LOCK`) leaves the CALLER holding it
    /// for writing at depth one; `flag` 0 leaves it free. Any other flag, compared
    /// unsigned, is refused with `SCE_KERNEL_ERROR_INVALID_FLAGS` and leaves the
    /// lock untouched. `owner` is the caller in the preemptive model and `None`
    /// in the single-thread one, where ownership is not tracked and seeding a
    /// depth would freeze it in the info report (the mutex cancel rule). Returns
    /// the released `(readers, writers)`; `None` for a uid naming no
    /// synchronization object, or naming one of another family with a valid flag.
    pub(super) fn rwlock_cancel(
        &mut self,
        cx: &mut Sched,
        uid: i32,
        flag: i32,
        owner: Option<i32>,
    ) -> Option<Result<(u32, u32), u32>> {
        let uid = self.resolve_uid(uid);
        let Some(idx) = self.rwlock_index(uid) else {
            return (flag as u32 > 1 && self.sync_object_exists(uid))
                .then_some(Err(SCE_KERNEL_ERROR_INVALID_FLAGS));
        };
        if flag as u32 > 1 {
            return Some(Err(SCE_KERNEL_ERROR_INVALID_FLAGS));
        }
        let waiters = std::mem::take(&mut self.rwlocks[idx].waiters);
        let write_waiters = waiters.iter().filter(|w| w.write).count() as u32;
        let read_waiters = waiters.len() as u32 - write_waiters;
        let l = &mut self.rwlocks[idx];
        l.readers.clear();
        match (flag == 1).then_some(owner).flatten() {
            Some(owner) => {
                l.writer = Some(owner);
                l.write_count = 1;
            }
            None => {
                l.writer = None;
                l.write_count = 0;
            }
        }
        for waiter in waiters
            .iter()
            .filter(|w| w.write)
            .chain(waiters.iter().filter(|w| !w.write))
        {
            wake!(cx, waiter.thid);
            // A waiter already carrying a resume code keeps exactly that one; a
            // second code would stay pending and corrupt its next wait, as at
            // the mutex cancel.
            if !cx.resume_codes.iter().any(|&(t, _)| t == waiter.thid) {
                cx.resume_code(waiter.thid, SCE_KERNEL_ERROR_WAIT_CANCEL);
            }
        }
        Some(Ok((read_waiters, write_waiters)))
    }

    pub(super) fn rwlock_try(&mut self, uid: i32, write: bool, cur: i32) -> RwLockResult {
        let uid = self.resolve_uid(uid);
        let Some(l) = self.rwlock_rec_mut(uid) else {
            return RwLockResult::Unknown;
        };
        let recursive = l.attr & Self::RWLOCK_ATTR_RECURSIVE != 0;
        let holds_write = l.writer == Some(cur);
        let holds_read = l.readers.iter().any(|&(t, _)| t == cur);
        if (holds_write || holds_read) && !recursive {
            return RwLockResult::Recursive;
        }
        if write {
            let others_read = l.readers.iter().any(|&(t, _)| t != cur);
            if holds_write
                || (l.writer.is_none() && !others_read && (holds_read || l.waiters.is_empty()))
            {
                l.writer = Some(cur);
                l.write_count += 1;
                return RwLockResult::Done;
            }
            return RwLockResult::Busy;
        }
        let writer_queued = l.waiters.iter().any(|w| w.write);
        if holds_write || holds_read || (l.writer.is_none() && !writer_queued) {
            match l.readers.iter_mut().find(|(t, _)| *t == cur) {
                Some(r) => r.1 += 1,
                None => l.readers.push((cur, 1)),
            }
            return RwLockResult::Done;
        }
        RwLockResult::Busy
    }

    pub(super) fn rwlock_by_name(&self, name: &str) -> Option<i32> {
        if name.is_empty() {
            return None;
        }
        self.rwlocks
            .iter()
            .find(|l| l.name == name && l.attr & SCE_KERNEL_ATTR_OPENABLE != 0)
            .map(|l| l.uid)
    }

    pub(super) fn rwlock_info(&self, uid: i32) -> Option<(&str, u32, u32, i32, u32, u32)> {
        let opened = self.uid_attr(uid);
        let uid = self.resolve_uid(uid);
        let l = self.rwlock_rec(uid)?;
        let count = match l.writer {
            Some(_) => l.write_count,
            None => l.readers.iter().map(|&(_, n)| n).sum(),
        };
        let write_waiters = l.waiters.iter().filter(|w| w.write).count() as u32;
        let read_waiters = l.waiters.len() as u32 - write_waiters;
        Some((
            l.name.as_str(),
            l.attr | opened,
            count,
            l.writer.unwrap_or(0),
            read_waiters,
            write_waiters,
        ))
    }

    pub(super) fn rwlock_block(&mut self, uid: i32, write: bool, thid: i32, deadline: Option<u64>) {
        let uid = self.resolve_uid(uid);
        self.note_parked_waiter(deadline, false);
        if let Some(l) = self.rwlock_rec_mut(uid) {
            l.waiters.push(RwWaiter {
                thid,
                write,
                deadline,
            });
        }
    }

    pub(super) fn rwlock_unlock(&mut self, cx: &mut Sched, uid: i32, write: bool) -> RwLockResult {
        let uid = self.resolve_uid(uid);
        let cur = cx.current;
        let Some(l) = self.rwlock_rec_mut(uid) else {
            return RwLockResult::Unknown;
        };
        if write {
            if l.writer != Some(cur) {
                return RwLockResult::NotOwned;
            }
            l.write_count -= 1;
            if l.write_count == 0 {
                l.writer = None;
            }
        } else {
            let Some(i) = l.readers.iter().position(|&(t, _)| t == cur) else {
                return RwLockResult::NotOwned;
            };
            l.readers[i].1 -= 1;
            if l.readers[i].1 == 0 {
                l.readers.remove(i);
            }
        }
        self.rwlock_grant(cx, uid);
        RwLockResult::Done
    }

    /// Let parked lockers into reader/writer lock `uid` in FIFO order: the head writer once
    /// nobody holds the lock, or the run of readers at the head while nobody writes. Stops at
    /// the first waiter that cannot get in, so a queued writer is never overtaken by a reader
    /// that arrived after it.
    fn rwlock_grant(&mut self, cx: &mut Sched, uid: i32) {
        let mut woken = Vec::new();
        if let Some(l) = self.rwlock_rec_mut(uid) {
            while let Some(w) = l.waiters.first() {
                if l.writer.is_some() {
                    break;
                }
                if w.write {
                    if !l.readers.is_empty() {
                        break;
                    }
                    let w = l.waiters.remove(0);
                    l.writer = Some(w.thid);
                    l.write_count = 1;
                    woken.push(w.thid);
                    break;
                }
                let w = l.waiters.remove(0);
                match l.readers.iter_mut().find(|(t, _)| *t == w.thid) {
                    Some(r) => r.1 += 1,
                    None => l.readers.push((w.thid, 1)),
                }
                woken.push(w.thid);
            }
        }
        for thid in woken {
            tracing::trace!(target: "vitars::sema", id = uid, thread = thid, "rwlock GRANTED on wake");
            wake!(cx, thid);
        }
    }

    // lightweight mutexes, whose state lives in the GUEST WORK AREA
    //
    // A lightweight mutex has no kernel handle. Identity, owner and recursion count are
    // four words of the caller's own `SceKernelLwMutexWork` (see `crate::vita::lwwork`),
    // which is where the hardware keeps them and what lets the uncontended take be
    // emitted straight into guest code. Everything below is the CONTENDED half plus the
    // parked queue - the part a userspace CAS cannot do, and the part that on the device
    // is a syscall too.
    //
    // These still mirror the heavyweight `mutex_lock`/`mutex_contended`/`mutex_unlock`
    // in behaviour, so a `sceKernelLockLwMutex` genuinely blocks on contention and enforces
    // mutual exclusion.

    /// The record for the lightweight mutex at guest work address `work`, created (with no
    /// waiters) on first use - a title may lock a work area it zero-initialized itself
    /// without a distinct create call.
    fn lwmutex_rec(&mut self, work: u32) -> &mut LwMutexRec {
        if !self.lwmutexes.iter().any(|m| m.work == work) {
            self.lwmutexes.push(LwMutexRec {
                work,
                waiters: Vec::new(),
                meta: Default::default(),
                created: false,
            });
        }
        self.lwmutexes
            .iter_mut()
            .find(|m| m.work == work)
            .expect("just inserted")
    }

    pub(super) fn lwmutex_register(&mut self, cx: &mut Sched, w: &mut dyn GuestWords, work: u32) {
        self.lwmutex_register_init(cx, w, work, 0, cx.current);
    }

    /// [`lwmutex_register`](Self::lwmutex_register) at a creation depth: the
    /// creating thread holds the mutex `init` levels deep from the start.
    pub(super) fn lwmutex_register_init(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
        init: i32,
        creator: i32,
    ) {
        // A create (or adoption, which resolution only allows for a work
        // area that was never deleted) ends any deleted record.
        self.deleted_lwmutexes.retain(|&deleted| deleted != work);
        let depth = init.max(0) as u32;
        if depth == 0 {
            // A free re-create over parked waiters must not orphan them on a
            // mutex nobody holds, waiting for an unlock that cannot come:
            // hand it to the head of the queue, as a release would. The
            // handoff is decided BEFORE anything is published and the work
            // area is laid out already held by that waiter - publishing a
            // free, uncontended mutex first would open a window where the
            // parallel inline form takes it on another worker, only for the
            // handoff to clobber that take and leave two holders.
            let next = {
                let m = self.lwmutex_rec(work);
                let next = (!m.waiters.is_empty()).then(|| {
                    let waiter = m.waiters.remove(0);
                    (waiter.thid, waiter.count)
                });
                next.map(|(thid, count)| (thid, count, m.waiters.len()))
            };
            match next {
                Some((thid, count, remaining)) => {
                    lwwork::init_held(w, work, thid, count as u32, remaining);
                    wake!(cx, thid);
                }
                None => lwwork::init_held(w, work, creator, 0, 0),
            }
            return;
        }
        // Re-creating held over parked waiters must not orphan them: the
        // queue projections go into the layout itself, so there is no window
        // where the CONTENDED bit the parallel inline form reads is cleared
        // over a parked queue and the host unlock is bypassed.
        let waiters = self.lwmutex_rec(work).waiters.len();
        lwwork::init_held(w, work, creator, depth, waiters);
    }

    pub(super) fn lwmutex_set_meta(&mut self, work: u32, name: String, attr: u32, init: i32) {
        let rec = self.lwmutex_rec(work);
        rec.meta = (name, attr, init);
        rec.created = true;
    }

    /// The creation attr of the lightweight mutex at `work`, when a create
    /// call supplied one. `None` for an adopted static work area.
    pub(super) fn lwmutex_created_attr(&self, work: u32) -> Option<u32> {
        self.lwmutexes
            .iter()
            .find(|m| m.work == work && m.created)
            .map(|m| m.meta.1)
    }

    /// Whether the lightweight mutex at `work` was deleted and not recreated.
    pub(super) fn lwmutex_is_deleted(&self, work: u32) -> bool {
        self.deleted_lwmutexes.contains(&work)
    }

    pub(super) fn lwmutex_meta(&self, work: u32) -> Option<(String, u32, i32, usize)> {
        self.lwmutexes
            .iter()
            .find(|m| m.work == work)
            .map(|m| (m.meta.0.clone(), m.meta.1, m.meta.2, m.waiters.len()))
    }

    pub(super) fn lwmutex_is_known(&self, work: u32) -> bool {
        self.lwmutexes.iter().any(|m| m.work == work)
    }

    /// Whether any thread is parked on the lightweight mutex at `work`.
    fn lwmutex_queued(&self, work: u32) -> bool {
        self.lwmutexes
            .iter()
            .any(|m| m.work == work && !m.waiters.is_empty())
    }

    pub(super) fn lwmutex_lock(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        cur: i32,
        count: i32,
        deadline: Option<u64>,
    ) -> bool {
        if lwwork::fast_lock(w, work, cur, count as u32) {
            return true;
        }
        self.lwmutex_take_or_park(w, work, cur, count, deadline)
    }

    /// Take the lightweight mutex at `work` for `thid`, or
    /// park it: the [`mutex_take_or_park`](Self::mutex_take_or_park)
    /// shape and proof, over the lightweight Dekker pair (a
    /// fast release to zero rechecks the waiter word and
    /// restores for the host handoff). Finite - one attempt,
    /// queue and publish, one more attempt, park - where the
    /// old mark-and-recheck loop could spin under the host
    /// lock while holders flipped the count, republishing
    /// waiters=0 on every cycle.
    fn lwmutex_take_or_park(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        thid: i32,
        count: i32,
        deadline: Option<u64>,
    ) -> bool {
        if self.lwmutex_take_for(w, work, thid, count) {
            return true;
        }
        self.note_parked_waiter(deadline, false);
        let m = self.lwmutex_rec(work);
        m.waiters.push(LwMutexWaiter {
            thid,
            deadline,
            count,
        });
        let parked = m.waiters.len();
        lwwork::set_waiters(w, work, parked);
        if !self.lwmutex_take_for(w, work, thid, count) {
            return false;
        }
        // Taken over our own queue entry: drop it, publish
        // what remains, and restate the contended bit to
        // match - the take left it set for our own entry.
        // Only the owner changes a held count and the owner
        // is `thid`, not running, so the restate is exact.
        let m = self.lwmutex_rec(work);
        if let Some(pos) = m.waiters.iter().rposition(|x| x.thid == thid) {
            m.waiters.remove(pos);
        }
        let parked = m.waiters.len();
        lwwork::set_waiters(w, work, parked);
        let depth = lwwork::count(w, work);
        lwwork::set_held(w, work, depth, parked > 0);
        true
    }

    /// Take the lightweight mutex at `work` for `thid` if it is free or already `thid`'s, or
    /// else mark it [`lwwork::CONTENDED`] so its owner's release comes to the host - in which
    /// case the caller parks `thid`. Returns whether it was taken.
    ///
    /// One attempt, never a spin: a lost swap means the count
    /// flipped under the decision, and the caller queues,
    /// publishes the waiter word and attempts once more
    /// before parking (see `lwmutex_take_or_park` for why
    /// that park cannot lose its wakeup even when this
    /// attempt's mark lost to the release itself).
    ///
    /// Taking a free mutex past parked threads (`queued`) is the host's barge, as before.
    fn lwmutex_take_for(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        thid: i32,
        count: i32,
    ) -> bool {
        let queued = self.lwmutex_queued(work);
        let raw = lwwork::count_word(w, work);
        let held = raw & !lwwork::CONTENDED;
        if held == 0 {
            return lwwork::take_free(w, work, thid, count as u32, queued);
        }
        if lwwork::owner(w, work) == thid {
            // `thid` is not running guest code (it is this call's caller, or parked), and
            // only the owner changes a held count - a plain store is exact. The handler
            // refused a depth that would overflow before this could wrap.
            lwwork::set_held(w, work, held + count as u32, queued);
            return true;
        }
        if raw & lwwork::CONTENDED == 0 {
            lwwork::mark_contended(w, work, raw);
        }
        false
    }

    pub(super) fn lwmutex_try_lock(
        &mut self,
        w: &mut dyn GuestWords,
        work: u32,
        cur: i32,
        count: i32,
    ) -> bool {
        if lwwork::fast_lock(w, work, cur, count as u32) {
            return true;
        }
        let queued = self.lwmutex_queued(work);
        let raw = lwwork::count_word(w, work);
        let held = raw & !lwwork::CONTENDED;
        if held == 0 {
            // A lost swap is contention at that instant,
            // which is a try-lock's false, not a spin.
            return lwwork::take_free(w, work, cur, count as u32, queued);
        }
        if lwwork::owner(w, work) == cur {
            lwwork::set_held(w, work, held + count as u32, queued);
            return true;
        }
        false
    }

    /// Release `count` levels of the lightweight mutex at `work` for the
    /// current thread, with the same refusal codes as the kernel family.
    pub(super) fn lwmutex_unlock(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
        count: i32,
    ) -> Result<(), u32> {
        let held = lwwork::count(w, work);
        if held != 0 && lwwork::owner(w, work) != cx.current {
            return Err(SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED);
        }
        if count as u32 > held {
            // A free mutex is not owned by the caller either; the kernel
            // spells that NOT_OWNED, reserving UNLOCK_UDF for an owner
            // releasing past its own depth.
            return Err(if held == 0 {
                SCE_KERNEL_ERROR_LW_MUTEX_NOT_OWNED
            } else {
                SCE_KERNEL_ERROR_LW_MUTEX_UNLOCK_UDF
            });
        }
        if held == 0 {
            // An unlock with nothing held. The old host-side record silently ignored this
            // and so does this, but say so: it is either a title bug or a mutex we failed
            // to resolve, and both are worth seeing when a deadlock is being read.
            tracing::debug!(
                target: "vitars::sema",
                work = format_args!("{work:#010x}"),
                thread = format_args!("{:#x}", cx.current),
                "sceKernelUnlockLwMutex on a mutex nothing holds"
            );
            return Ok(());
        }
        let remaining = held.saturating_sub(count as u32);
        if remaining != 0 {
            let queued = self.lwmutex_queued(work);
            lwwork::set_held(w, work, remaining, queued);
            return Ok(());
        }
        // Fully released. Hand it straight to the next parked thread rather than freeing
        // it - a woken waiter that had to race for it could lose to a barging inline take
        // and park again, forever.
        let (next, still_queued) = {
            let m = self.lwmutex_rec(work);
            let next = (!m.waiters.is_empty()).then(|| {
                let waiter = m.waiters.remove(0);
                (waiter.thid, waiter.count)
            });
            lwwork::set_waiters(w, work, m.waiters.len());
            (next, !m.waiters.is_empty())
        };
        match next {
            Some((thid, depth)) => {
                lwwork::hand_to(w, work, thid, depth as u32, still_queued);
                wake!(cx, thid);
            }
            None => lwwork::release(w, work),
        }
        Ok(())
    }

    /// Destroy the lightweight mutex at `work`: clear its identity stamp, drop
    /// the record, and release every parked locker with
    /// `SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX`. A locker that is really a
    /// lightweight-cond waiter re-acquiring this mutex already carries its
    /// resume code, so no second code is queued for it.
    pub(super) fn lwmutex_delete(&mut self, cx: &mut Sched, w: &mut dyn GuestWords, work: u32) {
        lwwork::clear(w, work);
        if !self.deleted_lwmutexes.contains(&work) {
            self.deleted_lwmutexes.push(work);
        }
        let mut waiters = Vec::new();
        if let Some(idx) = self.lwmutexes.iter().position(|m| m.work == work) {
            waiters = self.lwmutexes.remove(idx).waiters;
        }
        // Deferred cond re-acquires owed this mutex are released the same way;
        // they already carry their timeout code.
        self.pending_lwmutex_acquires.retain(|&(pending_work, thid)| {
            if pending_work == work {
                wake!(cx, thid);
                false
            } else {
                true
            }
        });
        for waiter in waiters {
            wake!(cx, waiter.thid);
            if !cx.resume_codes.iter().any(|&(t, _)| t == waiter.thid) {
                cx.resume_code(waiter.thid, SCE_KERNEL_ERROR_WAIT_DELETE_LW_MUTEX);
            }
        }
    }

    /// Acquire the lightweight mutex at `work` on behalf of thread `thid` (not the
    /// current thread). Used when a lightweight-cond signal/timeout transfers a waiter
    /// back to its mutex: if free the thread takes it and is woken now, else it queues
    /// behind the owner and is woken when the owner unlocks. Work-keyed twin of
    /// [`mutex_acquire_for`](Self::mutex_acquire_for).
    fn lwmutex_acquire_for(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
        thid: i32,
    ) {
        // The bound mutex was deleted while this waiter was parked: wake it
        // without taking or queueing on the dead work area, which would
        // resurrect the mutex or park the waiter on it for good.
        if !lwwork::is_mutex(w, work) {
            wake!(cx, thid);
            return;
        }
        // A cond waiter handed back to its mutex waits for
        // the OWNER, not for a clock: its own timeout already
        // expired (that is why it is here), so it carries
        // none. Parked means woken later, when the owner
        // unlocks.
        if self.lwmutex_take_or_park(w, work, thid, 1, None) {
            wake!(cx, thid);
        }
    }

    pub(super) fn resolve_deferred_lwmutex(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
    ) -> usize {
        let queued = std::mem::take(&mut self.pending_lwmutex_acquires);
        for &(work, thid) in &queued {
            self.lwmutex_acquire_for(cx, w, work, thid);
        }
        let heavy = std::mem::take(&mut self.pending_mutex_acquires);
        for &(uid, thid) in &heavy {
            self.mutex_acquire_for(cx, w, uid, thid);
        }
        queued.len() + heavy.len()
    }

    /// Queue a cond waiter's mutex re-acquisition for the scheduler's
    /// deferred settle, where guest memory is reachable.
    pub(super) fn defer_mutex_acquire(&mut self, mutex: i32, thid: i32) {
        self.pending_mutex_acquires.push((mutex, thid));
    }

    // condition variables

    pub(super) fn create_cond(&mut self, uid: i32, name: &str, attr: u32, mutex_uid: i32) {
        let mutex_uid = self.resolve_uid(mutex_uid);
        insert_sorted(
            &mut self.conds,
            CondRec {
                uid,
                name: name.to_string(),
                attr,
                mutex: mutex_uid,
                waiters: Vec::new(),
            },
            |c| c.uid,
        );
    }

    pub(super) fn cond_exists(&self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.cond_index(uid).is_some()
    }

    pub(super) fn cond_by_name(&self, name: &str) -> Option<i32> {
        if name.is_empty() {
            return None;
        }
        self.conds
            .iter()
            .find(|c| c.name == name && c.attr & SCE_KERNEL_ATTR_OPENABLE != 0)
            .map(|c| c.uid)
    }

    // Cond info fields
    pub(super) fn cond_info(&self, uid: i32) -> Option<(&str, u32, i32, i32)> {
        let uid = self.resolve_uid(uid);
        let c = self.cond_rec(uid)?;
        Some((c.name.as_str(), c.attr, c.mutex, c.waiters.len() as i32))
    }

    pub(super) fn cond_wait(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        uid: i32,
        deadline: Option<u64>,
        callback: bool,
        timeout_addr: u32,
    ) {
        let uid = self.resolve_uid(uid);
        let Some(mutex) = self.cond_rec(uid).map(|c| c.mutex) else {
            return;
        };
        let _ = self.mutex_unlock(cx, w, mutex, 1);
        let cur = cx.current;
        self.cond_reblock(uid, cur, deadline, callback, timeout_addr);
    }

    /// Queue a cond waiter whose mutex is already released.
    pub(super) fn cond_reblock(
        &mut self,
        uid: i32,
        thid: i32,
        deadline: Option<u64>,
        callback: bool,
        timeout_addr: u32,
    ) {
        self.note_parked_waiter(deadline, callback);
        if let Some(c) = self.cond_rec_mut(uid) {
            c.waiters.push(CondWaiter {
                thid,
                deadline,
                callback,
                timeout_addr,
            });
        }
    }

    /// Reinsert a cond waiter at its old queue index (delivery rollback).
    pub(super) fn cond_reinsert(&mut self, thid: i32, index: usize, parked: CbParked) {
        if let CbParked::Cond { uid, timeout_addr, deadline, .. } = parked {
            self.note_parked_waiter(deadline, true);
            let Some(c) = self.cond_rec_mut(uid) else {
                return;
            };
            let index = index.min(c.waiters.len());
            c.waiters.insert(index, CondWaiter {
                thid,
                deadline,
                callback: true,
                timeout_addr,
                },
            );
        }
    }

    /// Signal one (or all) cond waiters.
    pub(super) fn cond_signal(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        uid: i32,
        all: bool,
    ) {
        let uid = self.resolve_uid(uid);
        let (mutex, woken) = {
            let Some(c) = self.cond_rec_mut(uid) else {
                return;
            };
            let woken: Vec<CondWaiter> = if all {
                std::mem::take(&mut c.waiters)
            } else if c.waiters.is_empty() {
                Vec::new()
            } else {
                vec![c.waiters.remove(0)]
            };
            (c.mutex, woken)
        };
        for waiter in woken {
            cx.write_remaining(waiter.timeout_addr, waiter.deadline);
            self.mutex_acquire_for(cx, w, mutex, waiter.thid);
        }
    }

    /// `sceKernelSignalCondTo`: release only the named waiter, wherever it sits
    /// in the queue. A target that is not waiting on this cond releases nobody;
    /// the signal is not remembered for a later wait.
    pub(super) fn cond_signal_to(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        uid: i32,
        target: i32,
    ) {
        let uid = self.resolve_uid(uid);
        let Some(c) = self.cond_rec_mut(uid) else {
            return;
        };
        let Some(pos) = c.waiters.iter().position(|waiter| waiter.thid == target) else {
            return;
        };
        let waiter = c.waiters.remove(pos);
        let mutex = c.mutex;
        cx.write_remaining(waiter.timeout_addr, waiter.deadline);
        self.mutex_acquire_for(cx, w, mutex, target);
    }

    /// Destroy condition variable `uid`: drop the record and release every parked
    /// waiter with `SCE_KERNEL_ERROR_WAIT_DELETE_COND`, without re-acquiring the
    /// associated mutex. `false` for an unknown uid.
    pub(super) fn delete_cond(
        &mut self,
        cx: &mut Sched,
        _w: &mut dyn GuestWords,
        uid: i32,
    ) -> bool {
        let uid = self.resolve_uid(uid);
        let Some(idx) = self.cond_index(uid) else {
            return false;
        };
        let c = self.conds.remove(idx);
        for waiter in c.waiters {
            cx.write_remaining(waiter.timeout_addr, waiter.deadline);
            cx.resume_code(waiter.thid, SCE_KERNEL_ERROR_WAIT_DELETE_COND);
            wake!(cx, waiter.thid);
        }
        self.forget_references(uid);
        true
    }

    // lightweight condition variables

    pub(super) fn lwcond_bind_mutex(&mut self, cond_work: u32, mutex_work: u32) {
        self.lwcond_mutex.retain(|&(c, _)| c != cond_work);
        self.lwcond_mutex.push((cond_work, mutex_work));
    }

    /// The lightweight mutex work address bound to lightweight cond `cond_work`, if
    /// its `CreateLwCond` was seen.
    pub(super) fn lwcond_mutex_of(&self, cond_work: u32) -> Option<u32> {
        self.lwcond_mutex
            .iter()
            .find(|&&(c, _)| c == cond_work)
            .map(|&(_, m)| m)
    }

    pub(super) fn lwcond_set_meta(&mut self, cond_work: u32, name: String, attr: u32) {
        self.lwcond_meta.retain(|&(c, _, _)| c != cond_work);
        self.lwcond_meta.push((cond_work, name, attr));
    }

    /// `(name, attr, bound mutex work, live waiter count)` for a created lightweight
    /// cond, for `sceKernelGetLwCondInfo`. `None` when no binding was recorded.
    pub(super) fn lwcond_info(&self, cond_work: u32) -> Option<(String, u32, u32, usize)> {
        let mutex_work = self.lwcond_mutex_of(cond_work)?;
        let (name, attr) = self
            .lwcond_meta
            .iter()
            .find(|&&(c, _, _)| c == cond_work)
            .map(|(_, n, a)| (n.clone(), *a))
            .unwrap_or_default();
        let waiting = self
            .lwcond_waiters
            .iter()
            .filter(|&&(_, w, _)| w == cond_work)
            .count();
        Some((name, attr, mutex_work, waiting))
    }

    /// Live waiters parked on cond `work`, for the work area's
    /// published count.
    fn lwcond_waiter_count(&self, work: u32) -> usize {
        self.lwcond_waiters
            .iter()
            .filter(|&&(_, w, _)| w == work)
            .count()
    }

    pub(super) fn lwcond_wait(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
        deadline: Option<u64>,
    ) -> bool {
        let Some(mutex_work) = self.lwcond_mutex_of(work) else {
            return false;
        };
        self.note_parked_waiter(deadline, false);
        self.lwcond_waiters.push((cx.current, work, deadline));
        // Published SeqCst BEFORE the bound mutex is released:
        // a signaler that acquires that mutex afterwards and
        // SeqCst-loads the waiter word cannot read zero over
        // this waiter, so the fast signal falls back and the
        // host signal - serialized with this dispatch by the
        // host lock - finds the queue entry. Publishing after
        // the release left a window where the signal read
        // zero and the wakeup was lost whole.
        crate::vita::lwcond::publish_waiters(w, work, self.lwcond_waiter_count(work));
        let _ = self.lwmutex_unlock(cx, w, mutex_work, 1);
        true
    }

    pub(super) fn lwcond_signal(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
        all: bool,
    ) {
        let mut woke_one = false;
        let mut woken: Vec<i32> = Vec::new();
        self.lwcond_waiters.retain(|&(thid, w, _)| {
            if w == work && (all || !woke_one) {
                woken.push(thid);
                woke_one = true;
                false
            } else {
                true
            }
        });
        crate::vita::lwcond::publish_waiters(w, work, self.lwcond_waiter_count(work));
        match self.lwcond_mutex_of(work) {
            Some(mutex_work) => {
                for thid in woken {
                    self.lwmutex_acquire_for(cx, w, mutex_work, thid);
                }
            }
            // No bound mutex recorded (a bare cond): just make the waiters runnable.
            None => {
                for t in woken {
                    wake!(cx, t);
                }
            }
        }
    }

    /// `sceKernelSignalLwCondTo`: the lightweight twin of
    /// [`cond_signal_to`](Self::cond_signal_to) - only the named waiter is
    /// released, and it re-acquires the bound mutex before it runs.
    pub(super) fn lwcond_signal_to(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
        target: i32,
    ) {
        let Some(pos) = self
            .lwcond_waiters
            .iter()
            .position(|&(thid, cond, _)| thid == target && cond == work)
        else {
            return;
        };
        self.lwcond_waiters.remove(pos);
        crate::vita::lwcond::publish_waiters(w, work, self.lwcond_waiter_count(work));
        match self.lwcond_mutex_of(work) {
            Some(mutex_work) => self.lwmutex_acquire_for(cx, w, mutex_work, target),
            None => wake!(cx, target),
        }
    }

    /// Destroy lightweight cond `work`: drop its binding and release every
    /// parked waiter with `SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND`, re-acquiring
    /// the bound mutex for each first - a cond wait returns holding its mutex,
    /// on an error path as on a signal. `false` for an unknown cond.
    pub(super) fn lwcond_delete(
        &mut self,
        cx: &mut Sched,
        w: &mut dyn GuestWords,
        work: u32,
    ) -> bool {
        let Some(idx) = self.lwcond_mutex.iter().position(|&(c, _)| c == work) else {
            return false;
        };
        let (_, mutex_work) = self.lwcond_mutex.remove(idx);
        self.lwcond_meta.retain(|&(c, _, _)| c != work);
        let mut woken = Vec::new();
        self.lwcond_waiters.retain(|&(thid, cond, _)| {
            if cond == work {
                woken.push(thid);
                false
            } else {
                true
            }
        });
        // The stamp goes with the binding: a signal on the area
        // afterwards is the host's unknown-cond error, not a fast
        // return over a cond that no longer exists.
        crate::vita::lwcond::clear(w, work);
        for thid in woken {
            cx.resume_code(thid, SCE_KERNEL_ERROR_WAIT_DELETE_LW_COND);
            self.lwmutex_acquire_for(cx, w, mutex_work, thid);
        }
        true
    }

    /// Drop `thid` from the lightweight-cond wait list - its thread is gone.
    /// No guest memory is reachable here, so the cond's published
    /// waiter count is left standing high; the next host signal
    /// republishes it (see `crate::vita::lwcond`).
    pub(super) fn forget_lwcond_waiter(&mut self, thid: i32) {
        self.lwcond_waiters.retain(|&(t, _, _)| t != thid);
    }

    // event flags and simple events

    pub(super) fn create_event_flag(&mut self, uid: i32, init: u32) {
        insert_sorted(&mut self.event_flags, (uid, init), |&(u, _)| u);
    }

    pub(super) fn name_event_flag(&mut self, uid: i32, name: &str) {
        let uid = self.resolve_uid(uid);
        if !name.is_empty() {
            self.event_flag_names.insert(uid, name.to_string());
        }
    }

    pub(super) fn record_event_flag_params(&mut self, uid: i32, attr: u32, init: u32) {
        let uid = self.resolve_uid(uid);
        self.event_flag_params.insert(uid, (attr, init));
    }

    pub(super) fn event_flag_info(&self, uid: i32) -> Option<(u32, u32, u32, u32)> {
        let opened = self.uid_attr(uid);
        let uid = self.resolve_uid(uid);
        let &(_, current) = self.evf_rec(uid)?;
        let (attr, init) = self.event_flag_params.get(&uid).copied().unwrap_or((0, 0));
        let waiters = self.evf_waiters.iter().filter(|w| w.uid == uid).count() as u32;
        Some((attr | opened, init, current, waiters))
    }

    pub(super) fn event_flag_name(&self, uid: i32) -> &str {
        let uid = self.resolve_uid(uid);
        self.event_flag_names
            .get(&uid)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub(super) fn event_flag_by_name(&self, name: &str) -> Option<i32> {
        if name.is_empty() {
            return None;
        }
        self.event_flags.iter().find_map(|&(uid, _)| {
            let openable = self
                .event_flag_params
                .get(&uid)
                .is_some_and(|&(attr, _)| attr & SCE_KERNEL_ATTR_OPENABLE != 0);
            (openable && self.event_flag_name(uid) == name).then_some(uid)
        })
    }

    pub(super) fn event_set(&mut self, uid: i32, bits: u32) {
        let uid = self.resolve_uid(uid);
        if let Some((_, p)) = self.evf_rec_mut(uid) {
            *p |= bits;
        }
    }

    /// Whether `pattern` satisfies a wait for `bits` under `mode`.
    fn evf_satisfied(pattern: u32, bits: u32, mode: u32) -> bool {
        if mode & Self::EVF_WAITOR != 0 {
            pattern & bits != 0
        } else {
            pattern & bits == bits
        }
    }

    pub(super) fn evf_exists(&self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.evf_index(uid).is_some()
    }

    pub(super) fn evf_try_wait(&mut self, uid: i32, bits: u32, mode: u32) -> Option<u32> {
        let uid = self.resolve_uid(uid);
        let (_, p) = self.evf_rec_mut(uid)?;
        if !Self::evf_satisfied(*p, bits, mode) {
            return None;
        }
        let at_match = *p;
        if mode & Self::EVF_WAITCLEAR != 0 {
            *p = 0;
        } else if mode & Self::EVF_WAITCLEAR_PAT != 0 {
            *p &= !bits;
        }
        Some(at_match)
    }

    /// Park `thid` on event flag `uid`. `user_data_addr` is non-zero only for a simple event.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evf_block(
        &mut self,
        uid: i32,
        thid: i32,
        bits: u32,
        mode: u32,
        out_addr: u32,
        deadline: Option<u64>,
        user_data_addr: u32,
        timeout_addr: u32,
        event_wait: bool,
        callback: bool,
    ) {
        let uid = self.resolve_uid(uid);
        self.note_parked_waiter(deadline, callback);
        self.evf_waiters.push(EvfWaiter {
            uid,
            thid,
            bits,
            mode,
            out_addr,
            deadline,
            user_data_addr,
            timeout_addr,
            event_wait,
            callback,
        });
    }

    pub(super) fn event_set_wake(&mut self, cx: &mut Sched, uid: i32, bits: u32) {
        let uid = self.resolve_uid(uid);
        self.event_set(uid, bits);
        loop {
            let pattern = self.event_pattern(uid);
            let next = self
                .evf_waiters
                .iter()
                .position(|w| w.uid == uid && Self::evf_satisfied(pattern, w.bits, w.mode));
            let Some(idx) = next else { break };
            let w = self.evf_waiters.remove(idx);
            let at_match = self
                .evf_try_wait(uid, w.bits, w.mode)
                .expect("matched waiter satisfies its own condition");
            if w.out_addr != 0 {
                cx.stat_write(w.out_addr, waiter_result(&w, at_match));
            }
            if w.user_data_addr != 0 {
                let d = self.simple_events.get(&uid).map_or(0, |e| e.1);
                cx.stat_write(w.user_data_addr, d as u32);
                cx.stat_write(w.user_data_addr + 4, (d >> 32) as u32);
            }
            write_event_remaining(cx, &w);
            wake!(cx, w.thid);
        }
    }

    /// Pulse `bits` on `uid`: release satisfied waiters without leaving the bits set.
    pub(super) fn event_pulse_wake(&mut self, cx: &mut Sched, uid: i32, bits: u32) {
        let uid = self.resolve_uid(uid);
        let mut clear_left = 1usize;
        loop {
            let pattern = self.event_pattern(uid) | bits;
            let next = self.evf_waiters.iter().position(|w| {
                w.uid == uid
                    && Self::evf_satisfied(pattern, w.bits, w.mode)
                    && (clear_left > 0
                        || w.mode & (Self::EVF_WAITCLEAR | Self::EVF_WAITCLEAR_PAT) == 0)
            });
            let Some(idx) = next else { break };
            let w = self.evf_waiters.remove(idx);
            if w.mode & Self::EVF_WAITCLEAR != 0 {
                self.event_clear(uid, 0);
            } else if w.mode & Self::EVF_WAITCLEAR_PAT != 0 {
                self.event_clear(uid, !w.bits);
            }
            if w.out_addr != 0 {
                cx.stat_write(w.out_addr, waiter_result(&w, pattern));
            }
            if w.user_data_addr != 0 {
                cx.stat_write(w.user_data_addr, 0);
                cx.stat_write(w.user_data_addr + 4, 0);
            }
            write_event_remaining(cx, &w);
            wake!(cx, w.thid);
            // A clear-on-match waiter consumes the pulse: one such release
            // per firing. Waiters off-queue for callback delivery miss it.
            if w.mode & (Self::EVF_WAITCLEAR | Self::EVF_WAITCLEAR_PAT) != 0 {
                clear_left -= 1;
                if clear_left == 0 {
                    break;
                }
            }
        }
    }

    /// Take thread `thid`'s parked `...CB` wait out of its queue for
    /// callback interruption.
    pub(super) fn take_cb_waiter(&mut self, thid: i32) -> Option<CbParked> {
        if let Some(idx) = self
            .evf_waiters
            .iter()
            .position(|w| w.thid == thid && w.callback)
        {
            return Some(CbParked::Event(self.evf_waiters.remove(idx), idx));
        }
        if let Some(idx) = self
            .sema_waiters
            .iter()
            .position(|w| w.thid == thid && w.callback)
        {
            let w = self.sema_waiters.remove(idx);
            return Some(CbParked::Sema {
                uid: w.uid,
                need: w.need,
                timeout_addr: w.timeout_addr,
                deadline: w.deadline,
                index: idx,
                began: w.began,
            });
        }
        for c in &mut self.conds {
            if let Some(idx) = c
                .waiters
                .iter()
                .position(|w| w.thid == thid && w.callback)
            {
                let w = c.waiters.remove(idx);
                return Some(CbParked::Cond {
                    uid: c.uid,
                    mutex: c.mutex,
                    timeout_addr: w.timeout_addr,
                    deadline: w.deadline,
                    index: idx,
                });
            }
        }
        None
    }

    /// Take thread `thid`'s parked cond wait on `uid` specifically.
    pub(super) fn take_cb_cond_waiter(&mut self, thid: i32, uid: i32) -> Option<CbParked> {
        let uid = self.resolve_uid(uid);
        let c = self.cond_rec_mut(uid)?;
        let idx = c
            .waiters
            .iter()
            .position(|w| w.thid == thid && w.callback)?;
        let w = c.waiters.remove(idx);
        Some(CbParked::Cond {
            uid,
            mutex: c.mutex,
            timeout_addr: w.timeout_addr,
            deadline: w.deadline,
            index: idx,
        })
    }

    /// Reinsert an event waiter at its old queue index (delivery rollback).
    pub(super) fn evf_reinsert(&mut self, index: usize, w: EvfWaiter) {
        self.note_parked_waiter(w.deadline, w.callback);
        let index = index.min(self.evf_waiters.len());
        self.evf_waiters.insert(index, w);
    }

    /// Owners of parked `...CB` waits.
    pub(super) fn cb_waiter_owners(&self) -> Vec<i32> {
        if !self.cb_waiters_maybe.get() {
            return Vec::new();
        }
        let mut owners: Vec<i32> = self
            .evf_waiters
            .iter()
            .filter(|w| w.callback)
            .map(|w| w.thid)
            .collect();
        owners.extend(
            self.sema_waiters
                .iter()
                .filter(|w| w.callback)
                .map(|w| w.thid),
        );
        for c in &self.conds {
            owners.extend(
                c.waiters
                    .iter()
                    .filter(|w| w.callback)
                    .map(|w| w.thid),
            );
        }
        if owners.is_empty() {
            self.cb_waiters_maybe.set(false);
        }
        owners
    }

    /// At a sema `...CB` resume, take the count if no queued waiter the
    /// count can satisfy stands ahead of this wait.
    pub(super) fn sema_cb_try_resume(&mut self, uid: i32, need: i32) -> bool {
        let uid = self.resolve_uid(uid);
        let count = self.sema_rec(uid)
            .map(|s| s.count)
            .unwrap_or(0);
        if count < need
            || self
                .sema_waiters
                .iter()
                .any(|w| w.uid == uid && w.need <= count)
        {
            return false;
        }
        self.sema_signal(uid, -need);
        true
    }

    pub(super) fn evf_waiter_count(&self, uid: i32) -> u32 {
        let uid = self.resolve_uid(uid);
        self.evf_waiters.iter().filter(|w| w.uid == uid).count() as u32
    }

    pub(super) fn evf_first_waiter(&self, uid: i32) -> Option<i32> {
        let uid = self.resolve_uid(uid);
        self.evf_waiters.iter().find(|w| w.uid == uid).map(|w| w.thid)
    }

    /// Release every waiter on `uid` with `code`, returning how many were released.
    pub(super) fn release_evf_waiters(&mut self, cx: &mut Sched, uid: i32, code: u32) -> usize {
        let uid = self.resolve_uid(uid);
        let pattern = self.event_pattern(uid);
        let waiters = self.take_evf_waiters(uid);
        for w in &waiters {
            if code == SCE_KERNEL_ERROR_WAIT_DELETE {
                write_event_delete_result(cx, w, pattern);
            } else if code == SCE_KERNEL_ERROR_WAIT_CANCEL && w.event_wait {
                write_event_error_result(cx, w);
            }
            write_event_remaining(cx, w);
            wake!(cx, w.thid);
            cx.resume_code(w.thid, code);
        }
        waiters.len()
    }

    /// Drop the pattern record for `uid` without touching its waiters.
    pub(super) fn drop_event_record(&mut self, uid: i32) {
        let uid = self.resolve_uid(uid);
        self.event_flags.retain(|(u, _)| *u != uid);
        self.forget_references(uid);
    }

    pub(super) fn event_clear(&mut self, uid: i32, bits: u32) {
        let uid = self.resolve_uid(uid);
        if let Some((_, p)) = self.evf_rec_mut(uid) {
            *p &= bits;
        }
    }

    pub(super) fn event_pattern(&self, uid: i32) -> u32 {
        let uid = self.resolve_uid(uid);
        self.event_flags
            .iter()
            .find(|(u, _)| *u == uid)
            .map(|(_, p)| *p)
            .unwrap_or(0)
    }

    pub(super) fn create_simple_event(&mut self, uid: i32, attr: u32, init: u32) {
        self.create_event_flag(uid, init);
        self.simple_events.insert(uid, (attr, 0));
    }

    pub(super) fn simple_event_mode(&self, uid: i32) -> Option<u32> {
        let uid = self.resolve_uid(uid);
        self.simple_events.get(&uid).map(|(attr, _)| {
            Self::EVF_WAITOR
                | if attr & Self::SIMPLE_EVENT_AUTO_RESET != 0 {
                    // Clear the matched bits only, not the whole pattern.
                    Self::EVF_WAITCLEAR_PAT
                } else {
                    0
                }
        })
    }

    pub(super) fn set_simple_event_data(&mut self, uid: i32, data: u64) {
        let uid = self.resolve_uid(uid);
        if let Some(e) = self.simple_events.get_mut(&uid) {
            e.1 = data;
        }
    }

    pub(super) fn simple_event_data(&self, uid: i32) -> u64 {
        let uid = self.resolve_uid(uid);
        self.simple_events.get(&uid).map_or(0, |e| e.1)
    }

    pub(super) fn delete_simple_event(&mut self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        if self.simple_events.remove(&uid).is_none() {
            return false;
        }
        self.event_flags.retain(|(u, _)| *u != uid);
        self.forget_references(uid);
        true
    }

    /// Remove and return the threads still parked on event flag `uid`. A
    /// waiter no set can satisfy (a zero wait pattern under an OR wait) is
    /// still here after every satisfiable waiter was released; deleting the
    /// event must hand these back so the caller can wake them rather than
    /// leave them parked on an object that no longer exists.
    pub(super) fn take_evf_waiters(&mut self, uid: i32) -> Vec<EvfWaiter> {
        let uid = self.resolve_uid(uid);
        let mut taken = Vec::new();
        let mut i = 0;
        while i < self.evf_waiters.len() {
            if self.evf_waiters[i].uid == uid {
                taken.push(self.evf_waiters.remove(i));
            } else {
                i += 1;
            }
        }
        taken
    }

    /// Destroy event flag `uid`: drop the pattern, its name/params (and any simple-event
    /// record on the same uid) and release every parked waiter with
    /// `SCE_KERNEL_ERROR_WAIT_DELETE`. `false` for an unknown uid.
    pub(super) fn delete_event_flag(&mut self, cx: &mut Sched, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        if !self.evf_exists(uid) {
            return false;
        }
        let pattern = self.event_pattern(uid);
        self.event_flags.retain(|(u, _)| *u != uid);
        self.event_flag_names.remove(&uid);
        self.event_flag_params.remove(&uid);
        self.simple_events.remove(&uid);
        self.forget_references(uid);
        for w in self.take_evf_waiters(uid) {
            write_event_delete_result(cx, &w, pattern);
            write_event_remaining(cx, &w);
            wake!(cx, w.thid);
            cx.resume_code(w.thid, SCE_KERNEL_ERROR_WAIT_DELETE);
        }
        true
    }

    /// Cancel event flag `uid`: release every parked waiter with
    /// `SCE_KERNEL_ERROR_WAIT_CANCEL`, report `set_pattern` through each
    /// waiter's `outBits`, and set the pattern to it, returning how many
    /// waiters were released. `None` for an unknown uid or a simple event,
    /// which shares this storage but is its own family.
    pub(super) fn cancel_event_flag(
        &mut self,
        cx: &mut Sched,
        uid: i32,
        set_pattern: u32,
    ) -> Option<i32> {
        let uid = self.resolve_uid(uid);
        if !self.evf_exists(uid) || self.simple_events.contains_key(&uid) {
            return None;
        }
        if let Some((_, p)) = self.evf_rec_mut(uid) {
            *p = set_pattern;
        }
        let waiters = self.take_evf_waiters(uid);
        for w in &waiters {
            if w.out_addr != 0 {
                cx.stat_write(w.out_addr, set_pattern);
            }
            write_event_remaining(cx, w);
            wake!(cx, w.thid);
            cx.resume_code(w.thid, SCE_KERNEL_ERROR_WAIT_CANCEL);
        }
        Some(waiters.len() as i32)
    }

    // message pipes

    pub(super) fn msg_pipe_create(&mut self, uid: i32, name: &str, attr: u32, buf_size: u32) {
        self.msg_pipes
            .insert(uid, std::collections::VecDeque::new());
        self.msg_pipe_params
            .insert(uid, (name.to_string(), attr, buf_size));
    }

    pub(super) fn msg_pipe_remove(&mut self, uid: i32) -> bool {
        let uid = self.resolve_uid(uid);
        self.msg_pipe_params.remove(&uid);
        let existed = self.msg_pipes.remove(&uid).is_some();
        if existed {
            self.forget_references(uid);
        }
        existed
    }

    pub(super) fn msg_pipe_by_name(&self, name: &str) -> Option<i32> {
        if name.is_empty() {
            return None;
        }
        self.msg_pipe_params
            .iter()
            .find(|(uid, (n, attr, _))| {
                n == name
                    && attr & SCE_KERNEL_ATTR_OPENABLE != 0
                    && self.msg_pipes.contains_key(uid)
            })
            .map(|(uid, _)| *uid)
    }

    /// `(name, attr, bufSize, freeSize, receive waiters)` for a live pipe.
    pub(super) fn msg_pipe_info(&self, uid: i32) -> Option<(&str, u32, u32, u32, u32)> {
        let opened = self.uid_attr(uid);
        let uid = self.resolve_uid(uid);
        let pipe = self.msg_pipes.get(&uid)?;
        let (name, attr, buf_size) = self.msg_pipe_params.get(&uid)?;
        let held = u32::try_from(pipe.len()).unwrap_or(u32::MAX);
        let waiters = self.msgpipe_waiters.iter().filter(|w| w.uid == uid).count() as u32;
        Some((
            name.as_str(),
            *attr | opened,
            *buf_size,
            buf_size.saturating_sub(held),
            waiters,
        ))
    }

    pub(super) fn msg_pipe(&self, uid: i32) -> Option<&std::collections::VecDeque<u8>> {
        let uid = self.resolve_uid(uid);
        self.msg_pipes.get(&uid)
    }

    pub(super) fn msg_pipe_mut(&mut self, uid: i32) -> Option<&mut std::collections::VecDeque<u8>> {
        let uid = self.resolve_uid(uid);
        self.msg_pipes.get_mut(&uid)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn msgpipe_block(
        &mut self,
        uid: i32,
        thid: i32,
        segs: Vec<(u32, u32)>,
        size: u32,
        full: bool,
        result: u32,
        deadline: Option<u64>,
    ) {
        let uid = self.resolve_uid(uid);
        self.note_parked_waiter(deadline, false);
        self.msgpipe_waiters.push(MsgPipeWaiter {
            uid,
            thid,
            segs,
            size,
            full,
            result,
            deadline,
        });
    }

    pub(super) fn msgpipe_release(&mut self, cx: &mut Sched, uid: i32, code: u32) -> u32 {
        let uid = self.resolve_uid(uid);
        let mut n = 0;
        let mut i = 0;
        while i < self.msgpipe_waiters.len() {
            if self.msgpipe_waiters[i].uid == uid {
                let w = self.msgpipe_waiters.remove(i);
                wake!(cx, w.thid);
                cx.resume_code(w.thid, code);
                n += 1;
            } else {
                i += 1;
            }
        }
        n
    }

    pub(super) fn msgpipe_service(&mut self, cx: &mut Sched, ctx: &mut GuestCtx, uid: i32) {
        let uid = self.resolve_uid(uid);
        loop {
            let held = self.msg_pipes.get(&uid).map_or(0, |p| p.len());
            let Some(idx) = self.msgpipe_waiters.iter().position(|x| x.uid == uid) else {
                break;
            };
            let x = &self.msgpipe_waiters[idx];
            let ok = if x.full {
                held >= x.size as usize
            } else {
                held > 0
            };
            if !ok {
                break;
            }
            let x = self.msgpipe_waiters.remove(idx);
            let n = (x.size as usize).min(held);
            let bytes: Vec<u8> = self
                .msg_pipes
                .get_mut(&uid)
                .expect("held > 0")
                .drain(..n)
                .collect();
            let mut off = 0usize;
            for (buf, seg) in &x.segs {
                let take = (*seg as usize).min(bytes.len() - off);
                ctx.write_bytes(*buf, &bytes[off..off + take]);
                off += take;
                if off == bytes.len() {
                    break;
                }
            }
            if x.result != 0 {
                ctx.write_u32(x.result, n as u32);
            }
            wake!(cx, x.thid);
        }
    }

    // time: deadlines and expiry

    /// The earliest pending timed-wake deadline among the sync waits, with who waits on it -
    /// `sleepers` (the host's pure sleeps) slotted in right after the lightweight-cond waits.
    /// That position is not cosmetic: `min_by_key` keeps the FIRST of equal deadlines, and only
    /// one wait may be credited for an idle jump, so the order decides the attribution.
    pub(super) fn earliest_deadline_owner(
        &self,
        sleepers: impl Iterator<Item = (u64, IdleOwner)>,
    ) -> Option<(u64, IdleOwner)> {
        let own = |kind: IdleKind, thid: i32| IdleOwner { kind, thid };
        let lw = self
            .lwcond_waiters
            .iter()
            .filter_map(|&(t, _, d)| d.map(|d| (d, own(IdleKind::LwCond, t))));
        let ev = self
            .evf_waiters
            .iter()
            .filter_map(|w| w.deadline.map(|d| (d, own(IdleKind::EventFlag, w.thid))));
        let sem = self
            .sema_waiters
            .iter()
            .filter_map(|w| w.deadline.map(|d| (d, own(IdleKind::Sema, w.thid))));
        let cnd = self.conds.iter().flat_map(|c| {
            c.waiters
                .iter()
                .filter_map(|w| w.deadline.map(|d| (d, own(IdleKind::Cond, w.thid))))
        });
        // A timed lightweight-mutex lock is a real deadline like any other: omitted here, the
        // scheduler would refuse to jump the clock for it and a run where every other thread
        // is parked would report a DEADLOCK instead of letting the lock time out.
        let lwm = self.lwmutexes.iter().flat_map(|m| {
            m.waiters
                .iter()
                .filter_map(|x| x.deadline.map(|d| (d, own(IdleKind::LwMutex, x.thid))))
        });
        // `min_by_key` on the deadline alone: two waits can share a deadline and either is a
        // correct answer for the JUMP, but only one may be credited for the time or the
        // attribution double-counts.
        let mpp = self
            .msgpipe_waiters
            .iter()
            .filter_map(|w| w.deadline.map(|d| (d, own(IdleKind::MsgPipe, w.thid))));
        let mtx = self.mutexes.iter().flat_map(|m| {
            m.waiters
                .iter()
                .filter_map(|x| x.deadline.map(|d| (d, own(IdleKind::Mutex, x.thid))))
        });
        let rw = self.rwlocks.iter().flat_map(|l| {
            l.waiters
                .iter()
                .filter_map(|x| x.deadline.map(|d| (d, own(IdleKind::RwLock, x.thid))))
        });
        lw.chain(sleepers)
            .chain(ev)
            .chain(sem)
            .chain(cnd)
            .chain(lwm)
            .chain(mtx)
            .chain(mpp)
            .chain(rw)
            .min_by_key(|&(d, _)| d)
    }

    /// Record a parked waiter's deadline and callback flag
    /// against the sweep gates. Every waiter insertion calls
    /// this; removals never raise the watermark, so it can
    /// only be stale low (one extra sweep), never stale high
    /// (a missed expiry).
    fn note_parked_waiter(&mut self, deadline: Option<u64>, callback: bool) {
        if let Some(d) = deadline {
            self.next_timed_wait_us.0 = self.next_timed_wait_us.0.min(d);
        }
        if callback {
            self.cb_waiters_maybe.set(true);
        }
    }

    /// The expiry gate as it stands: the earliest timed
    /// deadline a sweep is owed at, or `u64::MAX` for none.
    #[cfg(test)]
    pub(super) fn next_timed_wait_us(&self) -> u64 {
        self.next_timed_wait_us.0
    }

    /// Restate the gate exactly from the waiters still
    /// parked. Runs at the end of a sweep that ran, over the
    /// same records the sweep just walked.
    fn recompute_next_timed_wait(&mut self) {
        let mut next = u64::MAX;
        let mut note = |deadline: Option<u64>| {
            if let Some(d) = deadline {
                next = next.min(d);
            }
        };
        for &(_, _, deadline) in &self.lwcond_waiters {
            note(deadline);
        }
        for m in &self.lwmutexes {
            for x in &m.waiters {
                note(x.deadline);
            }
        }
        for m in &self.mutexes {
            for x in &m.waiters {
                note(x.deadline);
            }
        }
        for l in &self.rwlocks {
            for x in &l.waiters {
                note(x.deadline);
            }
        }
        for w in &self.sema_waiters {
            note(w.deadline);
        }
        for c in &self.conds {
            for w in &c.waiters {
                note(w.deadline);
            }
        }
        for w in &self.msgpipe_waiters {
            note(w.deadline);
        }
        for w in &self.evf_waiters {
            note(w.deadline);
        }
        self.next_timed_wait_us.0 = next;
    }

    /// The FIRST half of the timed-wait expiry at `cx.now`: lightweight conds, lightweight
    /// mutexes and reader/writer locks. The host's pure sleeps expire between this and
    /// [`expire_waits`](Self::expire_waits), which keeps the wake order the scheduler has
    /// always seen.
    pub(super) fn expire_locks(&mut self, cx: &mut Sched, timeout_wakes: &mut Vec<i32>) {
        let now = cx.now;
        if now < self.next_timed_wait_us.0 {
            return;
        }
        // Timed lightweight-cond waits: like the heavyweight cond, a timed-out
        // WaitLwCond re-acquires its bound mutex before resuming, so collect the
        // expirees, then hand each to its mutex (or wake directly if none is bound).
        let mut expired_lw: Vec<(i32, u32)> = Vec::new(); // (thid, cond work address)
        self.lwcond_waiters
            .retain(|&(thid, work, deadline)| match deadline {
                Some(d) if d <= now => {
                    expired_lw.push((thid, work));
                    false
                }
                _ => true,
            });
        // The conds' published waiter counts are left standing
        // high, as the lightweight mutex's parked count is below:
        // no guest memory is reachable here, and a high word only
        // sends the next signal to the host, which republishes it.
        for (thid, work) in expired_lw {
            timeout_wakes.push(thid);
            cx.resume_code(thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            match self.lwcond_mutex_of(work) {
                // No guest memory is reachable here (see `resolve_deferred_lwmutex`), and
                // deciding this needs to READ the work area, so queue the intent and let
                // the scheduler settle it before anything resumes.
                Some(mutex_work) => self.pending_lwmutex_acquires.push((mutex_work, thid)),
                None => wake!(cx, thid),
            }
        }
        // Timed lightweight-MUTEX locks whose deadline passed. Unlike a cond wait there is
        // nothing to re-acquire - the whole point is that the lock was never taken - so the
        // thread is simply woken carrying WAIT_TIMEOUT, which is what
        // `sceKernelLockLwMutex` returns when its timeout expires. The parked COUNT in the
        // work area is refreshed by the next unlock; it is a hint for the inline fast path
        // (non-zero means "go to the host"), and leaving it high only costs a crossing.
        for m in self.lwmutexes.iter_mut() {
            m.waiters.retain(|x| match x.deadline {
                Some(d) if d <= now => {
                    wake!(cx, x.thid);
                    cx.resume_code(x.thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                    false
                }
                _ => true,
            });
        }
        // Timed kernel-MUTEX locks whose deadline passed: nothing was taken, so the
        // thread is woken carrying WAIT_TIMEOUT and leaves the queue. The table's
        // parked count is refreshed by the next host unlock; leaving it high only
        // keeps the inline form off this mutex until then.
        for m in self.mutexes.iter_mut() {
            m.waiters.retain(|x| match x.deadline {
                Some(d) if d <= now => {
                    wake!(cx, x.thid);
                    cx.resume_code(x.thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                    false
                }
                _ => true,
            });
        }
        // Timed reader/writer lock waits: like the lightweight mutex, nothing was taken, so
        // the thread is woken carrying WAIT_TIMEOUT. Its leaving the queue can let readers
        // queued behind it in (a parked WRITER holds back later readers), so each lock that
        // lost a waiter is re-granted.
        let mut rw_touched = Vec::new();
        for l in self.rwlocks.iter_mut() {
            let before = l.waiters.len();
            l.waiters.retain(|x| match x.deadline {
                Some(d) if d <= now => {
                    wake!(cx, x.thid);
                    cx.resume_code(x.thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                    false
                }
                _ => true,
            });
            if l.waiters.len() != before {
                rw_touched.push(l.uid);
            }
        }
        for uid in rw_touched {
            self.rwlock_grant(cx, uid);
        }
    }

    /// The SECOND half of the timed-wait expiry: semaphores, heavyweight conds, message pipes
    /// and event flags. `clock` is `(quanta, wall floor, idle jumps)` now and `frame` the
    /// display frame, for the line a timed-out semaphore wait leaves in [`timed_out_waits`].
    pub(super) fn expire_waits(
        &mut self,
        cx: &mut Sched,
        timeout_wakes: &mut Vec<i32>,
        clock: (u64, u64, u64),
        frame: u64,
    ) {
        let now = cx.now;
        if now < self.next_timed_wait_us.0 {
            return;
        }
        // Timed semaphore waits whose deadline passed: wake with WAIT_TIMEOUT. The
        // count is untouched (nothing was available to consume).
        let (q, wl, idl) = clock;
        self.sema_waiters.retain(|w| match w.deadline {
            Some(d) if d <= now => {
                cx.write_remaining(w.timeout_addr, Some(d));
                wake!(cx, w.thid);
                cx.resume_code(w.thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                note_timed_out_wait(format!(
                    "f{frame} sema {:#x} thread {:#x}: timeout {} us expired after {} us of guest time = quanta {} + wall floor {} + idle jumps {} (+ other {})",
                    w.uid,
                    w.thid,
                    d.saturating_sub(w.began.0),
                    now.saturating_sub(w.began.0),
                    q.saturating_sub(w.began.1),
                    wl.saturating_sub(w.began.2),
                    idl.saturating_sub(w.began.3),
                    now.saturating_sub(w.began.0)
                        .saturating_sub(q.saturating_sub(w.began.1) + wl.saturating_sub(w.began.2) + idl.saturating_sub(w.began.3)),
                ));
                false
            }
            _ => true,
        });
        // Timed heavyweight cond waits whose deadline passed: a timed-out WaitCond must
        // re-acquire its mutex before returning, so collect the expirees first, then
        // hand each to its mutex (taken now if free, else queued behind the owner). The
        // WAIT_TIMEOUT code is delivered whenever the thread ultimately resumes.
        let mut expired_cond: Vec<(i32, i32, u32)> = Vec::new(); // (thid, mutex uid, timeout word)
        for c in self.conds.iter_mut() {
            let mutex = c.mutex;
            c.waiters.retain(|w| match w.deadline {
                Some(d) if d <= now => {
                    expired_cond.push((w.thid, mutex, w.timeout_addr));
                    false
                }
                _ => true,
            });
        }
        for (thid, mutex, timeout_addr) in expired_cond {
            if timeout_addr != 0 {
                cx.stat_write(timeout_addr, 0);
            }
            cx.resume_code(thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            // No guest memory is reachable here and re-acquiring now needs to READ the mutex
            // table, so the intent is queued and the scheduler settles it before anything
            // resumes - the same deferral `pending_lwmutex_acquires` already makes, and for
            // the same reason. See `resolve_deferred_lwmutex`.
            self.pending_mutex_acquires.push((mutex, thid));
            timeout_wakes.push(thid);
        }
        // Timed event waits whose deadline passed: wake with WAIT_TIMEOUT.
        // An event flag reports its current pattern through outBits; a simple
        // event or timer reports a zero result pattern.
        // Timed message-pipe receives: wake with WAIT_TIMEOUT and nothing received.
        let mut expired_mpp = Vec::new();
        self.msgpipe_waiters.retain(|w| match w.deadline {
            Some(d) if d <= now => {
                expired_mpp.push((w.thid, w.result));
                false
            }
            _ => true,
        });
        for (thid, result) in expired_mpp {
            if result != 0 {
                cx.stat_write(result, 0);
            }
            wake!(cx, thid);
            cx.resume_code(thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        }
        let patterns = &self.event_flags;
        self.evf_waiters.retain(|w| match w.deadline {
            Some(d) if d <= now => {
                if w.out_addr != 0 {
                    let p = if w.event_wait {
                        0
                    } else {
                        patterns
                            .iter()
                            .find(|(u, _)| *u == w.uid)
                            .map(|(_, p)| *p)
                            .unwrap_or(0)
                    };
                    cx.stat_write(w.out_addr, p);
                }
                if w.timeout_addr != 0 {
                    cx.stat_write(w.timeout_addr, 0);
                }
                wake!(cx, w.thid);
                cx.resume_code(w.thid, SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                false
            }
            _ => true,
        });
        // The pair of sweeps has run; restate the gate from
        // what is still parked. `expire_locks` alone leaves
        // it stale low, which only costs one more sweep.
        self.recompute_next_timed_wait();
    }

    // reports

    /// What thread `thid` is parked on among the sync objects, as one line - `None` when it
    /// is in none of their waiter lists. The order is the stall dump's, which reports the
    /// first list a thread appears in.
    /// The census bucket for `thid`'s sync wait, or `None` when it is in no
    /// waiter list. Same first-match order as [`Self::wait_state`], without
    /// building its phrase: this runs at every park, the phrase only when a
    /// person reads a dump. A guest-chosen object name therefore cannot
    /// sway the bucket the way it could sway phrase classification.
    pub(super) fn wait_bucket(&self, thid: i32) -> Option<usize> {
        use crate::census as c;
        if self.lwmutexes.iter().any(|m| m.waiters.iter().any(|x| x.thid == thid)) {
            Some(c::BLOCK_LWMUTEX)
        } else if self.mutexes.iter().any(|m| m.waiters.iter().any(|x| x.thid == thid)) {
            Some(c::BLOCK_MUTEX)
        } else if self.rwlocks.iter().any(|l| l.waiters.iter().any(|w| w.thid == thid)) {
            Some(c::BLOCK_RWLOCK)
        } else if self.sema_waiters.iter().any(|w| w.thid == thid) {
            Some(c::BLOCK_SEMA)
        } else if self.msgpipe_waiters.iter().any(|w| w.thid == thid) {
            Some(c::BLOCK_MSGPIPE)
        } else if self.evf_waiters.iter().any(|w| w.thid == thid) {
            Some(c::BLOCK_EVF)
        } else if self.conds.iter().any(|c| c.waiters.iter().any(|w| w.thid == thid)) {
            Some(c::BLOCK_COND)
        } else if self.lwcond_waiters.iter().any(|(t, _, _)| *t == thid) {
            Some(c::BLOCK_LWCOND)
        } else {
            None
        }
    }

    pub(super) fn wait_state(&self, thid: i32) -> Option<String> {
        for m in &self.lwmutexes {
            if m.waiters.iter().any(|x| x.thid == thid) {
                // No owner here on purpose: it lives in the guest's work area now, and
                // this dump has no guest memory. Naming the address is enough to go and
                // read it (`VITARS_PEEK=<work>:16`), and inventing a host-side echo of
                // it would print a value the inline take never updated - a wrong answer
                // in the one report that exists to explain a deadlock.
                return Some(format!(
                    "blocked on lwmutex work={:#010x} ({} parked; owner is in the work area)",
                    m.work,
                    m.waiters.len()
                ));
            }
        }
        for m in &self.mutexes {
            if m.waiters.iter().any(|x| x.thid == thid) {
                return Some(format!(
                    "blocked on mutex uid={:#x} (owner={:?})",
                    m.uid, m.owner
                ));
            }
        }
        for l in &self.rwlocks {
            if let Some(w) = l.waiters.iter().find(|w| w.thid == thid) {
                return Some(format!(
                    "blocked on rwlock uid={:#x} {:?} for {} (writer={:?} readers={:x?})",
                    l.uid,
                    l.name,
                    if w.write { "WRITE" } else { "READ" },
                    l.writer,
                    l.readers
                ));
            }
        }
        if let Some(w) = self.sema_waiters.iter().find(|w| w.thid == thid) {
            // The semaphore's own state beside the wait: a waiter parked while the count already
            // covers its need is a LOST WAKE-UP, and the line alone could not say so.
            let state = self
                .sema_info(w.uid)
                .map(|(name, _, _, count, max, waiting)| {
                    format!(" ({name:?} count={count} max={max} waiting={waiting})")
                })
                .unwrap_or_else(|| " (NO SUCH SEMAPHORE)".into());
            return Some(format!(
                "blocked on sema uid={:#x} need={}{state}",
                w.uid, w.need
            ));
        }
        if let Some(w) = self.msgpipe_waiters.iter().find(|w| w.thid == thid) {
            return Some(format!(
                "blocked on msgpipe uid={:#x} want={} ({}) holding={}",
                w.uid,
                w.size,
                if w.full { "FULL" } else { "ASAP" },
                self.msg_pipes.get(&w.uid).map_or(0, |p| p.len())
            ));
        }
        if let Some(w) = self.evf_waiters.iter().find(|w| w.thid == thid) {
            let pattern = self
                .event_flags
                .iter()
                .find(|(u, _)| *u == w.uid)
                .map(|(_, p)| *p)
                .unwrap_or(0);
            return Some(format!(
                "blocked on eventflag uid={:#x}{} want={:#x} mode={:#x} have={:#x}{}",
                w.uid,
                match self.event_flag_name(w.uid) {
                    "" => String::new(),
                    n => format!(" {n:?}"),
                },
                w.bits,
                w.mode,
                pattern,
                match w.deadline {
                    Some(d) => format!(" deadline_us={d}"),
                    None => String::new(),
                }
            ));
        }
        for c in &self.conds {
            if c.waiters.iter().any(|w| w.thid == thid) {
                return Some(format!(
                    "blocked on cond uid={:#x} (mutex uid={:#x})",
                    c.uid, c.mutex
                ));
            }
        }
        if let Some((_, work, deadline)) = self.lwcond_waiters.iter().find(|(t, _, _)| *t == thid) {
            return Some(format!(
                "blocked on lwcond work={work:#010x} deadline={deadline:?}"
            ));
        }
        None
    }

    /// Append every sync object's ownership and waiter state to the stall dump `s`. With
    /// `read_word`, the lightweight mutexes' guest-resident owner and count are printed too.
    pub(super) fn dump_into(&self, s: &mut String, read_word: Option<&dyn Fn(u32) -> u32>) {
        use std::fmt::Write;
        let _ = writeln!(s, "lwmutexes ({}):", self.lwmutexes.len());
        for m in &self.lwmutexes {
            // Owner and count are guest-resident (`vita::lwwork`). WITH a reader they are
            // printed here, which is the line that names the thread holding a mutex a stalled
            // one is parked on; without, `VITARS_PEEK=<work>:16` reads them in that order.
            //
            // The owner is only meaningful while the COUNT is non-zero - thid 0 is the main
            // thread, so no owner value can spell "nobody" - which is why both are printed
            // and a count of zero says FREE outright rather than leaving a stale owner to be
            // read as the holder.
            match read_word {
                Some(read) => {
                    let (owner, count) = (
                        read(m.work + crate::vita::lwwork::off::OWNER),
                        read(m.work + crate::vita::lwwork::off::COUNT),
                    );
                    let held = if count == 0 {
                        "FREE".to_string()
                    } else {
                        format!("held by thid={owner:#x} count={count}")
                    };
                    let _ = writeln!(s, "  work={:#010x} {held} parked={:x?}", m.work, m.waiters);
                }
                None => {
                    let _ = writeln!(s, "  work={:#010x} parked={:x?}", m.work, m.waiters);
                }
            }
        }
        let _ = writeln!(s, "mutexes ({}):", self.mutexes.len());
        for m in &self.mutexes {
            let _ = writeln!(
                s,
                "  uid={:#x} owner={:?} count={} waiters={:x?}",
                m.uid, m.owner, m.count, m.waiters
            );
        }
        let _ = writeln!(s, "rwlocks ({}):", self.rwlocks.len());
        for l in &self.rwlocks {
            let waiters: Vec<(i32, bool)> = l.waiters.iter().map(|w| (w.thid, w.write)).collect();
            let _ = writeln!(
                s,
                "  uid={:#x} name={:?} writer={:?}x{} readers={:x?} waiters(thid,write)={waiters:x?}",
                l.uid, l.name, l.writer, l.write_count, l.readers
            );
        }
        let _ = writeln!(s, "semaphores ({}):", self.semaphores.len());
        for sem in &self.semaphores {
            let waiters: Vec<(i32, i32)> = self
                .sema_waiters
                .iter()
                .filter(|w| w.uid == sem.uid)
                .map(|w| (w.thid, w.need))
                .collect();
            let _ = writeln!(
                s,
                "  uid={:#x} name={:?} count={} waiters(thid,need)={waiters:x?}",
                sem.uid, sem.name, sem.count
            );
        }
        // Event flags were missing from this dump entirely, and they are what a title's
        // own worker threads actually park on - so a stall could show every printed
        // list empty while several threads were blocked.
        let _ = writeln!(s, "event flags ({}):", self.event_flags.len());
        for (uid, pattern) in &self.event_flags {
            let waiters: Vec<(i32, u32)> = self
                .evf_waiters
                .iter()
                .filter(|w| w.uid == *uid)
                .map(|w| (w.thid, w.bits))
                .collect();
            if !waiters.is_empty() {
                let _ = writeln!(
                    s,
                    "  uid={uid:#x} pattern={pattern:#x} waiters(thid,want)={waiters:x?}"
                );
            }
        }
        let _ = writeln!(s, "cond waiters:");
        for c in &self.conds {
            let w: Vec<i32> = c.waiters.iter().map(|x| x.thid).collect();
            if !w.is_empty() {
                let _ = writeln!(
                    s,
                    "  cond uid={:#x} mutex={:#x} waiters={:x?}",
                    c.uid, c.mutex, w
                );
            }
        }
        let _ = writeln!(
            s,
            "lwcond waiters (thid, cond_work, deadline): {:x?}",
            self.lwcond_waiters
        );
        let _ = writeln!(
            s,
            "lwcond->mutex bindings (cond_work, mutex_work): {:x?}",
            self.lwcond_mutex
        );
    }
}

#[cfg(test)]
mod uid_table_tests {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Words(BTreeMap<u32, u32>);

    impl GuestWords for Words {
        fn word(&self, addr: u32) -> u32 {
            self.0.get(&addr).copied().unwrap_or(0)
        }
        fn set_word(&mut self, addr: u32, value: u32) {
            self.0.insert(addr, value);
        }
    }

    // The uid tables are binary-searched on every dispatched sync
    // call, so creation must keep each one sorted by uid even when
    // uids arrive out of order, and every lookup must still name
    // exactly the object a linear scan would have found.
    #[test]
    fn uid_tables_stay_sorted_and_lookups_stay_exact() {
        let mut sync = SyncObjects::default();
        let mut words = Words::default();
        // Deliberately out of order, with gaps: production uids are
        // monotonic, but the invariant must not rest on that.
        let uids = [0x410, 0x108, 0x2f0, 0x109, 0x900, 0x10a];
        for &uid in &uids {
            sync.create_sema(uid, "s", 0, 1, 4);
            sync.create_mutex(&mut words, uid + 1, "m", 0x02, 0, None);
            sync.create_cond(uid + 2, "c", 0, uid + 1);
            sync.create_rwlock(uid + 3, "r", 0);
            sync.create_event_flag(uid + 4, 0);
        }
        let sorted = |v: &[i32]| v.windows(2).all(|w| w[0] < w[1]);
        assert!(sorted(
            &sync.semaphores.iter().map(|s| s.uid).collect::<Vec<_>>()
        ));
        assert!(sorted(
            &sync.mutexes.iter().map(|m| m.uid).collect::<Vec<_>>()
        ));
        assert!(sorted(&sync.conds.iter().map(|c| c.uid).collect::<Vec<_>>()));
        assert!(sorted(
            &sync.rwlocks.iter().map(|l| l.uid).collect::<Vec<_>>()
        ));
        assert!(sorted(
            &sync.event_flags.iter().map(|&(u, _)| u).collect::<Vec<_>>()
        ));

        for &uid in &uids {
            assert!(sync.sema_exists(uid), "sema {uid:#x}");
            assert!(sync.mutex_exists(uid + 1), "mutex {:#x}", uid + 1);
            assert!(sync.mutex_recursive(uid + 1));
            assert!(sync.cond_exists(uid + 2), "cond {:#x}", uid + 2);
            assert!(!sync.sema_exists(uid + 5));
            assert!(!sync.mutex_exists(uid + 5));
            // Each semaphore's own count moves, nobody else's.
            assert!(sync.sema_try_acquire(uid, 1));
            assert!(!sync.sema_try_acquire(uid, 1));
            sync.sema_signal(uid, 1);
            assert!(sync.sema_try_acquire(uid, 1));
        }

        // An opened alias resolves to its creating uid, and a
        // deleted creating uid stops naming the object while the
        // alias still does.
        sync.register_alias(uids[0], 0x777);
        assert_eq!(sync.resolve_uid(0x777), uids[0]);
        assert!(sync.sema_exists(0x777));
        let (canonical, last) = sync.take_reference(uids[0]).expect("a live reference");
        assert_eq!((canonical, last), (uids[0], false));
        assert_eq!(sync.guest_uid(uids[0]), -1);
        assert_eq!(sync.guest_uid(0x777), uids[0]);
        let (canonical, last) = sync.take_reference(0x777).expect("the alias reference");
        assert_eq!((canonical, last), (uids[0], true));
        assert_eq!(sync.resolve_uid(0x777), 0x777);
    }
}

#[cfg(test)]
mod park_tests {
    use super::*;
    use crate::vita::{kmutex, lwwork};
    use std::collections::BTreeMap;

    /// Words that record every waiter publication and can
    /// land a release the instant a publication lands - the
    /// interleaving the park side must survive without
    /// spinning or losing the wakeup.
    #[derive(Default)]
    struct ParkWords {
        map: BTreeMap<u32, u32>,
        waiters: u32,
        count: u32,
        owner: u32,
        publications: Vec<u32>,
        free_on_publish: bool,
    }

    impl GuestWords for ParkWords {
        fn word(&self, addr: u32) -> u32 {
            self.map.get(&addr).copied().unwrap_or(0)
        }
        fn set_word(&mut self, addr: u32, value: u32) {
            self.map.insert(addr, value);
            if addr == self.waiters {
                self.publications.push(value);
                if self.free_on_publish && value > 0 {
                    self.map.insert(self.count, 0);
                    self.map.insert(self.owner, kmutex::NO_OWNER);
                }
            }
        }
    }

    /// The kernel park: one publication, never reopened to
    /// zero while the waiter stands parked, and a release
    /// landing on the publication is taken instead of
    /// parked on. The old recheck loop republished zero and
    /// retried for as long as holders kept flipping.
    #[test]
    fn kernel_park_publishes_once_and_takes_a_raced_release() {
        const TABLE: u32 = 0x8000_0000;
        const UID: i32 = 0x101;
        let entry = kmutex::entry_addr(TABLE, UID);
        for free_on_publish in [false, true] {
            let mut sync = SyncObjects::default();
            sync.set_mutex_table(TABLE);
            let mut words = ParkWords {
                waiters: entry + kmutex::off::WAITERS,
                count: entry + kmutex::off::COUNT,
                owner: entry + kmutex::off::OWNER,
                free_on_publish,
                ..Default::default()
            };
            sync.create_mutex(&mut words, UID, "m", SCE_KERNEL_MUTEX_ATTR_RECURSIVE, 0, None);
            kmutex::set_owner(&mut words, TABLE, UID, 9);
            kmutex::set_count(&mut words, TABLE, UID, 1);
            words.publications.clear();
            let taken = sync.mutex_lock(&mut words, UID, 7, 1, None);
            assert_eq!(taken, free_on_publish);
            if free_on_publish {
                assert_eq!(words.publications, [1, 0], "publish, take, restate");
                assert_eq!(kmutex::owner(&words, TABLE, UID), Some(7));
                assert!(sync.mutex_rec(UID).unwrap().waiters.is_empty());
            } else {
                assert_eq!(words.publications, [1], "never reopened while parked");
                assert_eq!(kmutex::owner(&words, TABLE, UID), Some(9));
                assert_eq!(sync.mutex_rec(UID).unwrap().waiters.len(), 1);
            }
        }
    }

    /// The lightweight twin of the kernel park test.
    #[test]
    fn lw_park_publishes_once_and_takes_a_raced_release() {
        const WORK: u32 = 0x8000_1000;
        for free_on_publish in [false, true] {
            let mut sync = SyncObjects::default();
            let mut words = ParkWords {
                waiters: WORK + lwwork::off::WAITERS,
                count: WORK + lwwork::off::COUNT,
                owner: WORK + lwwork::off::OWNER,
                free_on_publish,
                ..Default::default()
            };
            lwwork::init_held(&mut words, WORK, 9, 1, 0);
            words.publications.clear();
            let taken = sync.lwmutex_lock(&mut words, WORK, 7, 1, None);
            assert_eq!(taken, free_on_publish);
            if free_on_publish {
                assert_eq!(words.publications, [1, 0], "publish, take, restate");
                assert_eq!(lwwork::owner(&words, WORK), 7);
                assert_eq!(
                    lwwork::count_word(&words, WORK),
                    1,
                    "contended bit restated clear over an empty queue"
                );
            } else {
                assert_eq!(words.publications, [1], "never reopened while parked");
                assert_eq!(lwwork::owner(&words, WORK), 9);
                assert_ne!(lwwork::count_word(&words, WORK) & lwwork::CONTENDED, 0);
            }
        }
    }
}

#[cfg(test)]
mod wait_bucket_tests {
    use super::*;
    use crate::census::{self, classify_block};

    // The bucket must agree with classifying the dump phrase for
    // every sync wait, in wait_state's first-match order, and a
    // guest-chosen name inside the phrase must not sway it.
    #[test]
    fn wait_bucket_matches_the_phrase_for_every_sync_wait() {
        let mut sync = SyncObjects::default();
        sync.lwmutexes.push(LwMutexRec {
            work: 0x1000,
            waiters: vec![LwMutexWaiter {
                thid: 1,
                deadline: None,
                count: 1,
            }],
            meta: (String::new(), 0, 0),
            created: false,
        });
        sync.mutexes.push(MutexRec {
            uid: 2,
            name: "m".into(),
            attr: 0,
            init: 0,
            owner: Some(9),
            count: 1,
            waiters: vec![MutexWaiter {
                thid: 2,
                deadline: None,
                count: 1,
            }],
        });
        sync.rwlocks.push(RwLockRec {
            uid: 3,
            name: "lwmutex in the name".into(),
            attr: 0,
            writer: Some(9),
            write_count: 1,
            readers: Vec::new(),
            waiters: vec![RwWaiter {
                thid: 3,
                write: true,
                deadline: None,
            }],
        });
        sync.sema_waiters.push(SemaWaiter {
            uid: 4,
            thid: 4,
            need: 1,
            deadline: None,
            callback: false,
            timeout_addr: 0,
            began: (0, 0, 0, 0),
        });
        sync.msgpipe_waiters.push(MsgPipeWaiter {
            uid: 5,
            thid: 5,
            segs: Vec::new(),
            size: 4,
            full: false,
            result: 0,
            deadline: None,
        });
        sync.evf_waiters.push(EvfWaiter {
            uid: 6,
            thid: 6,
            bits: 1,
            mode: 0,
            out_addr: 0,
            deadline: None,
            user_data_addr: 0,
            timeout_addr: 0,
            event_wait: false,
            callback: false,
        });
        sync.conds.push(CondRec {
            uid: 7,
            name: "c".into(),
            attr: 0,
            mutex: 2,
            waiters: vec![CondWaiter {
                thid: 7,
                deadline: None,
                callback: false,
                timeout_addr: 0,
            }],
        });
        sync.lwcond_waiters.push((8, 0x2000, None));

        let want = [
            census::BLOCK_LWMUTEX,
            census::BLOCK_MUTEX,
            census::BLOCK_RWLOCK,
            census::BLOCK_SEMA,
            census::BLOCK_MSGPIPE,
            census::BLOCK_EVF,
            census::BLOCK_COND,
            census::BLOCK_LWCOND,
        ];
        for (i, &bucket) in want.iter().enumerate() {
            let thid = i as i32 + 1;
            assert_eq!(sync.wait_bucket(thid), Some(bucket), "thid {thid}");
            if thid != 3 {
                let phrase = sync.wait_state(thid).expect("a phrase");
                assert_eq!(classify_block(&phrase), bucket, "{phrase}");
            }
        }
        // The rwlock's guest name contains "lwmutex": phrase
        // classification read it as a lwmutex wait, the bucket does not.
        let phrase = sync.wait_state(3).expect("a phrase");
        assert_eq!(classify_block(&phrase), census::BLOCK_LWMUTEX, "{phrase}");
        assert_eq!(sync.wait_bucket(99), None);
        // First match wins when a thread sits in two lists.
        sync.lwcond_waiters.push((1, 0x3000, None));
        assert_eq!(sync.wait_bucket(1), Some(census::BLOCK_LWMUTEX));
    }
}
