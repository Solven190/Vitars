//! Lightweight mutexes and condition variables (SceLibKernel LwMutex/LwCond).
//!
//! Unlike the heavyweight primitives, a lightweight object's state lives in a
//! caller-provided work area (`SceKernelLwMutexWork` / `SceKernelLwCondWork`, both
//! 32 bytes) rather than a kernel handle - libc embeds them directly in its own
//! structures.
//!
//! The MUTEX takes that literally: its identity, owner and recursion count are four words
//! of the guest's own work area ([`super::lwwork`]), which is where the device keeps them
//! and what lets the uncontended take be emitted straight into guest code with no boundary
//! crossing at all. The handlers below are the contended half - parking, waking, and
//! resolving a work area the fast path would not serve.
//!
//! The COND keeps its waiter list host-side (a list of parked thread ids is not something
//! guest memory holds usefully), identified by the id stamped in its own work area.

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, SCE_KERNEL_ERROR_WAIT_TIMEOUT, VitaState};
use crate::vita::lwwork;

/// `SCE_KERNEL_ERROR_LW_MUTEX_FAILED_TO_OWN`: `sceKernelTryLockLwMutex` on a
/// lightweight mutex another thread holds returns this rather than blocking.
const ERR_LW_MUTEX_FAILED_TO_OWN: u32 = 0x8002_8185;

/// `SCE_KERNEL_ERROR_LW_MUTEX_RECURSIVE`: the owner re-locking a lightweight
/// mutex that was not created recursive.
const ERR_LW_MUTEX_RECURSIVE: u32 = 0x8002_8182;

/// `SCE_KERNEL_ERROR_LW_MUTEX_LOCK_OVF`: the owner deepening a lightweight
/// mutex already at the depth ceiling.
const ERR_LW_MUTEX_LOCK_OVF: u32 = 0x8002_8183;

/// `SCE_KERNEL_ERROR_ILLEGAL_COUNT`: a lock/unlock count below one, or a
/// creation `initCount` below zero / above one on a non-recursive mutex.
const ERR_ILLEGAL_COUNT: u32 = 0x8002_000F;

/// `SCE_KERNEL_ERROR_INVALID_ARGUMENT`: a required option block is null.
const ERR_INVALID_ARGUMENT: u32 = 0x8002_0005;

/// `SCE_KERNEL_MUTEX_ATTR_RECURSIVE`: the attribute bit a creation depth
/// above one requires (the lightweight family shares the attribute word).
const ATTR_RECURSIVE: u32 = 0x02;

/// Whether deepening `work` by `count` levels for its current owner would pass
/// the depth ceiling and wrap the count word. Only the owner changes a held
/// count, so this cannot go stale under the caller.
fn lwmutex_lock_overflows(ctx: &GuestCtx, st: &VitaState, work: u32, count: i32) -> bool {
    lwwork::count(ctx, work) != 0
        && lwwork::owner(ctx, work) == st.current_thread()
        && lwwork::count(ctx, work) as i64 + count as i64 > i32::MAX as i64
}

/// `SCE_KERNEL_ERROR_UNKNOWN_LW_COND_ID`: `sceKernelWaitLwCond`/`SignalLwCond` on a
/// lightweight cond that was never created (no `CreateLwCond` observed). The kernel
/// rejects it with this code; it does not block or touch any mutex.
const ERR_UNKNOWN_LW_COND_ID: u32 = 0x8002_81C1;

/// Size of `SceKernelLwCondWork` (`SceInt32 data[4]`), in bytes. Distinct from the
/// [`lwwork::WORK_SIZE`] - a cond work area is half as large, and zeroing the mutex size
/// over it would overrun into whatever the caller placed immediately after.
pub(super) const LW_COND_WORK_SIZE: usize = 16;

/// Resolve a lightweight-cond work pointer to the canonical cond recorded at
/// `sceKernelCreateLwCond`. The kernel identifies a cond by an id stored *inside* its
/// work area, so a caller may legitimately wait or signal on a byte *copy* of the work
/// area at a different address - e.g. a C++ condition-variable wrapper that stages its
/// embedded `SceKernelLwCondWork` on the stack and passes `&copy` to the kernel. A
/// pointer that is itself a known cond resolves directly; otherwise read the identity
/// word the copy carries (written by `create_lw_cond`) and resolve that. `None` means
/// neither the pointer nor its identity word names a created cond.
fn resolve_cond(ctx: &GuestCtx, st: &VitaState, work: u32) -> Option<u32> {
    if st.lwcond_is_known(work) {
        return Some(work);
    }
    let carried = ctx.read_u32(work);
    st.lwcond_is_known(carried).then_some(carried)
}

/// int sceKernelWaitLwCond(SceKernelLwCondWork *work, SceUInt32 *ppTimeout)
/// Preemptive: release the cond's bound lightweight mutex and park the calling thread
/// so the scheduler can run the thread that will signal it; a non-null timeout also
/// arms a deadline wake. In the single-thread model nothing contends, so the wait is
/// immediate success.
pub(super) fn wait_lw_cond(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let work = ctx.arg(0);
    let timeout_ptr = ctx.arg(1);
    // Null is "wait forever"; a pointer to 0 is "do not wait at all". Carried as an `Option`
    // because `lwcond_wait` reads a zero as INFINITE, so collapsing the two parked every
    // polling caller forever - see `sync::report_zero_timeout_poll`.
    let timeout = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    sample_wait(st, work, timeout_ptr, timeout.unwrap_or(0));
    if !st.is_preemptive() {
        // Single-thread model: uncontended, immediate success.
        ctx.ret(0);
        return SvcOutcome::Continue;
    }
    // Resolve the (possibly copied) work area to its canonical created cond. A pointer
    // that names no created cond is genuinely unknown: the kernel rejects it with
    // SCE_KERNEL_ERROR_UNKNOWN_LW_COND_ID without releasing a mutex or blocking.
    let Some(canonical) = resolve_cond(ctx, st, work) else {
        tracing::warn!(
            target: "vitars::sema",
            thread = format_args!("0x{:x}", st.current_thread()),
            cond = format_args!("0x{work:08x}"),
            "sceKernelWaitLwCond on an unknown lightweight cond -> UNKNOWN_LW_COND_ID"
        );
        ctx.ret(ERR_UNKNOWN_LW_COND_ID);
        return SvcOutcome::Continue;
    };
    if timeout == Some(0) {
        // A POLL. Like the heavyweight cond, a timed-out `WaitLwCond` re-acquires its bound
        // lightweight mutex before resuming, so a wait that never RELEASED it is already in
        // the right state: answer WAIT_TIMEOUT without calling `lwcond_wait`, which is the
        // call that would have unlocked the mutex.
        super::sync::report_zero_timeout_poll("lwcond", canonical as i32, st.current_thread());
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        return SvcOutcome::Continue;
    }
    // Parks publish-then-release inside `lwcond_wait`: the
    // waiter count is SeqCst-published before the bound
    // mutex unlocks, pairing with the fast signal's load.
    let parked = st.lwcond_wait(ctx, canonical, timeout.unwrap_or(0));
    debug_assert!(parked, "canonical cond is known, so the wait must park");
    // A satisfied/woken wait returns 0.
    ctx.ret(0);
    SvcOutcome::Block
}

/// int sceKernelSignalLwCond(SceKernelLwCondWork *work) and friends.
///
/// A signal on a work area that names no created cond is refused with
/// `UNKNOWN_LW_COND_ID`, as the wait and delete are.
pub(super) fn signal_lw_cond(ctx: &mut GuestCtx, st: &mut VitaState, all: bool) {
    let work = ctx.arg(0);
    // Resolve a possibly-copied work area to the canonical cond so waiters parked
    // via the original (or another copy) are woken.
    let Some(canonical) = resolve_cond(ctx, st, work) else {
        ctx.ret(ERR_UNKNOWN_LW_COND_ID);
        return;
    };
    if st.is_preemptive() {
        st.lwcond_signal(ctx, canonical, all);
    }
    ctx.ret(0);
}

/// int sceKernelSignalLwCondTo(SceKernelLwCondWork *work, SceUID threadId)
pub(super) fn signal_lw_cond_to(ctx: &mut GuestCtx, st: &mut VitaState) {
    let work = ctx.arg(0);
    let target = ctx.arg(1) as i32;
    let Some(canonical) = resolve_cond(ctx, st, work) else {
        ctx.ret(ERR_UNKNOWN_LW_COND_ID);
        return;
    };
    if st.is_preemptive() {
        st.lwcond_signal_to(ctx, canonical, target);
    }
    ctx.ret(0);
}

/// Diagnostic: capture the first few `sceKernelWaitLwCond(work, *timeout)` calls -
/// the cond work pointer and the timeout (0 = infinite wait). Distinguishes a
/// producer/consumer wait from a timed delay loop. Capped, then free.
pub(super) fn sample_wait(st: &mut VitaState, work: u32, timeout_ptr: u32, timeout: u32) {
    if st.capture.lwcond_wait_samples.len() < 8 {
        st.capture
            .lwcond_wait_samples
            .push((work, timeout_ptr, timeout));
    }
}

/// int sceKernelCreateLwMutex(SceKernelLwMutexWork *pWork, const char *pName,
///     unsigned int attr, int initCount, const ...OptParam *pOpt)
///
/// Register the lightweight mutex at its work-area address as the canonical object and lay
/// its state out there: free, unowned, nothing parked, stamped with its own address as an
/// identity id. Like [`create_lw_cond`], the stamp is what lets a lock/unlock on a byte
/// *copy* of the work area resolve back to this mutex (see [`resolve_mutex`]) - the real
/// kernel keeps an id inside the work area, and a caller may stage the struct elsewhere and
/// operate on the copy.
///
/// `initCount` is the depth the creating thread starts out holding, so the
/// mutex is contended for everyone else until that many levels are released;
/// a negative depth, or one above one without the recursive attribute, is
/// refused and the work area is left untouched.
///
/// The rest of the 32-byte work area is zeroed as it always was: it is the guest's storage
/// and we own all of it, so leaving whatever the caller happened to have there would make
/// an uninitialised read look like state.
pub(super) fn create_lw_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    create_lw_mutex_impl(
        ctx,
        st,
        ctx.arg(0),
        ctx.arg(1),
        ctx.arg(2),
        ctx.arg(3) as i32,
    );
}

/// int __sceKernelCreateLwMutex(SceKernelLwMutexWork *work, const char *name,
///     SceUInt32 attr, const sceKernelCreateLwMutex_opt *opt)
///
/// The double-underscore spelling of the creation above. The published
/// declaration requires the 0x10-byte opt block, whose `init_count` is the
/// depth the sce form takes as a plain argument and whose `opt_param` and
/// unused words are ignored (the sce form ignores its opt-param argument
/// the same way), so a null opt is refused with nothing created and a
/// valid call is the sce form exactly.
pub(super) fn create_lw_mutex_double_underscore(ctx: &mut GuestCtx, st: &mut VitaState) {
    let opt = ctx.arg(3);
    if opt == 0 {
        ctx.ret(ERR_INVALID_ARGUMENT);
        return;
    }
    let init = ctx.read_u32(opt) as i32;
    create_lw_mutex_impl(ctx, st, ctx.arg(0), ctx.arg(1), ctx.arg(2), init);
}

fn create_lw_mutex_impl(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    work: u32,
    name_ptr: u32,
    attr: u32,
    init: i32,
) {
    if init < 0 || (init > 1 && attr & ATTR_RECURSIVE == 0) {
        ctx.ret(ERR_ILLEGAL_COUNT);
        return;
    }
    let name = if name_ptr != 0 {
        ctx.read_cstr(name_ptr, 31)
    } else {
        String::new()
    };
    ctx.write_bytes(work, &[0u8; lwwork::WORK_SIZE as usize]);
    st.lwmutex_register_init(ctx, work, init);
    st.lwmutex_set_meta(work, name, attr, init);
    ctx.ret(0);
}

/// `SCE_KERNEL_ERROR_UNKNOWN_LW_MUTEX_ID`.
const ERR_UNKNOWN_LW_MUTEX_ID: u32 = 0x8002_8181;

/// int sceKernelGetLwMutexInfo(SceKernelLwMutexWork *pWork, SceKernelLwMutexInfo *pInfo)
///
/// `SceKernelLwMutexInfo` (0x40 bytes): size, uid, name[0x20], attr, work, initCount,
/// currentCount, currentOwnerId, numWaitThreads. The uid of a lightweight mutex here is its
/// canonical work address (the identity stamped in the work area). Owner and count are the
/// work area's own words - the same ones the inline lock updates - and the waiter count is
/// the host's parked queue.
pub(super) fn get_lw_mutex_info(ctx: &mut GuestCtx, st: &mut VitaState) {
    // A query adopts nothing: a never-created or deleted work area is unknown.
    match resolve_mutex(ctx, st, ctx.arg(0)) {
        MutexResolution::Live(canonical) => {
            write_lw_mutex_info(ctx, st, canonical, ctx.arg(1))
        }
        _ => ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID),
    }
}

/// int sceKernelGetLwMutexInfoById(SceUID lightweight_mutex_id, SceKernelLwMutexInfo *info)
///
/// The id is the one the info query reports - here the canonical work address - so it is
/// looked up as-is: no work-area resolution and no adoption of a never-created address.
pub(super) fn get_lw_mutex_info_by_id(ctx: &mut GuestCtx, st: &mut VitaState) {
    write_lw_mutex_info(ctx, st, ctx.arg(0), ctx.arg(1));
}

fn write_lw_mutex_info(ctx: &mut GuestCtx, st: &mut VitaState, canonical: u32, info: u32) {
    let Some((name, attr, init, waiting)) = st.lwmutex_meta(canonical) else {
        ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID);
        return;
    };
    if info == 0 {
        ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID);
        return;
    }
    let count = lwwork::count(ctx, canonical);
    let owner = if count != 0 {
        lwwork::owner(ctx, canonical)
    } else {
        0
    };
    let mut name_buf = [0u8; 32];
    let n = name.len().min(31);
    name_buf[..n].copy_from_slice(&name.as_bytes()[..n]);
    ctx.write_u32(info, 0x40);
    ctx.write_u32(info + 0x04, canonical);
    ctx.write_bytes(info + 0x08, &name_buf);
    ctx.write_u32(info + 0x28, attr);
    ctx.write_u32(info + 0x2c, canonical);
    ctx.write_u32(info + 0x30, init as u32);
    ctx.write_u32(info + 0x34, count);
    ctx.write_u32(info + 0x38, owner as u32);
    ctx.write_u32(info + 0x3c, waiting as u32);
    ctx.ret(0);
}

/// How a lightweight-mutex work pointer resolves, with no side effect:
/// adoption is the caller's step, after its own argument validation, so a
/// refused call never stamps a work area it did not take.
enum MutexResolution {
    /// The canonical live mutex.
    Live(u32),
    /// A never-created work area that may be adopted as a static mutex.
    Adoptable(u32),
    /// No live mutex: deleted, a copy of a deleted one, or no record.
    Unknown,
}

/// Resolve a lightweight-mutex work pointer. The identity word separates
/// the cases: a copy carrying a live mutex's id resolves to that mutex
/// wherever it is staged, even at an address whose own mutex was deleted;
/// a zero identity at a never-deleted address is adoptable; a deleted work
/// area, a copy of one, and a self-stamped area with no record are unknown.
fn resolve_mutex(ctx: &GuestCtx, st: &VitaState, work: u32) -> MutexResolution {
    if work == 0 {
        return MutexResolution::Unknown;
    }
    let carried = lwwork::carried_id(ctx, work);
    if carried != 0 && carried != work {
        if st.lwmutex_is_known(carried) && !st.lwmutex_is_deleted(carried) {
            return MutexResolution::Live(carried);
        }
        return MutexResolution::Unknown;
    }
    if st.lwmutex_is_deleted(work) {
        return MutexResolution::Unknown;
    }
    if lwwork::is_mutex(ctx, work) {
        return if st.lwmutex_is_known(work) {
            MutexResolution::Live(work)
        } else {
            MutexResolution::Unknown
        };
    }
    MutexResolution::Adoptable(work)
}

/// The recursive-rule refusal for a lock/unlock of `count` levels on the
/// created lightweight mutex at `work`, if any. An adopted static mutex has
/// no known attr and is never refused here.
fn lwmutex_recursive_refusal(
    ctx: &GuestCtx,
    st: &VitaState,
    work: u32,
    count: i32,
    lock: bool,
) -> Option<u32> {
    let attr = st.lwmutex_created_attr(work)?;
    if attr & ATTR_RECURSIVE != 0 {
        return None;
    }
    if count > 1 {
        return Some(ERR_ILLEGAL_COUNT);
    }
    if lock && lwwork::count(ctx, work) != 0 && lwwork::owner(ctx, work) == st.current_thread() {
        return Some(ERR_LW_MUTEX_RECURSIVE);
    }
    None
}

/// int sceKernelCreateLwCond(SceKernelLwCondWork *pWork, const char *pName,
///     unsigned int attr, SceKernelLwMutexWork *pLwMutex, const ...OptParam *pOpt)
///
/// Record which lightweight mutex (arg 3) this cond binds to, so `sceKernelWaitLwCond`
/// releases and re-acquires that mutex atomically (without the binding a waiter would
/// hold the mutex across the wait and deadlock any locker). Then initialize the work
/// area: zero it, and stamp its own address into the first word as an identity id. The
/// real kernel stores an id inside the work area; a caller may wait/signal on a byte
/// copy of it (a wrapper staging the struct on the stack), and [`resolve_cond`] uses
/// this id to map the copy back to the canonical cond.
pub(super) fn create_lw_cond(ctx: &mut GuestCtx, st: &mut VitaState) {
    let cond_work = ctx.arg(0);
    // Resolve a possibly-copied mutex work area to its canonical mutex, so
    // the binding names the same object lock/unlock/delete operate on.
    let mutex_work = match resolve_mutex(ctx, st, ctx.arg(3)) {
        MutexResolution::Live(work) => work,
        MutexResolution::Adoptable(work) => {
            st.lwmutex_adopt(ctx, work);
            work
        }
        MutexResolution::Unknown => {
            ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID);
            return;
        }
    };
    let name = if ctx.arg(1) != 0 {
        ctx.read_cstr(ctx.arg(1), 31)
    } else {
        String::new()
    };
    st.lwcond_bind_mutex(cond_work, mutex_work);
    st.lwcond_set_meta(cond_work, name, ctx.arg(2));
    ctx.write_bytes(cond_work, &[0u8; LW_COND_WORK_SIZE]);
    ctx.write_u32(cond_work, cond_work);
    ctx.ret(0);
}

/// int sceKernelGetLwCondInfo(SceKernelLwCondWork *pWork, SceKernelLwCondInfo *pInfo)
///
/// `SceKernelLwCondInfo` (0x38 bytes): size, lwcond_id, name[0x20], attr, work, lwmutex,
/// num_wait_threads. The id of a lightweight cond here is its canonical work address
/// (the identity stamped in the work area), as for the lightweight mutex info.
pub(super) fn get_lw_cond_info(ctx: &mut GuestCtx, st: &mut VitaState) {
    let Some(canonical) = resolve_cond(ctx, st, ctx.arg(0)) else {
        ctx.ret(ERR_UNKNOWN_LW_COND_ID);
        return;
    };
    write_lw_cond_info(ctx, st, canonical, ctx.arg(1));
}

/// int sceKernelGetLwCondInfoById(SceUID lwcond_id, SceKernelLwCondInfo *info)
///
/// The id is the one the info query reports - here the canonical work address - so it is
/// looked up as-is, without resolving a work area.
pub(super) fn get_lw_cond_info_by_id(ctx: &mut GuestCtx, st: &mut VitaState) {
    write_lw_cond_info(ctx, st, ctx.arg(0), ctx.arg(1));
}

fn write_lw_cond_info(ctx: &mut GuestCtx, st: &mut VitaState, canonical: u32, info: u32) {
    let Some((name, attr, mutex_work, waiting)) = st.lwcond_info(canonical) else {
        ctx.ret(ERR_UNKNOWN_LW_COND_ID);
        return;
    };
    if info == 0 {
        ctx.ret(ERR_UNKNOWN_LW_COND_ID);
        return;
    }
    let mut name_buf = [0u8; 32];
    let n = name.len().min(31);
    name_buf[..n].copy_from_slice(&name.as_bytes()[..n]);
    ctx.write_u32(info, 0x38);
    ctx.write_u32(info + 0x04, canonical);
    ctx.write_bytes(info + 0x08, &name_buf);
    ctx.write_u32(info + 0x28, attr);
    ctx.write_u32(info + 0x2c, canonical);
    ctx.write_u32(info + 0x30, mutex_work);
    ctx.write_u32(info + 0x34, waiting as u32);
    ctx.ret(0);
}

/// int sceKernelTryLockLwMutex(SceKernelLwMutexWork *pWork, int lockCount)
///
/// The non-blocking spelling, and it is SEPARATE from [`lock_lw_mutex`] for one reason: this
/// is the only member of the family that cannot park, and a handler that returns NOTHING is
/// how that is said. Folded into the blocking handler behind a `try_lock` flag it returned
/// an `SvcOutcome` like its parking sibling.
///
/// It cannot park because the refusal below is the SAME predicate the park is: `lwmutex_lock`
/// queues the caller exactly when the work area is held by another thread
/// (`VitaState::lwmutex_lock`), which is exactly what [`VitaState::lwmutex_contended`]
/// answers - so past that check the take always succeeds, and it is asked with no timeout, so
/// there is no deadline to overwrite the answer later either.
pub(super) fn try_lock_lw_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    let count = ctx.arg(1) as i32;
    let resolution = resolve_mutex(ctx, st, ctx.arg(0));
    if matches!(resolution, MutexResolution::Unknown) {
        ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID);
        return;
    }
    if count < 1 {
        ctx.ret(ERR_ILLEGAL_COUNT);
        return;
    }
    let work = match resolution {
        MutexResolution::Live(work) => work,
        MutexResolution::Adoptable(work) => {
            st.lwmutex_adopt(ctx, work);
            work
        }
        MutexResolution::Unknown => unreachable!("refused above"),
    };
    if let Some(code) = lwmutex_recursive_refusal(ctx, st, work, count, true) {
        ctx.ret(code);
        return;
    }
    if lwmutex_lock_overflows(ctx, st, work, count) {
        ctx.ret(ERR_LW_MUTEX_LOCK_OVF);
        return;
    }
    // One decision that never parks (`VitaState::lwmutex_try_lock`). A contended check
    // followed by a separate take was exact with one baton, but under the parallel run an
    // inline take on another worker can land between the two, and the take would then QUEUE
    // a caller that was promised no wait.
    let acquired = st.lwmutex_try_lock_count(ctx, work, count);
    ctx.ret(if acquired {
        0
    } else {
        ERR_LW_MUTEX_FAILED_TO_OWN
    });
}

/// int sceKernelLockLwMutex(SceKernelLwMutexWork *pWork, int lockCount,
///     unsigned int *pTimeout), and (with `try_lock`) sceKernelTryLockLwMutex.
///
/// Acquire the lightweight mutex if free or already held by this thread (recursive), else
/// the plain lock parks the caller ([`SvcOutcome::Block`]) while the try-lock returns
/// `ERR_LW_MUTEX_FAILED_TO_OWN` without blocking.
///
/// The uncontended take is settled by `lwwork`'s fast path inside
/// `VitaState::lwmutex_lock_count`; what parks here is a contended take. That split is
/// the device's own: on hardware this call is userspace until it contends.
///
/// `lockCount` acquires that many levels at once, as the heavyweight mutex does, and a
/// parked waiter is granted its whole depth on handoff.
///
/// # The TIMEOUT is real, and ignoring it was a hang
/// `pTimeout` points at a microsecond timeout, or is null for "wait forever". A title that
/// passes one has a path for the lock FAILING, and parking such a caller forever turns a
/// wait it meant to abandon into a deadlock. MEASURED on a retail title: its display thread
/// takes this mutex and then idles inside its own work loop, so the timed lock its MAIN
/// thread uses to post work into that loop is the only way either of them ever moves - with
/// the timeout dropped, the title froze on its title screen at the same frame every run,
/// main parked on a mutex the display thread would not release until main posted work.
///
/// A timeout of ZERO means do not wait at all, which is `sceKernelTryLockLwMutex`'s answer
/// (`ERR_LW_MUTEX_FAILED_TO_OWN`), not an infinite wait - reading it as one is the same
/// mistake as ignoring the pointer, one value narrower.
pub(super) fn lock_lw_mutex(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let count = ctx.arg(1) as i32;
    let resolution = resolve_mutex(ctx, st, ctx.arg(0));
    if matches!(resolution, MutexResolution::Unknown) {
        ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID);
        return SvcOutcome::Continue;
    }
    if count < 1 {
        ctx.ret(ERR_ILLEGAL_COUNT);
        return SvcOutcome::Continue;
    }
    let work = match resolution {
        MutexResolution::Live(work) => work,
        MutexResolution::Adoptable(work) => {
            st.lwmutex_adopt(ctx, work);
            work
        }
        MutexResolution::Unknown => unreachable!("refused above"),
    };
    if let Some(code) = lwmutex_recursive_refusal(ctx, st, work, count, true) {
        ctx.ret(code);
        return SvcOutcome::Continue;
    }
    if lwmutex_lock_overflows(ctx, st, work, count) {
        ctx.ret(ERR_LW_MUTEX_LOCK_OVF);
        return SvcOutcome::Continue;
    }
    let timeout_ptr = ctx.arg(2);
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    // A zero timeout is a try-lock spelled the other way; the non-blocking spelling itself is
    // [`try_lock_lw_mutex`], which returns nothing because it cannot park.
    if timeout_us == Some(0) {
        let acquired = st.lwmutex_try_lock_count(ctx, work, count);
        ctx.ret(if acquired {
            0
        } else {
            ERR_LW_MUTEX_FAILED_TO_OWN
        });
        return SvcOutcome::Continue;
    }
    // Success returns 0 whether acquired now or after a wake by the releasing thread. A
    // caller that ends up parked with a deadline has this overwritten with WAIT_TIMEOUT
    // when the deadline passes (`VitaState::advance_time_to`).
    ctx.ret(0);
    let (pre_count, pre_owner) = (lwwork::count_word(ctx, work), lwwork::owner(ctx, work));
    let acquired = st.lwmutex_lock_count(ctx, work, count, timeout_us.filter(|&us| us != 0));
    // The trace names the CONTENDED path only (see the message), so an empty lwmutex
    // log means "never contended", NOT "never taken".
    tracing::trace!(
        target: "vitars::sema",
        work = format_args!("{work:#010x}").to_string(),
        thread = st.current_thread(),
        lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
        acquired,
        count_word = format_args!("{pre_count:#x}").to_string(),
        owner = format_args!("{pre_owner:#x}").to_string(),
        "lwmutex lock (contended path only)"
    );
    if acquired || !st.is_preemptive() {
        // The single-thread model has nobody to wake a parked caller, so it cannot park
        // one. It also cannot reach here: with one thread of control every lock is free or
        // recursive. Refusing to block is the belt to that argument's braces.
        SvcOutcome::Continue
    } else {
        SvcOutcome::Block
    }
}

/// int sceKernelUnlockLwMutex(SceKernelLwMutexWork *pWork, int unlockCount) and the
/// `...2` variant: release `unlockCount` levels of the lightweight mutex, waking the
/// next parked waiter only when the depth reaches zero.
pub(super) fn unlock_lw_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    let count = ctx.arg(1) as i32;
    let resolution = resolve_mutex(ctx, st, ctx.arg(0));
    if matches!(resolution, MutexResolution::Unknown) {
        ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID);
        return;
    }
    if count < 1 {
        ctx.ret(ERR_ILLEGAL_COUNT);
        return;
    }
    let work = match resolution {
        MutexResolution::Live(work) => work,
        MutexResolution::Adoptable(work) => {
            st.lwmutex_adopt(ctx, work);
            work
        }
        MutexResolution::Unknown => unreachable!("refused above"),
    };
    if let Some(code) = lwmutex_recursive_refusal(ctx, st, work, count, false) {
        ctx.ret(code);
        return;
    }
    tracing::trace!(
        target: "vitars::sema",
        work = format_args!("{work:#010x}").to_string(),
        thread = st.current_thread(),
        lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
        count_word = format_args!("{:#x}", lwwork::count_word(ctx, work)).to_string(),
        owner = format_args!("{:#x}", lwwork::owner(ctx, work)).to_string(),
        n = ctx.arg(1),
        "lwmutex unlock (host path)"
    );
    match st.lwmutex_unlock_count(ctx, work, count) {
        Ok(()) => ctx.ret(0),
        Err(code) => ctx.ret(code),
    }
}

/// int sceKernelDeleteLwMutex(SceKernelLwMutexWork *pWork): clear the work area's
/// identity stamp and release parked lockers with WAIT_DELETE_LW_MUTEX.
pub(super) fn delete_lw_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    // Deleting adopts nothing: never-created and already-deleted are unknown.
    match resolve_mutex(ctx, st, ctx.arg(0)) {
        MutexResolution::Live(work) => {
            st.lwmutex_delete(ctx, work);
            ctx.ret(0);
        }
        _ => ctx.ret(ERR_UNKNOWN_LW_MUTEX_ID),
    }
}

/// int sceKernelDeleteLwCond(SceKernelLwCondWork *pWork): drop the cond and
/// release parked waiters with WAIT_DELETE_LW_COND, re-acquiring the bound
/// mutex for each. An unknown cond reports itself instead of succeeding.
pub(super) fn delete_lw_cond(ctx: &mut GuestCtx, st: &mut VitaState) {
    let work = ctx.arg(0);
    match resolve_cond(ctx, st, work) {
        Some(canonical) if st.lwcond_delete(ctx, canonical) => ctx.ret(0),
        _ => ctx.ret(ERR_UNKNOWN_LW_COND_ID),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nid::lwsync as lw;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// A state and a guest image, with the registers a call would arrive with.
    fn with<R>(f: impl FnOnce(&mut GuestCtx, &mut VitaState) -> R) -> R {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, &mut st)
    }

    const WORK: u32 = 0x800;

    /// The handler must reach the SAME decision `lwwork`'s fast path reaches, from the
    /// same work area - the fast path is the definition of the uncontended take, and
    /// the handler is held to it rather than to a second reading of the rules.
    #[test]
    fn the_handler_takes_exactly_what_the_fast_path_takes() {
        for _nid in [lw::LOCK_LW_MUTEX, lw::LOCK_LW_MUTEX_CB, lw::LOCK_LW_MUTEX_0] {
            with(|ctx, st| {
                st.set_current(3);
                create(ctx, st, WORK);
                // A free mutex: the fast path would take it, and so must the handler,
                // leaving the same words behind.
                assert!(
                    lwwork::fast_lock(ctx, WORK, 3, 1),
                    "the definition takes it"
                );
                // Put it back and let the handler do it instead.
                lwwork::init(ctx, WORK);
                ctx.regs[0] = WORK;
                ctx.regs[1] = 1;
                assert!(
                    matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue),
                    "uncontended"
                );
                assert_eq!(ctx.regs[0], 0, "success");
                assert_eq!(lwwork::count(ctx, WORK), 1);
                assert_eq!(lwwork::owner(ctx, WORK), 3);
            });
        }
    }

    #[test]
    fn a_lightweight_mutex_at_the_ceiling_reports_overflow() {
        with(|ctx, st| {
            st.set_current(3);
            create_recursive(ctx, st, WORK);
            // Held by the caller at the ceiling, as a long recursion leaves it.
            ctx.write_u32(WORK + lwwork::off::OWNER, 3);
            ctx.write_u32(WORK + lwwork::off::COUNT, i32::MAX as u32);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], ERR_LW_MUTEX_LOCK_OVF);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            try_lock_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], ERR_LW_MUTEX_LOCK_OVF);
            assert_eq!(
                lwwork::count_word(ctx, WORK),
                i32::MAX as u32,
                "the count word is unchanged, not wrapped"
            );
        });
    }

    /// `lockCount`/`unlockCount` move the whole depth: a multi-level take is released
    /// level by level, a parked waiter is granted the depth it asked for on handoff, and
    /// a count below one or past the ceiling is refused without touching the state.
    #[test]
    fn lock_and_unlock_counts_move_the_whole_depth() {
        with(|ctx, st| {
            st.set_current(3);
            create_recursive(ctx, st, WORK);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(lwwork::count(ctx, WORK), 2, "both levels taken at once");
            // Another thread parks asking for three levels.
            st.set_current(4);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 3;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Block));
            // A partial release wakes nobody.
            st.set_current(3);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            unlock_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(lwwork::count(ctx, WORK), 1);
            assert_eq!(lwwork::owner(ctx, WORK), 3, "still the owner's");
            // The last level hands the waiter its whole requested depth.
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            unlock_lw_mutex(ctx, st);
            assert_eq!(lwwork::owner(ctx, WORK), 4);
            assert_eq!(lwwork::count(ctx, WORK), 3, "granted whole on handoff");
            st.set_current(4);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 3;
            unlock_lw_mutex(ctx, st);
            assert_eq!(lwwork::count(ctx, WORK), 0, "released whole");
            // Illegal counts change nothing.
            for bad in [0, -1] {
                ctx.regs[0] = WORK;
                ctx.regs[1] = bad as u32;
                ctx.regs[2] = 0;
                assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
                assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT);
                ctx.regs[0] = WORK;
                ctx.regs[1] = bad as u32;
                try_lock_lw_mutex(ctx, st);
                assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT);
                ctx.regs[0] = WORK;
                ctx.regs[1] = bad as u32;
                unlock_lw_mutex(ctx, st);
                assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT);
                assert_eq!(lwwork::count(ctx, WORK), 0);
            }
            // Deepening past the ceiling by more than one is refused whole.
            ctx.write_u32(WORK + lwwork::off::OWNER, 4);
            ctx.write_u32(WORK + lwwork::off::COUNT, i32::MAX as u32 - 1);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], ERR_LW_MUTEX_LOCK_OVF);
            assert_eq!(lwwork::count(ctx, WORK), i32::MAX as u32 - 1);
        });
    }

    /// `sceKernelCreateLwMutex` must leave a work area the fast path recognises, or every
    /// lock the title makes crosses to the host and the whole change buys nothing. That is
    /// a silent failure - correct, just slow - so it is asserted rather than assumed.
    #[test]
    fn a_mutex_created_held_is_held_by_its_creator() {
        with(|ctx, st| {
            st.set_current(3);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 0; // no name
            ctx.regs[2] = ATTR_RECURSIVE;
            ctx.regs[3] = 2; // initCount
            create_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(lwwork::count(ctx, WORK), 2);
            assert_eq!(lwwork::owner(ctx, WORK), 3);
            // An impossible depth is refused and leaves the work area alone.
            for (attr, init) in [(0, -1), (0, 2)] {
                ctx.regs[0] = WORK + 0x40;
                ctx.regs[1] = 0;
                ctx.regs[2] = attr;
                ctx.regs[3] = init as u32;
                create_lw_mutex(ctx, st);
                assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT);
                assert!(!lwwork::is_mutex(ctx, WORK + 0x40), "nothing created");
            }
        });
    }

    #[test]
    fn a_created_mutex_is_takeable() {
        with(|ctx, st| {
            create(ctx, st, WORK);
            assert!(
                lwwork::is_mutex(ctx, WORK),
                "create must stamp the identity"
            );
            assert!(lwwork::fast_lock(ctx, WORK, 1, 1), "and leave it free");
        });
    }

    /// A release to zero on the HOST's fast path leaves no owner behind. The inline parallel
    /// lock reads "held, and the owner is me" as a recursive take, so a stale owner lets its
    /// old holder walk into a mutex another thread has just taken (inline: count first, owner
    /// after) - two threads in one critical section.
    #[test]
    fn a_fast_release_to_zero_clears_the_owner() {
        with(|ctx, st| {
            create(ctx, st, WORK);
            assert!(lwwork::fast_lock(ctx, WORK, 7, 1));
            assert!(lwwork::fast_lock(ctx, WORK, 7, 1), "recursive");
            assert!(lwwork::fast_unlock(ctx, WORK, 7, 1));
            assert_eq!(lwwork::owner(ctx, WORK), 7, "still held once - the owner stays");
            assert!(lwwork::fast_unlock(ctx, WORK, 7, 1));
            assert_eq!(lwwork::count(ctx, WORK), 0);
            assert_eq!(lwwork::owner(ctx, WORK) as u32, lwwork::NO_OWNER, "free means unowned");
        });
    }

    /// A work area no create ever touched is ADOPTED on its first host-side lock, so the
    /// second lock is inline. Statically-initialized lightweight mutexes are ordinary in
    /// libc, and a title that uses one would otherwise never see the fast path at all.
    #[test]
    fn a_never_created_work_area_is_adopted_on_first_use() {
        with(|ctx, st| {
            st.set_current(1);
            assert!(
                !lwwork::is_mutex(ctx, WORK),
                "zeroed memory is not yet a mutex"
            );
            assert!(
                !lwwork::fast_lock(ctx, WORK, 1, 1),
                "so the fast path refuses it"
            );
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            assert!(
                matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue),
                "uncontended"
            );
            assert!(lwwork::is_mutex(ctx, WORK), "the handler adopted it");
            assert_eq!(lwwork::count(ctx, WORK), 1, "and took it");
            // Released, the next take is inline.
            ctx.regs[0] = WORK;
            unlock_lw_mutex(ctx, st);
            assert!(lwwork::fast_lock(ctx, WORK, 1, 1));
        });
    }

    /// A byte COPY of a created work area must resolve to the ORIGINAL. This is the
    /// reference-semantics bug the whole layout exists to avoid: a wrapper that stages its
    /// embedded work struct elsewhere and locks the copy must not get a second, independent
    /// mutex - two threads would then hold what the title believes is one lock.
    #[test]
    fn a_copy_of_a_work_area_locks_the_original() {
        with(|ctx, st| {
            let copy = WORK + 0x100;
            st.set_current(1);
            create(ctx, st, WORK);
            for i in 0..lwwork::BYTES / 4 {
                let v = ctx.read_u32(WORK + i * 4);
                ctx.write_u32(copy + i * 4, v);
            }
            assert!(
                !lwwork::fast_lock(ctx, copy, 1, 1),
                "the fast path will not serve a copy"
            );
            ctx.regs[0] = copy;
            ctx.regs[1] = 1;
            assert!(
                matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue),
                "uncontended"
            );
            assert_eq!(
                lwwork::count(ctx, WORK),
                1,
                "the ORIGINAL is the one that got locked"
            );
            assert_eq!(lwwork::count(ctx, copy), 0, "and the copy is untouched");
        });
    }

    /// Deleting a mutex must make its work area untakeable, or a guest that kept the
    /// pointer keeps locking a mutex nothing tracks - inline, so the host never sees it.
    #[test]
    fn a_deleted_mutex_cannot_be_taken() {
        with(|ctx, st| {
            create(ctx, st, WORK);
            ctx.regs[0] = WORK;
            delete_lw_mutex(ctx, st);
            assert!(!lwwork::is_mutex(ctx, WORK));
            assert!(!lwwork::fast_lock(ctx, WORK, 1, 1));
        });
    }

    #[test]
    fn recursive_attribute_is_enforced_for_created_lwmutexes() {
        with(|ctx, st| {
            st.set_current(3);
            create(ctx, st, WORK);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT, "depth two needs recursive");
            assert_eq!(lwwork::count(ctx, WORK), 0);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0x8002_8182, "LW_MUTEX_RECURSIVE");
            assert_eq!(lwwork::count(ctx, WORK), 1, "refusal takes no level");
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            try_lock_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0x8002_8182);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            unlock_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT);
            assert_eq!(lwwork::count(ctx, WORK), 1);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            unlock_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
        });
        with(|ctx, st| {
            st.set_current(3);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 0;
            ctx.regs[2] = ATTR_RECURSIVE;
            ctx.regs[3] = 0;
            create_lw_mutex(ctx, st);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(lwwork::count(ctx, WORK), 2);
        });
        // An adopted static work area has no known attr, so recursion stays allowed.
        with(|ctx, st| {
            st.set_current(3);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(lwwork::count(ctx, WORK), 2);
        });
    }

    #[test]
    fn a_deleted_lwmutex_is_unknown_until_recreated() {
        const COPY: u32 = WORK + 0x100;
        const INFO: u32 = 0x1000;
        with(|ctx, st| {
            st.set_current(3);
            // Never-created: info/delete refuse without adopting.
            ctx.regs[0] = WORK;
            ctx.regs[1] = INFO;
            get_lw_mutex_info(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID);
            assert!(!st.lwmutex_is_known(WORK));
            ctx.regs[0] = WORK;
            delete_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID);
            assert!(!st.lwmutex_is_known(WORK));

            create(ctx, st, WORK);
            for i in 0..lwwork::BYTES / 4 {
                let v = ctx.read_u32(WORK + i * 4);
                ctx.write_u32(COPY + i * 4, v);
            }
            ctx.regs[0] = WORK;
            delete_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            for work in [WORK, COPY] {
                ctx.regs[0] = work;
                ctx.regs[1] = 1;
                ctx.regs[2] = 0;
                assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID, "lock {work:#x}");
                ctx.regs[0] = work;
                ctx.regs[1] = 1;
                try_lock_lw_mutex(ctx, st);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID, "try {work:#x}");
                ctx.regs[0] = work;
                ctx.regs[1] = 1;
                unlock_lw_mutex(ctx, st);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID, "unlock {work:#x}");
                ctx.regs[0] = work;
                ctx.regs[1] = INFO;
                get_lw_mutex_info(ctx, st);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID, "info {work:#x}");
            }
            ctx.regs[0] = WORK;
            delete_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID, "second delete");
            assert!(!st.lwmutex_is_known(WORK), "deleted work is not re-adopted");

            create(ctx, st, WORK);
            assert_eq!(ctx.regs[0], 0, "re-create at the same address");
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0);
        });
    }

    #[test]
    fn lwmutex_resolution_edges_do_not_resurrect_or_mutate() {
        const OTHER: u32 = WORK + 0x100;
        const INFO: u32 = 0x1000;
        with(|ctx, st| {
            st.set_current(3);
            // A refused illegal count adopts nothing.
            ctx.regs[0] = WORK;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], ERR_ILLEGAL_COUNT);
            assert!(!st.lwmutex_is_known(WORK));
            ctx.regs[0] = WORK;
            ctx.regs[1] = INFO;
            get_lw_mutex_info(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID);
            // A self-stamped area with no record is unknown, words preserved.
            ctx.write_u32(WORK, WORK);
            ctx.write_u32(WORK + lwwork::off::OWNER, 9);
            ctx.write_u32(WORK + lwwork::off::COUNT, 1);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID);
            assert_eq!(lwwork::owner(ctx, WORK), 9);
            assert_eq!(lwwork::count(ctx, WORK), 1);
            // A copy of a live mutex staged at a deleted mutex's address
            // still resolves to the live original.
            ctx.write_bytes(WORK, &[0u8; lwwork::WORK_SIZE as usize]);
            create(ctx, st, WORK);
            ctx.regs[0] = WORK;
            delete_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            create(ctx, st, OTHER);
            for i in 0..lwwork::BYTES / 4 {
                let v = ctx.read_u32(OTHER + i * 4);
                ctx.write_u32(WORK + i * 4, v);
            }
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0, "copy at a reused address locks the live mutex");
            assert_eq!(lwwork::count(ctx, OTHER), 1);
        });
    }

    /// A lightweight-cond POLL (`*pTimeout == 0`) must time out rather than park, and must
    /// leave the bound lightweight mutex HELD - `lwcond_wait` is the call that unlocks it, so
    /// a poll has to answer before reaching it. Asserted on the outcome, not on a log line.
    #[test]
    fn an_lwcond_poll_times_out_and_keeps_its_mutex() {
        const COND: u32 = 0x820;
        const TIMEOUT_PTR: u32 = 0x900;
        with(|ctx, st| {
            st.set_current(3);
            create(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            // Take the bound mutex, the way a caller of WaitLwCond always has.
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(lwwork::owner(ctx, WORK), 3, "held going in");

            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = COND;
            ctx.regs[1] = TIMEOUT_PTR;
            let out = wait_lw_cond(ctx, st);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            assert_eq!(
                lwwork::owner(ctx, WORK),
                3,
                "and must not have unlocked the mutex"
            );
            assert_eq!(lwwork::count(ctx, WORK), 1);
        });
    }

    /// The NEGATIVE CONTROL: a null `pTimeout` still parks, and still releases the mutex on
    /// the way in. Without this the poll fix could pass by never blocking at all.
    #[test]
    fn an_lwcond_wait_with_a_null_timeout_still_parks() {
        const COND: u32 = 0x820;
        with(|ctx, st| {
            st.set_current(3);
            create(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            ctx.regs[0] = COND;
            ctx.regs[1] = 0; // NULL - wait forever
            assert!(
                matches!(wait_lw_cond(ctx, st), SvcOutcome::Block),
                "null still parks"
            );
        });
    }

    /// The lightweight twin of the heavy cond depth rule: a wait releases
    /// exactly one level, so a recursive owner at depth 2 still owns at
    /// depth 1 while parked and returns to depth 2 on signal.
    #[test]
    fn an_lwcond_wait_releases_one_mutex_level_only() {
        const COND: u32 = 0x820;
        with(|ctx, st| {
            st.set_current(3);
            create_recursive(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            ctx.regs[0] = WORK;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            assert_eq!(lwwork::count(ctx, WORK), 2);
            ctx.regs[0] = COND;
            ctx.regs[1] = 0;
            assert!(matches!(wait_lw_cond(ctx, st), SvcOutcome::Block));
            assert_eq!(lwwork::owner(ctx, WORK), 3, "still owned while parked");
            assert_eq!(lwwork::count(ctx, WORK), 1, "one level released");
            st.set_current(1);
            ctx.regs[0] = COND;
            signal_lw_cond(ctx, st, false);
            assert_eq!(st.take_wakes(), vec![3]);
            assert_eq!(lwwork::owner(ctx, WORK), 3);
            assert_eq!(lwwork::count(ctx, WORK), 2, "one level taken back");
        });
    }

    /// Signalling a lightweight cond that was never created (or was deleted) is
    /// refused in every variant, while a live cond - original or byte copy -
    /// signals fine.
    #[test]
    fn signalling_an_unknown_lwcond_is_refused() {
        const COND: u32 = 0x820;
        const COPY: u32 = 0x840;
        with(|ctx, st| {
            // The refusal is not gated on the preemptive model.
            st.set_preemptive(false);
            ctx.regs[0] = COND;
            signal_lw_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_COND_ID);
            st.set_preemptive(true);
            for all in [false, true] {
                ctx.regs[0] = COND;
                signal_lw_cond(ctx, st, all);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_COND_ID);
            }
            ctx.regs[0] = COND;
            ctx.regs[1] = 2;
            signal_lw_cond_to(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_COND_ID);

            create(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            ctx.regs[0] = COND;
            signal_lw_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], 0, "a live cond signals fine");
            // A byte copy carries the identity word and resolves canonical.
            ctx.write_u32(COPY, COND);
            ctx.regs[0] = COPY;
            ctx.regs[1] = 2;
            signal_lw_cond_to(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a copy of a live cond signals fine");

            ctx.regs[0] = COND;
            delete_lw_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = COND;
            signal_lw_cond(ctx, st, true);
            assert_eq!(
                ctx.regs[0], ERR_UNKNOWN_LW_COND_ID,
                "a deleted cond is unknown again"
            );
        });
    }

    /// `sceKernelGetLwCondInfo` reports the creation name/attr, the bound mutex and the
    /// live waiter count; unknown, null-info and deleted conds are refused.
    #[test]
    fn lwcond_info_reports_live_fields_and_refuses_unknown() {
        const COND: u32 = 0x820;
        const COPY: u32 = 0x840;
        const NAME: u32 = 0x900;
        const INFO: u32 = 0x1000;
        with(|ctx, st| {
            st.set_current(3);
            create(ctx, st, WORK);
            ctx.write_bytes(NAME, b"12345678901234567890123456789012345\0");
            ctx.regs[0] = COND;
            ctx.regs[1] = NAME;
            ctx.regs[2] = 0x2002;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            // Park one waiter: hold the bound mutex, then wait on the cond.
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            ctx.regs[0] = COND;
            ctx.regs[1] = 0;
            assert!(matches!(wait_lw_cond(ctx, st), SvcOutcome::Block));

            ctx.write_u32(INFO + 0x38, 0xdead_beef);
            ctx.regs[0] = COND;
            ctx.regs[1] = INFO;
            assert!(matches!(
                super::super::dispatch(0, 0xE4DF_36A0, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(INFO), 0x38, "size");
            assert_eq!(ctx.read_u32(INFO + 0x04), COND, "lwcond_id");
            assert_eq!(
                ctx.read_cstr(INFO + 0x08, 32),
                "1234567890123456789012345678901",
                "name truncated to 31 bytes"
            );
            assert_eq!(ctx.read_u32(INFO + 0x24) >> 24, 0, "name NUL-terminated");
            assert_eq!(ctx.read_u32(INFO + 0x28), 0x2002, "attr");
            assert_eq!(ctx.read_u32(INFO + 0x2c), COND, "work");
            assert_eq!(ctx.read_u32(INFO + 0x30), WORK, "lwmutex");
            assert_eq!(ctx.read_u32(INFO + 0x34), 1, "num_wait_threads");
            assert_eq!(ctx.read_u32(INFO + 0x38), 0xdead_beef, "nothing past the struct");

            // A byte copy resolves to the canonical cond.
            ctx.write_u32(COPY, COND);
            ctx.regs[0] = COPY;
            ctx.regs[1] = INFO;
            get_lw_cond_info(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(INFO + 0x04), COND);

            for (work, info) in [(0x7777, INFO), (COND, 0)] {
                ctx.regs[0] = work;
                ctx.regs[1] = info;
                get_lw_cond_info(ctx, st);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_COND_ID);
            }

            ctx.regs[0] = COND;
            delete_lw_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = COND;
            ctx.regs[1] = INFO;
            get_lw_cond_info(ctx, st);
            assert_eq!(
                ctx.regs[0], ERR_UNKNOWN_LW_COND_ID,
                "a deleted cond is unknown again"
            );
        });
    }

    /// The work area's published waiter count tracks the queue:
    /// zero at create, one while a waiter is parked, zero again
    /// after the signal that wakes it, and the stamp cleared by
    /// delete. This word is what the fast signal reads, so a park
    /// that left it zero would lose the wakeup whole.
    #[test]
    fn lwcond_work_area_publishes_its_waiter_count() {
        const COND: u32 = 0x820;
        with(|ctx, st| {
            st.set_current(3);
            create(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            assert_eq!(ctx.read_u32(COND), COND, "stamped at create");
            assert_eq!(ctx.read_u32(COND + 4), 0, "nobody parked at create");
            ctx.regs[0] = WORK;
            ctx.regs[1] = 1;
            assert!(matches!(lock_lw_mutex(ctx, st), SvcOutcome::Continue));
            ctx.regs[0] = COND;
            ctx.regs[1] = 0;
            assert!(matches!(wait_lw_cond(ctx, st), SvcOutcome::Block));
            assert_eq!(ctx.read_u32(COND + 4), 1, "the park publishes");
            st.set_current(4);
            ctx.regs[0] = COND;
            signal_lw_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(COND + 4), 0, "the signal republishes");
            ctx.regs[0] = COND;
            delete_lw_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(COND), 0, "delete clears the stamp");
            assert_eq!(ctx.read_u32(COND + 4), 0);
        });
    }

    /// The ById info queries answer for the id the plain queries report (the canonical
    /// work address) and refuse unknown, null-info and deleted ids without adopting a
    /// never-created address.
    #[test]
    fn lw_info_by_id_reports_and_refuses_unknown() {
        const COND: u32 = 0x820;
        const INFO: u32 = 0x1000;
        with(|ctx, st| {
            st.set_current(3);
            create(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0x2002;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);

            ctx.regs[0] = WORK;
            ctx.regs[1] = INFO;
            assert!(matches!(
                super::super::dispatch(0, 0x4846_613D, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(INFO), 0x40, "mutex size");
            assert_eq!(ctx.read_u32(INFO + 0x04), WORK, "mutex uid");
            assert_eq!(ctx.read_u32(INFO + 0x2c), WORK, "mutex work");

            ctx.regs[0] = COND;
            ctx.regs[1] = INFO;
            assert!(matches!(
                super::super::dispatch(0, 0x971F_1DE8, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(INFO), 0x38, "cond size");
            assert_eq!(ctx.read_u32(INFO + 0x04), COND, "lwcond_id");
            assert_eq!(ctx.read_u32(INFO + 0x30), WORK, "lwmutex");

            // Unknown ids and null info are refused, and a never-created address is
            // not adopted by asking about it.
            for (id, info) in [(0x7777, INFO), (WORK, 0)] {
                ctx.regs[0] = id;
                ctx.regs[1] = info;
                get_lw_mutex_info_by_id(ctx, st);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID);
            }
            assert!(!st.lwmutex_is_known(0x7777), "no adoption by query");
            for (id, info) in [(0x7777, INFO), (COND, 0)] {
                ctx.regs[0] = id;
                ctx.regs[1] = info;
                get_lw_cond_info_by_id(ctx, st);
                assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_COND_ID);
            }

            ctx.regs[0] = COND;
            delete_lw_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = COND;
            ctx.regs[1] = INFO;
            get_lw_cond_info_by_id(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_COND_ID, "deleted cond");
            ctx.regs[0] = WORK;
            delete_lw_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = WORK;
            ctx.regs[1] = INFO;
            get_lw_mutex_info_by_id(ctx, st);
            assert_eq!(ctx.regs[0], ERR_UNKNOWN_LW_MUTEX_ID, "deleted mutex");
        });
    }

    #[test]
    fn underscore_lwcond_spellings_dispatch_like_sce_forms() {
        // Underscore LwCond exports: same signatures as the sce forms.
        const COND: u32 = 0x820;
        const TIMEOUT: u32 = 0x900;
        with(|ctx, st| {
            st.set_current(3);
            let run = |ctx: &mut GuestCtx, st: &mut VitaState, nid: u32, args: [u32; 2]| {
                ctx.regs[0] = args[0];
                ctx.regs[1] = args[1];
                let out = super::super::dispatch(0, nid, ctx, st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{nid:#010x} must dispatch, not stop the run"
                );
                ctx.regs[0]
            };
            // An unknown cond is refused, not adopted or blocked on.
            assert_eq!(
                run(ctx, st, 0xC37F_6983, [COND, 0]),
                ERR_UNKNOWN_LW_COND_ID,
                "_sceKernelSignalLwCond on a never-created cond"
            );
            create(ctx, st, WORK);
            ctx.regs[0] = COND;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = WORK;
            create_lw_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(run(ctx, st, 0xC37F_6983, [COND, 0]), 0);
            assert_eq!(run(ctx, st, 0x07D2_584A, [COND, 0]), 0);
            // A zero timeout is a poll: refused as timed out, never parked.
            ctx.write_u32(TIMEOUT, 0);
            assert_eq!(
                run(ctx, st, 0x18C6_5756, [COND, TIMEOUT]),
                SCE_KERNEL_ERROR_WAIT_TIMEOUT
            );
            assert_eq!(
                run(ctx, st, 0x72DB_B96B, [COND, TIMEOUT]),
                SCE_KERNEL_ERROR_WAIT_TIMEOUT
            );
            assert_eq!(run(ctx, st, 0x75FC_F058, [COND, 0]), 0);
            assert_eq!(
                run(ctx, st, 0x75FC_F058, [COND, 0]),
                ERR_UNKNOWN_LW_COND_ID,
                "a deleted cond is unknown again"
            );
        });
    }

    #[test]
    fn double_underscore_create_lw_mutex_unpacks_opt() {
        // `__sceKernelCreateLwMutex(work, name, attr, opt)` requires the
        // opt block, whose init_count is the creation depth the sce form
        // takes as a plain argument; opt_param and the unused words are
        // ignored, and a null opt is refused with nothing created.
        const OPT: u32 = 0x900;
        with(|ctx, st| {
            st.set_current(3);
            let run = |ctx: &mut GuestCtx, st: &mut VitaState, args: [u32; 4]| {
                ctx.regs[..4].copy_from_slice(&args);
                let out = super::super::dispatch(0, 0x4BB3_154A, ctx, st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "0x4bb3154a must dispatch, not stop the run"
                );
                ctx.regs[0]
            };
            // Recursive, created held at depth two by its creator; the
            // opt block is read, never written.
            ctx.write_u32(OPT, 2);
            ctx.write_u32(OPT + 4, 0x940);
            ctx.write_u32(OPT + 8, 0xDEAD_BEEF);
            ctx.write_u32(OPT + 12, 0xDEAD_BEEF);
            ctx.write_u32(0x940, 0x1234_5678);
            assert_eq!(run(ctx, st, [WORK, 0, ATTR_RECURSIVE, OPT]), 0);
            assert_eq!(lwwork::count(ctx, WORK), 2);
            assert_eq!(lwwork::owner(ctx, WORK), 3);
            assert_eq!(ctx.read_u32(OPT), 2);
            assert_eq!(ctx.read_u32(OPT + 4), 0x940);
            assert_eq!(ctx.read_u32(OPT + 8), 0xDEAD_BEEF);
            assert_eq!(ctx.read_u32(0x940), 0x1234_5678);
            // A null opt is refused and the work area is untouched.
            ctx.write_u32(WORK + 0x40, 0xAAAA_AAAA);
            assert_eq!(
                run(ctx, st, [WORK + 0x40, 0, 0, 0]),
                0x8002_0005,
                "SCE_KERNEL_ERROR_INVALID_ARGUMENT"
            );
            assert_eq!(ctx.read_u32(WORK + 0x40), 0xAAAA_AAAA);
            assert!(!lwwork::is_mutex(ctx, WORK + 0x40), "nothing created");
            // An impossible depth keeps the sce form's refusal.
            for (attr, init) in [(0, -1i32), (0, 2)] {
                ctx.write_u32(OPT, init as u32);
                assert_eq!(run(ctx, st, [WORK + 0x80, 0, attr, OPT]), ERR_ILLEGAL_COUNT);
                assert!(!lwwork::is_mutex(ctx, WORK + 0x80), "nothing created");
            }
            // Depth zero creates a free mutex.
            ctx.write_u32(OPT, 0);
            assert_eq!(run(ctx, st, [WORK + 0xC0, 0, 0, OPT]), 0);
            assert_eq!(lwwork::count(ctx, WORK + 0xC0), 0);
            assert!(lwwork::fast_lock(ctx, WORK + 0xC0, 3, 1));
        });
    }

    fn create(ctx: &mut GuestCtx, st: &mut VitaState, work: u32) {
        ctx.regs[0] = work;
        ctx.regs[1] = 0;
        ctx.regs[2] = 0;
        ctx.regs[3] = 0;
        create_lw_mutex(ctx, st);
    }

    fn create_recursive(ctx: &mut GuestCtx, st: &mut VitaState, work: u32) {
        ctx.regs[0] = work;
        ctx.regs[1] = 0;
        ctx.regs[2] = ATTR_RECURSIVE;
        ctx.regs[3] = 0;
        create_lw_mutex(ctx, st);
    }
}
