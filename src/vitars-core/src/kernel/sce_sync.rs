//! Synchronization primitives (mutex, semaphore, event flag) and system time.
//!
//! Bring-up model: one thread of control, with workers run synchronously to
//! completion (see the re-entry seam in `host_calls.rs`). Nothing ever actually
//! contends, so a mutex lock/unlock is unconditional success - which is exactly
//! correct for the common single-thread use (guarding data touched by the main
//! thread and a synchronously-run worker). A semaphore's count and an event
//! flag's bit pattern are still tracked so wait-then-read is observable and
//! faithful. Cross-thread blocking semantics arrive with the preemptive
//! multi-thread scheduler (see the runtime README concurrency model).

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, SCE_KERNEL_ERROR_WAIT_TIMEOUT, VitaState};
use crate::hostcall;

/// `SCE_KERNEL_ERROR_MUTEX_FAILED_TO_OWN`: a `sceKernelTryLockMutex` (or a
/// zero-timeout lock) refused because another thread owns the mutex.
const ERR_MUTEX_FAILED_TO_OWN: u32 = 0x8002_8145;

/// `SCE_KERNEL_ERROR_MUTEX_RECURSIVE`: the owner re-locking a mutex that was
/// not created recursive.
const ERR_MUTEX_RECURSIVE: u32 = 0x8002_8142;

/// `SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID`: waiting on / signalling a semaphore id that
/// names no live semaphore. The kernel returns this at once instead of blocking.
const SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID: u32 = 0x8002_8101;
/// `SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID`: the mutex sibling, from the same error table.
const SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID: u32 = 0x8002_8141;
/// `SCE_KERNEL_ERROR_INVALID_ARGUMENT`: a required option block is null or
/// does not name the full info size.
const ERR_INVALID_ARGUMENT: u32 = 0x8002_0005;
/// `SCE_KERNEL_ERROR_MUTEX_LOCK_OVF`: a lock whose count would overflow the
/// recursion depth. From the same error table.
const SCE_KERNEL_ERROR_MUTEX_LOCK_OVF: u32 = 0x8002_8143;
/// `SCE_KERNEL_ERROR_ILLEGAL_COUNT`: a lock/unlock count below one, or a
/// creation `initCount` below zero / above one on a non-recursive mutex.
const SCE_KERNEL_ERROR_ILLEGAL_COUNT: u32 = 0x8002_000F;
/// `SCE_KERNEL_MUTEX_ATTR_RECURSIVE`: the attribute bit a creation depth
/// above one requires.
const SCE_KERNEL_MUTEX_ATTR_RECURSIVE: u32 = 0x02;

/// `SCE_KERNEL_ERROR_UNKNOWN_COND_ID` (`psp2/kernel/error.h`): a wait or signal on a
/// condition-variable uid that names no condition variable.
const SCE_KERNEL_ERROR_UNKNOWN_COND_ID: u32 = 0x8002_81A1;
/// `SCE_KERNEL_ERROR_SEMA_OVF`: a `sceKernelSignalSema` whose count would exceed the
/// semaphore's `maxCount`. From vitasdk `psp2/kernel/error.h`.
const SCE_KERNEL_ERROR_SEMA_OVF: u32 = 0x8002_8103;

// mutex

/// SceUID sceKernelCreateMutex(const char *name, SceUInt attr, int initCount,
///     SceKernelMutexOptParam *option)
#[hostcall]
pub(super) fn create_mutex(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    attr: u32,
    init: i32,
    _opt: Ptr,
) -> i32 {
    // Recording ownership state is harmless single-thread (lock/unlock take the
    // immediate path there) and necessary for preemptive blocking.
    // `ctx` is here for the KERNEL MUTEX TABLE, not for an argument: the mutex claims its
    // entry in guest memory at create ([`crate::vita::kmutex`]).
    // `initCount` is the depth the creating thread starts out holding, so an
    // impossible depth is refused before any uid is spent on it.
    let id = if init < 0 || (init > 1 && attr & SCE_KERNEL_MUTEX_ATTR_RECURSIVE == 0) {
        SCE_KERNEL_ERROR_ILLEGAL_COUNT as i32
    } else {
        // The name, attributes and initial count are kept for `sceKernelGetMutexInfo`.
        let name = if name.addr() == 0 {
            String::new()
        } else {
            super::iofilemgr::read_cstr(ctx, name.addr())
        };
        st.create_mutex(ctx, &name, attr, init)
    };
    // `attr` carries the waiter discipline (TH_FIFO 0x0000 vs TH_PRIO 0x2000) and the
    // recursion/ceiling bits. It is traced rather than dropped because "which discipline did
    // the guest ask for" is the first question any thread-ordering investigation asks, and a
    // silently discarded argument reads as "the guest never said".
    tracing::trace!(
        target: "vitars::sema",
        id, attr = format_args!("{attr:#x}"), thread = st.current_thread(), "mutex create"
    );
    id
}

/// int sceKernelLockMutex(SceUID mutexid, int lockCount, unsigned int *timeout),
/// and (with `try_lock`) int sceKernelTryLockMutex(SceUID, int).
///
/// Single-thread model: uncontended, always succeeds. Preemptive: acquire if free
/// or already held by this thread (recursive), else the plain lock parks the caller
/// ([`SvcOutcome::Block`]) while the try-lock returns an error without blocking.
pub(super) fn lock_mutex(ctx: &mut GuestCtx, st: &mut VitaState, try_lock: bool) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let count = ctx.arg(1) as i32;
    if !st.mutex_exists(id) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        return SvcOutcome::Continue;
    }
    if count < 1 || (count > 1 && !st.mutex_recursive(id)) {
        ctx.ret(SCE_KERNEL_ERROR_ILLEGAL_COUNT);
        return SvcOutcome::Continue;
    }
    if !st.is_preemptive() {
        ctx.ret(0);
        return SvcOutcome::Continue;
    }
    // The owner's own re-lock of a non-recursive mutex fails at once; it
    // must not park the thread on itself or deepen the count.
    if !st.mutex_recursive(id) && st.mutex_owned_by_current(ctx, id) {
        ctx.ret(ERR_MUTEX_RECURSIVE);
        return SvcOutcome::Continue;
    }
    // The timeout pointer is the third argument of the blocking spelling only;
    // a pointer to zero means do not wait at all, as with the lightweight mutex.
    let timeout_us = if try_lock {
        None
    } else {
        let timeout_ptr = ctx.arg(2);
        (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr))
    };
    // `lr` is the whole point of tracing this: "which mutex" is rarely the question, "which
    // guest code took it, and did the other thread take the same one" always is. Traced on the
    // `vitars::sema` target alongside the semaphores and event flags, which carried every
    // other blocking primitive EXCEPT the mutexes - so a run asking what serialises two threads
    // saw everything but the answer. Formatted inside each trace
    // call, never before it: a `String` built here was allocated on
    // every dispatched lock, traced or not.
    if st.mutex_lock_overflows(ctx, id, count) {
        ctx.ret(SCE_KERNEL_ERROR_MUTEX_LOCK_OVF);
        return SvcOutcome::Continue;
    }
    if (try_lock || timeout_us == Some(0)) && st.mutex_contended(ctx, id) {
        tracing::trace!(
            target: "vitars::sema",
            id, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "mutex TRYLOCK refused"
        );
        ctx.ret(ERR_MUTEX_FAILED_TO_OWN);
        return SvcOutcome::Continue;
    }
    // The return value on success is 0, whether acquired now or after a wake.
    ctx.ret(0);
    if st.mutex_lock_timed(ctx, id, count, timeout_us.filter(|&us| us != 0)) {
        tracing::trace!(
            target: "vitars::sema",
            id, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), try_lock, "mutex lock acquired"
        );
        SvcOutcome::Continue
    } else {
        tracing::trace!(
            target: "vitars::sema",
            id, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "mutex lock BLOCK"
        );
        SvcOutcome::Block
    }
}

/// int sceKernelUnlockMutex(SceUID mutexid, int unlockCount)
#[hostcall]
pub(super) fn unlock_mutex(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, count: i32) -> i32 {
    // Expression-bodied, for the reason `get_sema_info` states.
    if !st.mutex_exists(id) {
        SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32
    } else if count < 1 || (count > 1 && !st.mutex_recursive(id)) {
        SCE_KERNEL_ERROR_ILLEGAL_COUNT as i32
    } else if st.is_preemptive() {
        tracing::trace!(target: "vitars::sema", id, thread = st.current_thread(), "mutex unlock");
        // Ownership is only tracked preemptively; the single-thread model
        // keeps its unconditional success below.
        match st.mutex_unlock_count(ctx, id, count) {
            Ok(()) => 0,
            Err(code) => code as i32,
        }
    } else {
        0
    }
}

/// int sceKernelCancelMutex(SceUID mutexid, int newCount, int *numWaitThreads)
///
/// Releases every thread waiting on the mutex with `SCE_KERNEL_ERROR_WAIT_CANCEL`
/// and resets the lock: `newCount` at or below zero leaves it free, above zero the
/// caller owns it at that depth, replacing the previous owner. `numWaitThreads`
/// may be NULL; when given it receives how many waiters were released. An id that
/// names no mutex is refused with the family's unknown-id error and writes nothing.
#[hostcall]
pub(super) fn cancel_mutex(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    new_count: i32,
    out: Ptr,
) -> i32 {
    // Expression-bodied, for the reason `get_sema_info` states.
    match st.mutex_cancel(ctx, id, new_count) {
        Some(Ok(waiters)) => {
            if !out.is_null() {
                ctx.write_u32(out.addr(), waiters as u32);
            }
            0
        }
        Some(Err(code)) => code as i32,
        None => SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32,
    }
}

// semaphore

/// SceUID sceKernelCreateSema(const char *name, SceUInt attr, int initVal,
///     int maxVal, SceKernelSemaOptParam *option)
#[hostcall]
pub(super) fn create_sema(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    attr: u32,
    init: i32,
    max: i32,
    _opt: Ptr,
) -> i32 {
    let name = if name.addr() == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, name.addr())
    };
    let id = st.create_sema(&name, attr, init, max);
    tracing::trace!(target: "vitars::sema", id, init, max, name, thread = st.current_thread(), "create");
    id
}

/// SceUID sceKernelOpenSema(const char *name)
///
/// Resolve an existing openable semaphore by name; it does NOT create one. Two
/// modules sharing a semaphore do it this way - one creates it named, the other opens
/// it - so returning a fresh object here would hand them two independent counters that
/// look right and synchronize nothing. A name that names nothing is an error.
fn read_open_name(ctx: &mut GuestCtx, name: crate::Ptr) -> String {
    if name.addr() == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, name.addr())
    }
}

#[hostcall]
pub(super) fn open_sema(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.open_sema(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32)
}

/// SceUID sceKernelOpenMutex(const char *name)
#[hostcall]
pub(super) fn open_mutex(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.open_mutex(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32)
}

/// SceUID sceKernelOpenCond(const char *name)
#[hostcall]
pub(super) fn open_cond(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.open_cond(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_COND_ID as i32)
}

/// SceUID sceKernelOpenRWLock(const char *name)
#[hostcall]
pub(super) fn open_rwlock(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.open_rwlock(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32)
}

/// SceUID sceKernelOpenEventFlag(const char *name)
#[hostcall]
pub(super) fn open_event_flag(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.open_event_flag(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32)
}

/// Byte size of a guest `SceKernelSemaInfo`, and the offset of each field after the
/// 32-byte `name` array. Layout (vitasdk `psp2common/kernel/threadmgr.h`, asserted
/// there at 0x3C): size, semaId, name[32], attr, initCount, currentCount, maxCount,
/// numWaitThreads.
const SEMA_INFO_SIZE: u32 = 0x3C;
const SEMA_INFO_NAME: u32 = 8;
const SEMA_INFO_ATTR: u32 = 40;

/// int sceKernelGetSemaInfo(SceUID semaId, SceKernelSemaInfo *info)
///
/// The caller sets `info->size` before the call and the kernel fills the rest. Every
/// field is real state here (the name and attr from create, the count from the live
/// primitive, the waiter count from the park queue), so a title that reports or asserts
/// on a semaphore sees what the semaphore is actually doing.
#[hostcall]
pub(super) fn get_sema_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    sema_id: i32,
    info: Ptr,
) -> i32 {
    // Expression-bodied throughout: `#[hostcall]` inlines this into a `()` wrapper, so
    // an early `return` would leave the wrapper rather than this handler.
    match st.sema_info(sema_id) {
        Some((name, attr, init, current, max, waiting)) if info.addr() != 0 => {
            let addr = info.addr();
            let mut name_buf = [0u8; 32];
            let bytes = name.as_bytes();
            let n = bytes.len().min(31); // keep the terminating NUL
            name_buf[..n].copy_from_slice(&bytes[..n]);

            ctx.write_u32(addr, SEMA_INFO_SIZE);
            ctx.write_u32(addr + 4, sema_id as u32);
            ctx.write_bytes(addr + SEMA_INFO_NAME, &name_buf);
            ctx.write_u32(addr + SEMA_INFO_ATTR, attr);
            ctx.write_u32(addr + SEMA_INFO_ATTR + 4, init as u32);
            ctx.write_u32(addr + SEMA_INFO_ATTR + 8, current as u32);
            ctx.write_u32(addr + SEMA_INFO_ATTR + 12, max as u32);
            ctx.write_u32(addr + SEMA_INFO_ATTR + 16, waiting as u32);
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32,
    }
}

/// Layout of `SceKernelMutexInfo`: `{ size, mutexId, name[32], attr, initCount, currentCount,
/// currentOwnerId, numWaitThreads }` - 0x3C bytes.
const MUTEX_INFO_SIZE: u32 = 0x3C;
const MUTEX_INFO_NAME: u32 = 8;
const MUTEX_INFO_ATTR: u32 = 40;

/// int sceKernelGetMutexInfo(SceUID mutexid, SceKernelMutexInfo *info)
///
/// The same shape as [`get_sema_info`]: the mutex's creation parameters plus its live
/// ownership - current recursion count, owning thread (0 when free) and the number of threads
/// parked on it. A sports title's engine reads this at boot.
#[hostcall]
pub(super) fn get_mutex_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    mutex_id: i32,
    info: Ptr,
) -> i32 {
    // Expression-bodied, for the reason `get_sema_info` states.
    match st.mutex_info(ctx, mutex_id) {
        Some((name, attr, init, current, owner, waiting)) if info.addr() != 0 => {
            let addr = info.addr();
            let mut name_buf = [0u8; 32];
            let bytes = name.as_bytes();
            let n = bytes.len().min(31);
            name_buf[..n].copy_from_slice(&bytes[..n]);
            ctx.write_u32(addr, MUTEX_INFO_SIZE);
            ctx.write_u32(addr + 4, mutex_id as u32);
            ctx.write_bytes(addr + MUTEX_INFO_NAME, &name_buf);
            ctx.write_u32(addr + MUTEX_INFO_ATTR, attr);
            ctx.write_u32(addr + MUTEX_INFO_ATTR + 4, init as u32);
            ctx.write_u32(addr + MUTEX_INFO_ATTR + 8, current as u32);
            ctx.write_u32(addr + MUTEX_INFO_ATTR + 12, owner as u32);
            ctx.write_u32(addr + MUTEX_INFO_ATTR + 16, waiting as u32);
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32,
    }
}

/// int _sceKernelGetMutexInfo(SceUID mutex_id, SceKernelMutexInfo *info,
///     const _sceKernelGetMutexInfo_opt *opt)
///
/// The underscore spelling of the query above. The published declaration
/// requires the 0x8-byte opt block, whose `info_size` is the number of
/// bytes to copy to and from `info` and whose unused word is ignored.
/// Only the full [`MUTEX_INFO_SIZE`] copy is answered: the partial and
/// oversized copy semantics are not published, so they are refused with
/// nothing written rather than guessed, as a null opt block is. A valid
/// call is the sce form exactly, unknown-id answer included.
pub(super) fn get_mutex_info_underscore(ctx: &mut GuestCtx, st: &mut VitaState) {
    let opt = ctx.arg(2);
    if opt == 0 || ctx.read_u32(opt) != MUTEX_INFO_SIZE {
        ctx.ret(ERR_INVALID_ARGUMENT);
        return;
    }
    get_mutex_info(ctx, st);
}

/// Whether `signal` is a count this semaphore can ever be waited on for:
/// at least one, and no more than its maximum. A wait above the maximum
/// could never be satisfied, and a count below one would take nothing (or,
/// negative, add to the count), so both are `ILLEGAL_COUNT`. The id is
/// resolved first, so an unknown id keeps its own error.
fn sema_count_illegal(st: &VitaState, id: i32, signal: i32) -> bool {
    match st.sema_info(id) {
        Some(info) => signal < 1 || signal > info.4,
        None => false,
    }
}

/// int sceKernelPollSema(SceUID semaid, int signal): take `signal` from the count if it is
/// there, never waiting - SEMA_ZERO when it is not, ILLEGAL_COUNT for a signal below 1 or
/// above the maximum, and UNKNOWN_SEMA_ID for an id that names no semaphore.
#[hostcall]
pub(super) fn poll_sema(st: &mut VitaState, id: i32, signal: i32) -> i32 {
    const SCE_KERNEL_ERROR_SEMA_ZERO: u32 = 0x8002_8102;
    if !st.sema_exists(id) {
        SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32
    } else if sema_count_illegal(st, id, signal) {
        SCE_KERNEL_ERROR_ILLEGAL_COUNT as i32
    } else if st.sema_try_acquire(id, signal) {
        0
    } else {
        SCE_KERNEL_ERROR_SEMA_ZERO as i32
    }
}

/// int sceKernelWaitSema(SceUID semaid, int signal, unsigned int *timeout)
///
/// Single-thread model: take `signal` from the count (floored, never blocks).
/// Preemptive: take it if available, else park the caller until a signal delivers
/// it ([`SvcOutcome::Block`]) or the timeout passes. A satisfied wait (now or by a
/// later signal) returns 0; a `*timeout`-armed wait that expires first returns
/// `SCE_KERNEL_ERROR_WAIT_TIMEOUT`, delivered at wake through the resume-code channel
/// (the return value is set to 0 before parking, since a woken thread resumes with
/// the registers it parked with).
pub(super) fn wait_sema(ctx: &mut GuestCtx, st: &mut VitaState, callback: bool) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let signal = ctx.arg(1) as i32;
    let timeout_ptr = ctx.arg(2);
    // A NULL POINTER AND A POINTER TO ZERO ARE DIFFERENT CALLS. Null is "park until
    // signalled"; a pointer to 0 is "do not wait at all". Carried as an `Option` for exactly
    // that reason - the old `u32` could not tell them apart, and `sema_block` reads a zero as
    // INFINITE, so every polling caller was parked forever. See
    // [`report_zero_timeout_poll`], and `lock_lw_mutex` for the same fix on the mutex.
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    // A wait on a semaphore that does not exist is not a wait at all: the real kernel
    // rejects it immediately with SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID rather than parking
    // the caller forever (id 0 - an uninitialized `SceUID` - is the common case). A
    // title that reaches such a wait is on an error/cleanup path and expects the error
    // back so it can carry on, so returning it is what the hardware does.
    if !st.sema_exists(id) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
        return SvcOutcome::Continue;
    }
    // An impossible count is refused before the count is examined, before
    // any callback delivery, and without touching the timeout word.
    if sema_count_illegal(st, id, signal) {
        ctx.ret(SCE_KERNEL_ERROR_ILLEGAL_COUNT);
        return SvcOutcome::Continue;
    }
    ctx.ret(0);
    if !st.is_preemptive() {
        st.sema_wait(id, signal);
        return SvcOutcome::Continue;
    }
    // `WaitSemaCB` delivers a pending callback before the count is examined.
    if callback && st.cb_wait_start_sema(id, signal, timeout_us, timeout_ptr) {
        return SvcOutcome::Block;
    }
    if st.sema_try_acquire(id, signal) {
        tracing::trace!(target: "vitars::sema", id, n = signal, thread = st.current_thread(), "wait acquired");
        SvcOutcome::Continue
    } else if timeout_us == Some(0) {
        // A POLL the count could not satisfy. The deadline is "now", so this must answer
        // exactly what a deadline that expires answers (`VitaState::advance_time_to`).
        report_zero_timeout_poll("sema", id, st.current_thread());
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        SvcOutcome::Continue
    } else {
        tracing::trace!(
            target: "vitars::sema",
            id, n = signal, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]),
            "wait BLOCK"
        );
        if sema_trail_watched(id) {
            tracing::warn!(
                target: "vitars::warning",
                id = format_args!("{id:#x}").to_string(), thread = st.current_thread(),
                lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
                trail = %super::guest_return_trail(ctx, 192),
                "SEMA TRAIL: a thread PARKED on a watched semaphore; the trail is the plausible saved return addresses on its stack, innermost first"
            );
        }
        st.sema_block_callback(id, signal, timeout_us.map(|t| st.now_us() + t as u64), callback, timeout_ptr);
        SvcOutcome::Block
    }
}

/// A wait whose `*timeout` is ZERO is a POLL, and this says so the first time each
/// primitive does it.
///
/// # Why this is a report and not a trace
/// The value a guest passes here separates two calls that look identical at the ABI: a NULL
/// `pTimeout` means "park until signalled", and a pointer to the value 0 means "do not wait
/// at all - tell me now if you cannot". This engine used to collapse both onto an infinite
/// park, so every caller of the second form was parked FOREVER on a primitive nothing was
/// ever going to signal. MEASURED on a retail sports title: its `LoopSimulation` polled an
/// asset manager's semaphore through `EA::Thread::Semaphore::Wait(kTimeoutImmediate)` - the
/// eboot carries both EA constants, `0xFFFFFFFFFFFFFFFF` at 140 sites and ZERO at the six in
/// that subsystem - and never came back; the stall surfaced 160 frames later as a display
/// frame that never ended.
///
/// So the population this line names is exactly the population whose behaviour CHANGED. A
/// guest that polls in a loop is perfectly normal and needs no fix; a guest that polls a
/// primitive we would previously have parked on is the evidence that this fix reaches it, and
/// a run that never prints one is a run where the fix is not being exercised. ONE LINE PER
/// PRIMITIVE - a poll in a loop polls every frame, and a per-call warning would bury the
/// finding it exists to make [[vitars-a-diagnostic-can-bury-the-findings]].
pub(super) fn report_zero_timeout_poll(primitive: &str, id: i32, thread: i32) {
    // Fact space: this call site's own tag XOR the primitive it names. Deliberately NOT keyed
    // on the uid - the fact is "this primitive gets polled at all", and keying on the uid
    // would print a line per object for a title that polls a pool of them.
    let mut key = 0x7a17_0011_0000_0000_u64;
    for b in primitive.as_bytes() {
        key = key.rotate_left(8) ^ u64::from(*b);
    }
    if !crate::rtt_writeback::report_once(key) {
        return;
    }
    tracing::warn!(
        target: "vitars::warning",
        primitive,
        id = format_args!("{id:#x}").to_string(),
        thread,
        "a guest POLLED this primitive - *timeout == 0, which means DO NOT WAIT - and the \
         condition was not available, so it is answered with WAIT_TIMEOUT and NOT parked. \
         This engine used to read a pointer-to-zero the same way as a NULL pointer and park \
         such a caller forever; this line names the population that fix reaches."
    );
}

/// TEMPORARY DIAGNOSTIC. `VITARS_SEMA_TRAIL=<uid>[,<uid>...]` (hex with `0x`, else
/// decimal): when a thread PARKS on one of these semaphores, print the plausible saved
/// return addresses on its stack. A `sceKernelWaitSema` names only the thin EA wrapper in
/// `lr`; the subsystem that decided to wait is several frames up, and a park that never
/// ends has no other witness - the thread makes no further host calls, so a call-site
/// tally sees it as an absence.
fn sema_trail_watched(id: i32) -> bool {
    static WATCH: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();
    let watch = WATCH.get_or_init(|| {
        std::env::var("VITARS_SEMA_TRAIL")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| {
                let s = s.trim();
                match s.strip_prefix("0x") {
                    Some(hex) => i32::from_str_radix(hex, 16).ok(),
                    None if s.is_empty() => None,
                    None => s.parse::<i32>().ok(),
                }
            })
            .collect()
    });
    watch.contains(&id)
}

/// Whether this semaphore's overflow refusal has not been reported yet. One line per
/// semaphore: a handshake that hits its ceiling hits it every frame, and a per-call warning
/// would bury the finding it is there to make [[a-diagnostic-can-bury-the-findings]].
fn sema_ovf_first_time(id: i32) -> bool {
    static SEEN: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
    let Ok(mut seen) = SEEN.lock() else {
        return false;
    };
    if seen.contains(&id) {
        return false;
    }
    seen.push(id);
    true
}

/// Say ONCE per uid that a thread waited on an event flag that does not exist.
///
/// A WARNING, not a status line: the answer this path gives CHANGED from "park forever" to an
/// error, so a title whose behaviour moves when it starts hearing the truth is one we owe a
/// look [[vitars-a-warning-means-we-owe-a-fix]]. It is also the one line that names the uid,
/// and a uid of 0 is the whole tell - an uninitialised `SceUID` means the CREATE never ran or
/// never reached this thread, which is the bug upstream of the wait.
fn report_wait_on_unknown_evf(id: i32, bits: u32, mode: u32) {
    static SEEN: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
    let Ok(mut seen) = SEEN.lock() else { return };
    if seen.contains(&id) {
        return;
    }
    seen.push(id);
    tracing::warn!(
        target: "vitars::warning",
        id = format_args!("{id:#x}").to_string(),
        bits = format_args!("{bits:#x}").to_string(),
        mode = format_args!("{mode:#x}").to_string(),
        "sceKernelWaitEventFlag on a uid that names no event flag - UNKNOWN_EVF_ID. The device \
         refuses this immediately; parking on it is a permanent stall whose symptom surfaces \
         hundreds of frames later somewhere else. A uid of 0 means the CREATE never happened."
    );
}

/// int sceKernelSignalSema(SceUID semaid, int signal)
///
/// A signal that would push the count past the semaphore's `maxCount` is REFUSED with
/// `SCE_KERNEL_ERROR_SEMA_OVF` and changes nothing - see
/// [`VitaState::sema_signal_overflows`] for why silently exceeding it is a desync rather than
/// a harmless slack. Reported the first time it happens per semaphore, because a title whose
/// handshake relies on the ceiling is relying on a refusal this engine never used to give.
#[hostcall]
pub(super) fn signal_sema(st: &mut VitaState, id: i32, signal: i32) -> i32 {
    tracing::trace!(target: "vitars::sema", id, n = signal, thread = st.current_thread(), "signal");
    match st.sema_signal_overflows(id, signal) {
        None => {
            // A signal naming no live semaphore. The kernel refuses it, and this used to answer
            // 0 - "delivered" - which is a lie a title can build on. Reported once per uid
            // because the answer CHANGED, and a title whose picture moves when it starts
            // hearing the truth is a title we owe a look.
            if sema_ovf_first_time(id) {
                tracing::warn!(
                    target: "vitars::warning",
                    id = format_args!("{id:#x}").to_string(), thread = st.current_thread(),
                    "sceKernelSignalSema on a uid that names no semaphore - UNKNOWN_SEMA_ID"
                );
            }
            SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32
        }
        Some(true) => {
            if sema_ovf_first_time(id) {
                let (count, max) = st.sema_info(id).map(|i| (i.3, i.4)).unwrap_or((0, 0));
                tracing::warn!(
                    target: "vitars::warning",
                    id = format_args!("{id:#x}").to_string(), signal, count, max,
                    "sceKernelSignalSema REFUSED (SEMA_OVF): the count is already at the maximum \
                     this semaphore was created with, so the device refuses it too"
                );
            }
            SCE_KERNEL_ERROR_SEMA_OVF as i32
        }
        Some(false) => {
            if st.is_preemptive() {
                st.sema_signal_wake(id, signal);
            } else {
                st.sema_signal(id, signal);
            }
            0
        }
    }
}

/// int sceKernelCancelSema(SceUID semaId, int setCount, int *numWaitThreads)
///
/// Resets the count - a negative `setCount` means the initial count - and releases every
/// thread waiting on it with `SCE_KERNEL_ERROR_WAIT_CANCEL`, writing each waiter's
/// remaining timeout. An id that names no semaphore is refused with the family's
/// unknown-id error and writes nothing.
#[hostcall]
pub(super) fn cancel_sema(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    set_count: i32,
    out: Ptr,
) -> i32 {
    match st.sema_cancel(id, set_count) {
        Some(waiters) => {
            if !out.is_null() {
                ctx.write_u32(out.addr(), waiters as u32);
            }
            0
        }
        None => SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32,
    }
}

// condition variable

/// SceUID sceKernelCreateCond(const char *name, SceUInt attr, SceUID mutexId,
///     const SceKernelCondOptParam *option)
#[hostcall]
pub(super) fn create_cond(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    attr: u32,
    mutex: i32,
    _opt: Ptr,
) -> i32 {
    let name = read_open_name(ctx, name);
    st.create_cond(&name, attr, mutex)
}

// Cond info layout
const COND_INFO_SIZE: u32 = 0x34;
const COND_INFO_NAME: u32 = 8;
const COND_INFO_ATTR: u32 = 40;

/// int sceKernelGetCondInfo(SceUID condId, SceKernelCondInfo *info)
#[hostcall]
pub(super) fn get_cond_info(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, info: Ptr) -> i32 {
    match st.cond_info(id) {
        Some((name, attr, mutex, waiting)) if info.addr() != 0 => {
            let addr = info.addr();
            let mut name_buf = [0u8; 32];
            let bytes = name.as_bytes();
            let n = bytes.len().min(31);
            name_buf[..n].copy_from_slice(&bytes[..n]);
            ctx.write_u32(addr, COND_INFO_SIZE);
            ctx.write_u32(addr + 4, id as u32);
            ctx.write_bytes(addr + COND_INFO_NAME, &name_buf);
            ctx.write_u32(addr + COND_INFO_ATTR, attr);
            ctx.write_u32(addr + COND_INFO_ATTR + 4, mutex as u32);
            ctx.write_u32(addr + COND_INFO_ATTR + 8, waiting as u32);
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_COND_ID as i32,
    }
}

/// int sceKernelWaitCond(SceUID condId, unsigned int *timeout)
///
/// Single-thread model: nothing else can signal, so the wait returns immediately
/// (the mutex stays held) - correct for the degenerate single-thread use.
/// Preemptive: release the mutex and park the caller until a signal delivers it
/// back with the mutex re-acquired ([`SvcOutcome::Block`]), or the timeout passes -
/// on which the caller still re-acquires the mutex but the wait returns
/// `SCE_KERNEL_ERROR_WAIT_TIMEOUT` (via the resume-code channel). A null timeout
/// waits forever.
pub(super) fn wait_cond(ctx: &mut GuestCtx, st: &mut VitaState, callback: bool) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let timeout_ptr = ctx.arg(1);
    // Null is "wait forever"; a pointer to 0 is "do not wait" - see
    // [`report_zero_timeout_poll`] for why collapsing the two was a permanent park.
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    // A wait on a condition variable that does not exist parks the caller with NO WAITER
    // RECORDED - `cond_wait` returns early and this function blocks anyway - so nothing can
    // ever wake it and nothing can even see it waiting. See
    // [[vitars-a-wait-on-a-uid-that-names-nothing-must-be-an-error]].
    if st.is_preemptive() && !st.cond_exists(id) {
        report_wait_on_unknown_cond(id);
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        return SvcOutcome::Continue;
    }
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    // `WaitCondCB` releases the mutex and delivers pending callbacks even
    // on a zero timeout, then times out holding the mutex again.
    if callback && st.cb_wait_start_cond(ctx, id, timeout_us, timeout_ptr) {
        return SvcOutcome::Block;
    }
    if timeout_us == Some(0) {
        // A POLL. A timed-out cond wait re-acquires its mutex before returning, so a wait
        // that never RELEASED it is already in the right state: answer WAIT_TIMEOUT without
        // calling `cond_wait`, which is the call that would have dropped the mutex.
        report_zero_timeout_poll("cond", id, st.current_thread());
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        return SvcOutcome::Continue;
    }
    tracing::trace!(target: "vitars::sema", cond = id, timeout_us, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "cond WAIT");
    st.cond_wait_callback(ctx, id, timeout_us.map(|t| st.now_us() + t as u64), callback, timeout_ptr);
    SvcOutcome::Block
}

/// Say ONCE per uid that a thread waited on a condition variable that does not exist.
fn report_wait_on_unknown_cond(id: i32) {
    static SEEN: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());
    let Ok(mut seen) = SEEN.lock() else { return };
    if seen.contains(&id) {
        return;
    }
    seen.push(id);
    tracing::warn!(
        target: "vitars::warning",
        id = format_args!("{id:#x}").to_string(),
        "sceKernelWaitCond on a uid that names no condition variable - UNKNOWN_COND_ID. Parking \
         on it records no waiter anywhere, so nothing can wake it and nothing can see it waiting - \
         not even the stall watchdog. A uid of 0 means the CREATE never happened."
    );
}

/// int sceKernelSignalCond(SceUID condId) / sceKernelSignalCondAll(SceUID condId)
///
/// A signal on a uid that names no condition variable is refused with
/// `UNKNOWN_COND_ID`, as the wait and delete are - answering 0 would claim a
/// wake was delivered to an object that does not exist.
pub(super) fn signal_cond(ctx: &mut GuestCtx, st: &mut VitaState, all: bool) {
    let id = ctx.arg(0) as i32;
    tracing::trace!(target: "vitars::sema", cond = id, all, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "cond SIGNAL");
    if !st.cond_exists(id) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        return;
    }
    if st.is_preemptive() {
        st.cond_signal(ctx, id, all);
    }
    ctx.ret(0);
}

/// int sceKernelSignalCondTo(SceUID condId, SceUID threadId)
pub(super) fn signal_cond_to(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let target = ctx.arg(1) as i32;
    tracing::trace!(target: "vitars::sema", cond = id, target, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "cond SIGNAL TO");
    if !st.cond_exists(id) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        return;
    }
    if st.is_preemptive() {
        st.cond_signal_to(ctx, id, target);
    }
    ctx.ret(0);
}

// event flag

/// SceUID sceKernelCreateEventFlag(const char *name, int attr, int initPattern,
///     SceKernelEventFlagOptParam *opt)
///
/// The NAME is read only to be REPORTED. A wait report that says a thread is parked on
/// "eventflag uid=0x118" names a host-assigned integer the guest never chose and nothing
/// in the title can be searched for; the guest's own name for it ("NU::Geom::Request", and
/// so on) is the difference between a uid and a subsystem. `sceKernelCreateSema` has
/// always recorded its name for exactly this reason - the event flag was the one primitive
/// that dropped it.
#[hostcall]
pub(super) fn create_event_flag(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    attr: u32,
    init: u32,
    _opt: Ptr,
) -> i32 {
    let name = if name.addr() == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, name.addr())
    };
    let id = st.create_event_flag(init);
    st.name_event_flag(id, &name);
    st.record_event_flag_params(id, attr, init);
    tracing::trace!(
        target: "vitars::sema",
        id, init, name, thread = st.current_thread(),
        lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
        "evf create"
    );
    id
}

/// int sceKernelSetEventFlag(SceUID evid, unsigned int bitPattern)
/// Preemptive: also releases any parked waiters the new pattern satisfies.
#[hostcall]
pub(super) fn set_event_flag(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, bits: u32) -> i32 {
    // `lr` is what makes a set/wait pair searchable: a flag that is WAITED on and never SET is
    // either a subsystem the title does not use or a signal this engine is failing to deliver,
    // and the two are indistinguishable from the uid alone. The setter's call site names the
    // guest code, which is the only way to read the difference out of the binary.
    tracing::trace!(
        target: "vitars::sema",
        id, bits, thread = st.current_thread(),
        lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
        "evf set"
    );
    if !st.event_flag_exists(id) {
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32
    } else {
        if st.is_preemptive() {
            st.event_set_wake(id, bits);
        } else {
            st.event_set(id, bits);
        }
        0
    }
}

/// `SceKernelEventFlagInfo` (psp2common/kernel/threadmgr.h): size, evfId, name[32], attr,
/// initPattern, currentPattern, numWaitThreads - 0x38 bytes.
const EVENT_FLAG_INFO_BYTES: u32 = 0x38;

/// int sceKernelGetEventFlagInfo(SceUID evid, SceKernelEventFlagInfo *info)
///
/// Fills the caller's struct from the flag's own record. `info->size` is the caller's and is
/// left as it is; only that many bytes (at most the struct) are written, so a caller that
/// declares a shorter struct is not overrun. An unknown uid is `UNKNOWN_EVF_ID`.
pub(super) fn get_event_flag_info(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let (uid, info) = (ctx.arg(0) as i32, ctx.arg(1));
    let info_rec = st.event_flag_info(uid);
    let Some((attr, init, current, waiters)) = info_rec else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return SvcOutcome::Continue;
    };
    if info == 0 {
        return SvcOutcome::Fatal(format!(
            "sceKernelGetEventFlagInfo(evid={uid:#x}, info=NULL): the kernel's answer to a NULL info is not implemented (no silent stub)"
        ));
    }
    let size = ctx.read_u32(info).min(EVENT_FLAG_INFO_BYTES);
    let mut bytes = vec![0u8; EVENT_FLAG_INFO_BYTES as usize];
    bytes[0..4].copy_from_slice(&ctx.read_u32(info).to_le_bytes());
    bytes[4..8].copy_from_slice(&uid.to_le_bytes());
    let name = st.event_flag_name(uid).as_bytes();
    let n = name.len().min(31);
    bytes[8..8 + n].copy_from_slice(&name[..n]);
    for (at, v) in [(0x28, attr), (0x2c, init), (0x30, current), (0x34, waiters)] {
        bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    ctx.write_bytes(info, &bytes[..size as usize]);
    ctx.ret(0);
    SvcOutcome::Continue
}

/// int sceKernelClearEventFlag(SceUID evid, unsigned int bitPattern)
#[hostcall]
pub(super) fn clear_event_flag(st: &mut VitaState, id: i32, bits: u32) -> i32 {
    if !st.event_flag_exists(id) {
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32
    } else {
        st.event_clear(id, bits);
        0
    }
}

/// int sceKernelCancelEventFlag(SceUID evid, unsigned int setPattern,
///     int *numWaitThreads)
///
/// Releases every thread waiting on the flag with `SCE_KERNEL_ERROR_WAIT_CANCEL`,
/// reports `setPattern` through each waiter's `outBits`, and sets the pattern
/// to it. `numWaitThreads` may be NULL; when
/// given it receives how many waiters were released. An id that names no event
/// flag is refused with the family's unknown-id error and writes nothing.
#[hostcall]
pub(super) fn cancel_event_flag(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    set_pattern: u32,
    out: Ptr,
) -> i32 {
    // Expression-bodied, for the reason `get_sema_info` states.
    match st.cancel_event_flag(id, set_pattern) {
        Some(waiters) => {
            if !out.is_null() {
                ctx.write_u32(out.addr(), waiters as u32);
            }
            0
        }
        None => SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32,
    }
}

/// int sceKernelWaitEventFlag(SceUID evid, unsigned int bits, unsigned int wait,
///     unsigned int *outBits, SceUInt *timeout)
///
/// Single-thread model: report the current pattern and succeed (workers ran
/// synchronously, so whatever would set the bits already ran).
///
/// Preemptive: a REAL wait. If the pattern already satisfies `bits` under the
/// wait mode, apply the mode's clear op and return; otherwise PARK the caller
/// until a `sceKernelSetEventFlag` satisfies it (the match pattern is delivered
/// to `outBits` at wake through the scheduler's stat-write channel) or the
/// timeout passes. A stub that returns success without blocking makes every
/// waiter a busy-spin - tens of millions of no-op host calls that starve the
/// threads doing real work.
///
/// The return value is fixed at 0 before parking (a woken thread resumes inside
/// the call with the registers it parked with); expiry replaces it with
/// `WAIT_TIMEOUT` and reports the then-current pattern in `outBits`.
pub(super) fn wait_event_flag(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    callback: bool,
) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let bits = ctx.arg(1);
    let mode = ctx.arg(2);
    let out = ctx.arg(3);
    let timeout_ptr = ctx.arg(4);
    // A wait on an event flag that does not exist is not a wait - see
    // [`SCE_KERNEL_ERROR_UNKNOWN_EVF_ID`], which is where the measurement is.
    // A wrong-kind uid (simple event, timer) is refused in both models; an
    // unknown uid keeps the degenerate model's answer.
    if st.timer_exists(id) || (!st.event_flag_exists(id) && (st.is_preemptive() || st.evf_exists(id))) {
        report_wait_on_unknown_evf(id, bits, mode);
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return SvcOutcome::Continue;
    }
    ctx.ret(0);
    if callback
        && st.is_preemptive()
        && st.cb_wait_start(
            id,
            bits,
            mode,
            out,
            0,
            (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr)),
            timeout_ptr,
            false,
        )
    {
        return SvcOutcome::Block;
    }
    if !st.is_preemptive() {
        let pattern = st.event_pattern(id);
        if out != 0 {
            ctx.write_u32(out, pattern);
        }
        return SvcOutcome::Continue;
    }
    match st.evf_try_wait(id, bits, mode) {
        Some(at_match) => {
            tracing::trace!(target: "vitars::sema", id, bits, mode, thread = st.current_thread(), "evf wait satisfied");
            if out != 0 {
                ctx.write_u32(out, at_match);
            }
            SvcOutcome::Continue
        }
        None => {
            // Null is "wait forever"; a pointer to 0 is "do not wait" - see
            // [`report_zero_timeout_poll`].
            let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
            if timeout_us == Some(0) {
                // A POLL whose bits are not set. NOT `SCE_KERNEL_ERROR_EVF_COND`: that is
                // `sceKernelPollEventFlag`'s own answer. This is a WAIT whose deadline is
                // NOW, so it must agree with the deadline path in `advance_time_to`, which
                // wakes an expired evf waiter with WAIT_TIMEOUT.
                report_zero_timeout_poll("evf", id, st.current_thread());
                if out != 0 {
                    ctx.write_u32(out, st.event_pattern(id));
                }
                ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                return SvcOutcome::Continue;
            }
            tracing::trace!(
                target: "vitars::sema",
                id, bits, mode, timeout_us, thread = st.current_thread(),
                lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
                "evf wait BLOCK"
            );
            st.evf_block(id, bits, mode, out, timeout_us.unwrap_or(0), timeout_ptr, callback);
            SvcOutcome::Block
        }
    }
}

/// SceUID sceKernelCreateSimpleEvent(const char *name, SceUInt32 attr, SceUInt32 initPattern,
///     const void *opt)
///
/// # Where the prototypes come from
/// No allowed source publishes them; these are read off a fighting title's own call sites (the first
/// title to CALL them): create `(name "Task::Event", 0x100, 0, NULL)`; set
/// `(uid, 0xff000000, r2:r3 = 0)` - a u64 user data in the aligned register pair; wait
/// `(uid, 0xff000000, NULL, NULL, [sp] = NULL)` - result-pattern, user-data and timeout
/// pointers. See `VitaState::create_simple_event` for the semantics.
pub(super) fn create_simple_event(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (name_ptr, attr, init) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    let uid = st.create_simple_event(attr, init);
    if name_ptr != 0 {
        let name = ctx.read_cstr(name_ptr, 31);
        st.name_event_flag(uid, &name);
    }
    ctx.ret(uid as u32);
}

/// int sceKernelDeleteSimpleEvent(SceUID uid)
///
/// A thread parked on the event is released with `SCE_KERNEL_ERROR_WAIT_DELETE`:
/// the object it waited on is gone and nothing else would ever release it.
pub(super) fn delete_simple_event(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    ctx.ret(if st.delete_simple_event_releasing_waiters(uid) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID
    });
}

/// int sceKernelSetEvent(SceUID uid, SceUInt32 setPattern, SceUInt64 userData)
pub(super) fn set_event(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let bits = ctx.arg(1);
    let data = ctx.arg(2) as u64 | (ctx.arg(3) as u64) << 32;
    if st.simple_event_mode(uid).is_none() {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return;
    }
    st.set_simple_event_data(uid, data);
    if st.is_preemptive() {
        st.event_set_wake(uid, bits);
    } else {
        st.event_set(uid, bits);
    }
    ctx.ret(0);
}

/// int sceKernelClearEvent(SceUID uid, SceUInt32 pattern)
///
/// Read like `sceKernelClearEventFlag`: the bits KEPT are `pattern` (`pattern &= arg`). That title's
/// one call site clears with 0 right after creating the event with pattern 0, where both
/// readings agree - so the choice is consistency with the event flag, not evidence.
pub(super) fn clear_event(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let uid = st.timer_canonical(uid).unwrap_or(uid);
    let keep = ctx.arg(1);
    if st.simple_event_mode(uid).is_none() && !st.timer_exists(uid) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return;
    }
    st.event_clear(uid, keep);
    ctx.ret(0);
}

/// int sceKernelWaitEvent(SceUID uid, SceUInt32 waitPattern, SceUInt32 *pResultPattern,
///     SceUInt64 *pUserData, SceUInt32 *pTimeout)  (also the CB spelling)
///
/// Published contract: the result pattern receives the matched bits only, an
/// auto-clear event removes those bits after a successful wait, and the
/// timeout word receives the remaining duration if the call blocks (0 on
/// expiry, unchanged when satisfied immediately). Expiry reports a zero
/// result pattern and leaves user data untouched.
pub(super) fn wait_event(ctx: &mut GuestCtx, st: &mut VitaState, callback: bool) -> SvcOutcome {
    let uid = ctx.arg(0) as i32;
    let bits = ctx.arg(1);
    let (out, user_data, timeout_ptr) = (ctx.arg(2), ctx.arg(3), ctx.arg(4));
    st.pump_timer_events();
    // Any live timer uid names the same event object.
    let uid = st.timer_canonical(uid).unwrap_or(uid);
    let Some(mode) = st
        .simple_event_mode(uid)
        .or_else(|| st.timer_event_mode(uid))
    else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return SvcOutcome::Continue;
    };
    ctx.ret(0);
    if callback
        && st.is_preemptive()
        && st.cb_wait_start(
            uid,
            bits,
            mode,
            out,
            user_data,
            (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr)),
            timeout_ptr,
            true,
        )
    {
        return SvcOutcome::Block;
    }
    let write_data = |ctx: &mut GuestCtx, d: u64| {
        if user_data != 0 {
            ctx.write_u32(user_data, d as u32);
            ctx.write_u32(user_data + 4, (d >> 32) as u32);
        }
    };
    if let Some(at_match) = st.evf_try_wait(uid, bits, mode) {
        if out != 0 {
            ctx.write_u32(out, at_match & bits);
        }
        write_data(ctx, st.simple_event_data(uid));
        return SvcOutcome::Continue;
    }
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    if !st.is_preemptive() || timeout_us == Some(0) {
        if out != 0 {
            ctx.write_u32(out, 0);
        }
        if timeout_ptr != 0 {
            ctx.write_u32(timeout_ptr, 0);
        }
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        return SvcOutcome::Continue;
    }
    st.simple_event_block(
        uid,
        bits,
        mode,
        out,
        user_data,
        timeout_us.unwrap_or(0),
        timeout_ptr,
        callback,
    );
    SvcOutcome::Block
}

/// int sceKernelPollEvent(SceUID uid, SceUInt32 waitPattern, SceUInt32 *pResultPattern,
///     SceUInt64 *pUserData)
///
/// The non-blocking `sceKernelWaitEvent`: the same test and the same
/// auto-reset clear on a match (through the shared `evf_try_wait`), reporting
/// the result pattern and user data on success, but
/// `SCE_KERNEL_ERROR_EVF_COND` instead of parking when the pattern does not
/// satisfy. A failed poll reports a zero result pattern and leaves user
/// data untouched (inferred from the simple-event expiry result).
pub(super) fn poll_event(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let uid = st.timer_canonical(uid).unwrap_or(uid);
    let bits = ctx.arg(1);
    let (out, user_data) = (ctx.arg(2), ctx.arg(3));
    st.pump_timer_events();
    let Some(mode) = st
        .simple_event_mode(uid)
        .or_else(|| st.timer_event_mode(uid))
    else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return;
    };
    match st.evf_try_wait(uid, bits, mode) {
        Some(at_match) => {
            if out != 0 {
                ctx.write_u32(out, at_match & bits);
            }
            if user_data != 0 {
                let d = st.simple_event_data(uid);
                ctx.write_u32(user_data, d as u32);
                ctx.write_u32(user_data + 4, (d >> 32) as u32);
            }
            ctx.ret(0);
        }
        None => {
            if out != 0 {
                ctx.write_u32(out, 0);
            }
            ctx.ret(SCE_KERNEL_ERROR_EVF_COND);
        }
    }
}

/// `SCE_KERNEL_ERROR_EVF_COND` (`psp2/kernel/error.h`): a POLL whose condition the current
/// pattern does not satisfy. This is the whole difference between poll and wait - the wait
/// parks, the poll says "not yet" - so it must be a real error rather than a success with a
/// stale pattern, which a caller polling in a loop cannot tell from the bits being set.
const SCE_KERNEL_ERROR_EVF_COND: u32 = 0x8002_80E3;

/// `SCE_KERNEL_ERROR_UNKNOWN_EVF_ID` (`psp2/kernel/error.h`): a wait on an event-flag uid that
/// names no event flag.
///
/// THIS IS THE DIFFERENCE BETWEEN AN ERROR AND A PERMANENT STALL, AND IT WAS MEASURED.
/// A football title's loader thread calls `sceKernelWaitEventFlag(0x0, 1, 4, 0)` - uid **0**, an
/// uninitialised `SceUID` - exactly once, and parked there for the rest of the run. The title
/// screen then kept queueing UI commands with nothing draining them until it overran its own
/// 256 KB command buffer and faulted 400 frames later, which is a very long way from the
/// instruction that actually went wrong. The real kernel rejects the wait immediately and the
/// caller carries on down its error path. `wait_sema` already does this for semaphores and
/// names id 0 as the common case; the event-flag path did not.
const SCE_KERNEL_ERROR_UNKNOWN_EVF_ID: u32 = 0x8002_80E1;

/// int sceKernelPollEventFlag(int evid, unsigned int bits, unsigned int wait,
///     unsigned int *outBits)
///
/// The non-blocking `sceKernelWaitEventFlag`: identical test, identical clear-on-match
/// side effect, but it reports `SCE_KERNEL_ERROR_EVF_COND` instead of parking when the
/// pattern does not satisfy the condition.
///
/// It shares [`VitaState::evf_try_wait`] with the wait, deliberately: the wait mode's
/// AND/OR semantics and its CLEAR_ALL / CLEAR_PAT side effects are the subtle part, and a
/// second copy of them here would be a second thing to get wrong. `outBits` receives the
/// pattern AT MATCH (before the mode's clear) on success and the current
/// pattern on a failed poll.
///
/// In the non-preemptive single-thread model there is nothing that could set the bits
/// later, so - exactly as [`wait_event_flag`] argues - whatever would have set them has
/// already run, and the current pattern is reported as a success. An unknown uid is
/// refused in both models, as set, clear, info and delete already do: a poll never
/// parks, so it needs no degenerate answer, and `EVF_COND` would claim a live flag
/// whose bits are merely unset.
#[hostcall]
pub(super) fn poll_event_flag(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    bits: u32,
    mode: u32,
    out: Ptr,
) -> i32 {
    do_poll_event_flag(ctx, st, id, bits, mode, out.addr())
}

/// See [`poll_event_flag`]. Split out because a `#[hostcall]` body cannot early-return.
fn do_poll_event_flag(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    bits: u32,
    mode: u32,
    out: u32,
) -> i32 {
    if !st.event_flag_exists(id) {
        return SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32;
    }
    if !st.is_preemptive() {
        let pattern = st.event_pattern(id);
        if out != 0 {
            ctx.write_u32(out, pattern);
        }
        return 0;
    }
    match st.evf_try_wait(id, bits, mode) {
        Some(at_match) => {
            tracing::trace!(
                target: "vitars::sema",
                id, bits, mode, thread = st.current_thread(),
                "evf poll satisfied"
            );
            if out != 0 {
                ctx.write_u32(out, at_match);
            }
            0
        }
        None => {
            if out != 0 {
                ctx.write_u32(out, st.event_pattern(id));
            }
            tracing::trace!(
                target: "vitars::sema",
                id, bits, mode, thread = st.current_thread(),
                "evf poll NOT satisfied"
            );
            SCE_KERNEL_ERROR_EVF_COND as i32
        }
    }
}

// reader/writer lock

/// `SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID` and siblings, from `psp2/kernel/error.h`.
const SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID: u32 = 0x8002_81E1;
const SCE_KERNEL_ERROR_RW_LOCK_RECURSIVE: u32 = 0x8002_81E2;
const SCE_KERNEL_ERROR_RW_LOCK_NOT_OWNED: u32 = 0x8002_81E4;
const SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_LOCK: u32 = 0x8002_81E6;

/// The guest-facing code for a reader/writer lock answer that is not a park.
fn rwlock_code(r: crate::host_calls::RwLockResult) -> u32 {
    use crate::host_calls::RwLockResult as R;
    match r {
        R::Done => 0,
        R::Busy => SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_LOCK,
        R::Unknown => SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID,
        R::Recursive => SCE_KERNEL_ERROR_RW_LOCK_RECURSIVE,
        R::NotOwned => SCE_KERNEL_ERROR_RW_LOCK_NOT_OWNED,
    }
}

/// SceUID sceKernelCreateRWLock(const char *name, SceUInt32 attr,
///     const SceKernelRWLockOptParam *opt_param)
#[hostcall]
pub(super) fn create_rwlock(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    attr: u32,
    _opt: Ptr,
) -> i32 {
    let name = if name.addr() == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, name.addr())
    };
    let id = st.create_rwlock(&name, attr);
    tracing::trace!(target: "vitars::sema", id, attr = format_args!("{attr:#x}"), name, "rwlock create");
    id
}

/// Layout of `SceKernelRWLockInfo` (`psp2/kernel/threadmgr/rwlock.h`, asserted there at 0x3C):
/// `{ size, rwLockId, name[32], attr, lockCount, writeOwnerId, numReadWaitThreads,
/// numWriteWaitThreads }`.
const RW_LOCK_INFO_SIZE: u32 = 0x3C;
const RW_LOCK_INFO_NAME: u32 = 8;
const RW_LOCK_INFO_ATTR: u32 = 40;

/// int sceKernelGetRWLockInfo(SceUID rwlock_id, SceKernelRWLockInfo *info)
///
/// The [`get_mutex_info`] shape for a reader/writer lock, and every field is the lock's live
/// state (`VitaState::rwlock_info`): who holds it for writing, how deep, and how many threads
/// are parked for each mode - the waiter counts split by what they asked for, because a title
/// that reports a stall needs to see a queued WRITER holding readers back.
#[hostcall]
pub(super) fn get_rwlock_info(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, info: Ptr) -> i32 {
    // Expression-bodied, for the reason `get_sema_info` states.
    match st.rwlock_info(id) {
        Some((name, attr, count, owner, read_waiters, write_waiters)) if info.addr() != 0 => {
            let addr = info.addr();
            let mut name_buf = [0u8; 32];
            let bytes = name.as_bytes();
            let n = bytes.len().min(31);
            name_buf[..n].copy_from_slice(&bytes[..n]);
            ctx.write_u32(addr, RW_LOCK_INFO_SIZE);
            ctx.write_u32(addr + 4, id as u32);
            ctx.write_bytes(addr + RW_LOCK_INFO_NAME, &name_buf);
            ctx.write_u32(addr + RW_LOCK_INFO_ATTR, attr);
            ctx.write_u32(addr + RW_LOCK_INFO_ATTR + 4, count);
            ctx.write_u32(addr + RW_LOCK_INFO_ATTR + 8, owner as u32);
            ctx.write_u32(addr + RW_LOCK_INFO_ATTR + 12, read_waiters);
            ctx.write_u32(addr + RW_LOCK_INFO_ATTR + 16, write_waiters);
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32,
    }
}

/// int sceKernelDeleteRWLock(SceUID rwlock_id)
#[hostcall]
pub(super) fn delete_rwlock(st: &mut VitaState, id: i32) -> i32 {
    if st.delete_rwlock(id) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32
    }
}

/// int sceKernelLockReadRWLock(SceUID rwlock_id, unsigned int *timeout) and its Write
/// sibling (`write`).
///
/// Takes the lock now if it can, else parks the caller until a release lets it in or the
/// timeout passes (`SCE_KERNEL_ERROR_WAIT_TIMEOUT`, delivered at wake). A NULL `timeout` waits
/// forever; a pointer to ZERO is a poll - see [`report_zero_timeout_poll`]. Outside the
/// preemptive scheduler nothing can contend, so it is unconditional success, as for the mutex.
pub(super) fn lock_rwlock(ctx: &mut GuestCtx, st: &mut VitaState, write: bool) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let timeout_ptr = ctx.arg(1);
    if !st.is_preemptive() {
        ctx.ret(0);
        return SvcOutcome::Continue;
    }
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    match st.rwlock_try(id, write) {
        crate::host_calls::RwLockResult::Busy => {}
        r => {
            ctx.ret(rwlock_code(r));
            return SvcOutcome::Continue;
        }
    }
    if timeout_us == Some(0) {
        report_zero_timeout_poll("rwlock", id, st.current_thread());
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        return SvcOutcome::Continue;
    }
    tracing::trace!(
        target: "vitars::sema",
        id, write, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "rwlock BLOCK"
    );
    ctx.ret(0);
    st.rwlock_block(id, write, timeout_us);
    SvcOutcome::Block
}

/// int sceKernelTryLockReadRWLock(SceUID) / sceKernelTryLockWriteRWLock(SceUID): the lock,
/// refused with `SCE_KERNEL_ERROR_RW_LOCK_FAILED_TO_LOCK` instead of parking.
pub(super) fn try_lock_rwlock(ctx: &mut GuestCtx, st: &mut VitaState, write: bool) {
    let id = ctx.arg(0) as i32;
    let code = if st.is_preemptive() {
        rwlock_code(st.rwlock_try(id, write))
    } else {
        0
    };
    ctx.ret(code);
}

/// int sceKernelUnlockReadRWLock(SceUID) / sceKernelUnlockWriteRWLock(SceUID).
pub(super) fn unlock_rwlock(ctx: &mut GuestCtx, st: &mut VitaState, write: bool) {
    let id = ctx.arg(0) as i32;
    let code = if st.is_preemptive() {
        rwlock_code(st.rwlock_unlock(id, write))
    } else {
        0
    };
    ctx.ret(code);
}

/// int sceKernelCancelRWLock(SceUID rwLockId, SceUInt32 *pNumReadWaitThreads,
///     SceUInt32 *pNumWriteWaitThreads, SceInt32 flag)
///
/// Releases every thread waiting on the lock with `SCE_KERNEL_ERROR_WAIT_CANCEL`
/// and resets it, dropping every current holder: `flag` 0 leaves it free, `flag`
/// 1 (`SCE_KERNEL_RW_LOCK_CANCEL_WITH_WRITE_LOCK`) leaves the caller holding it
/// for writing at depth one, and any other flag is refused with
/// `SCE_KERNEL_ERROR_INVALID_FLAGS`. Either count pointer may be NULL; when
/// given it receives how many waiters of that mode were released, and both read
/// 0 when the cancel fails - an id naming no reader/writer lock, or a bad flag.
#[hostcall]
pub(super) fn cancel_rwlock(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    read_out: Ptr,
    write_out: Ptr,
    flag: i32,
) -> i32 {
    // The counts read 0 if the cancel fails, so they are cleared before it runs.
    if !read_out.is_null() {
        ctx.write_u32(read_out.addr(), 0);
    }
    if !write_out.is_null() {
        ctx.write_u32(write_out.addr(), 0);
    }
    // Expression-bodied, for the reason `get_sema_info` states.
    match st.rwlock_cancel(id, flag) {
        Some(Ok((read_waiters, write_waiters))) => {
            if !read_out.is_null() {
                ctx.write_u32(read_out.addr(), read_waiters);
            }
            if !write_out.is_null() {
                ctx.write_u32(write_out.addr(), write_waiters);
            }
            0
        }
        Some(Err(code)) => code as i32,
        None => SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32,
    }
}

// delete / close

/// int sceKernelDeleteMutex(SceUID id): end the creating UID; opened UIDs keep
/// the mutex live, and the last UID's end releases parked lockers with
/// WAIT_DELETE. An unknown or opened id reports itself instead of succeeding.
pub(super) fn delete_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let deleted = st.delete_mutex(ctx, id);
    ctx.ret(if deleted {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID
    });
}

/// int sceKernelDeleteSema(SceUID id): end the creating UID; the last UID's
/// end releases parked waiters with WAIT_DELETE. An unknown or opened id
/// reports itself.
#[hostcall]
pub(super) fn delete_sema(st: &mut VitaState, id: i32) -> i32 {
    if st.delete_sema(id) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32
    }
}

/// int sceKernelDeleteCond(SceUID id): end the creating UID; the last UID's
/// end releases parked waiters with WAIT_DELETE_COND (mutex not re-acquired).
/// An unknown or opened id reports itself.
pub(super) fn delete_cond(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let deleted = st.delete_cond(ctx, id);
    ctx.ret(if deleted {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_COND_ID
    });
}

/// int sceKernelDeleteEventFlag(SceUID id): end the creating UID; the last
/// UID's end releases parked waiters with WAIT_DELETE. An unknown or opened
/// id reports itself.
#[hostcall]
pub(super) fn delete_event_flag(st: &mut VitaState, id: i32) -> i32 {
    if st.delete_event_flag(id) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32
    }
}

/// Close ends an opened UID and Delete ends the creating one; each
/// refuses the other kind. Ending one UID leaves the others live, and
/// ending the last destroys the object and releases its waiters. An id
/// naming no object of the family, or already ended, is refused with the
/// family's unknown-id error.
fn close_known(exists: bool, unknown: u32) -> i32 {
    if exists { 0 } else { unknown as i32 }
}

/// int sceKernelCloseMutex(SceUID mutexid)
pub(super) fn close_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let closed = st.close_mutex(ctx, id);
    ctx.ret(if closed {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID
    });
}

/// int sceKernelCloseSema(SceUID semaid)
#[hostcall]
pub(super) fn close_sema(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.close_sema(id), SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID)
}

/// int sceKernelCloseEventFlag(SceUID evfId)
#[hostcall]
pub(super) fn close_event_flag(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.close_event_flag(id), SCE_KERNEL_ERROR_UNKNOWN_EVF_ID)
}

/// int sceKernelCloseCond(SceUID condId)
pub(super) fn close_cond(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let closed = st.close_cond(ctx, id);
    ctx.ret(if closed {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_COND_ID
    });
}

/// int sceKernelCloseRWLock(SceUID rwlock_id)
#[hostcall]
pub(super) fn close_rwlock(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.close_rwlock(id), SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID)
}

/// int sceKernelCloseTimer(SceUID timerId)
#[hostcall]
pub(super) fn close_timer(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.close_timer(id), SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID)
}

/// Timer errors, from `psp2/kernel/error.h`:
///   `SCE_KERNEL_ERROR_TIMER_COUNTING` - start on a timer already counting
///   `SCE_KERNEL_ERROR_TIMER_STOPPED`  - stop on a timer that is not counting
///   `SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID` - a uid that is not a timer
const SCE_KERNEL_ERROR_TIMER_COUNTING: u32 = 0x8002_7303;
const SCE_KERNEL_ERROR_TIMER_STOPPED: u32 = 0x8002_7304;
const SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID: u32 = 0x8002_8241;

// virtual timers
//
// A Vita timer is a stopwatch and an event object: create it, start it, read it back,
// or arm an event on it and wait. The
// titles seen so far use it exactly that way (the one that brought this family in
// creates one called "System Debug Timer" and reads it for its own profiling), so the
// counting half is implemented and so is the EVENT half: an armed event fires at
// its logical count and a thread waits on the timer with `sceKernelWaitEvent`.
//
// The count is DERIVED from `st.now_us()` rather than ticked, so it is exact under a
// scheduler that does not run in real time. See `VitaState::timer_time_us`.
//
// vitasdk publishes these NIDs with no header; prototypes are from the henkaku wiki.

/// SceUID sceKernelCreateTimer(const char *name, SceUInt32 attr,
///     const SceKernelTimerOptParam *opt)
///
/// Created STOPPED with a count of zero: `sceKernelStartTimer` is a separate call.
#[hostcall]
pub(super) fn create_timer(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    attr: u32,
    _opt: Ptr,
) -> i32 {
    let name = if name.addr() == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, name.addr())
    };
    let id = st.create_timer(&name, attr);
    tracing::trace!(
        target: "vitars::sema",
        id, attr, name, thread = st.current_thread(),
        "timer create"
    );
    id
}

/// SceUID sceKernelOpenTimer(const char *name)
///
/// Resolves an EXISTING timer by name, the way `sceKernelOpenSema` does. A name that
/// was never created is the guest asking for something that is not there, so it gets
/// the not-found error rather than a fresh timer it would then read as zero forever.
#[hostcall]
pub(super) fn open_timer(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = if name.addr() == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, name.addr())
    };
    match st.open_timer(&name) {
        Some(id) => id,
        None => {
            tracing::warn!(
                target: "vitars::warning",
                name, thread = st.current_thread(),
                "sceKernelOpenTimer: no timer with this name exists"
            );
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID as i32
        }
    }
}

/// int sceKernelStartTimer(SceUID timerId)
///
/// Zero if it started, and the "already counting" error if it was running - which is
/// REPORTED rather than treated as a restart, because a silent restart would throw away
/// however long the timer had already counted.
#[hostcall]
pub(super) fn start_timer(_ctx: &mut GuestCtx, st: &mut VitaState, id: i32) -> i32 {
    match st.timer_start(id) {
        Some(false) => 0,
        Some(true) => SCE_KERNEL_ERROR_TIMER_COUNTING as i32,
        None => timer_not_found(st, id, "sceKernelStartTimer"),
    }
}

/// int sceKernelStopTimer(SceUID timerId)
#[hostcall]
pub(super) fn stop_timer(_ctx: &mut GuestCtx, st: &mut VitaState, id: i32) -> i32 {
    st.pump_timer_events();
    match st.timer_stop(id) {
        Some(true) => 0,
        Some(false) => SCE_KERNEL_ERROR_TIMER_STOPPED as i32,
        None => timer_not_found(st, id, "sceKernelStopTimer"),
    }
}

/// int sceKernelGetTimerTime(SceUID timerId, SceUInt64 *time)
///
/// The count in microseconds. The output pointer must be non-NULL, as
/// the published header states; a null one is refused, as in
/// [`get_timer_event_remaining_time`].
#[hostcall]
pub(super) fn get_timer_time(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, out: Ptr) -> i32 {
    // One expression, no early return: a `#[hostcall]` body cannot return early - the
    // macro wraps it and the `return` would leave through the wrapper's `()`.
    match (out.addr(), st.timer_time_us(id)) {
        (0, Some(_)) => SCE_KERNEL_ERROR_ILLEGAL_ADDR as i32,
        (addr, Some(us)) => {
            ctx.write_u32(addr, us as u32);
            ctx.write_u32(addr + 4, (us >> 32) as u32);
            0
        }
        (_, None) => timer_not_found(st, id, "sceKernelGetTimerTime"),
    }
}

/// int sceKernelSetTimerTime(SceUID timerId, SceKernelSysClock *timerTime)
///
/// The pointer carries the new count in and the previous count out, and must
/// be non-NULL, as the published header states. A running timer keeps
/// counting from the new count; a stopped one just banks it. A null pointer
/// is refused with the address error, as in [`get_timer_time`], and an
/// unknown uid keeps its own error; either refusal writes nothing.
#[hostcall]
pub(super) fn set_timer_time(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, time: Ptr) -> i32 {
    match (time.addr(), st.timer_time_us(id)) {
        (0, Some(_)) => SCE_KERNEL_ERROR_ILLEGAL_ADDR as i32,
        (addr, Some(_)) => {
            let us = u64::from(ctx.read_u32(addr)) | (u64::from(ctx.read_u32(addr + 4)) << 32);
            match st.timer_set_time_us(id, us) {
                Some(before) => {
                    st.pump_timer_events();
                    ctx.write_u32(addr, before as u32);
                    ctx.write_u32(addr + 4, (before >> 32) as u32);
                    0
                }
                None => timer_not_found(st, id, "sceKernelSetTimerTime"),
            }
        }
        (_, None) => timer_not_found(st, id, "sceKernelSetTimerTime"),
    }
}

/// int sceKernelGetTimerBase(SceUID timerId, SceKernelSysClock *baseTime)
///
/// The reference process time a running timer is measured from; 0 while stopped,
/// even with a banked count. The output pointer must be non-NULL, as the
/// published header states; a null one is refused with the address error, as
/// in [`get_timer_time`], and an unknown uid keeps its own error.
#[hostcall]
pub(super) fn get_timer_base(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, out: Ptr) -> i32 {
    match (out.addr(), st.timer_info(id)) {
        (0, Some(_)) => SCE_KERNEL_ERROR_ILLEGAL_ADDR as i32,
        (addr, Some((_, _, active, base, ..))) => {
            let base = if active { base } else { 0 };
            ctx.write_u32(addr, base as u32);
            ctx.write_u32(addr + 4, (base >> 32) as u32);
            0
        }
        (_, None) => timer_not_found(st, id, "sceKernelGetTimerBase"),
    }
}

/// int sceKernelCancelTimer(SceUID timerId, SceUInt32 *numWaitThreads)
///
/// Disarms a timer event and cancels waits on the timer, releasing waiters with
/// WAIT_CANCEL, an `EVENT_ERROR` result pattern and zeroed user data; the
/// timer keeps counting. The count pointer is optional. An
/// unknown uid is refused and writes nothing.
#[hostcall]
pub(super) fn cancel_timer(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, out: Ptr) -> i32 {
    st.pump_timer_events();
    match st.timer_cancel(id) {
        Some(waiters) => {
            if out.addr() != 0 {
                ctx.write_u32(out.addr(), waiters as u32);
            }
            0
        }
        None => timer_not_found(st, id, "sceKernelCancelTimer"),
    }
}

/// SceUInt64 sceKernelGetTimerTimeWide(SceUID timerId)
///
/// The same count as `sceKernelGetTimerTime`, RETURNED in r0:r1 (a 64-bit return, which
/// `#[hostcall]` cannot express, so it is marshalled by hand like
/// `sceRtcGetAccumulativeTime`). The unknown-uid case has no error channel - the return IS
/// the value - so it is reported and reads as zero, which is what a stopped timer reads.
pub(super) fn get_timer_time_wide(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let us = match st.timer_time_us(id) {
        Some(us) => us,
        None => {
            timer_not_found(st, id, "sceKernelGetTimerTimeWide");
            0
        }
    };
    ctx.regs[0] = us as u32;
    ctx.regs[1] = (us >> 32) as u32;
    note_timer_step(st, id, us);
}

/// SceUInt64 sceKernelGetTimerBaseWide(SceUID timerId)
///
/// The same reference process time as `sceKernelGetTimerBase`, RETURNED in r0:r1;
/// 0 while stopped, even with a banked count. The unknown-uid case has no error
/// channel - the return IS the value - so it is reported and reads as zero.
pub(super) fn get_timer_base_wide(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let base = match st.timer_info(id) {
        Some((_, _, true, base, ..)) => base,
        Some(_) => 0,
        None => {
            timer_not_found(st, id, "sceKernelGetTimerBaseWide");
            0
        }
    };
    ctx.regs[0] = base as u32;
    ctx.regs[1] = (base >> 32) as u32;
}

/// int sceKernelSetTimerTimeWide(SceUID timerId, SceUInt64 time)
///
/// The same count set as `sceKernelSetTimerTime`, taken from the aligned register
/// pair r2:r3 with no previous count written back. A running timer keeps counting
/// from the new count; a stopped one just banks it. An unknown uid is refused.
pub(super) fn set_timer_time_wide(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let us = u64::from(ctx.arg(2)) | (u64::from(ctx.arg(3)) << 32);
    ctx.regs[0] = match st.timer_set_time_us(id, us) {
        Some(_) => {
            st.pump_timer_events();
            0
        }
        None => timer_not_found(st, id, "sceKernelSetTimerTimeWide") as u32,
    };
}

/// A THREAD WHOSE TIMER STEPS FAR BETWEEN TWO OF ITS OWN READS, said once per (thread,
/// timer). A title's front end that polls a kernel timer every tick and treats a long step as
/// "the app was suspended" stops updating - a stall with every thread idle and nothing
/// blocked. MEASURED (10-06, a football title on the phone): the front end skips its state
/// update when more than 250 ms of timer time has passed since a stamp; whether the engine's
/// clock ever hands a polling thread a step that size is what this line answers.
fn note_timer_step(st: &VitaState, id: i32, us: u64) {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static LAST: Mutex<Option<HashMap<(i32, i32), u64>>> = Mutex::new(None);
    static SAID: Mutex<Vec<(i32, i32)>> = Mutex::new(Vec::new());
    let key = (st.current_thread(), id);
    let prev = {
        let Ok(mut g) = LAST.lock() else { return };
        g.get_or_insert_with(HashMap::new).insert(key, us)
    };
    let Some(prev) = prev else { return };
    let step = us.saturating_sub(prev);
    if step < 200_000 {
        return;
    }
    let Ok(mut said) = SAID.lock() else { return };
    if said.contains(&key) || said.len() >= 64 {
        return;
    }
    said.push(key);
    tracing::warn!(
        target: "vitars::warning",
        thread = format_args!("{:#x}", key.0).to_string(),
        timer = format_args!("{id:#x}").to_string(),
        frame = st.cur_frame(),
        step_ms = step / 1000,
        "a thread's kernel timer stepped this far between two of its own reads"
    );
}

/// int sceKernelDeleteTimer(SceUID timerId)
#[hostcall]
pub(super) fn delete_timer(_ctx: &mut GuestCtx, st: &mut VitaState, id: i32) -> i32 {
    st.pump_timer_events();
    if st.timer_delete(id) {
        0
    } else {
        timer_not_found(st, id, "sceKernelDeleteTimer")
    }
}

// Timer info layout
const TIMER_INFO_SIZE: u32 = 0x60;

/// int sceKernelGetTimerInfo(SceUID timerId, SceKernelTimerInfo *info)
///
/// The caller's `size` bounds the copy, as the header states.
#[hostcall]
pub(super) fn get_timer_info(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, info: Ptr) -> i32 {
    st.pump_timer_events();
    match st.timer_info(id) {
        Some((name, attr, active, base, current, schedule, interval, pulse, repeat))
            if info.addr() != 0 =>
        {
            let addr = info.addr();
            let declared = ctx.read_u32(addr);
            let mut bytes = [0u8; TIMER_INFO_SIZE as usize];
            bytes[0..4].copy_from_slice(&declared.to_le_bytes());
            bytes[4..8].copy_from_slice(&id.to_le_bytes());
            let name = name.as_bytes();
            let n = name.len().min(31);
            bytes[8..8 + n].copy_from_slice(&name[..n]);
            bytes[40..44].copy_from_slice(&attr.to_le_bytes());
            bytes[44..48].copy_from_slice(&(active as u32).to_le_bytes());
            bytes[48..56].copy_from_slice(&base.to_le_bytes());
            bytes[56..64].copy_from_slice(&current.to_le_bytes());
            bytes[64..72].copy_from_slice(&schedule.to_le_bytes());
            bytes[72..80].copy_from_slice(&interval.to_le_bytes());
            bytes[80..84].copy_from_slice(&(pulse as u32).to_le_bytes());
            bytes[84..88].copy_from_slice(&(repeat as u32).to_le_bytes());
            bytes[88..92].copy_from_slice(&st.timer_waiter_count(id).to_le_bytes());
            let size = declared.min(TIMER_INFO_SIZE) as usize;
            ctx.write_bytes(addr, &bytes[..size]);
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID as i32,
    }
}

const SCE_KERNEL_ERROR_ILLEGAL_ADDR: u32 = 0x8002_0006;
const SCE_KERNEL_ERROR_ILLEGAL_TYPE: u32 = 0x8002_000C;

/// int sceKernelSetTimerEvent(SceUID timerId, SceKernelTimerType type,
///     const SceKernelSysClock *interval, SceBool repeat)
///
/// Arms the event `interval` counts from the current count, replacing any armed
/// one. A zero interval fires at once while running.
#[hostcall]
pub(super) fn set_timer_event(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    kind: u32,
    interval: Ptr,
    repeat: u32,
) -> i32 {
    st.pump_timer_events();
    match (st.timer_exists(id), interval.addr(), kind) {
        (false, _, _) => timer_not_found(st, id, "sceKernelSetTimerEvent"),
        (true, 0, _) => SCE_KERNEL_ERROR_ILLEGAL_ADDR as i32,
        (true, _, k) if k > 1 => SCE_KERNEL_ERROR_ILLEGAL_TYPE as i32,
        (true, addr, k) => {
            let us = u64::from(ctx.read_u32(addr)) | (u64::from(ctx.read_u32(addr + 4)) << 32);
            st.timer_set_event(id, k == 1, us, repeat != 0);
            st.pump_timer_events();
            0
        }
    }
}

/// int sceKernelGetTimerEventRemainingTime(SceUID timerId,
///     SceKernelSysClock *remainingTime)
///
/// Counts before the armed event fires; zero when none is armed.
#[hostcall]
pub(super) fn get_timer_event_remaining_time(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    out: Ptr,
) -> i32 {
    st.pump_timer_events();
    match (out.addr(), st.timer_event_remaining(id)) {
        (0, Some(_)) => SCE_KERNEL_ERROR_ILLEGAL_ADDR as i32,
        (addr, Some(remaining)) => {
            let remaining = remaining.unwrap_or(0);
            ctx.write_u32(addr, remaining as u32);
            ctx.write_u32(addr + 4, (remaining >> 32) as u32);
            0
        }
        (_, None) => timer_not_found(st, id, "sceKernelGetTimerEventRemainingTime"),
    }
}

/// The one report for a timer call naming a uid that does not exist. It is a WARNING:
/// either the title opened a timer we failed to create, or it is using a uid from a
/// family we have not implemented, and both are ours to fix.
fn timer_not_found(st: &VitaState, id: i32, what: &str) -> i32 {
    tracing::warn!(
        target: "vitars::warning",
        id = format_args!("{id:#x}").to_string(), thread = st.current_thread(),
        "{what}: no timer with this uid"
    );
    SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID as i32
}

// time

/// SceUInt64 sceKernelGetSystemTimeWide(void)
/// A 64-bit return goes in r0 (low) and r1 (high), so this is hand-written rather
/// than `#[hostcall]` (whose value returns are 32-bit). Time is the virtual
/// monotonic clock, so it never goes backward.
pub(super) fn get_system_time_wide(ctx: &mut GuestCtx, st: &mut VitaState) {
    let t = st.now_us();
    ctx.regs[0] = t as u32;
    ctx.regs[1] = (t >> 32) as u32;
}

#[cfg(test)]
#[path = "sync_tests.rs"]
mod tests;
