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

// --- mutex ---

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
        target: "vitaslop::sema",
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
    if count < 1 {
        ctx.ret(SCE_KERNEL_ERROR_ILLEGAL_COUNT);
        return SvcOutcome::Continue;
    }
    if !st.is_preemptive() {
        ctx.ret(0);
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
    // `vitaslop::sema` target alongside the semaphores and event flags, which carried every
    // other blocking primitive EXCEPT the mutexes - so a run asking what serialises two threads
    // saw everything but the answer.
    let lr = format_args!("{:#010x}", ctx.regs[14]).to_string();
    if st.mutex_lock_overflows(ctx, id, count) {
        ctx.ret(SCE_KERNEL_ERROR_MUTEX_LOCK_OVF);
        return SvcOutcome::Continue;
    }
    if (try_lock || timeout_us == Some(0)) && st.mutex_contended(ctx, id) {
        tracing::trace!(
            target: "vitaslop::sema",
            id, thread = st.current_thread(), lr, "mutex TRYLOCK refused"
        );
        ctx.ret(ERR_MUTEX_FAILED_TO_OWN);
        return SvcOutcome::Continue;
    }
    // The return value on success is 0, whether acquired now or after a wake.
    ctx.ret(0);
    if st.mutex_lock_timed(ctx, id, count, timeout_us.filter(|&us| us != 0)) {
        tracing::trace!(
            target: "vitaslop::sema",
            id, thread = st.current_thread(), lr, try_lock, "mutex lock acquired"
        );
        SvcOutcome::Continue
    } else {
        tracing::trace!(
            target: "vitaslop::sema",
            id, thread = st.current_thread(), lr, "mutex lock BLOCK"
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
    } else if count < 1 {
        SCE_KERNEL_ERROR_ILLEGAL_COUNT as i32
    } else if st.is_preemptive() {
        tracing::trace!(target: "vitaslop::sema", id, thread = st.current_thread(), "mutex unlock");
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

// --- semaphore ---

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
    tracing::trace!(target: "vitaslop::sema", id, init, max, name, thread = st.current_thread(), "create");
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
    st.sema_by_name(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32)
}

/// SceUID sceKernelOpenMutex(const char *name)
#[hostcall]
pub(super) fn open_mutex(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.mutex_by_name(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32)
}

/// SceUID sceKernelOpenCond(const char *name)
#[hostcall]
pub(super) fn open_cond(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.cond_by_name(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_COND_ID as i32)
}

/// SceUID sceKernelOpenRWLock(const char *name)
#[hostcall]
pub(super) fn open_rwlock(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.rwlock_by_name(&name)
        .unwrap_or(SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32)
}

/// SceUID sceKernelOpenEventFlag(const char *name)
#[hostcall]
pub(super) fn open_event_flag(ctx: &mut GuestCtx, st: &mut VitaState, name: Ptr) -> i32 {
    let name = read_open_name(ctx, name);
    st.event_flag_by_name(&name)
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

/// int sceKernelWaitSema(SceUID semaid, int signal, unsigned int *timeout)
///
/// Single-thread model: take `signal` from the count (floored, never blocks).
/// Preemptive: take it if available, else park the caller until a signal delivers
/// it ([`SvcOutcome::Block`]) or the timeout passes. A satisfied wait (now or by a
/// later signal) returns 0; a `*timeout`-armed wait that expires first returns
/// `SCE_KERNEL_ERROR_WAIT_TIMEOUT`, delivered at wake through the resume-code channel
/// (the return value is set to 0 before parking, since a woken thread resumes with
/// the registers it parked with).
/// int sceKernelPollSema(SceUID semaid, int signal): take `signal` from the count if it is
/// there, never waiting - SEMA_ZERO when it is not, ILLEGAL_COUNT for a signal below 1, and
/// UNKNOWN_SEMA_ID for an id that names no semaphore.
#[hostcall]
pub(super) fn poll_sema(st: &mut VitaState, id: i32, signal: i32) -> i32 {
    const SCE_KERNEL_ERROR_SEMA_ZERO: u32 = 0x8002_8102;
    if !st.sema_exists(id) {
        SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32
    } else if signal < 1 {
        SCE_KERNEL_ERROR_ILLEGAL_COUNT as i32
    } else if st.sema_try_acquire(id, signal) {
        0
    } else {
        SCE_KERNEL_ERROR_SEMA_ZERO as i32
    }
}

pub(super) fn wait_sema(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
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
    if st.is_preemptive() && !st.sema_exists(id) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
        return SvcOutcome::Continue;
    }
    ctx.ret(0);
    if !st.is_preemptive() {
        st.sema_wait(id, signal);
        return SvcOutcome::Continue;
    }
    if st.sema_try_acquire(id, signal) {
        tracing::trace!(target: "vitaslop::sema", id, n = signal, thread = st.current_thread(), "wait acquired");
        SvcOutcome::Continue
    } else if timeout_us == Some(0) {
        // A POLL the count could not satisfy. The deadline is "now", so this must answer
        // exactly what a deadline that expires answers (`VitaState::advance_time_to`).
        report_zero_timeout_poll("sema", id, st.current_thread());
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        SvcOutcome::Continue
    } else {
        tracing::trace!(
            target: "vitaslop::sema",
            id, n = signal, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]),
            "wait BLOCK"
        );
        if sema_trail_watched(id) {
            tracing::warn!(
                target: "vitaslop::warning",
                id = format_args!("{id:#x}").to_string(), thread = st.current_thread(),
                lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
                trail = %super::guest_return_trail(ctx, 192),
                "SEMA TRAIL: a thread PARKED on a watched semaphore; the trail is the plausible saved return addresses on its stack, innermost first"
            );
        }
        st.sema_block(id, signal, timeout_us.unwrap_or(0));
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
/// finding it exists to make [[vitaslop-a-diagnostic-can-bury-the-findings]].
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
        target: "vitaslop::warning",
        primitive,
        id = format_args!("{id:#x}").to_string(),
        thread,
        "a guest POLLED this primitive - *timeout == 0, which means DO NOT WAIT - and the \
         condition was not available, so it is answered with WAIT_TIMEOUT and NOT parked. \
         This engine used to read a pointer-to-zero the same way as a NULL pointer and park \
         such a caller forever; this line names the population that fix reaches."
    );
}

/// TEMPORARY DIAGNOSTIC. `VITASLOP_SEMA_TRAIL=<uid>[,<uid>...]` (hex with `0x`, else
/// decimal): when a thread PARKS on one of these semaphores, print the plausible saved
/// return addresses on its stack. A `sceKernelWaitSema` names only the thin EA wrapper in
/// `lr`; the subsystem that decided to wait is several frames up, and a park that never
/// ends has no other witness - the thread makes no further host calls, so a call-site
/// tally sees it as an absence.
fn sema_trail_watched(id: i32) -> bool {
    static WATCH: std::sync::OnceLock<Vec<i32>> = std::sync::OnceLock::new();
    let watch = WATCH.get_or_init(|| {
        std::env::var("VITASLOP_SEMA_TRAIL")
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
/// look [[vitaslop-a-warning-means-we-owe-a-fix]]. It is also the one line that names the uid,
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
        target: "vitaslop::warning",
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
    tracing::trace!(target: "vitaslop::sema", id, n = signal, thread = st.current_thread(), "signal");
    match st.sema_signal_overflows(id, signal) {
        None => {
            // A signal naming no live semaphore. The kernel refuses it, and this used to answer
            // 0 - "delivered" - which is a lie a title can build on. Reported once per uid
            // because the answer CHANGED, and a title whose picture moves when it starts
            // hearing the truth is a title we owe a look.
            if sema_ovf_first_time(id) {
                tracing::warn!(
                    target: "vitaslop::warning",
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
                    target: "vitaslop::warning",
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
/// thread waiting on it with `SCE_KERNEL_ERROR_WAIT_CANCEL`. The release is done by
/// signalling the waiters' worth of count first (the same wake path `sceKernelSignalSema`
/// takes), then setting the count; a waiter that wakes this way returns 0 rather than the
/// cancel error, which is the one deviation and is REPORTED when it happens. An id
/// that names no semaphore is refused with the family's unknown-id error and
/// writes nothing.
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
            if waiters > 0 {
                tracing::warn!(
                    target: "vitaslop::warning",
                    id = format_args!("{id:#x}").to_string(), waiters,
                    "sceKernelCancelSema released waiters by SIGNALLING them - they return 0, not SCE_KERNEL_ERROR_WAIT_CANCEL"
                );
            }
            if !out.is_null() {
                ctx.write_u32(out.addr(), waiters as u32);
            }
            0
        }
        None => SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32,
    }
}

// --- condition variable ---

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
pub(super) fn wait_cond(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let timeout_ptr = ctx.arg(1);
    // Null is "wait forever"; a pointer to 0 is "do not wait" - see
    // [`report_zero_timeout_poll`] for why collapsing the two was a permanent park.
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    // A wait on a condition variable that does not exist parks the caller with NO WAITER
    // RECORDED - `cond_wait` returns early and this function blocks anyway - so nothing can
    // ever wake it and nothing can even see it waiting. See
    // [[vitaslop-a-wait-on-a-uid-that-names-nothing-must-be-an-error]].
    if st.is_preemptive() && !st.cond_exists(id) {
        report_wait_on_unknown_cond(id);
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        return SvcOutcome::Continue;
    }
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    if timeout_us == Some(0) {
        // A POLL. A timed-out cond wait re-acquires its mutex before returning, so a wait
        // that never RELEASED it is already in the right state: answer WAIT_TIMEOUT without
        // calling `cond_wait`, which is the call that would have dropped the mutex.
        report_zero_timeout_poll("cond", id, st.current_thread());
        ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        return SvcOutcome::Continue;
    }
    tracing::trace!(target: "vitaslop::sema", cond = id, timeout_us, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "cond WAIT");
    st.cond_wait(ctx, id, timeout_us.unwrap_or(0));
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
        target: "vitaslop::warning",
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
    tracing::trace!(target: "vitaslop::sema", cond = id, all, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "cond SIGNAL");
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
    tracing::trace!(target: "vitaslop::sema", cond = id, target, thread = st.current_thread(), lr = format_args!("{:#010x}", ctx.regs[14]), "cond SIGNAL TO");
    if !st.cond_exists(id) {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        return;
    }
    if st.is_preemptive() {
        st.cond_signal_to(ctx, id, target);
    }
    ctx.ret(0);
}

// --- event flag ---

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
        target: "vitaslop::sema",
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
        target: "vitaslop::sema",
        id, bits, thread = st.current_thread(),
        lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
        "evf set"
    );
    if !st.evf_exists(id) || st.timer_exists(id) {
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
    let info_rec = if st.timer_exists(uid) {
        None
    } else {
        st.event_flag_info(uid)
    };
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
    if !st.evf_exists(id) || st.timer_exists(id) {
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32
    } else {
        st.event_clear(id, bits);
        0
    }
}

/// int sceKernelCancelEventFlag(SceUID evid, unsigned int setPattern,
///     int *numWaitThreads)
///
/// Releases every thread waiting on the flag with `SCE_KERNEL_ERROR_WAIT_CANCEL`
/// and sets the pattern to `setPattern`. `numWaitThreads` may be NULL; when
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
/// the call with the registers it parked with), so a timed-out wait also reads
/// as success with the then-current pattern in `outBits`; a caller distinguishes
/// by re-checking its condition, which is exactly what the wait-in-a-loop shape
/// that uses timeouts does.
pub(super) fn wait_event_flag(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let id = ctx.arg(0) as i32;
    let bits = ctx.arg(1);
    let mode = ctx.arg(2);
    let out = ctx.arg(3);
    let timeout_ptr = ctx.arg(4);
    // A wait on an event flag that does not exist is not a wait - see
    // [`SCE_KERNEL_ERROR_UNKNOWN_EVF_ID`], which is where the measurement is.
    if st.timer_exists(id) || (st.is_preemptive() && !st.evf_exists(id)) {
        report_wait_on_unknown_evf(id, bits, mode);
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return SvcOutcome::Continue;
    }
    ctx.ret(0);
    if !st.is_preemptive() {
        let pattern = st.event_pattern(id);
        if out != 0 {
            ctx.write_u32(out, pattern);
        }
        return SvcOutcome::Continue;
    }
    match st.evf_try_wait(id, bits, mode) {
        Some(at_match) => {
            tracing::trace!(target: "vitaslop::sema", id, bits, mode, thread = st.current_thread(), "evf wait satisfied");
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
                ctx.ret(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                return SvcOutcome::Continue;
            }
            tracing::trace!(
                target: "vitaslop::sema",
                id, bits, mode, timeout_us, thread = st.current_thread(),
                lr = format_args!("{:#010x}", ctx.regs[14]).to_string(),
                "evf wait BLOCK"
            );
            st.evf_block(id, bits, mode, out, timeout_us.unwrap_or(0));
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
/// expiry, unchanged when satisfied immediately).
pub(super) fn wait_event(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let uid = ctx.arg(0) as i32;
    let bits = ctx.arg(1);
    let (out, user_data, timeout_ptr) = (ctx.arg(2), ctx.arg(3), ctx.arg(4));
    st.pump_timer_events();
    let Some(mode) = st
        .simple_event_mode(uid)
        .or_else(|| st.timer_event_mode(uid))
    else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        return SvcOutcome::Continue;
    };
    ctx.ret(0);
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
            ctx.write_u32(out, st.event_pattern(uid));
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
/// satisfy. On a failed poll neither out-parameter is written, as with
/// `sceKernelPollEventFlag`.
pub(super) fn poll_event(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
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
        None => ctx.ret(SCE_KERNEL_ERROR_EVF_COND),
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
/// >>> THIS IS THE DIFFERENCE BETWEEN AN ERROR AND A PERMANENT STALL, AND IT WAS MEASURED.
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
/// pattern AT MATCH (before the mode's clear), which is what the waiting path delivers too.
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
    if !st.evf_exists(id) || st.timer_exists(id) {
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
                target: "vitaslop::sema",
                id, bits, mode, thread = st.current_thread(),
                "evf poll satisfied"
            );
            if out != 0 {
                ctx.write_u32(out, at_match);
            }
            0
        }
        None => {
            // The out-parameter is deliberately NOT written on a failed poll: there is no
            // matched pattern to report, and writing the current one would hand a caller
            // that ignores the return code a pattern that never satisfied its condition.
            tracing::trace!(
                target: "vitaslop::sema",
                id, bits, mode, thread = st.current_thread(),
                "evf poll NOT satisfied"
            );
            SCE_KERNEL_ERROR_EVF_COND as i32
        }
    }
}

// --- reader/writer lock ---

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
    tracing::trace!(target: "vitaslop::sema", id, attr = format_args!("{attr:#x}"), name, "rwlock create");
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
        target: "vitaslop::sema",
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

// --- delete / close ---

/// int sceKernelDeleteMutex(SceUID id): destroy the mutex, releasing parked lockers
/// with WAIT_DELETE; an unknown id reports itself instead of succeeding.
pub(super) fn delete_mutex(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let deleted = st.delete_mutex(ctx, id);
    ctx.ret(if deleted {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID
    });
}

/// int sceKernelDeleteSema(SceUID id): destroy the semaphore, releasing parked
/// waiters with WAIT_DELETE; an unknown id reports itself.
#[hostcall]
pub(super) fn delete_sema(st: &mut VitaState, id: i32) -> i32 {
    if st.delete_sema(id) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID as i32
    }
}

/// int sceKernelDeleteCond(SceUID id): destroy the condition variable, releasing
/// parked waiters with WAIT_DELETE_COND (mutex re-acquired); unknown id reports itself.
pub(super) fn delete_cond(ctx: &mut GuestCtx, st: &mut VitaState) {
    let id = ctx.arg(0) as i32;
    let deleted = st.delete_cond(ctx, id);
    ctx.ret(if deleted {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_COND_ID
    });
}

/// int sceKernelDeleteEventFlag(SceUID id): destroy the flag, releasing parked
/// waiters with WAIT_DELETE; an unknown id reports itself.
#[hostcall]
pub(super) fn delete_event_flag(st: &mut VitaState, id: i32) -> i32 {
    if st.delete_event_flag(id) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID as i32
    }
}

/// Close releases this thread's REFERENCE to an object, as opposed to Delete's
/// destruction of it. References are not counted here, so closing a live object drops
/// nothing and it stays live - a title that only ever closes must not lose the object
/// under its other threads. An id naming no object of the family is refused with the
/// family's unknown-id error, as delete and info already refuse it.
fn close_known(exists: bool, unknown: u32) -> i32 {
    if exists { 0 } else { unknown as i32 }
}

/// int sceKernelCloseMutex(SceUID mutexid)
#[hostcall]
pub(super) fn close_mutex(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.mutex_exists(id), SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID)
}

/// int sceKernelCloseSema(SceUID semaid)
#[hostcall]
pub(super) fn close_sema(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.sema_exists(id), SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID)
}

/// int sceKernelCloseEventFlag(SceUID evfId)
#[hostcall]
pub(super) fn close_event_flag(st: &mut VitaState, id: i32) -> i32 {
    // A simple event shares event-flag storage but is its own family.
    close_known(
        st.evf_exists(id) && st.simple_event_mode(id).is_none() && !st.timer_exists(id),
        SCE_KERNEL_ERROR_UNKNOWN_EVF_ID,
    )
}

/// int sceKernelCloseCond(SceUID condId)
#[hostcall]
pub(super) fn close_cond(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.cond_exists(id), SCE_KERNEL_ERROR_UNKNOWN_COND_ID)
}

/// int sceKernelCloseRWLock(SceUID rwlock_id)
#[hostcall]
pub(super) fn close_rwlock(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.rwlock_info(id).is_some(), SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID)
}

/// int sceKernelCloseTimer(SceUID timerId)
#[hostcall]
pub(super) fn close_timer(st: &mut VitaState, id: i32) -> i32 {
    close_known(st.timer_time_us(id).is_some(), SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID)
}

/// Timer errors, from `psp2/kernel/error.h`:
///   `SCE_KERNEL_ERROR_TIMER_COUNTING` - start on a timer already counting
///   `SCE_KERNEL_ERROR_TIMER_STOPPED`  - stop on a timer that is not counting
///   `SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID` - a uid that is not a timer
const SCE_KERNEL_ERROR_TIMER_COUNTING: u32 = 0x8002_7303;
const SCE_KERNEL_ERROR_TIMER_STOPPED: u32 = 0x8002_7304;
const SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID: u32 = 0x8002_8241;

// --- virtual timers ---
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
        target: "vitaslop::sema",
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
    match st.timer_by_name(&name) {
        Some(id) => id,
        None => {
            tracing::warn!(
                target: "vitaslop::warning",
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
/// WAIT_CANCEL; the timer keeps counting. The count pointer is optional. An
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

/// >>> A THREAD WHOSE TIMER STEPS FAR BETWEEN TWO OF ITS OWN READS, said once per (thread,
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
        target: "vitaslop::warning",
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
        target: "vitaslop::warning",
        id = format_args!("{id:#x}").to_string(), thread = st.current_thread(),
        "{what}: no timer with this uid"
    );
    SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID as i32
}

// --- time ---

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
mod zero_timeout_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SP};

    /// A preemptive state and a guest image, with the registers a call arrives with.
    fn with<R>(f: impl FnOnce(&mut GuestCtx, &mut VitaState) -> R) -> R {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, &mut st)
    }

    /// Guest address of the `SceUInt32` a polling caller points `pTimeout` at.
    const TIMEOUT_PTR: u32 = 0x900;
    /// Guest address of `sceKernelWaitEventFlag`'s `outBits`.
    const OUT_PTR: u32 = 0x910;
    /// A stack pointer for the one call whose `pTimeout` is a STACK argument.
    const SP_ADDR: u32 = 0xA00;

    #[test]
    fn a_mutex_count_below_one_is_refused_without_taking_it() {
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            for count in [0u32, (-1i32) as u32] {
                ctx.regs[0] = id as u32;
                ctx.regs[1] = count;
                ctx.regs[2] = 0;
                assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            }
            assert_eq!(
                st.mutex_info(ctx, id).expect("a live mutex").3,
                0,
                "a refused count takes no level"
            );
            // An unknown id still reports itself first.
            ctx.regs[0] = (id + 0x1000) as u32;
            ctx.regs[1] = 0;
            assert!(matches!(lock_mutex(ctx, st, false), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        });
        // A fresh context per call, as dispatch builds one: the hostcall
        // marshalling cursor is per-call state.
        for count in [0u32, (-1i32) as u32] {
            with(|ctx, st| {
                let id = st.create_mutex(ctx, "m", 0, 0);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = count;
                unlock_mutex(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            });
        }
    }

    #[test]
    fn a_mutex_init_count_the_kernel_refuses_creates_nothing() {
        for (attr, init) in [(0u32, -1i32), (0, 2)] {
            with(|ctx, st| {
                ctx.regs[0] = 0; // no name
                ctx.regs[1] = attr;
                ctx.regs[2] = init as u32;
                ctx.regs[3] = 0;
                create_mutex(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            });
        }
        // The same depth with the recursive attribute is a held mutex.
        with(|ctx, st| {
            st.set_current(1);
            ctx.regs[0] = 0;
            ctx.regs[1] = SCE_KERNEL_MUTEX_ATTR_RECURSIVE;
            ctx.regs[2] = 2;
            ctx.regs[3] = 0;
            create_mutex(ctx, st);
            let id = ctx.regs[0] as i32;
            assert!(id > 0, "created, got {id:#x}");
            assert_eq!(
                st.mutex_info(ctx, id).map(|info| (info.2, info.3, info.4)),
                Some((2, 2, 1))
            );
        });
        // Single-thread model: ownership is not tracked, so the depth is
        // recorded but not seeded - it must not freeze in the info report.
        with(|ctx, st| {
            st.set_preemptive(false);
            ctx.regs[0] = 0;
            ctx.regs[1] = 0;
            ctx.regs[2] = 1;
            ctx.regs[3] = 0;
            create_mutex(ctx, st);
            let id = ctx.regs[0] as i32;
            assert!(id > 0, "created, got {id:#x}");
            assert_eq!(
                st.mutex_info(ctx, id).map(|info| (info.2, info.3, info.4)),
                Some((1, 0, 0))
            );
        });
    }

    /// >>> THE WHOLE POINT. A POINTER TO ZERO IS NOT A NULL POINTER.
    ///
    /// Null `pTimeout` means "park until signalled"; a pointer to the value 0 means "do not
    /// wait at all". This engine read a zero as infinite and parked every polling caller
    /// forever - MEASURED as a retail sports title's `LoopSimulation` polling an asset
    /// manager's semaphore through `EA::Thread::Semaphore::Wait(kTimeoutImmediate)` and never
    /// coming back.
    ///
    /// Asserted on the OUTCOME and the return value, not on a log line: a diagnostic can be
    /// right while the behaviour is wrong, and it is the `SvcOutcome::Block` that is the park.
    #[test]
    fn a_semaphore_poll_times_out_and_does_not_park() {
        with(|ctx, st| {
            let id = st.create_sema("poll", 0, 0, 1);
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = TIMEOUT_PTR;
            let out = wait_sema(ctx, st);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT,
                "and must say why"
            );

            // The count being available is still a plain success through the same path.
            st.sema_signal(id, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = TIMEOUT_PTR;
            assert!(matches!(wait_sema(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0, "an available count is taken, not refused");
        });
    }

    /// The NEGATIVE CONTROL for all four, and the reason the fix is an `Option` rather than a
    /// second comparison against 0: a null `pTimeout` must still park forever. Without this
    /// the fix could pass its own tests by never blocking at all.
    #[test]
    fn a_null_timeout_still_parks_forever() {
        with(|ctx, st| {
            let id = st.create_sema("wait", 0, 0, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0; // NULL - wait forever
            assert!(
                matches!(wait_sema(ctx, st), SvcOutcome::Block),
                "null still parks"
            );
        });
    }

    /// Signalling a cond that does not exist is refused, in every variant -
    /// never-created and deleted alike - while a live cond signals fine.
    #[test]
    fn signalling_an_unknown_cond_is_refused() {
        with(|ctx, st| {
            // The refusal is not gated on the preemptive model.
            st.set_preemptive(false);
            ctx.regs[0] = 0x1234;
            signal_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
            st.set_preemptive(true);
            for all in [false, true] {
                ctx.regs[0] = 0x1234;
                signal_cond(ctx, st, all);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
            }
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 2;
            signal_cond_to(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);

            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            signal_cond(ctx, st, false);
            assert_eq!(ctx.regs[0], 0, "a live cond signals fine");
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            signal_cond_to(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live cond signals to a non-waiter fine");

            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = id as u32;
            signal_cond(ctx, st, true);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID,
                "a deleted cond is unknown again"
            );
        });
    }

    /// Setting or clearing an event flag that does not exist is refused, as
    /// info and delete already do; the wait keeps its degenerate-model
    /// answer. One hostcall per `with`:
    /// the argument cursor is per-call in production and does not reset here.
    #[test]
    fn setting_an_unknown_event_flag_is_refused() {
        with(|ctx, st| {
            st.set_preemptive(false);
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 1;
            set_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x1234;
            ctx.regs[1] = 0;
            clear_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            set_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live flag sets fine");
            assert_eq!(st.event_pattern(id), 1);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            clear_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live flag clears fine");
            assert_eq!(st.event_pattern(id), 0);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            assert!(st.delete_event_flag(id));
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            set_event_flag(ctx, st);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID,
                "a deleted flag is unknown again"
            );
        });
    }

    /// Polling an event flag that does not exist is refused in both models,
    /// not answered `EVF_COND` or degenerate success; a live flag keeps both
    /// of its answers. One hostcall per `with`.
    #[test]
    fn polling_an_unknown_event_flag_is_refused() {
        for preemptive in [true, false] {
            with(|ctx, st| {
                st.set_preemptive(preemptive);
                ctx.write_u32(OUT_PTR, 0xdead_beef);
                ctx.regs[0] = 0x1234;
                ctx.regs[1] = 1;
                ctx.regs[2] = 0;
                ctx.regs[3] = OUT_PTR;
                poll_event_flag(ctx, st);
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
                assert_eq!(ctx.read_u32(OUT_PTR), 0xdead_beef, "no pattern written");
            });
        }
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.write_u32(OUT_PTR, 0xdead_beef);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_EVF_COND,
                "a live unsatisfied flag still reports its condition"
            );
            assert_eq!(ctx.read_u32(OUT_PTR), 0xdead_beef, "no pattern written");
        });
        with(|ctx, st| {
            let id = st.create_event_flag(1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "a live satisfied flag polls fine");
            assert_eq!(ctx.read_u32(OUT_PTR), 1);
        });
        with(|ctx, st| {
            st.set_preemptive(false);
            let id = st.create_event_flag(1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0, "the degenerate live answer is unchanged");
            assert_eq!(ctx.read_u32(OUT_PTR), 1);
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            assert!(st.delete_event_flag(id));
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            poll_event_flag(ctx, st);
            assert_eq!(
                ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID,
                "a deleted flag is unknown again"
            );
        });
    }

    /// Cancelling an event flag releases its parked waiters with WAIT_CANCEL
    /// and sets the pattern; refusals write nothing.
    #[test]
    fn cancelling_an_event_flag_releases_waiters_and_sets_the_pattern() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        with(|ctx, st| {
            let id = st.create_event_flag(0b0001);
            st.set_current(2);
            st.evf_block(id, 0b0010, 0, OUT_PTR, 0);
            st.set_current(3);
            st.evf_block(id, 0b0100, 0, OUT_PTR, 0);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0b1000;
            ctx.regs[2] = OUT_PTR;
            assert!(matches!(
                super::super::dispatch(0, 0x2A12_D9B7, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 2, "both waiters reported");
            assert_eq!(st.take_wakes(), vec![2, 3]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.event_pattern(id), 0b1000, "the pattern is replaced");
        });
        // The count pointer is optional, and a flag with no waiters reports none.
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0b0110;
            ctx.regs[2] = 0;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.event_pattern(id), 0b0110);
        });
        // Unknown, wrong-family, simple-event and deleted ids are refused.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert_eq!(st.event_pattern(id), 0, "the simple event is untouched");
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            assert!(st.delete_event_flag(id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
    }

    /// Cancelling a semaphore sets its count; an id that names no semaphore is
    /// refused with the semaphore family's unknown-id error and writes nothing.
    #[test]
    fn cancelling_a_semaphore_refuses_ids_that_name_no_semaphore() {
        // A live semaphore still cancels and reports no waiters.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 2);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 0, "no waiters reported");
            assert_eq!(st.sema_info(id).expect("a live semaphore").3, 1);
        });
        // Unknown, wrong-family and deleted ids report the semaphore error.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let timer = st.create_timer("t", 0);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = timer as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert!(st.timer_time_us(timer).is_some(), "the timer is untouched");
        });
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 1);
            assert!(st.delete_sema(id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
    }

    /// The callback spellings of the rwlock locks take the same lock as the
    /// plain ones; ids naming no rwlock are refused with the family error.
    #[test]
    fn locking_an_rwlock_with_callbacks_takes_the_same_lock() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::dispatch(0, 0x2D4A_62B7, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.rwlock_info(id).expect("a live rwlock").2, 1);
        });
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::dispatch(0, 0xA477_7082, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 1), "the caller holds the write lock");
        });
        // Unknown, wrong-family and deleted ids report the rwlock error.
        for nid in [0x2D4A_62B7u32, 0xA477_7082] {
            with(|ctx, st| {
                ctx.regs[0] = 0x7777;
                ctx.regs[1] = 0;
                assert!(matches!(
                    super::super::dispatch(0, nid, ctx, st),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            });
            with(|ctx, st| {
                let timer = st.create_timer("t", 0);
                ctx.regs[0] = timer as u32;
                ctx.regs[1] = 0;
                assert!(matches!(
                    super::super::dispatch(0, nid, ctx, st),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
                assert!(st.timer_time_us(timer).is_some(), "the timer is untouched");
            });
            with(|ctx, st| {
                let id = st.create_rwlock("rw", 0);
                assert!(st.delete_rwlock(id));
                ctx.regs[0] = id as u32;
                ctx.regs[1] = 0;
                assert!(matches!(
                    super::super::dispatch(0, nid, ctx, st),
                    SvcOutcome::Continue
                ));
                assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            });
        }
    }

    /// The callback spelling of the cond wait is the same wait: a live cond
    /// polls with WAIT_TIMEOUT, unknown and deleted ids are refused.
    #[test]
    fn waiting_on_a_cond_with_callbacks_is_the_same_wait() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = TIMEOUT_PTR;
            assert!(matches!(
                super::super::dispatch(0, 0x4CE4_2CE2, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::dispatch(0, 0x4CE4_2CE2, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            assert!(matches!(
                super::super::dispatch(0, 0x4CE4_2CE2, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
    }

    /// Cancelling a mutex releases its parked lockers with WAIT_CANCEL and resets
    /// the lock to the caller's count; refusals write nothing and leave it untouched.
    #[test]
    fn cancelling_a_mutex_releases_waiters_and_resets_the_lock() {
        // First call through dispatch with the raw NID: unhandled before this batch.
        // A third party cancels a held, contended table mutex to a depth of one.
        with(|ctx, st| {
            st.set_mutex_table(0x2000);
            let id = st.create_mutex(ctx, "m", 0, 0);
            assert!(st.mutex_lock(ctx, id), "thread 1 holds it");
            st.set_current(2);
            assert!(!st.mutex_lock(ctx, id), "thread 2 parks on it");
            st.set_current(3);
            assert!(!st.mutex_lock(ctx, id), "thread 3 parks on it");
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            assert!(matches!(
                super::super::dispatch(0, 0x2144_890D, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 2, "both waiters reported");
            assert_eq!(st.take_wakes(), vec![2, 3]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_8007), "WAIT_CANCEL");
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007), "WAIT_CANCEL");
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4, info.5), (1, 9, 0), "caller owns it now");
            let entry = crate::vita::kmutex::entry_addr(0x2000, id);
            assert_eq!(
                ctx.read_u32(entry + crate::vita::kmutex::off::WAITERS),
                0,
                "the table waiter count is republished"
            );
        });
        // A count at or below zero leaves the mutex free, whoever held it.
        for new_count in [0, -1] {
            with(|ctx, st| {
                let id = st.create_mutex(ctx, "m", 0, 0);
                assert!(st.mutex_lock(ctx, id));
                st.set_current(2);
                assert!(!st.mutex_lock(ctx, id));
                st.set_current(9);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = new_count as u32;
                ctx.regs[2] = OUT_PTR;
                cancel_mutex(ctx, st);
                assert_eq!(ctx.regs[0], 0);
                assert_eq!(ctx.read_u32(OUT_PTR), 1);
                assert_eq!(st.take_resume_code(2), Some(0x8002_8007));
                let info = st.mutex_info(ctx, id).expect("a live mutex");
                assert_eq!((info.3, info.4, info.5), (0, 0, 0), "free, nobody waiting");
            });
        }
        // A recursive mutex resets to the deeper count; a non-recursive one refuses
        // that depth, writes nothing, and keeps its owner and waiter.
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", SCE_KERNEL_MUTEX_ATTR_RECURSIVE, 0);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = 0; // the count pointer is optional
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4), (2, 9));
        });
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            assert!(st.mutex_lock(ctx, id), "thread 1 holds it");
            st.set_current(2);
            assert!(!st.mutex_lock(ctx, id), "thread 2 parks on it");
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 2;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_ILLEGAL_COUNT);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert!(st.take_wakes().is_empty(), "the waiter stays parked");
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4, info.5), (1, 1, 1), "untouched");
        });
        // Unknown, wrong-family and deleted ids report the mutex family's error.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
            assert!(st.sema_exists(sema), "the semaphore is untouched");
        });
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            assert!(st.delete_mutex(ctx, id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 42, "refusal writes nothing");
        });
        // Single-thread model: ownership is not tracked, so a positive count is
        // accepted and reported with no waiters, but no depth is seeded.
        with(|ctx, st| {
            st.set_preemptive(false);
            let id = st.create_mutex(ctx, "m", 0, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            let info = st.mutex_info(ctx, id).expect("a live mutex");
            assert_eq!((info.3, info.4), (0, 0), "no frozen depth");
        });
        // A cond waiter queued re-acquiring keeps its own resume code, as at delete.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let cond = st.create_cond("", 0, mutex);
            st.set_current(2);
            assert!(st.mutex_lock(ctx, mutex));
            st.cond_wait(ctx, cond, 0);
            st.set_current(1);
            assert!(st.mutex_lock(ctx, mutex), "thread 1 takes the released mutex");
            assert!(st.delete_cond(ctx, cond));
            st.set_current(9);
            ctx.regs[0] = mutex as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            cancel_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_81A4));
            assert_eq!(st.take_resume_code(2), None, "no stale second code");
        });
    }

    /// Cancelling a reader/writer lock releases its parked lockers with
    /// WAIT_CANCEL, split by mode, and resets the lock; a failed cancel zeroes
    /// both counts and leaves the lock untouched.
    #[test]
    fn cancelling_an_rwlock_releases_waiters_and_resets_the_lock() {
        use crate::host_calls::RwLockResult as R;
        // First call through dispatch with the raw NID: unhandled before this batch.
        // A third party cancels a read-held lock with writers and a reader parked.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            assert_eq!(st.rwlock_try(id, false), R::Done, "thread 1 reads");
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(3);
            assert_eq!(st.rwlock_try(id, false), R::Busy, "a writer is queued");
            st.rwlock_block(id, false, None);
            st.set_current(4);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.write_u32(OUT_PTR + 4, 43);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 0;
            assert!(matches!(
                super::super::dispatch(0, 0x190C_A94B, ctx, st),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1, "one reader released");
            assert_eq!(ctx.read_u32(OUT_PTR + 4), 2, "two writers released");
            assert_eq!(st.take_wakes(), vec![2, 4, 3], "writers first");
            for thid in [2, 3, 4] {
                assert_eq!(st.take_resume_code(thid), Some(0x8002_8007), "WAIT_CANCEL");
                assert_eq!(st.take_resume_code(thid), None, "no stale second code");
            }
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3, info.4, info.5), (0, 0, 0, 0), "free");
            st.set_current(1);
            assert_eq!(st.rwlock_unlock(id, false), R::NotOwned, "holders dropped");
            st.set_current(5);
            assert_eq!(st.rwlock_try(id, true), R::Done, "a writer gets in now");
        });
        // Flag 1 leaves the caller holding the write lock, whoever held it; the
        // count pointers are optional.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            assert_eq!(st.rwlock_try(id, false), R::Done, "thread 1 reads");
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, false), R::Done, "thread 2 reads");
            st.set_current(3);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![3]);
            assert_eq!(st.take_resume_code(3), Some(0x8002_8007));
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 9), "the caller writes now");
            st.set_current(1);
            assert_eq!(st.rwlock_unlock(id, false), R::NotOwned, "readers dropped");
            st.set_current(9);
            assert_eq!(st.rwlock_unlock(id, true), R::Done);
        });
        // The caller already holding it is no obstacle, recursive or not: the
        // reset replaces its hold with exactly one write level under flag 1.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            st.set_current(9);
            assert_eq!(st.rwlock_try(id, false), R::Done, "the caller reads");
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, true), R::Busy);
            st.rwlock_block(id, true, None);
            st.set_current(9);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = OUT_PTR;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1, "one writer released");
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 9), "read hold replaced by write");
        });
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0x02);
            st.set_current(9);
            assert_eq!(st.rwlock_try(id, true), R::Done);
            assert_eq!(st.rwlock_try(id, true), R::Done);
            assert_eq!(st.rwlock_try(id, false), R::Done);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (1, 9), "depth reset to one");
        });
        // Flag 0 frees a lock the caller itself writes.
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            st.set_current(9);
            assert_eq!(st.rwlock_try(id, true), R::Done);
            st.set_current(2);
            assert_eq!(st.rwlock_try(id, false), R::Busy);
            st.rwlock_block(id, false, None);
            st.set_current(9);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 1, "one reader released");
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (0, 0), "free");
        });
        // A flag outside 0 and 1 is refused, compared unsigned; the counts read
        // 0 and the holder and waiter are untouched.
        for flag in [2u32, (-1i32) as u32] {
            with(|ctx, st| {
                let id = st.create_rwlock("rw", 0);
                assert_eq!(st.rwlock_try(id, true), R::Done, "thread 1 writes");
                st.set_current(2);
                assert_eq!(st.rwlock_try(id, false), R::Busy);
                st.rwlock_block(id, false, None);
                st.set_current(9);
                ctx.write_u32(OUT_PTR, 42);
                ctx.write_u32(OUT_PTR + 4, 43);
                ctx.regs[0] = id as u32;
                ctx.regs[1] = OUT_PTR;
                ctx.regs[2] = OUT_PTR + 4;
                ctx.regs[3] = flag;
                cancel_rwlock(ctx, st);
                assert_eq!(ctx.regs[0], 0x8002_000A, "INVALID_FLAGS");
                assert_eq!(ctx.read_u32(OUT_PTR), 0, "counts read 0 on failure");
                assert_eq!(ctx.read_u32(OUT_PTR + 4), 0, "counts read 0 on failure");
                assert!(st.take_wakes().is_empty(), "the waiter stays parked");
                let info = st.rwlock_info(id).expect("a live rwlock");
                assert_eq!((info.2, info.3, info.4), (1, 1, 1), "untouched");
            });
        }
        // Unknown, wrong-family and deleted ids report the rwlock family's
        // error and zero the counts. The flag is checked once the uid names an
        // object and before its class: a wrong-family uid with a bad flag
        // reports the flag, a uid naming nothing reports itself unknown.
        with(|ctx, st| {
            ctx.write_u32(OUT_PTR, 42);
            ctx.write_u32(OUT_PTR + 4, 43);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            assert_eq!(ctx.read_u32(OUT_PTR + 4), 0);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            assert!(st.sema_exists(sema), "the semaphore is untouched");
        });
        with(|ctx, st| {
            let sema = st.create_sema("s", 0, 0, 1);
            ctx.regs[0] = sema as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0x8002_000A, "INVALID_FLAGS");
            assert!(st.sema_exists(sema), "the semaphore is untouched");
        });
        with(|ctx, st| {
            let timer = st.create_timer("t", 0);
            ctx.regs[0] = timer as u32;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0x8002_000A, "INVALID_FLAGS");
            assert!(st.timer_time_us(timer).is_some(), "the timer is untouched");
        });
        with(|ctx, st| {
            let id = st.create_rwlock("rw", 0);
            assert!(st.delete_rwlock(id));
            ctx.write_u32(OUT_PTR, 42);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = 0;
            ctx.regs[3] = 2;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
        });
        // Single-thread model: ownership is not tracked, so flag 1 is accepted
        // and reports no waiters, but no write hold is seeded; an unknown id is
        // still refused.
        with(|ctx, st| {
            st.set_preemptive(false);
            let id = st.create_rwlock("rw", 0);
            ctx.write_u32(OUT_PTR, 42);
            ctx.write_u32(OUT_PTR + 4, 43);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = OUT_PTR;
            ctx.regs[2] = OUT_PTR + 4;
            ctx.regs[3] = 1;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT_PTR), 0);
            assert_eq!(ctx.read_u32(OUT_PTR + 4), 0);
            let info = st.rwlock_info(id).expect("a live rwlock");
            assert_eq!((info.2, info.3), (0, 0), "no frozen hold");
        });
        with(|ctx, st| {
            st.set_preemptive(false);
            ctx.regs[0] = 0x7777;
            ctx.regs[1] = 0;
            ctx.regs[2] = 0;
            ctx.regs[3] = 0;
            cancel_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
    }

    /// Deleting a kernel object destroys it: parked waiters are released with
    /// WAIT_DELETE, later operations report the id unknown, and a second delete
    /// reports it too. Close, by contrast, drops only a reference and keeps the
    /// object live.
    #[test]
    fn deleting_sync_objects_releases_waiters_and_forgets_them() {
        // Mutex: table entry freed, parked locker released.
        with(|ctx, st| {
            st.set_mutex_table(0x2000);
            let id = st.create_mutex(ctx, "m", 0, 0);
            let entry = crate::vita::kmutex::entry_addr(0x2000, id);
            assert_eq!(ctx.read_u32(entry), id as u32, "the entry is claimed");
            assert!(st.mutex_lock(ctx, id), "thread 1 holds it");
            st.set_current(2);
            assert!(!st.mutex_lock(ctx, id), "thread 2 parks on it");
            st.set_current(1);
            ctx.regs[0] = id as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            assert!(st.mutex_info(ctx, id).is_none(), "the record is gone");
            assert_eq!(ctx.read_u32(entry), 0, "the table entry is freed");
            ctx.regs[0] = id as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        });
        // Semaphore: parked waiter released, name no longer resolves.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 1);
            st.set_current(2);
            st.sema_block(id, 1, 0);
            st.set_current(1);
            assert!(st.delete_sema(id));
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            assert!(!st.sema_exists(id));
            assert_eq!(st.sema_by_name("s"), None);
            assert!(!st.delete_sema(id), "a second delete reports unknown");
            let _ = ctx;
        });
        // Cond: waiter released with WAIT_DELETE_COND holding its mutex again.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            st.set_current(2);
            assert!(st.mutex_lock(ctx, mutex));
            st.cond_wait(ctx, id, 0);
            st.set_current(1);
            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_81A4));
            assert_eq!(
                st.mutex_info(ctx, mutex).expect("a live mutex").4,
                2,
                "the waiter re-acquired its mutex before resuming"
            );
            assert!(!st.cond_exists(id));
            ctx.regs[0] = id as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        // Event flag: parked waiter released, flag forgotten.
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            st.set_current(2);
            st.evf_block(id, 1, 0, 0, 0);
            st.set_current(1);
            assert!(st.delete_event_flag(id));
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(
                st.take_resume_code(2),
                Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
            );
            assert!(!st.evf_exists(id));
            assert!(!st.delete_event_flag(id));
            let _ = ctx;
        });
        // Cond deleted under contention, then its mutex deleted: the waiter queued
        // re-acquiring keeps exactly its WAIT_DELETE_COND code, no stale second code.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let cond = st.create_cond("", 0, mutex);
            st.set_current(2);
            assert!(st.mutex_lock(ctx, mutex));
            st.cond_wait(ctx, cond, 0);
            st.set_current(1);
            assert!(
                st.mutex_lock(ctx, mutex),
                "thread 1 takes the released mutex"
            );
            ctx.regs[0] = cond as u32;
            delete_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            ctx.regs[0] = mutex as u32;
            delete_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![2]);
            assert_eq!(st.take_resume_code(2), Some(0x8002_81A4));
            assert_eq!(st.take_resume_code(2), None, "no stale second code");
        });
        // Close keeps the object live.
        with(|ctx, st| {
            let id = st.create_mutex(ctx, "m", 0, 0);
            ctx.regs[0] = id as u32;
            close_mutex(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(
                st.mutex_exists(id),
                "close drops a reference, not the object"
            );
        });
    }

    /// Closing a live object drops only a reference, so it stays live; closing an id
    /// that names no object of the family - never created or already deleted - is
    /// refused with that family's unknown-id error. One hostcall per fresh context,
    /// as dispatch builds one: the marshalling cursor is per-call state.
    #[test]
    fn closing_an_unknown_sync_object_is_refused() {
        // Live objects close cleanly and stay live.
        with(|ctx, st| {
            let id = st.create_sema("s", 0, 0, 1);
            ctx.regs[0] = id as u32;
            close_sema(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(st.sema_exists(id));
        });
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.regs[0] = id as u32;
            close_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(st.evf_exists(id));
        });
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            ctx.regs[0] = id as u32;
            close_cond(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(st.cond_exists(id));
        });
        with(|ctx, st| {
            let id = st.create_rwlock("r", 0);
            ctx.regs[0] = id as u32;
            close_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(st.rwlock_info(id).is_some());
        });
        with(|ctx, st| {
            let id = st.create_timer("t", 0);
            ctx.regs[0] = id as u32;
            close_timer(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert!(st.timer_time_us(id).is_some());
        });
        // Unknown ids are refused per family.
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_mutex(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_sema(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_SEMA_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
        with(|ctx, st| {
            ctx.regs[0] = 0x7777;
            close_timer(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
        });
        // A simple event is not an event flag, despite the shared storage.
        with(|ctx, st| {
            let id = st.create_simple_event(0, 0);
            ctx.regs[0] = id as u32;
            close_event_flag(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
            assert!(st.simple_event_mode(id).is_some());
        });
        // A deleted object is unknown again.
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            assert!(st.delete_cond(ctx, id));
            ctx.regs[0] = id as u32;
            close_cond(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_COND_ID);
        });
        with(|ctx, st| {
            let id = st.create_rwlock("r", 0);
            assert!(st.delete_rwlock(id));
            ctx.regs[0] = id as u32;
            close_rwlock(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID);
        });
        with(|ctx, st| {
            let id = st.create_timer("t", 0);
            assert!(st.timer_delete(id));
            ctx.regs[0] = id as u32;
            close_timer(ctx, st);
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
        });
    }

    /// A cond poll must not park - and must not RELEASE THE MUTEX either. A timed-out cond
    /// wait re-acquires its mutex before returning, so the state a poll leaves behind has to
    /// be the state it arrived with; dropping the mutex and handing back a timeout would be a
    /// silent unlock the caller never asked for.
    #[test]
    fn a_cond_poll_times_out_without_releasing_the_mutex() {
        with(|ctx, st| {
            let mutex = st.create_mutex(ctx, "m", 0, 0);
            let id = st.create_cond("", 0, mutex);
            assert!(st.mutex_lock(ctx, mutex), "the caller holds it going in");
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = TIMEOUT_PTR;
            let out = wait_cond(ctx, st);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            let owner = st.mutex_info(ctx, mutex).expect("a live mutex").4;
            assert_eq!(
                owner, 1,
                "the mutex is still ours - a poll must not unlock it"
            );
        });
    }

    /// An event-flag poll whose bits are not set times out rather than parking. NOT
    /// `SCE_KERNEL_ERROR_EVF_COND`: that is `sceKernelPollEventFlag`'s own answer, and this is
    /// a WAIT whose deadline is now, so it must agree with the deadline path.
    #[test]
    fn an_event_flag_poll_times_out_and_does_not_park() {
        with(|ctx, st| {
            let id = st.create_event_flag(0);
            ctx.write_u32(TIMEOUT_PTR, 0);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1; // waiting on bit 0, which is clear
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            // `pTimeout` is argument FIVE, so AAPCS puts it on the STACK, not in r4 -
            // `GuestCtx::arg(4)` reads `[sp]`. Getting this wrong is what the first run of
            // this test caught, and it would have silently tested nothing.
            ctx.regs[SP] = SP_ADDR;
            ctx.write_u32(SP_ADDR, TIMEOUT_PTR);
            let out = wait_event_flag(ctx, st);
            assert!(matches!(out, SvcOutcome::Continue), "a poll must NOT park");
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);

            // A pattern that IS satisfied still succeeds through the same call.
            st.event_set_wake(id, 1);
            ctx.regs[0] = id as u32;
            ctx.regs[1] = 1;
            ctx.regs[2] = 0;
            ctx.regs[3] = OUT_PTR;
            ctx.regs[SP] = SP_ADDR;
            ctx.write_u32(SP_ADDR, TIMEOUT_PTR);
            assert!(matches!(wait_event_flag(ctx, st), SvcOutcome::Continue));
            assert_eq!(ctx.regs[0], 0, "a satisfied wait is not a timeout");
        });
    }
}

#[cfg(test)]
mod rwlock_tests {
    use super::*;
    use crate::host_calls::RwLockResult as R;
    use crate::world::DeterministicWorld;

    const RECURSIVE: u32 = 0x02;

    fn state() -> VitaState {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        st
    }

    fn as_thread(st: &mut VitaState, thid: i32) -> &mut VitaState {
        st.set_current(thid);
        st
    }

    /// Readers share; a writer parks behind them and is let in, and woken, by the LAST
    /// reader's release - not the first.
    #[test]
    fn readers_share_and_the_last_release_admits_a_writer() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(as_thread(&mut st, 1).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 3).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, None);
        assert_eq!(as_thread(&mut st, 1).rwlock_unlock(id, false), R::Done);
        assert!(st.take_wakes().is_empty(), "one reader still holds it");
        assert_eq!(as_thread(&mut st, 2).rwlock_unlock(id, false), R::Done);
        assert_eq!(st.take_wakes(), vec![3]);
        // Thread 3 now OWNS it for writing: its release is legal, another thread's is not.
        assert_eq!(as_thread(&mut st, 1).rwlock_unlock(id, true), R::NotOwned);
        assert_eq!(as_thread(&mut st, 3).rwlock_unlock(id, true), R::Done);
    }

    /// A queued writer holds back a reader that arrives after it, and the reader gets in once
    /// the writer has been and gone.
    #[test]
    fn a_queued_writer_is_not_overtaken_by_a_later_reader() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(as_thread(&mut st, 1).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, None);
        assert_eq!(as_thread(&mut st, 3).rwlock_try(id, false), R::Busy);
        st.rwlock_block(id, false, None);
        as_thread(&mut st, 1).rwlock_unlock(id, false);
        assert_eq!(st.take_wakes(), vec![2], "the writer first");
        as_thread(&mut st, 2).rwlock_unlock(id, true);
        assert_eq!(st.take_wakes(), vec![3]);
    }

    /// Re-taking a NON-recursive lock is refused with the kernel's error rather than parking
    /// the thread on itself; a recursive one nests, read under write included.
    #[test]
    fn recursion_follows_the_attribute() {
        let mut st = state();
        let plain = st.create_rwlock("p", 0);
        assert_eq!(st.rwlock_try(plain, true), R::Done);
        assert_eq!(st.rwlock_try(plain, true), R::Recursive);
        assert_eq!(st.rwlock_try(plain, false), R::Recursive);
        let rec = st.create_rwlock("r", RECURSIVE);
        assert_eq!(st.rwlock_try(rec, true), R::Done);
        assert_eq!(st.rwlock_try(rec, true), R::Done);
        assert_eq!(st.rwlock_try(rec, false), R::Done);
        assert_eq!(st.rwlock_unlock(rec, false), R::Done);
        assert_eq!(st.rwlock_unlock(rec, true), R::Done);
        assert_eq!(
            as_thread(&mut st, 2).rwlock_try(rec, false),
            R::Busy,
            "still write-held once"
        );
        assert_eq!(as_thread(&mut st, 1).rwlock_unlock(rec, true), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(rec, false), R::Done);
    }

    /// A timed writer that gives up leaves the queue with WAIT_TIMEOUT, and the reader it was
    /// holding back is let in by its leaving.
    #[test]
    fn a_timed_out_writer_releases_the_readers_behind_it() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(as_thread(&mut st, 1).rwlock_try(id, false), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, Some(100));
        assert_eq!(as_thread(&mut st, 3).rwlock_try(id, false), R::Busy);
        st.rwlock_block(id, false, None);
        let now = st.now_us();
        st.advance_time_to(now + 100);
        let mut woke = st.take_wakes();
        woke.sort();
        assert_eq!(woke, vec![2, 3]);
        assert_eq!(st.take_resume_code(2), Some(SCE_KERNEL_ERROR_WAIT_TIMEOUT));
        assert_eq!(
            st.take_resume_code(3),
            None,
            "the reader was GRANTED, not timed out"
        );
    }

    /// Deleting a lock with parked lockers releases them with WAIT_DELETE.
    #[test]
    fn delete_wakes_the_parked_with_wait_delete() {
        let mut st = state();
        let id = st.create_rwlock("l", 0);
        assert_eq!(st.rwlock_try(id, true), R::Done);
        assert_eq!(as_thread(&mut st, 2).rwlock_try(id, true), R::Busy);
        st.rwlock_block(id, true, None);
        assert!(st.delete_rwlock(id));
        assert_eq!(st.take_wakes(), vec![2]);
        assert_eq!(
            st.take_resume_code(2),
            Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
        );
        assert_eq!(st.rwlock_try(id, false), R::Unknown);
    }
}

#[cfg(test)]
mod rwlock_info_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const INFO: u32 = 0x1000;

    /// The info struct reads back the lock's live holders and its parked threads split by
    /// mode, at the published offsets; an unknown id is refused.
    #[test]
    fn info_reports_holders_and_waiters_by_mode() {
        // A FRESH context per call: `#[hostcall]` reads its arguments through the context's
        // cursor, so a reused one would hand the second call the first call's tail.
        fn info(bytes: &mut [u8], st: &mut VitaState, id: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, INFO);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_rwlock_info(&mut ctx, st);
            regs[0]
        }
        let word = |b: &[u8], a: u32| u32::from_le_bytes(b[a as usize..a as usize + 4].try_into().unwrap());
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut bytes = vec![0u8; 0x4000];
        let id = st.create_rwlock("Lock", 0x02);
        st.set_current(1);
        st.rwlock_try(id, true);
        st.rwlock_try(id, true);
        st.set_current(2);
        st.rwlock_block(id, false, None);
        st.set_current(3);
        st.rwlock_block(id, true, None);
        st.set_current(4);
        st.rwlock_block(id, false, None);
        let end = (INFO + RW_LOCK_INFO_SIZE) as usize;
        bytes[end..end + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert_eq!(info(&mut bytes, &mut st, id as u32), 0);
        assert_eq!(word(&bytes, INFO), RW_LOCK_INFO_SIZE);
        assert_eq!(word(&bytes, INFO + 4), id as u32);
        assert_eq!(&bytes[INFO as usize + 8..INFO as usize + 13], b"Lock\0");
        assert_eq!(word(&bytes, INFO + 0x28), 0x02, "attr");
        assert_eq!(word(&bytes, INFO + 0x2c), 2, "the writer's recursion depth");
        assert_eq!(word(&bytes, INFO + 0x30), 1, "writeOwnerId");
        assert_eq!(word(&bytes, INFO + 0x34), 2, "readers parked");
        assert_eq!(word(&bytes, INFO + 0x38), 1, "writers parked");
        assert_eq!(word(&bytes, INFO + RW_LOCK_INFO_SIZE), 0xdead_beef);

        // Released, then shared by two readers: the count is theirs and no thread writes.
        let mut st2 = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st2.set_preemptive(true);
        let id2 = st2.create_rwlock("R", 0);
        st2.set_current(5);
        st2.rwlock_try(id2, false);
        st2.set_current(6);
        st2.rwlock_try(id2, false);
        assert_eq!(info(&mut bytes, &mut st2, id2 as u32), 0);
        assert_eq!(word(&bytes, INFO + 0x2c), 2);
        assert_eq!(word(&bytes, INFO + 0x30), 0);

        assert_eq!(
            info(&mut bytes, &mut st, 0x7777),
            SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID
        );
    }
}

#[cfg(test)]
mod cond_info_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const INFO: u32 = 0x1000;

    #[test]
    fn info_reports_live_fields_and_refuses_unknown_ids() {
        fn info(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_cond_info(&mut ctx, st);
            regs[0]
        }
        let word = |b: &[u8], a: u32| {
            u32::from_le_bytes(b[a as usize..a as usize + 4].try_into().unwrap())
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut bytes = vec![0xffu8; 0x4000];
        let (mutex, cond, sema) = {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let mutex = st.create_mutex(&mut ctx, "m", 0, 0);
            let cond = st.create_cond("12345678901234567890123456789012345", 0x2002, mutex);
            let sema = st.create_sema("s", 0, 0, 1);
            st.set_current(2);
            st.cond_wait(&mut ctx, cond, 0);
            st.set_current(3);
            st.cond_wait(&mut ctx, cond, 0);
            (mutex, cond, sema)
        };
        let end = (INFO + COND_INFO_SIZE) as usize;
        bytes[end..end + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (cond as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, 0x6864_DCE2, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(word(&bytes, INFO), COND_INFO_SIZE);
        assert_eq!(word(&bytes, INFO + 4), cond as u32);
        assert_eq!(
            &bytes[INFO as usize + 8..INFO as usize + 40],
            b"1234567890123456789012345678901\0"
        );
        assert_eq!(word(&bytes, INFO + 0x28), 0x2002, "attr");
        assert_eq!(word(&bytes, INFO + 0x2c), mutex as u32, "mutexId");
        assert_eq!(word(&bytes, INFO + 0x30), 2, "numWaitThreads");
        assert_eq!(word(&bytes, INFO + COND_INFO_SIZE), 0xdead_beef);

        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            st.cond_signal(&mut ctx, cond, false);
        }
        assert_eq!(info(&mut bytes, &mut st, cond as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO + 0x30), 1, "waiter count is live");

        for id in [0x7777, mutex as u32, sema as u32] {
            assert_eq!(
                info(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_COND_ID
            );
        }
        assert_eq!(
            info(&mut bytes, &mut st, cond as u32, 0),
            SCE_KERNEL_ERROR_UNKNOWN_COND_ID
        );

        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(st.delete_cond(&mut ctx, cond));
        }
        assert_eq!(
            info(&mut bytes, &mut st, cond as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_COND_ID,
            "a deleted cond is unknown again"
        );
    }
}

#[cfg(test)]
mod timer_info_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SP};

    const INFO: u32 = 0x1000;

    #[test]
    fn info_reports_live_fields_and_refuses_unknown_ids() {
        fn info(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_timer_info(&mut ctx, st);
            regs[0]
        }
        let word = |b: &[u8], a: u32| {
            u32::from_le_bytes(b[a as usize..a as usize + 4].try_into().unwrap())
        };
        let wide = |b: &[u8], a: u32| {
            u64::from_le_bytes(b[a as usize..a as usize + 8].try_into().unwrap())
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("12345678901234567890123456789012345", 0x1234);
        let sema = st.create_sema("s", 0, 0, 1);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xffu8; 0x4000];
        bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&TIMER_INFO_SIZE.to_le_bytes());
        let end = (INFO + TIMER_INFO_SIZE) as usize;
        bytes[end..end + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, 0x7E35_E10A, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(word(&bytes, INFO), TIMER_INFO_SIZE);
        assert_eq!(word(&bytes, INFO + 4), timer as u32);
        assert_eq!(
            &bytes[INFO as usize + 8..INFO as usize + 40],
            b"1234567890123456789012345678901\0"
        );
        assert_eq!(word(&bytes, INFO + 40), 0x1234, "attr");
        assert_eq!(word(&bytes, INFO + 44), 0, "active while stopped");
        assert_eq!(wide(&bytes, INFO + 48), 7_000, "base while stopped");
        assert_eq!(wide(&bytes, INFO + 56), 7_000, "current while stopped");
        for at in [64, 72] {
            assert_eq!(wide(&bytes, INFO + at), 0, "no event armed");
        }
        for at in [80, 84, 88, 92] {
            assert_eq!(word(&bytes, INFO + at), 0);
        }
        assert_eq!(word(&bytes, INFO + TIMER_INFO_SIZE), 0xdead_beef);

        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        assert_eq!(info(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO + 44), 1, "active while running");
        assert_eq!(wide(&bytes, INFO + 48), 93_000, "base while running");
        assert_eq!(wide(&bytes, INFO + 56), 12_000, "current while running");

        assert_eq!(st.timer_stop(timer), Some(true));
        assert_eq!(info(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO + 44), 0);
        assert_eq!(wide(&bytes, INFO + 48), 12_000, "base banks on stop");
        assert_eq!(wide(&bytes, INFO + 56), 12_000);

        // A shorter declared struct bounds the copy and keeps its size word.
        bytes[INFO as usize..INFO as usize + 16].fill(0xff);
        bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(info(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(word(&bytes, INFO), 8);
        assert_eq!(word(&bytes, INFO + 4), timer as u32);
        assert_eq!(bytes[INFO as usize + 8], 0xff, "past the declared size");

        for id in [0x7777, sema as u32] {
            assert_eq!(
                info(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
        }
        assert_eq!(
            info(&mut bytes, &mut st, timer as u32, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert!(st.timer_delete(timer));
        assert_eq!(
            info(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
    }

    #[test]
    fn set_time_writes_back_previous_and_refuses_unknown_ids() {
        fn set(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            set_timer_time(&mut ctx, st);
            regs[0]
        }
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);
        let mut bytes = vec![0u8; 0x4000];
        let put = |b: &mut [u8], v: u64| {
            b[INFO as usize..INFO as usize + 8].copy_from_slice(&v.to_le_bytes());
        };
        let get = |b: &[u8]| {
            u64::from_le_bytes(b[INFO as usize..INFO as usize + 8].try_into().unwrap())
        };

        // First call through dispatch with the raw NID: unhandled before this batch.
        put(&mut bytes, 7_000);
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, 0xFFAD_717F, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(get(&bytes), 0, "previous count written back");
        assert_eq!(st.timer_time_us(timer), Some(7_000));

        // A running timer keeps counting from the new count.
        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        put(&mut bytes, 1_000);
        assert_eq!(set(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(get(&bytes), 12_000, "previous live count");
        st.charge_cpu_quantum(2_000);
        assert_eq!(st.timer_time_us(timer), Some(3_000));
        assert_eq!(st.timer_stop(timer), Some(true));

        for id in [0x7777, sema as u32] {
            put(&mut bytes, 42);
            assert_eq!(
                set(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
            assert_eq!(get(&bytes), 42, "refusal writes nothing");
        }
        assert_eq!(
            set(&mut bytes, &mut st, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR
        );
        assert_eq!(st.timer_time_us(timer), Some(3_000), "null changes nothing");
        assert!(st.timer_delete(timer));
        put(&mut bytes, 42);
        assert_eq!(
            set(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
        assert_eq!(get(&bytes), 42);
    }

    #[test]
    fn base_is_zero_stopped_and_reference_time_running() {
        fn base(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            get_timer_base(&mut ctx, st);
            regs[0]
        }
        let wide = |b: &[u8]| {
            u64::from_le_bytes(b[INFO as usize..INFO as usize + 8].try_into().unwrap())
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xffu8; 0x4000];

        // First call through dispatch with the raw NID: unhandled before this batch.
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, 0x1F59_E04D, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(wide(&bytes), 0, "stopped with a banked count");

        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        assert_eq!(base(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(wide(&bytes), 93_000, "100000 start less 7000 banked");

        assert_eq!(st.timer_stop(timer), Some(true));
        assert_eq!(base(&mut bytes, &mut st, timer as u32, INFO), 0);
        assert_eq!(wide(&bytes), 0, "stopped again");

        for id in [0x7777, sema as u32] {
            bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&42u64.to_le_bytes());
            assert_eq!(
                base(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
            assert_eq!(wide(&bytes), 42, "refusal writes nothing");
        }
        assert_eq!(
            base(&mut bytes, &mut st, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR
        );
        assert!(st.timer_delete(timer));
        bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(
            base(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
        assert_eq!(wide(&bytes), 42);
    }

    #[test]
    fn cancel_reports_no_waits_and_keeps_counting() {
        fn cancel(bytes: &mut [u8], st: &mut VitaState, id: u32, addr: u32) -> u32 {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            cancel_timer(&mut ctx, st);
            regs[0]
        }
        let word =
            |b: &[u8]| u32::from_le_bytes(b[INFO as usize..INFO as usize + 4].try_into().unwrap());
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);
        let mut bytes = vec![0xffu8; 0x4000];

        // First call through dispatch with the raw NID: unhandled before this batch.
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            (regs[0], regs[1]) = (timer as u32, INFO);
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, 0x9CCF_768C, &mut ctx, &mut st),
                SvcOutcome::Continue
            ));
            assert_eq!(regs[0], 0);
        }
        assert_eq!(word(&bytes), 0, "no waits exist to cancel");

        // Cancel does not stop the count, and the count pointer is optional.
        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        assert_eq!(cancel(&mut bytes, &mut st, timer as u32, 0), 0);
        st.charge_cpu_quantum(2_000);
        assert_eq!(st.timer_time_us(timer), Some(7_000), "still counting");
        assert_eq!(st.timer_stop(timer), Some(true));

        for id in [0x7777, sema as u32] {
            bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&42u32.to_le_bytes());
            assert_eq!(
                cancel(&mut bytes, &mut st, id, INFO),
                SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
            );
            assert_eq!(word(&bytes), 42, "refusal writes nothing");
        }
        assert!(st.timer_delete(timer));
        bytes[INFO as usize..INFO as usize + 4].copy_from_slice(&42u32.to_le_bytes());
        assert_eq!(
            cancel(&mut bytes, &mut st, timer as u32, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "a deleted timer is unknown again"
        );
        assert_eq!(word(&bytes), 42);
    }


    #[test]
    fn timer_event_arms_fires_repeats_pulses_and_cancels() {
        const INFO: u32 = 0x1000;
        fn call(
            bytes: &mut [u8],
            st: &mut VitaState,
            nid: u32,
            regs_in: [u32; 5],
        ) -> (SvcOutcome, [u32; 5]) {
            let mut regs = [0u32; REG_COUNT];
            regs[..5].copy_from_slice(&regs_in);
            regs[SP] = 0xA00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            (out, regs[..5].try_into().unwrap())
        }
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let timer = st.create_timer("t", 0) as u32;
        let sema = st.create_sema("s", 0, 0, 1) as u32;
        let mut bytes = vec![0u8; 0x4000];
        let put = |b: &mut [u8], v: u64| {
            b[INFO as usize..INFO as usize + 8].copy_from_slice(&v.to_le_bytes());
        };
        let get = |b: &[u8]| {
            u64::from_le_bytes(b[INFO as usize..INFO as usize + 8].try_into().unwrap())
        };
        assert_eq!(st.timer_start(timer as i32), Some(false));

        // First call through dispatch with the raw NID: unhandled before this batch.
        put(&mut bytes, 5_000);
        let (out, regs) = call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 1, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(regs[0], 0);
        let (_, regs) = call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, INFO, 0, 0, 0]);
        assert_eq!(regs[0], 0);
        assert_eq!(get(&bytes), 5_000, "remaining before firing");

        // Poll before the deadline, then park a waiter on the timer.
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], SCE_KERNEL_ERROR_EVF_COND);
        let (out, _) = call(&mut bytes, &mut st, 0x120F_03AF, [timer, 0x8000, INFO, 0, 0]);
        assert!(matches!(out, SvcOutcome::Block), "wait parks");
        assert_eq!(
            st.earliest_lwcond_deadline(),
            Some(st.now_us() + 5_000),
            "the armed event is a scheduler deadline"
        );
        st.advance_time_to(st.now_us() + 5_000);
        assert_eq!(st.take_wakes(), vec![1], "the event woke the waiter");
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], 0, "set-type event leaves the pattern set");

        // Repeat: clear, let two intervals elapse at once, it fires again.
        let (_, regs) = call(&mut bytes, &mut st, 0x7B2A_4B28, [timer, 0, 0, 0, 0]);
        assert_eq!(regs[0], 0);
        st.advance_time_to(st.now_us() + 10_000);
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], 0, "repeating event fired again");
        let (_, _) = call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, INFO, 0, 0, 0]);
        assert!((1..=5_000).contains(&get(&bytes)), "next schedule is ahead");

        // Pulse: wakes the waiter without leaving the pattern set.
        call(&mut bytes, &mut st, 0x7B2A_4B28, [timer, 0, 0, 0, 0]);
        put(&mut bytes, 3_000);
        let (_, regs) = call(&mut bytes, &mut st, 0x621D_293B, [timer, 1, INFO, 0, 0]);
        assert_eq!(regs[0], 0);
        st.set_current(2);
        let (out, _) = call(&mut bytes, &mut st, 0x120F_03AF, [timer, 0x8000, INFO, 0, 0]);
        assert!(matches!(out, SvcOutcome::Block));
        st.advance_time_to(st.now_us() + 3_000);
        assert_eq!(st.take_wakes(), vec![2], "pulse woke the waiter");
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], SCE_KERNEL_ERROR_EVF_COND, "pulse leaves nothing set");

        // Cancel disarms and releases the waiter with WAIT_CANCEL.
        put(&mut bytes, 60_000);
        call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 0, 0]);
        st.set_current(3);
        let (out, _) = call(&mut bytes, &mut st, 0x120F_03AF, [timer, 0x8000, INFO, 0, 0]);
        assert!(matches!(out, SvcOutcome::Block));
        let (_, regs) = call(&mut bytes, &mut st, 0x9CCF_768C, [timer, INFO, 0, 0, 0]);
        assert_eq!(regs[0], 0);
        assert_eq!(
            u32::from_le_bytes(bytes[INFO as usize..INFO as usize + 4].try_into().unwrap()),
            1,
            "one waiter cancelled"
        );
        assert_eq!(st.take_wakes(), vec![3]);
        assert_eq!(st.take_resume_code(3), Some(0x8002_8007));
        call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, INFO, 0, 0, 0]);
        assert_eq!(get(&bytes), 0, "disarmed");

        // Refusals write nothing and arm nothing.
        put(&mut bytes, 1_000);
        for (id, kind, addr) in [(0x7777, 0, INFO), (sema, 0, INFO), (timer, 0, 0), (timer, 2, INFO)] {
            let (_, regs) = call(&mut bytes, &mut st, 0x621D_293B, [id, kind, addr, 0, 0]);
            assert_ne!(regs[0], 0, "refused arm id={id:#x} kind={kind}");
        }
        let (_, regs) = call(&mut bytes, &mut st, 0x75B1_EB3E, [timer, 0, 0, 0, 0]);
        assert_ne!(regs[0], 0, "null remaining pointer refused");
        // A timer is not an event flag.
        let (_, regs) = call(&mut bytes, &mut st, 0xEC94_DFF7, [timer, 0x8000, 0, 0, 0]);
        assert_eq!(regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);

        // Stopped: the schedule pauses with the count.
        assert_eq!(st.timer_stop(timer as i32), Some(true));
        put(&mut bytes, 4_000);
        call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 0, 0]);
        st.advance_time_to(st.now_us() + 100_000);
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], SCE_KERNEL_ERROR_EVF_COND, "stopped timer does not fire");
        assert_eq!(st.timer_start(timer as i32), Some(false));
        st.advance_time_to(st.now_us() + 4_000);
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], 0, "fires once the count reaches the schedule");

        // Delete releases a waiter with WAIT_DELETE; the uid is unknown after.
        call(&mut bytes, &mut st, 0x7B2A_4B28, [timer, 0, 0, 0, 0]);
        put(&mut bytes, 60_000);
        call(&mut bytes, &mut st, 0x621D_293B, [timer, 0, INFO, 0, 0]);
        st.set_current(4);
        let (out, _) = call(&mut bytes, &mut st, 0x120F_03AF, [timer, 0x8000, INFO, 0, 0]);
        assert!(matches!(out, SvcOutcome::Block));
        assert!(st.timer_delete(timer as i32));
        assert_eq!(st.take_wakes(), vec![4]);
        assert_eq!(st.take_resume_code(4), Some(0x8002_8006));
        let (_, regs) = call(&mut bytes, &mut st, 0x241F_3634, [timer, 0x8000, INFO, 0, 0]);
        assert_eq!(regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }


    #[test]
    fn timer_event_deadline_and_pulse_auto_reset() {
        const INFO: u32 = 0x1000;
        fn call(bytes: &mut [u8], st: &mut VitaState, nid: u32, regs_in: [u32; 4]) -> (SvcOutcome, u32) {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&regs_in);
            regs[SP] = 0xA00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            (out, regs[0])
        }
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        let put = |b: &mut [u8], v: u64| {
            b[INFO as usize..INFO as usize + 8].copy_from_slice(&v.to_le_bytes());
        };

        // The earliest armed timer has no waiter; the later one's deadline must
        // still reach the scheduler.
        let early = st.create_timer("early", 0);
        let late = st.create_timer("late", 0);
        assert_eq!(st.timer_start(early), Some(false));
        assert_eq!(st.timer_start(late), Some(false));
        put(&mut bytes, 1_000);
        call(&mut bytes, &mut st, 0x621D_293B, [early as u32, 0, INFO, 0]);
        put(&mut bytes, 9_000);
        call(&mut bytes, &mut st, 0x621D_293B, [late as u32, 0, INFO, 0]);
        let (out, _) = call(&mut bytes, &mut st, 0x120F_03AF, [late as u32, 0x8000, INFO, 0]);
        assert!(matches!(out, SvcOutcome::Block));
        assert_eq!(st.earliest_lwcond_deadline(), Some(st.now_us() + 9_000));

        // Exact refusal codes from psp2/kernel/error.h.
        let (_, r) = call(&mut bytes, &mut st, 0x621D_293B, [late as u32, 0, 0, 0]);
        assert_eq!(r, 0x8002_0006, "ILLEGAL_ADDR");
        put(&mut bytes, 1_000);
        let (_, r) = call(&mut bytes, &mut st, 0x621D_293B, [late as u32, 2, INFO, 0]);
        assert_eq!(r, 0x8002_000C, "ILLEGAL_TYPE");

        // Pulse on an auto-reset timer releases one waiter, not every waiter.
        let auto = st.create_timer("auto", 0x100);
        assert_eq!(st.timer_start(auto), Some(false));
        put(&mut bytes, 2_000);
        call(&mut bytes, &mut st, 0x621D_293B, [auto as u32, 1, INFO, 0]);
        for thid in [2, 3] {
            st.set_current(thid);
            let (out, _) = call(&mut bytes, &mut st, 0x120F_03AF, [auto as u32, 0x8000, INFO, 0]);
            assert!(matches!(out, SvcOutcome::Block));
        }
        st.advance_time_to(st.now_us() + 2_000);
        assert_eq!(st.take_wakes(), vec![2], "one pulse, one waiter");
    }

    #[test]
    fn wide_base_and_set_time_round_trip_and_refuse_unknown() {
        fn call(st: &mut VitaState, nid: u32, regs_in: [u32; 4]) -> [u32; 4] {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&regs_in);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut bytes = vec![0u8; 0x4000];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, nid, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[..4].try_into().unwrap()
        }
        let wide = |r: [u32; 4]| u64::from(r[0]) | (u64::from(r[1]) << 32);
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.charge_cpu_quantum(100_000);
        let timer = st.create_timer("t", 0);
        let sema = st.create_sema("s", 0, 0, 1);

        // First calls through dispatch with the raw NIDs: unhandled before this batch.
        // The set takes its count from r2:r3, high word included.
        let banked = (3u64 << 32) | 7_000;
        let r = call(
            &mut st,
            0x273B_4A4D,
            [timer as u32, 0, banked as u32, (banked >> 32) as u32],
        );
        assert_eq!(r[0], 0);
        assert_eq!(st.timer_time_us(timer), Some(banked));
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 0, "stopped with a banked count");

        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(banked));
        assert_eq!(st.timer_start(timer), Some(false));
        st.charge_cpu_quantum(5_000);
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 93_000, "100000 start less 7000 banked");
        let r = call(&mut st, 0x273B_4A4D, [timer as u32, 0, 1_000, 0]);
        assert_eq!(r[0], 0);
        st.charge_cpu_quantum(2_000);
        assert_eq!(st.timer_time_us(timer), Some(3_000), "keeps counting");
        assert_eq!(st.timer_stop(timer), Some(true));
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 0, "stopped again");

        for id in [0x7777, sema as u32] {
            let r = call(&mut st, 0x5DBC_1960, [id, 0, 0, 0]);
            assert_eq!(wide(r), 0, "unknown base reads zero");
            let r = call(&mut st, 0x273B_4A4D, [id, 0, 1, 0]);
            assert_eq!(r[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
        }
        assert!(st.timer_delete(timer));
        let r = call(&mut st, 0x5DBC_1960, [timer as u32, 0, 0, 0]);
        assert_eq!(wide(r), 0, "a deleted timer is unknown again");
        let r = call(&mut st, 0x273B_4A4D, [timer as u32, 0, 1, 0]);
        assert_eq!(r[0], SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID);
    }

    #[test]
    fn get_timer_time_requires_a_non_null_output() {
        // `sceKernelGetTimerTime(timer_id, timer_time)`, dispatched by
        // raw NID: the published header makes the output pointer
        // non-NULL, so a null one is refused instead of succeeding.
        const GET_TIMER_TIME: u32 = 0x381D_C300;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xA5u8; 0x4000];
        let run = |st: &mut VitaState, bytes: &mut [u8], id: u32, out: u32| {
            let mut regs = [0u32; REG_COUNT];
            (regs[0], regs[1]) = (id, out);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, GET_TIMER_TIME, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[0]
        };
        assert_eq!(run(&mut st, &mut bytes, timer as u32, INFO), 0);
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            7_000
        );
        assert_eq!(
            run(&mut st, &mut bytes, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR,
            "null output refused"
        );
        bytes[INFO as usize..INFO as usize + 8].fill(0xA5);
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert!(bytes[INFO as usize..INFO as usize + 8]
            .iter()
            .all(|&x| x == 0xA5));
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "unknown id wins over the null output"
        );
    }

    #[test]
    fn get_timer_base_answers_null_output_with_address_error() {
        // `sceKernelGetTimerBase(timer_id, base_time)`, dispatched by
        // raw NID: the published header makes the output pointer
        // non-NULL, so a null one gets the address error its sibling
        // timer reads answer, not the unknown-timer error.
        const GET_TIMER_BASE: u32 = 0x1F59_E04D;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xA5u8; 0x4000];
        let run = |st: &mut VitaState, bytes: &mut [u8], id: u32, out: u32| {
            let mut regs = [0u32; REG_COUNT];
            (regs[0], regs[1]) = (id, out);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, GET_TIMER_BASE, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[0]
        };
        assert_eq!(run(&mut st, &mut bytes, timer as u32, INFO), 0);
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            0,
            "stopped with a banked count"
        );
        assert_eq!(
            run(&mut st, &mut bytes, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR,
            "null output refused"
        );
        bytes[INFO as usize..INFO as usize + 8].fill(0xA5);
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert!(bytes[INFO as usize..INFO as usize + 8]
            .iter()
            .all(|&x| x == 0xA5));
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "unknown id wins over the null output"
        );
    }

    #[test]
    fn set_timer_time_answers_null_pointer_with_address_error() {
        // `sceKernelSetTimerTime(timer_id, timer_time)`, dispatched by
        // raw NID: the published header makes the pointer non-NULL, so
        // a null one gets the address error its sibling timer calls
        // answer, not the unknown-timer error.
        const SET_TIMER_TIME: u32 = 0xFFAD_717F;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let timer = st.create_timer("t", 0);
        assert_eq!(st.timer_set_time_us(timer, 7_000), Some(0));
        let mut bytes = vec![0xA5u8; 0x4000];
        bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&9_000u64.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], id: u32, addr: u32| {
            let mut regs = [0u32; REG_COUNT];
            (regs[0], regs[1]) = (id, addr);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(matches!(
                super::super::dispatch(0, SET_TIMER_TIME, &mut ctx, st),
                SvcOutcome::Continue
            ));
            regs[0]
        };
        assert_eq!(run(&mut st, &mut bytes, timer as u32, INFO), 0);
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            7_000,
            "previous count written back"
        );
        assert_eq!(st.timer_time_us(timer), Some(9_000));
        assert_eq!(
            run(&mut st, &mut bytes, timer as u32, 0),
            SCE_KERNEL_ERROR_ILLEGAL_ADDR,
            "null pointer refused"
        );
        assert_eq!(st.timer_time_us(timer), Some(9_000), "null changes nothing");
        bytes[INFO as usize..INFO as usize + 8].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, INFO),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID
        );
        assert_eq!(
            u64::from_le_bytes(bytes[INFO as usize..INFO as usize + 8].try_into().unwrap()),
            42,
            "refusal writes nothing"
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0x7777, 0),
            SCE_KERNEL_ERROR_UNKNOWN_TIMER_ID,
            "unknown id wins over the null pointer"
        );
    }
}

#[cfg(test)]
mod event_flag_info_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const INFO: u32 = 0x1000;

    /// The struct reads back the flag's own record at the vitasdk offsets, the caller's
    /// `size` is left alone, and an unknown uid is refused rather than answered with zeros.
    #[test]
    fn info_reports_the_flag_at_the_published_offsets() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let id = st.create_event_flag(0x5);
        st.name_event_flag(id, "Flag");
        st.record_event_flag_params(id, 0x200, 0x5);
        st.event_set(id, 0x30);
        ctx.write_u32(INFO, EVENT_FLAG_INFO_BYTES);
        ctx.write_u32(INFO + EVENT_FLAG_INFO_BYTES, 0xdead_beef); // the word past the struct
        (ctx.regs[0], ctx.regs[1]) = (id as u32, INFO);
        assert!(matches!(
            get_event_flag_info(&mut ctx, &mut st),
            SvcOutcome::Continue
        ));
        assert_eq!(ctx.regs[0], 0);
        assert_eq!(
            ctx.read_u32(INFO),
            EVENT_FLAG_INFO_BYTES,
            "size is the caller's"
        );
        assert_eq!(ctx.read_u32(INFO + 4), id as u32);
        assert_eq!(ctx.read_bytes(INFO + 8, 5), b"Flag\0");
        assert_eq!(ctx.read_u32(INFO + 0x28), 0x200, "attr");
        assert_eq!(ctx.read_u32(INFO + 0x2c), 0x5, "initPattern");
        assert_eq!(ctx.read_u32(INFO + 0x30), 0x35, "currentPattern");
        assert_eq!(ctx.read_u32(INFO + 0x34), 0, "numWaitThreads");
        assert_eq!(
            ctx.read_u32(INFO + EVENT_FLAG_INFO_BYTES),
            0xdead_beef,
            "nothing past the struct"
        );

        (ctx.regs[0], ctx.regs[1]) = (0x7777, INFO);
        assert!(matches!(
            get_event_flag_info(&mut ctx, &mut st),
            SvcOutcome::Continue
        ));
        assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
    }
}

#[cfg(test)]
mod simple_event_poll_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP};
    use crate::{SliceMemory, VFP_ARG_COUNT};

    const OUT: u32 = 0x900;
    const DATA: u32 = 0x910;
    const TIMEOUT: u32 = 0x920;
    const SP_ADDR: u32 = 0xA00;

    fn with<R>(f: impl FnOnce(&mut GuestCtx, &mut VitaState) -> R) -> R {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, &mut st)
    }

    fn poll(ctx: &mut GuestCtx, st: &mut VitaState, uid: i32, bits: u32) -> u32 {
        ctx.regs[0] = uid as u32;
        ctx.regs[1] = bits;
        ctx.regs[2] = OUT;
        ctx.regs[3] = DATA;
        poll_event(ctx, st);
        ctx.regs[0]
    }

    // WaitEvent args; the timeout pointer is the fifth, on the stack.
    fn wait(
        ctx: &mut GuestCtx,
        st: &mut VitaState,
        uid: i32,
        bits: u32,
        timeout_us: Option<u32>,
    ) -> SvcOutcome {
        ctx.regs[0] = uid as u32;
        ctx.regs[1] = bits;
        ctx.regs[2] = OUT;
        ctx.regs[3] = DATA;
        ctx.regs[SP] = SP_ADDR;
        match timeout_us {
            Some(us) => {
                ctx.write_u32(TIMEOUT, us);
                ctx.write_u32(SP_ADDR, TIMEOUT);
            }
            None => ctx.write_u32(SP_ADDR, 0),
        }
        wait_event(ctx, st)
    }

    /// Unsatisfied: EVF_COND and neither out-parameter written. Satisfied:
    /// result pattern and user data, and the auto-reset clear applies, so a
    /// second poll is unsatisfied again.
    #[test]
    fn poll_event_reports_cond_then_match_and_auto_resets() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0);
            ctx.write_u32(OUT, 0xdead_beef);
            ctx.write_u32(DATA, 0xdead_beef);
            assert_eq!(poll(ctx, st, uid, 0x1), SCE_KERNEL_ERROR_EVF_COND);
            assert_eq!(ctx.read_u32(OUT), 0xdead_beef, "no result on a failed poll");
            assert_eq!(ctx.read_u32(DATA), 0xdead_beef, "no user data on a failed poll");

            st.set_simple_event_data(uid, 0x1122_3344_5566_7788);
            st.event_set(uid, 0x3);
            assert_eq!(poll(ctx, st, uid, 0x1), 0);
            assert_eq!(ctx.read_u32(OUT), 0x1, "matched bits only");
            assert_eq!(ctx.read_u32(DATA), 0x5566_7788);
            assert_eq!(ctx.read_u32(DATA + 4), 0x1122_3344);
            assert_eq!(
                poll(ctx, st, uid, 0x1),
                SCE_KERNEL_ERROR_EVF_COND,
                "auto-reset cleared the matched bit"
            );
            assert_eq!(poll(ctx, st, uid, 0x2), 0, "unmatched bit survives");
            assert_eq!(ctx.read_u32(OUT), 0x2);
            assert_eq!(poll(ctx, st, 0x7777, 0x1), SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
    }

    /// Immediate match: matched bits only, auto-clear removes only those,
    /// and the timeout word is left unchanged.
    #[test]
    fn wait_event_immediate_match_reports_matched_bits_only() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0b110);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(5_000)),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(ctx.read_u32(OUT), 0b100, "matched bits only");
            assert_eq!(st.event_pattern(uid), 0b010, "unmatched bit survives");
            assert_eq!(ctx.read_u32(TIMEOUT), 5_000, "timeout unchanged");

            // Without auto-clear the pattern is left intact.
            let plain = st.create_simple_event(0, 0b110);
            assert!(matches!(
                wait(ctx, st, plain, 0b100, None),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.read_u32(OUT), 0b100);
            assert_eq!(st.event_pattern(plain), 0b110);
        });
    }

    /// Parked match: matched bits and the remaining timeout are delivered
    /// through the stat-write channel at wake.
    #[test]
    fn wait_event_parked_wake_reports_matched_bits_and_remaining() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0b010);
            st.set_simple_event_data(uid, 0x1122_3344_5566_7788);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(5_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 2_000);
            assert!(st.take_wakes().is_empty(), "still parked");
            st.set_current(2);
            st.event_set_wake(uid, 0b111);
            assert_eq!(st.take_wakes(), vec![1]);
            assert_eq!(
                st.take_stat_writes(),
                vec![
                    (OUT, 0b101),
                    (DATA, 0x5566_7788),
                    (DATA + 4, 0x1122_3344),
                    (TIMEOUT, 3_000),
                ]
            );
            assert_eq!(st.event_pattern(uid), 0b010, "unmatched bit survives");
        });
    }

    /// Expiry writes 0 into the timeout word; a zero-timeout poll and the
    /// single-thread model answer WAIT_TIMEOUT without parking.
    #[test]
    fn wait_event_expiry_writes_zero_remaining() {
        with(|ctx, st| {
            let uid = st.create_simple_event(0, 0b010);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(500)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 500);
            assert_eq!(st.take_wakes(), vec![1]);
            assert!(
                st.take_stat_writes().contains(&(TIMEOUT, 0)),
                "expired timeout reads 0"
            );
            assert_eq!(st.take_resume_code(1), Some(SCE_KERNEL_ERROR_WAIT_TIMEOUT));

            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(0)),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            assert_eq!(ctx.read_u32(TIMEOUT), 0);

            st.set_preemptive(false);
            assert!(matches!(
                wait(ctx, st, uid, 0b101, Some(5_000)),
                SvcOutcome::Continue
            ));
            assert_eq!(ctx.regs[0], SCE_KERNEL_ERROR_WAIT_TIMEOUT);
            assert_eq!(ctx.read_u32(TIMEOUT), 0, "expired timeout reads 0");
        });
    }

    /// Cancel and delete release a blocked wait with its remaining timeout.
    #[test]
    fn wait_event_cancel_and_delete_write_remaining() {
        with(|ctx, st| {
            let timer = st.create_timer("t", 0);
            assert!(matches!(
                wait(ctx, st, timer, 0x8000, Some(4_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 1_500);
            assert_eq!(st.timer_cancel(timer), Some(1));
            assert_eq!(st.take_wakes(), vec![1]);
            assert_eq!(st.take_stat_writes(), vec![(TIMEOUT, 2_500)]);

            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0);
            st.set_current(1);
            assert!(matches!(
                wait(ctx, st, uid, 0b001, Some(4_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 1_000);
            st.set_current(2);
            ctx.regs[0] = uid as u32;
            delete_simple_event(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            assert_eq!(st.take_wakes(), vec![1]);
            assert!(
                st.take_stat_writes().contains(&(TIMEOUT, 3_000)),
                "delete delivers the remaining timeout"
            );
        });
    }

    /// A timer pulse wakes with matched bits only, clears only those from
    /// the stored pattern, and reports the remaining timeout.
    #[test]
    fn wait_event_timer_pulse_reports_matched_bits_and_remaining() {
        with(|ctx, st| {
            let timer = st.create_timer("t", VitaState::SIMPLE_EVENT_AUTO_RESET);
            assert_eq!(st.timer_start(timer), Some(false));
            assert_eq!(st.timer_set_event(timer, true, 2_000, false), Some(()));
            st.event_set(timer, 0b1_0000);
            assert!(matches!(
                wait(ctx, st, timer, 0x8001, Some(5_000)),
                SvcOutcome::Block
            ));
            st.advance_time_to(st.now_us() + 2_000);
            assert_eq!(st.take_wakes(), vec![1]);
            assert_eq!(
                st.take_stat_writes(),
                vec![(OUT, 0x8000), (DATA, 0), (DATA + 4, 0), (TIMEOUT, 3_000)]
            );
            assert_eq!(st.event_pattern(timer), 0b1_0000, "unmatched bit survives");
        });
    }

    /// Deleting an event with parked waiters releases them all (auto-reset
    /// included) with WAIT_DELETE, instead of parking them for good.
    #[test]
    fn delete_simple_event_releases_waiters() {
        with(|ctx, st| {
            let uid = st.create_simple_event(VitaState::SIMPLE_EVENT_AUTO_RESET, 0);
            let mode = st.simple_event_mode(uid).unwrap();
            for thid in [2, 3] {
                st.set_current(thid);
                st.simple_event_block(uid, 0x1, mode, 0, 0, 0, 0);
            }
            // A zero wait pattern no set can satisfy is released too.
            st.set_current(4);
            st.simple_event_block(uid, 0, mode, 0, 0, 0, 0);
            st.set_current(1);
            ctx.regs[0] = uid as u32;
            delete_simple_event(ctx, st);
            assert_eq!(ctx.regs[0], 0);
            let mut woke = st.take_wakes();
            woke.sort_unstable();
            assert_eq!(woke, vec![2, 3, 4]);
            for thid in [2, 3, 4] {
                assert_eq!(
                    st.take_resume_code(thid),
                    Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
                );
            }
            assert_eq!(poll(ctx, st, uid, 0x1), SCE_KERNEL_ERROR_UNKNOWN_EVF_ID);
        });
    }
}

#[cfg(test)]
mod open_sync_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const OPENABLE: u32 = 0x80;
    const NAME: u32 = 0x900;

    fn call(
        bytes: &mut [u8],
        st: &mut VitaState,
        handler: fn(&mut GuestCtx, &mut VitaState),
        args: [u32; 4],
    ) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..4].copy_from_slice(&args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        handler(&mut ctx, st);
        regs[0]
    }

    /// Open-by-name resolves only a live object created openable: a private
    /// same-name object neither shadows it nor becomes visible after delete.
    #[test]
    fn open_resolves_only_live_openable_named_sync_objects() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[NAME as usize..NAME as usize + 7].copy_from_slice(b"shared\0");

        let _private_sema = st.create_sema("shared", 0, 0, 1);
        let sema = st.create_sema("shared", OPENABLE, 0, 1);
        let (mutex, _private_mutex) = {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let private = st.create_mutex(&mut ctx, "shared", 0, 0);
            let open = st.create_mutex(&mut ctx, "shared", OPENABLE, 0);
            (open, private)
        };
        let _private_rwlock = st.create_rwlock("shared", 0);
        let rwlock = st.create_rwlock("shared", OPENABLE);
        let _private_cond = st.create_cond("shared", 0, mutex);
        let cond = call(
            &mut bytes,
            &mut st,
            create_cond,
            [NAME, OPENABLE, mutex as u32, 0],
        ) as i32;
        let private_evf = st.create_event_flag(0);
        st.name_event_flag(private_evf, "shared");
        st.record_event_flag_params(private_evf, 0, 0);
        let evf = st.create_event_flag(0);
        st.name_event_flag(evf, "shared");
        st.record_event_flag_params(evf, OPENABLE, 0);

        assert_eq!(call(&mut bytes, &mut st, open_sema, [NAME, 0, 0, 0]), sema as u32);
        assert_eq!(call(&mut bytes, &mut st, open_mutex, [NAME, 0, 0, 0]), mutex as u32);
        assert_eq!(call(&mut bytes, &mut st, open_cond, [NAME, 0, 0, 0]), cond as u32);
        assert_eq!(call(&mut bytes, &mut st, open_rwlock, [NAME, 0, 0, 0]), rwlock as u32);
        assert_eq!(
            call(&mut bytes, &mut st, open_event_flag, [NAME, 0, 0, 0]),
            evf as u32
        );
        assert_eq!(
            call(&mut bytes, &mut st, open_mutex, [0, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID
        );

        assert!(st.delete_sema(sema));
        assert!(st.delete_rwlock(rwlock));
        assert!(st.delete_event_flag(evf));
        {
            let mut regs = [0u32; REG_COUNT];
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            assert!(st.delete_cond(&mut ctx, cond));
            assert!(st.delete_mutex(&mut ctx, mutex));
        }
        assert_eq!(st.sema_by_name("shared"), None);
        assert_eq!(st.mutex_by_name("shared"), None);
        assert_eq!(st.cond_by_name("shared"), None);
        assert_eq!(st.rwlock_by_name("shared"), None);
        assert_eq!(st.event_flag_by_name("shared"), None);
    }

    #[test]
    fn underscore_mutex_spellings_dispatch_like_sce_forms() {
        // Underscore mutex exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x104].copy_from_slice(b"mtx\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateMutex (recursive, init 0), lock both spellings.
        let id = run(&mut st, &mut bytes, 0x9266_7AE5, [0x100, 2, 0, 0]);
        assert!(id > 0, "create mutex {id:#x}");
        assert_eq!(
            run(&mut st, &mut bytes, 0x7FA9_45AD, [id as u32, 1, 0, 0]),
            0
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xDB9F_5333, [id as u32, 1, 0, 0]),
            0
        );
        // _sceKernelCreateLwMutex / LockLwMutex / DeleteLwMutex.
        assert_eq!(
            run(&mut st, &mut bytes, 0xB84E_F718, [0x400, 0x100, 2, 0]),
            0
        );
        assert_eq!(run(&mut st, &mut bytes, 0x9C57_2180, [0x400, 1, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x9126_2C5F, [0x400, 0, 0, 0]), 0);
    }

    #[test]
    fn underscore_cond_spellings_dispatch_like_sce_forms() {
        // Underscore cond exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x104].copy_from_slice(b"mtx\0");
        bytes[0x200..0x205].copy_from_slice(b"cond\0");
        // Timeout word at 0x300 stays zero: a poll, answered WAIT_TIMEOUT.
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // sceKernelCreateMutex, then _sceKernelCreateCond on it.
        let mutex = run(&mut st, &mut bytes, 0xED53_334A, [0x100, 2, 0, 0]);
        assert!(mutex > 0, "create mutex {mutex:#x}");
        let cond = run(
            &mut st,
            &mut bytes,
            0xCC14_FA59,
            [0x200, 0, mutex as u32, 0],
        );
        assert!(cond > 0, "create cond {cond:#x}");
        // Both wait spellings poll to WAIT_TIMEOUT without parking.
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(&mut st, &mut bytes, 0x0407_95C7, [cond as u32, 0x300, 0, 0]),
            timeout
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0x452B_0AB3, [cond as u32, 0x300, 0, 0]),
            timeout
        );
    }

    #[test]
    fn underscore_sema_spellings_dispatch_like_sce_forms() {
        // Underscore semaphore exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x105].copy_from_slice(b"sema\0");
        // Timeout word at 0x300 stays zero: a poll, answered WAIT_TIMEOUT.
        // Waiter word at 0x304 starts as a sentinel the cancel must overwrite.
        bytes[0x304..0x308].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // sceKernelCreateSema, init 2 of max 4; both wait spellings take one.
        let sema = run(&mut st, &mut bytes, 0x1BD6_7366, [0x100, 0, 2, 4]);
        assert!(sema > 0, "create sema {sema:#x}");
        assert_eq!(
            run(&mut st, &mut bytes, 0x4538_9B6B, [sema as u32, 1, 0x300, 0]),
            0
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xF8E0_6784, [sema as u32, 1, 0x300, 0]),
            0
        );
        // Count is now zero: both spellings poll to WAIT_TIMEOUT.
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(&mut st, &mut bytes, 0x4538_9B6B, [sema as u32, 1, 0x300, 0]),
            timeout
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xF8E0_6784, [sema as u32, 1, 0x300, 0]),
            timeout
        );
        // _sceKernelCancelSema resets the count to 3, reporting no waiters.
        assert_eq!(
            run(&mut st, &mut bytes, 0x1CAF_805D, [sema as u32, 3, 0x304, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x304..0x308].try_into().unwrap()),
            0
        );
        // The reset count is really there: a wait for 3 succeeds at once.
        assert_eq!(
            run(&mut st, &mut bytes, 0x4538_9B6B, [sema as u32, 3, 0x300, 0]),
            0
        );
    }

    #[test]
    fn underscore_event_flag_spellings_dispatch_like_sce_forms() {
        // Underscore event flag exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x105].copy_from_slice(b"evf\0\0");
        // Out word at 0x300 and waiter word at 0x304 start as sentinels.
        // Timeout word at 0x308 stays zero: a poll, answered WAIT_TIMEOUT.
        bytes[0x300..0x304].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        bytes[0x304..0x308].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 5]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            // The fifth argument rides the stack.
            regs[13] = 0x380;
            bytes[0x380..0x384].copy_from_slice(&args[4].to_le_bytes());
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateEventFlag, initial pattern 0b101.
        let evf = run(&mut st, &mut bytes, 0x38AA_5E8E, [0x100, 0, 0b101, 0, 0]);
        assert!(evf > 0, "create event flag {evf:#x}");
        // _sceKernelPollEventFlag: bit 0 set, out receives the pattern.
        assert_eq!(
            run(&mut st, &mut bytes, 0xDAB1_B1C8, [evf as u32, 0b001, 0, 0x300, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x300..0x304].try_into().unwrap()),
            0b101
        );
        // Bit 1 is clear: the poll refuses instead of parking.
        assert_eq!(
            run(&mut st, &mut bytes, 0xDAB1_B1C8, [evf as u32, 0b010, 0, 0x300, 0]),
            SCE_KERNEL_ERROR_EVF_COND as i32
        );
        // _sceKernelWaitEventFlagCB with a zero timeout word polls the same way.
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                0x401E_0C68,
                [evf as u32, 0b010, 0, 0x300, 0x308]
            ),
            timeout
        );
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                0x401E_0C68,
                [evf as u32, 0b100, 0, 0x300, 0x308]
            ),
            0
        );
        // _sceKernelCancelEventFlag sets the pattern, reporting no waiters.
        assert_eq!(
            run(&mut st, &mut bytes, 0xF76F_3056, [evf as u32, 0b010, 0x304, 0, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x304..0x308].try_into().unwrap()),
            0
        );
        // The cancel pattern is really there: bit 1 now polls satisfied.
        assert_eq!(
            run(&mut st, &mut bytes, 0xDAB1_B1C8, [evf as u32, 0b010, 0, 0x300, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x300..0x304].try_into().unwrap()),
            0b010
        );
    }

    #[test]
    fn underscore_rwlock_spellings_dispatch_like_sce_forms() {
        // Underscore rwlock exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x103].copy_from_slice(b"rw\0");
        // Timeout word at 0x300 stays zero: a poll, answered WAIT_TIMEOUT.
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateRWLock, recursive, no options.
        let id = run(&mut st, &mut bytes, 0xB187_7F5E, [0x100, 2, 0, 0]);
        assert!(id > 0, "create rwlock {id:#x}");
        // Both read spellings take the lock, depth two for this thread.
        assert_eq!(run(&mut st, &mut bytes, 0x7EB9_E8B5, [id as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x5D86_D763, [id as u32, 0, 0, 0]), 0);
        let info = st.rwlock_info(id).expect("a live rwlock");
        assert_eq!((info.2, info.3), (2, 0), "two reads, no writer");
        // Both write spellings upgrade the same recursive lock.
        assert_eq!(run(&mut st, &mut bytes, 0x8019_1FAA, [id as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0xDBD0_9B09, [id as u32, 0, 0, 0]), 0);
        let info = st.rwlock_info(id).expect("a live rwlock");
        assert_eq!((info.2, info.3), (2, 1), "write depth two, caller owns it");
        // No underscore unlock exists: the sce forms release both depths.
        for _ in 0..2 {
            assert_eq!(run(&mut st, &mut bytes, 0xB415_1397, [id as u32, 0, 0, 0]), 0);
            assert_eq!(run(&mut st, &mut bytes, 0x3EF9_1145, [id as u32, 0, 0, 0]), 0);
        }
        assert_eq!(st.rwlock_info(id).expect("a live rwlock").2, 0);
        // Another thread writes; this one polls both CB spellings in vain.
        st.set_current(2);
        assert_eq!(run(&mut st, &mut bytes, 0x8019_1FAA, [id as u32, 0, 0, 0]), 0);
        st.set_current(1);
        let timeout = SCE_KERNEL_ERROR_WAIT_TIMEOUT as i32;
        assert_eq!(
            run(&mut st, &mut bytes, 0x5D86_D763, [id as u32, 0x300, 0, 0]),
            timeout
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xDBD0_9B09, [id as u32, 0x300, 0, 0]),
            timeout
        );
        // Once released, the plain read spelling takes it again.
        st.set_current(2);
        assert_eq!(run(&mut st, &mut bytes, 0xB415_1397, [id as u32, 0, 0, 0]), 0);
        st.set_current(1);
        assert_eq!(run(&mut st, &mut bytes, 0x7EB9_E8B5, [id as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x3EF9_1145, [id as u32, 0, 0, 0]), 0);
        // An unknown id is refused with the family error, not success.
        assert_eq!(
            run(&mut st, &mut bytes, 0x7EB9_E8B5, [0x7777, 0, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_RW_LOCK_ID as i32
        );
    }

    #[test]
    fn underscore_timer_appmgr_spellings_dispatch_like_sce_forms() {
        // Underscore timer/appmgr exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_current(1);
        let mut bytes = vec![0xA5u8; 0x4000];
        bytes[0x100..0x103].copy_from_slice(b"tm\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // _sceKernelCreateTimer makes a real timer the sce form can read.
        let id = run(&mut st, &mut bytes, 0x79BA_0A6D, [0x100, 0, 0]);
        assert!(id > 0, "create timer {id:#x}");
        assert_eq!(run(&mut st, &mut bytes, 0x381D_C300, [id as u32, 0x300, 0]), 0);
        assert_eq!(&bytes[0x300..0x308], &[0u8; 8], "fresh timer reads zero");
        // _sceAppMgrReceiveSystemEvent zeroes the 64-byte event, no more.
        assert_eq!(run(&mut st, &mut bytes, 0x7240_375B, [0x400, 0, 0]), 0);
        assert_eq!(&bytes[0x400..0x440], &[0u8; 64]);
        assert_eq!(bytes[0x440], 0xA5, "past the event is untouched");
        // __sceAppMgrGetAppState zeroes len bytes, capped at the struct.
        assert_eq!(
            run(&mut st, &mut bytes, 0x210C_0046, [0x500, 0x80, 0x0360_0011]),
            0
        );
        assert_eq!(&bytes[0x500..0x580], &[0u8; 0x80]);
        assert_eq!(bytes[0x580], 0xA5, "past the state is untouched");
        assert_eq!(run(&mut st, &mut bytes, 0x210C_0046, [0, 0x80, 0]), 0);
    }

    #[test]
    fn underscore_get_mutex_info_requires_full_info_size() {
        // `_sceKernelGetMutexInfo(id, info, opt)` requires the opt block,
        // whose info_size is the number of bytes to copy to and from info
        // and whose unused word is ignored; only the full 0x3C-byte info
        // is answered, exactly as the sce form.
        const INVALID_ARGUMENT: i32 = 0x8002_0005u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        st.set_current(1);
        let mut bytes = vec![0xA5u8; 0x4000];
        bytes[0x100..0x104].copy_from_slice(b"mtx\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let w = |bytes: &[u8], a: usize| u32::from_le_bytes(bytes[a..a + 4].try_into().unwrap());
        let put = |bytes: &mut [u8], a: usize, v: u32| {
            bytes[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        // sceKernelCreateMutex, recursive, init count 1.
        let id = run(&mut st, &mut bytes, 0xED53_334A, [0x100, 2, 1, 0]);
        assert!(id > 0, "create mutex {id:#x}");
        // Opt block at 0x400: { info_size, unused sentinel }.
        put(&mut bytes, 0x404, 0xDEAD_BEEF);
        // A null opt block is refused, writing nothing.
        assert_eq!(
            run(&mut st, &mut bytes, 0xE8CC_3DF0, [id as u32, 0x300, 0, 0]),
            INVALID_ARGUMENT
        );
        assert_eq!(&bytes[0x300..0x33C], &[0xA5u8; 0x3C]);
        // A partial or oversized info_size is refused, writing nothing.
        for size in [0x38u32, 0x40] {
            put(&mut bytes, 0x400, size);
            assert_eq!(
                run(
                    &mut st,
                    &mut bytes,
                    0xE8CC_3DF0,
                    [id as u32, 0x300, 0x400, 0]
                ),
                INVALID_ARGUMENT
            );
            assert_eq!(&bytes[0x300..0x33C], &[0xA5u8; 0x3C]);
        }
        // The full size answers exactly as the sce form.
        put(&mut bytes, 0x400, 0x3C);
        assert_eq!(
            run(
                &mut st,
                &mut bytes,
                0xE8CC_3DF0,
                [id as u32, 0x300, 0x400, 0]
            ),
            0
        );
        assert_eq!((w(&bytes, 0x300), w(&bytes, 0x304)), (0x3C, id as u32));
        assert_eq!(&bytes[0x308..0x30C], b"mtx\0");
        assert_eq!(
            (
                w(&bytes, 0x328),
                w(&bytes, 0x32C),
                w(&bytes, 0x330),
                w(&bytes, 0x334),
                w(&bytes, 0x338)
            ),
            (2, 1, 1, 1, 0),
            "attr, init, current, owner, waiters"
        );
        assert_eq!(bytes[0x33C], 0xA5, "past the info is untouched");
        assert_eq!(w(&bytes, 0x404), 0xDEAD_BEEF, "unused word untouched");
        // An unknown id and a null info keep the sce form's answer.
        put(&mut bytes, 0x300, 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut bytes, 0xE8CC_3DF0, [0x7777, 0x300, 0x400, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32
        );
        assert_eq!(w(&bytes, 0x300), 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut bytes, 0xE8CC_3DF0, [id as u32, 0, 0x400, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MUTEX_ID as i32
        );
    }
}
