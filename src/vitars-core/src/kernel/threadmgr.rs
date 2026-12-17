//! SceThreadmgr: the thread-manager primitives not wrapped by SceLibKernel. The
//! user-facing create/start/wait wrappers live in `libkernel`; what remains here
//! are the direct primitives a program can also call.

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;

/// SceUID sceKernelGetProcessId(void)
/// A single process, so a fixed nonzero id is faithful and stable.
#[hostcall]
pub(super) fn get_process_id(_st: &mut VitaState) -> i32 {
    PROCESS_ID
}

/// The one process this kernel runs - what `sceKernelGetProcessId` and
/// `sceKernelGetCurrentProcess` both answer.
pub(super) const PROCESS_ID: i32 = 0x1000;

/// int sceKernelGetThreadCurrentPriority(void)
/// The scheduler priority of the calling thread (lower value = higher priority).
/// A title reads this to spawn a worker at a relative priority or to briefly raise
/// its own; returning the real running priority keeps that arithmetic correct.
#[hostcall]
pub(super) fn get_thread_current_priority(st: &mut VitaState) -> i32 {
    st.current_priority()
}

/// The CPU affinity mask a thread gets when it has never asked for one.
///
/// `SCE_KERNEL_CPU_MASK_USER_ALL` in `psp2/kernel/threadmgr/thread.h` terms: the three
/// cores a title's threads may run on (the console has four Cortex-A9 cores and the system
/// software reserves one - the same fact [`crate::host_calls::guest_cores`] encodes). 0 is
/// deliberately NOT the default: it means "inherit", and reporting it would tell a title
/// that queried an untouched thread that its affinity is unset when the kernel would name
/// the real set.
pub(crate) const CPU_MASK_USER_ALL: i32 = 0x0007_0000;

/// int sceKernelChangeThreadCpuAffinityMask(SceUID thid, int mask)
///
/// Records the requested mask so [`get_thread_cpu_affinity_mask`] reports it back, and
/// changes NOTHING about where the thread runs.
///
/// # Why recording it is the faithful answer and pinning would not be
/// This emulator runs guest threads on ONE baton, interleaved cooperatively - that is the
/// whole scheduler. There is no per-core placement to honour, so a mask cannot be obeyed;
/// the question is only what a title is TOLD. A title sets affinity to spread work and
/// then, commonly, reads it back to confirm - so a setter that silently discards the value
/// makes the getter contradict it, which is a disagreement the guest can see. Accepting and
/// remembering it is consistent, and the scheduling difference from the console is already
/// modelled where it belongs: `guest_cores` divides the clock charge by how many threads
/// would really have been running at once.
#[hostcall]
pub(super) fn change_thread_cpu_affinity_mask(st: &mut VitaState, thid: i32, mask: i32) -> i32 {
    st.set_thread_cpu_affinity(thid, mask)
}

/// int sceKernelGetThreadCpuAffinityMask(SceUID thid)
///
/// Returns the mask itself (a non-negative value) or a negative error, which is why it is
/// an `i32` return and not an out-parameter.
#[hostcall]
pub(super) fn get_thread_cpu_affinity_mask(st: &mut VitaState, thid: i32) -> i32 {
    st.thread_cpu_affinity(thid)
}

/// int sceKernelDeleteThread(SceUID thid)
/// Delete a DORMANT thread: drop its record so its SceUID stops resolving, and give its
/// stack back for reuse. A running thread cannot be deleted (`NOT_DORMANT`) - accepting
/// that would invalidate the id of a thread the scheduler is about to resume, which is a
/// corruption rather than an error. See [`VitaState::delete_thread`].
#[hostcall]
pub(super) fn delete_thread(st: &mut VitaState, thid: i32) -> i32 {
    match st.delete_thread(thid) {
        Ok(()) => 0,
        Err(e) => e as i32,
    }
}

/// int sceKernelChangeThreadVfpException(SceUInt32 clear, SceUInt32 set)
///
/// Changes the calling thread's VFP exception mask: `set | (mask & ~clear)`,
/// in FPSCR cumulative-bit positions (`SCE_KERNEL_VFP_EXCP_*`, QC included).
/// Foreign or overlapping bits are refused; see
/// [`VitaState::change_current_vfp_exception`].
#[hostcall]
pub(super) fn change_thread_vfp_exception(st: &mut VitaState, clear: u32, set: u32) -> i32 {
    st.change_current_vfp_exception(clear, set)
}

/// int sceKernelGetCurrentThreadVfpException(void)
///
/// The calling thread's VFP exception mask, as last changed by
/// [`change_thread_vfp_exception`].
#[hostcall]
pub(super) fn get_current_thread_vfp_exception(st: &mut VitaState) -> i32 {
    st.current_vfp_exception() as i32
}

/// int sceKernelCheckCallback(void)
///
/// Run the CALLING thread's pending kernel callbacks (see `host/kcallbacks.rs`). A
/// title puts it in its main loop so callbacks it made with `sceKernelCreateCallback` -
/// its vblank handler, its own `sceKernelNotifyCallback` posts - run at a point of its
/// choosing. One pending callback is delivered per call: it runs on its own fiber at the
/// caller's priority while the caller is parked, and the call returns 1; with nothing
/// pending it returns 0 at once.
///
/// The service-state pumps (`sceNpCheckCallback`, `sceNetCtlCheckCallback`) are a different
/// mechanism with their own registration and their own deliveries - see `vita::services`.
pub(super) fn check_callback(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    if st.kcb_deliver_one() {
        ctx.ret(1);
        return SvcOutcome::Block;
    }
    ctx.ret(0);
    SvcOutcome::Continue
}

/// `SCE_KERNEL_ERROR_UNKNOWN_CALLBACK_ID`.
const ERR_UNKNOWN_CALLBACK_ID: i32 = 0x8002_8190_u32 as i32;

/// int sceKernelCreateCallback(const char *name, unsigned int attr,
///     SceKernelCallbackFunction func, void *userData)
pub(super) fn create_callback(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (name_ptr, func, common) = (ctx.arg(0), ctx.arg(2), ctx.arg(3));
    let name = if name_ptr != 0 {
        ctx.read_cstr(name_ptr, 31)
    } else {
        String::new()
    };
    let uid = st.kcb_create(name, func, common);
    ctx.ret(uid as u32);
}

/// int sceKernelDeleteCallback(SceUID cb)
#[hostcall]
pub(super) fn delete_callback(st: &mut VitaState, uid: i32) -> i32 {
    if st.kcb_delete(uid) {
        0
    } else {
        ERR_UNKNOWN_CALLBACK_ID
    }
}

/// `SCE_KERNEL_ERROR_UNKNOWN_THREAD_EVENT_ID` (psp2/kernel/error.h).
const ERR_UNKNOWN_THREAD_EVENT_ID: i32 = 0x8002_8061_u32 as i32;

/// SceUID sceKernelRegisterThreadEventHandler(const char *name, SceUID thid,
///     SceInt32 eventMask, SceKernelThreadEventHandler handler, void *common)
///
/// Records the handler; EXIT events are delivered on the ending thread (see
/// `VitaState::thread_exit_event_calls`). Anything this cannot deliver faithfully stops the
/// run naming it rather than registering a handler that would never be called: a START
/// event (not delivered yet), a mask with bits outside START|EXIT, a NULL handler, or a
/// target that is neither "every thread in the process" nor a thread this process has.
pub(super) fn register_thread_event_handler(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    register_thread_event_handler_impl(
        ctx,
        st,
        ctx.arg(0),
        ctx.arg(1) as i32,
        ctx.arg(2),
        ctx.arg(3),
        ctx.arg(4),
    )
}

/// `SCE_KERNEL_ERROR_INVALID_ARGUMENT`: a required option block is null.
const ERR_INVALID_ARGUMENT: u32 = 0x8002_0005;

/// SceUID _sceKernelRegisterThreadEventHandler(const char *name, SceUID thid,
///     SceUInt32 mask, const sceKernelRegisterThreadEventHandlerOpt *opt)
///
/// The underscore spelling of the registration above. The published
/// declaration requires the 0x10-byte opt block, whose handler and common
/// are the sce form's last two arguments and whose unused words are
/// ignored, so a null opt is refused with nothing registered and a valid
/// call is the sce form exactly.
pub(super) fn register_thread_event_handler_underscore(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    let opt = ctx.arg(3);
    if opt == 0 {
        ctx.ret(ERR_INVALID_ARGUMENT);
        return SvcOutcome::Continue;
    }
    let (handler, common) = (ctx.read_u32(opt), ctx.read_u32(opt + 4));
    register_thread_event_handler_impl(
        ctx,
        st,
        ctx.arg(0),
        ctx.arg(1) as i32,
        ctx.arg(2),
        handler,
        common,
    )
}

fn register_thread_event_handler_impl(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name_ptr: u32,
    target: i32,
    mask: u32,
    handler: u32,
    common: u32,
) -> SvcOutcome {
    use crate::host_calls::{THREAD_EVENT_ALL_IN_PROCESS, THREAD_EVENT_EXIT, THREAD_EVENT_START};
    let name = if name_ptr != 0 {
        ctx.read_cstr(name_ptr, 31)
    } else {
        String::new()
    };
    // `SCE_KERNEL_THREAD_ID_SELF`: the calling thread.
    let target = if target == 0 {
        st.current_thread()
    } else {
        target
    };
    let refuse = if handler == 0 {
        Some("a NULL handler")
    } else if mask & THREAD_EVENT_START != 0 {
        Some("a START event (only EXIT events are delivered so far)")
    } else if mask & !(THREAD_EVENT_START | THREAD_EVENT_EXIT) != 0 || mask == 0 {
        Some("an event mask outside START|EXIT")
    } else if target != THREAD_EVENT_ALL_IN_PROCESS && !st.thread_exists(target) {
        Some("a target that is not a thread of this process")
    } else {
        None
    };
    if let Some(why) = refuse {
        return SvcOutcome::Fatal(format!(
            "sceKernelRegisterThreadEventHandler(\"{name}\", thid={target:#x}, mask={mask:#x}, handler={handler:#x}): \
             {why} - the kernel's answer to this is not implemented (no silent stub)"
        ));
    }
    ctx.ret(st.register_thread_event_handler(target, mask, handler, common) as u32);
    SvcOutcome::Continue
}

/// SceUID sceKernelUnregisterThreadEventHandler(SceUID id)
#[hostcall]
pub(super) fn unregister_thread_event_handler(st: &mut VitaState, uid: i32) -> i32 {
    if st.unregister_thread_event_handler(uid) {
        0
    } else {
        ERR_UNKNOWN_THREAD_EVENT_ID
    }
}

/// The ending of the calling thread (`sceKernelExitThread` / `sceKernelExitDeleteThread`)
/// under the preemptive scheduler: its EXIT handlers run on it first, then it ends.
///
/// Built for [`VitaState::call_guest`]'s replay: the claim (the one state change) happens
/// only on the first pass, and the handler list is rebuilt purely on each. A handler that
/// itself exits finds the thread already claimed and just ends it.
pub(super) fn exit_thread(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let thid = st.current_thread();
    let code = ctx.arg(0);
    if !st.guest_call_replaying() && !st.claim_thread_exit_events(thid) {
        return SvcOutcome::ThreadExit;
    }
    for call in st.thread_exit_event_calls(thid, code) {
        if st.call_guest(call, None).is_none() {
            // The wrapper turns this into `CallGuest` and restores the registers.
            return SvcOutcome::Continue;
        }
    }
    SvcOutcome::ThreadExit
}

/// int sceKernelNotifyCallback(SceUID cb, int arg2)
#[hostcall]
pub(super) fn notify_callback(st: &mut VitaState, uid: i32, arg: i32) -> i32 {
    if st.kcb_notify(uid, arg as u32) {
        0
    } else {
        ERR_UNKNOWN_CALLBACK_ID
    }
}

/// int sceKernelCancelCallback(SceUID cb)
#[hostcall]
pub(super) fn cancel_callback(st: &mut VitaState, uid: i32) -> i32 {
    if st.kcb_cancel(uid) {
        0
    } else {
        ERR_UNKNOWN_CALLBACK_ID
    }
}

/// int sceKernelGetCallbackCount(SceUID cb)
#[hostcall]
pub(super) fn get_callback_count(st: &mut VitaState, uid: i32) -> i32 {
    st.kcb_count(uid)
        .map_or(ERR_UNKNOWN_CALLBACK_ID, |n| n as i32)
}

/// Layout of `SceKernelCallbackInfo`: `{ size, callbackId, name[32], threadId,
/// callback, common, notifyCount, notifyArg }` - 0x3C bytes.
const CALLBACK_INFO_SIZE: u32 = 0x3C;
const CALLBACK_INFO_NAME: u32 = 8;
const CALLBACK_INFO_THREAD: u32 = 40;

/// int sceKernelGetCallbackInfo(SceUID cb, SceKernelCallbackInfo *infop)
///
/// The caller sets `infop->size` before the call and the kernel fills the
/// rest, the same shape as the semaphore, mutex and thread info queries.
/// Every field is the callback's own record here: the name, function and
/// common from create, the creating thread, and the pending notification
/// count and latest argument `sceKernelGetCallbackCount` and delivery
/// already report, vblank notifications included. An unknown or deleted
/// uid is `UNKNOWN_CALLBACK_ID` and writes nothing; a null `infop` answers
/// the same, as those sibling queries answer it.
pub(super) fn get_callback_info(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (uid, info) = (ctx.arg(0) as i32, ctx.arg(1));
    match st.kcb_info(uid) {
        Some((name, owner, func, common, count, notify_arg)) if info != 0 => {
            let mut name_buf = [0u8; 32];
            let bytes = name.as_bytes();
            let n = bytes.len().min(31); // keep the terminating NUL
            name_buf[..n].copy_from_slice(&bytes[..n]);
            ctx.write_u32(info, CALLBACK_INFO_SIZE);
            ctx.write_u32(info + 4, uid as u32);
            ctx.write_bytes(info + CALLBACK_INFO_NAME, &name_buf);
            ctx.write_u32(info + CALLBACK_INFO_THREAD, owner as u32);
            ctx.write_u32(info + CALLBACK_INFO_THREAD + 4, func);
            ctx.write_u32(info + CALLBACK_INFO_THREAD + 8, common);
            ctx.write_u32(info + CALLBACK_INFO_THREAD + 12, count);
            ctx.write_u32(info + CALLBACK_INFO_THREAD + 16, notify_arg);
            ctx.ret(0);
        }
        _ => ctx.ret(ERR_UNKNOWN_CALLBACK_ID as u32),
    }
}

/// int sceDisplayRegisterVblankStartCallback(SceUID uid) / ...Unregister...: every vblank
/// edge from here on is one notification of `uid`.
pub(super) fn vblank_start_callback_raw(st: &mut VitaState, uid: i32, on: bool) -> i32 {
    if st.kcb_vblank(uid, on) {
        0
    } else {
        ERR_UNKNOWN_CALLBACK_ID
    }
}

/// int sceKernelChangeThreadPriority(SceUID thid, int priority)
///
/// Retarget a thread's scheduler priority; `thid` 0 is the calling thread. Returns 0
/// (`psp2/kernel/threadmgr/thread.h`: "0 if successful"); the `...2` spelling below is
/// the one that answers with the previous priority. This genuinely moves the thread in
/// the run order - the scheduler picks the highest-priority runnable thread - so a title
/// raising a loader above the main thread gets the ordering it asked for.
#[hostcall]
pub(super) fn change_thread_priority(st: &mut VitaState, thid: i32, priority: i32) -> i32 {
    match st.change_thread_priority(thid, priority) {
        Ok(_) => 0,
        Err(e) => e as i32,
    }
}

/// int sceKernelChangeThreadPriority2(SceUID thid, int priority): the same change, answered
/// with the PREVIOUS priority - what a title saves so it can restore after a temporary boost.
#[hostcall]
pub(super) fn change_thread_priority2(st: &mut VitaState, thid: i32, priority: i32) -> i32 {
    match st.change_thread_priority(thid, priority) {
        Ok(previous) => previous,
        Err(e) => e as i32,
    }
}

/// int sceKernelDelayThread(SceUInt delay)
///
/// Preemptive: a REAL timed sleep - park the caller until the virtual clock
/// reaches `now + delay` ([`VitaState::sleep_park`]); the scheduler wakes it on a
/// display flip's clock advance, or jumps the clock straight to the deadline when
/// nothing else is runnable. A no-op "just succeed" here turns every
/// delay-then-poll loop into a full-speed busy spin (millions of host calls
/// starving the threads doing real work).
///
/// Single-thread model: still a no-op success (workers run synchronously, so
/// there is nothing to yield to and the clock is host-driven).
pub(super) fn delay_thread(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let delay_us = ctx.arg(0);
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    // THE CENSUS RUNS FIRST, BECAUSE THE CASE IT COULD NOT SEE IS THE COMMON ONE.
    //
    // It used to sit below the early return, so every `delay(0)` and `delay(1)` was invisible
    // to it - and those are the ones a polling loop makes. On a football title the call-site
    // profiler put 10.4 MILLION calls at one address and the delay census listed that address
    // NOWHERE, which reads as "that site does not sleep" rather than "this instrument cannot
    // see it" [[vitars-instrument-failure-imitating-its-subject]].
    delay_census(delay_us, ctx.regs[14]);
    // A zero/one-us delay is "give someone else the CPU", not a real sleep - and not
    // a display frame either (see [`SvcOutcome::Flip`]). A worker polling in a
    // delay(0) loop hits this thousands of times per rendered frame.
    //
    // AND WITH NOBODY TO GIVE IT TO, THE KERNEL RETURNS TO THE CALLER. Suspending anyway
    // costs a full fiber suspend and resume for a scheduler round that re-picks this same
    // thread - 2,377 of them a frame on that title, against 4 on another. See
    // [`VitaState::yield_would_repick_this_thread`] for why the answer is exact.
    if delay_us <= 1 {
        if st.yield_would_repick_this_thread() {
            return SvcOutcome::Continue;
        }
        return SvcOutcome::Reschedule;
    }
    st.sleep_park(delay_us as u64);
    SvcOutcome::Block
}

/// Diagnostic (`VITARS_DELAY_CENSUS=1`): every `sceKernelDelayThread` tallied by (call site,
/// requested microseconds), printed by [`dump_delay_census`] at the end of a run.
///
/// A polling thread's cost is `iterations x crossings`, and the iteration count is decided by
/// how long it asked to sleep - which is the ONE number the call-site profiler cannot show.
/// Without it, "this loop runs 8,000 times a second" reads the same whether the title asked for
/// a 125 us sleep or asked for a millisecond and this scheduler woke it eight times too often.
/// Those are opposite defects with opposite fixes.
static DELAY_HIST: std::sync::Mutex<Option<std::collections::BTreeMap<(u32, u32), u64>>> =
    std::sync::Mutex::new(None);

fn delay_census(delay_us: u32, lr: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::knobs::flag("VITARS_DELAY_CENSUS")) {
        return;
    }
    let mut g = DELAY_HIST.lock().unwrap_or_else(|e| e.into_inner());
    *g.get_or_insert_with(Default::default)
        .entry((lr, delay_us))
        .or_insert(0) += 1;
}

/// Print what [`delay_census`] gathered, most-called first. A no-op unless the knob is set.
pub fn dump_delay_census(top: usize) {
    let g = DELAY_HIST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(hist) = g.as_ref() else { return };
    let mut rows: Vec<_> = hist.iter().map(|(&(lr, us), &n)| (lr, us, n)).collect();
    rows.sort_by_key(|&(_, _, n)| std::cmp::Reverse(n));
    eprintln!("--- sceKernelDelayThread by (call site, requested us): count ---");
    for (lr, us, n) in rows.into_iter().take(top) {
        eprintln!("  {n:>10}  {us:>8} us @ lr={lr:#010x}");
    }
}

#[cfg(test)]
mod thread_event_tests {
    use crate::host_calls::{MAIN_THID, THREAD_EVENT_ALL_IN_PROCESS, THREAD_EVENT_EXIT, VitaState};
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
    use crate::{REG_COUNT, SP};

    fn state() -> VitaState {
        VitaState::new(0, 0x100, Box::new(DeterministicWorld::default()))
    }

    /// `sceKernelRegisterThreadEventHandler(NULL, target, EXIT, handler, common=0)` on the
    /// calling thread; the uid, or `None` when the call stopped the run.
    fn register(st: &mut VitaState, target: i32, handler: u32) -> Option<i32> {
        let mut regs = [0u32; REG_COUNT];
        (regs[0], regs[1], regs[2], regs[3]) = (0, target as u32, THREAD_EVENT_EXIT, handler);
        // `common`, the fifth argument, is the zero word at sp.
        regs[SP] = 0x40;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x100];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        match super::register_thread_event_handler(&mut ctx, st) {
            SvcOutcome::Continue => Some(regs[0] as i32),
            _ => None,
        }
    }

    /// The initial thread has no create record, yet it is a thread of the process: it can
    /// register a handler for itself (`SCE_KERNEL_THREAD_ID_SELF` = 0), and its end - only
    /// the end of its LAST entry, not an earlier `module_start` - owes its handlers and the
    /// process-wide ones. The host's own delivery threads owe none.
    #[test]
    fn the_initial_thread_gets_exit_handlers_at_its_final_end_only() {
        let mut st = state();
        let own =
            register(&mut st, 0, 0x100).expect("SELF from the initial thread is a valid target");
        let all = register(&mut st, THREAD_EVENT_ALL_IN_PROCESS, 0x200).expect("process-wide");
        assert!(own > 0 && all > 0);

        // An earlier module's initializer exits: that ends the initializer, not the thread.
        st.note_thread_entry(MAIN_THID, false);
        assert!(
            !st.claim_thread_exit_events(MAIN_THID),
            "no EXIT handlers between initializers"
        );
        // The final entry ends: both handlers, once.
        st.note_thread_entry(MAIN_THID, true);
        assert!(st.claim_thread_exit_events(MAIN_THID));
        let calls: Vec<u32> = st
            .thread_exit_event_calls(MAIN_THID, 3)
            .iter()
            .map(|c| c.entry)
            .collect();
        assert_eq!(calls, vec![0x100, 0x200]);
        assert!(
            !st.claim_thread_exit_events(MAIN_THID),
            "a thread ends once"
        );

        // A thread id the title never created (a delivery thread's) gets nothing.
        assert!(st.thread_exit_event_calls(0x7fff_0000, 3).is_empty());
    }

    #[test]
    fn underscore_register_thread_event_handler_unpacks_opt() {
        // `_sceKernelRegisterThreadEventHandler(name, thid, mask, opt)`
        // requires the opt block, whose handler/common are the sce form's
        // last two arguments and whose unused words are ignored; a null
        // opt is refused with nothing registered.
        let mut st = state();
        let mut bytes = vec![0u8; 0x1000];
        bytes[0x100..0x103].copy_from_slice(b"ev\0");
        for (off, word) in [
            (0x200, 0x400u32),
            (0x204, 0x500),
            (0x208, 0xDEAD_BEEF),
            (0x20C, 0xDEAD_BEEF),
        ] {
            bytes[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        let run = |st: &mut VitaState, bytes: &mut [u8], opt: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[0x100, 0, THREAD_EVENT_EXIT, opt]);
            regs[SP] = 0x800;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, 0xCE6B_49D8, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "0xce6b49d8 must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(
            run(&mut st, &mut bytes, 0),
            0x8002_0005,
            "SCE_KERNEL_ERROR_INVALID_ARGUMENT"
        );
        assert!(st.thread_exit_event_calls(MAIN_THID, 3).is_empty());
        let uid = run(&mut st, &mut bytes, 0x200) as i32;
        assert!(uid > 0, "register {uid:#x}");
        // The opt block is read, never written.
        assert_eq!(
            u32::from_le_bytes(bytes[0x208..0x20C].try_into().unwrap()),
            0xDEAD_BEEF
        );
        let calls = st.thread_exit_event_calls(MAIN_THID, 3);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].entry, 0x400);
        assert_eq!(
            calls[0].args,
            vec![THREAD_EVENT_EXIT, MAIN_THID as u32, 3, 0x500, uid as u32]
        );
        // The registration is the sce form's: unregistering it works.
        assert!(st.unregister_thread_event_handler(uid));
        assert!(st.thread_exit_event_calls(MAIN_THID, 3).is_empty());
    }

    /// A thread started, ended, and started again ends twice: each end runs its EXIT
    /// handlers, whether it returns or exits.
    #[test]
    fn a_restarted_thread_runs_its_exit_handlers_again() {
        let mut st = state();
        st.set_preemptive(true);
        let worker = st.create_thread(0x2000, 0x1000, crate::host_calls::DEFAULT_THREAD_PRIORITY, 0, 0);
        register(&mut st, THREAD_EVENT_ALL_IN_PROCESS, 0x200).expect("process-wide");
        for code in [5, 7] {
            st.start_thread(worker, 0, 0).unwrap();
            assert!(
                st.claim_thread_exit_events(worker),
                "run ending with {code} owes its handlers"
            );
            assert_eq!(st.thread_exit_event_calls(worker, code).len(), 1);
            assert!(!st.claim_thread_exit_events(worker), "and only once");
            st.set_thread_exit(worker, code);
        }
    }

    #[test]
    fn underscore_thread_spellings_dispatch_like_sce_forms() {
        // Underscore thread exports: same signatures as the sce forms.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut bytes = vec![0u8; 0x4000];
        bytes[0x100..0x107].copy_from_slice(b"worker\0");
        // Exit-status words start as sentinels the waits must overwrite.
        bytes[0x300..0x304].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        bytes[0x304..0x308].copy_from_slice(&0x7FFF_FFFFu32.to_le_bytes());
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            // Stack arguments (attr/cpu/opt) are the zero words at sp.
            regs[SP] = 0x800;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // sceKernelCreateThread: name, entry, priority, stack size.
        let worker = run(&mut st, &mut bytes, 0xC5C1_1EE7, [0x100, 0x2000, 0x100, 0x1000]);
        assert!(worker > 0, "create thread {worker:#x}");
        // _sceKernelGetThreadCpuAffinityMask: created with cpu 0 (inherit),
        // so the getter names the full user core set, like the sce form.
        assert_eq!(
            run(&mut st, &mut bytes, 0x212E_6C35, [worker as u32, 0, 0, 0]),
            super::CPU_MASK_USER_ALL
        );
        // Both wait spellings on the still-dormant worker complete at once
        // and write the exit status (0) over the sentinels.
        assert_eq!(
            run(&mut st, &mut bytes, 0xEA5C_52F5, [worker as u32, 0x300, 0, 0]),
            0
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xFA3D_4491, [worker as u32, 0x304, 0, 0]),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x300..0x304].try_into().unwrap()),
            0
        );
        assert_eq!(
            u32::from_le_bytes(bytes[0x304..0x308].try_into().unwrap()),
            0
        );
        // _sceKernelStartThread starts it; a second start is refused
        // NOT_DORMANT, proving the first really changed the state.
        assert_eq!(
            run(&mut st, &mut bytes, 0xC30B_1745, [worker as u32, 0, 0, 0]),
            0
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0xC30B_1745, [worker as u32, 0, 0, 0]),
            crate::host_calls::SCE_KERNEL_ERROR_NOT_DORMANT as i32
        );
    }

    #[test]
    fn get_callback_info_reads_back_the_callback_record() {
        // sceKernelGetCallbackInfo fills SceKernelCallbackInfo (0x3C bytes:
        // size, callbackId, name[32], threadId, callback, common,
        // notifyCount, notifyArg) from the record create/notify maintain.
        let mut st = state();
        let mut bytes = vec![0xAAu8; 0x1000];
        bytes[0x100..0x105].copy_from_slice(b"cb60\0");
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[SP] = 0x800;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let word =
            |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        // sceKernelCreateCallback(name, attr, func, common).
        let uid = run(&mut st, &mut bytes, 0xB19C_F7E9, [0x100, 0, 0x400, 0x500]);
        assert!(uid > 0 && uid < 0x8000_0000, "create callback {uid:#x}");
        // Two notifications: the count accumulates, the arg is the latest.
        assert_eq!(run(&mut st, &mut bytes, 0xA468_3592, [uid, 0x111, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0xA468_3592, [uid, 0x222, 0, 0]), 0);
        // The caller initialises size; the rest is sentinel the query overwrites.
        bytes[0x200..0x204].copy_from_slice(&0x3Cu32.to_le_bytes());
        assert_eq!(
            run(&mut st, &mut bytes, 0x88DD_1BC8, [uid, 0x200, 0, 0]),
            0,
            "sceKernelGetCallbackInfo"
        );
        assert_eq!(word(&bytes, 0x200), 0x3C, "size");
        assert_eq!(word(&bytes, 0x204), uid, "callbackId");
        assert_eq!(&bytes[0x208..0x20D], b"cb60\0", "name");
        assert!(
            bytes[0x20D..0x228].iter().all(|b| *b == 0),
            "name padding is zeroed, not sentinel"
        );
        assert_eq!(
            word(&bytes, 0x228),
            MAIN_THID as u32,
            "threadId is the creator"
        );
        assert_eq!(word(&bytes, 0x22C), 0x400, "callback");
        assert_eq!(word(&bytes, 0x230), 0x500, "common");
        assert_eq!(word(&bytes, 0x234), 2, "notifyCount");
        assert_eq!(word(&bytes, 0x238), 0x222, "notifyArg is the latest");
        // Cancel drops the pending notifications; the query reads that back.
        assert_eq!(run(&mut st, &mut bytes, 0x3074_1EF2, [uid, 0, 0, 0]), 0);
        assert_eq!(run(&mut st, &mut bytes, 0x88DD_1BC8, [uid, 0x200, 0, 0]), 0);
        assert_eq!(word(&bytes, 0x234), 0, "notifyCount after cancel");
        assert_eq!(word(&bytes, 0x238), 0, "notifyArg after cancel");
        // An unknown uid is UNKNOWN_CALLBACK_ID and writes nothing; a null
        // info pointer answers the same, as the sema/mutex/thread info
        // queries answer it.
        for at in 0x200..0x23C {
            bytes[at] = 0xAA;
        }
        assert_eq!(
            run(&mut st, &mut bytes, 0x88DD_1BC8, [0x7FFF_0000, 0x200, 0, 0]),
            0x8002_8190,
            "SCE_KERNEL_ERROR_UNKNOWN_CALLBACK_ID"
        );
        assert!(
            bytes[0x200..0x23C].iter().all(|b| *b == 0xAA),
            "nothing written"
        );
        assert_eq!(
            run(&mut st, &mut bytes, 0x88DD_1BC8, [uid, 0, 0, 0]),
            0x8002_8190
        );
        // A deleted callback is unknown again.
        assert_eq!(run(&mut st, &mut bytes, 0xD469_676B, [uid, 0, 0, 0]), 0);
        assert_eq!(
            run(&mut st, &mut bytes, 0x88DD_1BC8, [uid, 0x200, 0, 0]),
            0x8002_8190
        );
    }
}

#[cfg(test)]
mod vfp_exception_tests {
    use crate::host_calls::VitaState;
    use crate::world::DeterministicWorld;
    use crate::{REG_COUNT, SP, SliceMemory, SvcOutcome, VFP_ARG_COUNT};

    const CHANGE: u32 = 0xCC18_FBAE; // sceKernelChangeThreadVfpException
    const GET: u32 = 0xA37A_6057; // sceKernelGetCurrentThreadVfpException
    const INVALID_ARGUMENT: u32 = 0x8002_0005;

    fn run(st: &mut VitaState, nid: u32, args: [u32; 2]) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..2].copy_from_slice(&args);
        regs[SP] = 0x800;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x1000];
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = crate::host_calls::GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let out = super::super::dispatch(0, nid, &mut ctx, st);
        assert!(
            matches!(out, SvcOutcome::Continue),
            "{nid:#010x} must dispatch, not stop the run"
        );
        regs[0]
    }

    /// The mask is the calling thread's own, in FPSCR cumulative-bit
    /// positions: set then clear, read back through the getter, and a
    /// second thread starts at zero rather than inheriting it.
    #[test]
    fn vfp_exception_mask_is_per_thread_and_reads_back() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        assert_eq!(run(&mut st, GET, [0, 0]), 0, "starts clear");
        // Set DZC and QC; the change itself succeeds with SCE_OK.
        assert_eq!(run(&mut st, CHANGE, [0, 0x0800_0002]), 0);
        assert_eq!(run(&mut st, GET, [0, 0]), 0x0800_0002);
        // Clear DZC, set IOC: untouched bits survive.
        assert_eq!(run(&mut st, CHANGE, [0x2, 0x1]), 0);
        assert_eq!(run(&mut st, GET, [0, 0]), 0x0800_0001);
        // A worker thread has its own mask, starting clear.
        let worker = st.create_thread(0x2000, 0x1000, 0xA0, 0, 0);
        st.set_current(worker);
        assert_eq!(run(&mut st, GET, [0, 0]), 0, "worker starts clear");
        assert_eq!(run(&mut st, CHANGE, [0, 0x10]), 0);
        assert_eq!(run(&mut st, GET, [0, 0]), 0x10);
        st.set_current(crate::host_calls::MAIN_THID);
        assert_eq!(run(&mut st, GET, [0, 0]), 0x0800_0001, "main untouched");
    }

    /// Bits outside `SCE_KERNEL_VFP_EXCP_ALL` (the FPSCR cumulative
    /// bits and QC) and a bit named in both masks are refused, and a
    /// refused change leaves the mask as it was.
    #[test]
    fn vfp_exception_mask_refuses_foreign_and_overlapping_bits() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        assert_eq!(run(&mut st, CHANGE, [0, 0x80]), 0, "IDC is a real bit");
        for (clear, set) in [(0, 0x20), (0x40, 0), (0, 0x100), (0x1, 0x1), (0, u32::MAX)] {
            assert_eq!(
                run(&mut st, CHANGE, [clear, set]),
                INVALID_ARGUMENT,
                "clear={clear:#x} set={set:#x}"
            );
            assert_eq!(run(&mut st, GET, [0, 0]), 0x80, "mask unchanged");
        }
        // Every real bit at once is accepted.
        assert_eq!(run(&mut st, CHANGE, [0, 0x0800_009F]), 0);
        assert_eq!(run(&mut st, GET, [0, 0]), 0x0800_009F);
    }

    /// A callback delivery runs on a synthetic thread with no record: it
    /// sees a zero mask, a valid change succeeds but is discarded, and
    /// validation still applies.
    #[test]
    fn vfp_exception_mask_in_a_callback_delivery_is_zero_and_discarded() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        assert_eq!(run(&mut st, CHANGE, [0, 0x2]), 0, "owner sets DZC");
        st.set_current(0x7FFF_0000);
        assert_eq!(run(&mut st, GET, [0, 0]), 0, "callback sees zero");
        assert_eq!(run(&mut st, CHANGE, [0, 0x1]), 0, "valid change succeeds");
        assert_eq!(run(&mut st, GET, [0, 0]), 0, "and is discarded");
        assert_eq!(run(&mut st, CHANGE, [0, 0x20]), INVALID_ARGUMENT);
        st.set_current(crate::host_calls::MAIN_THID);
        assert_eq!(run(&mut st, GET, [0, 0]), 0x2, "owner mask untouched");
    }
}
