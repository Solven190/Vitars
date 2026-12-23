//! SceLibKernel: the user-facing clib (string/memory/print) plus process and
//! thread control. This is the module a plain C program leans on the most.
//!
//! Two shapes of handler live here:
//!   - Pure clib string/memory calls use `#[hostcall]`: a typed signature with
//!     the AAPCS marshalling generated (same as the sysmem handlers).
//!   - The `printf` family is VARIADIC, which the fixed-signature macro cannot
//!     express, so those are written by hand. They drive the shared C formatter
//!     ([`crate::vita::cfmt`]), which walks the variadic tail out of the core
//!     registers and stack (never the VFP file - variadic floats are promoted to
//!     double and passed in the integer sequence per AAPCS).
//!
//! `sceKernelExitProcess` is control flow, not a value call: it returns
//! [`SvcOutcome::Halt`] so the driver unwinds and stops the run cleanly (the
//! blob-free replacement for the cube's "halt on sceGxmTerminate" hack).

use crate::Ptr;
use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;
use crate::vita::cfmt;

/// Bound on an unbounded string read (strcmp), so a missing NUL cannot make us
/// scan the whole guest address space.
const MAX_STR: usize = 4096;

/// The SceUID reported for the implicit main thread (bring-up: one thread of
/// control, plus synchronously-run workers).
const MAIN_THREAD_ID: i32 = 0x40;

/// Diagnostic (`RUST_LOG=vitars::exit=debug`): when the guest calls
/// `sceKernelExitProcess`, dump the exit code, the immediate caller (LR), and a
/// window of the stack top. Return addresses saved on the stack (even words that
/// point into the code image) reveal the call chain that decided to quit, so the
/// deciding function can be disassembled. Zero cost when the log target is off.
pub(super) fn trace_exit(ctx: &mut GuestCtx, st: &VitaState) {
    if !tracing::enabled!(target: "vitars::exit", tracing::Level::DEBUG) {
        return;
    }
    macro_rules! exit_log {
        ($($arg:tt)*) => { tracing::debug!(target: "vitars::exit", $($arg)*) };
    }
    // The last serviced calls, tagged by thread, so the exiting (main) thread's final
    // decisions are legible apart from any worker's interleaved calls.
    let trace_len = st.capture.trace_len();
    // Optionally write the WHOLE thread-tagged trace to a file (VITARS_TRACE_FILE) so
    // the pre-exit decision region can be examined, not just the exit-machinery tail.
    if let Ok(path) = std::env::var("VITARS_TRACE_FILE") {
        let mut out = String::new();
        for (i, (nid, thid)) in st.capture.trace_iter().enumerate() {
            out.push_str(&format!("{i} t{thid:#x} {}\n", crate::nid::name(nid)));
        }
        let _ = std::fs::write(&path, out);
    }
    let start = trace_len.saturating_sub(30);
    exit_log!("last {} calls (idx thid name):", trace_len - start);
    for i in start..trace_len {
        let (nid, thid) = st.capture.trace_at(i).unwrap_or((0, 0));
        exit_log!("  {i} t{thid:#x} {}", crate::nid::name(nid));
    }
    let r0 = ctx.regs[0];
    let lr = ctx.regs[14];
    let sp = ctx.regs[13];
    exit_log!(
        "code={r0:#x} (r0={} signed) lr={lr:#010x} sp={sp:#010x}",
        r0 as i32
    );
    // r4..r12 ARE NOT MARSHALLED INTO A HOST CALL, so they are not printed as if they
    // were. The browser reads only the registers AAPCS lets a host call reach (arguments,
    // return, sp, lr, pc - see `NARROW_REGS`), and the callee-saved half stays in the guest's
    // own globals where the call is required to leave it. Printing zeros for them here would
    // read as a guest that had zeroed its saved registers, which is a different fault
    // entirely. `r1..r3` are argument lanes and ARE current.
    exit_log!(
        "r1..r3: {:08x?} (r4..r12 are not marshalled into a host call and are not shown)",
        &ctx.regs[1..4]
    );
    // Print stack words; flag any that fall inside the loaded code image (a plausible
    // return address, Thumb or ARM) so the manual backtrace is quick. The image spans
    // [base, base + ~5 MiB); use a generous 8 MiB window to stay title-agnostic.
    let base = ctx.base;
    let code_end = base.wrapping_add(0x0080_0000);
    for i in 0..48u32 {
        let a = sp.wrapping_add(i * 4);
        let v = ctx.read_u32(a);
        let tag = if v >= base && v < code_end {
            "  <- code?"
        } else {
            ""
        };
        exit_log!("  sp+{:<3} {a:#010x}: {v:#010x}{tag}", i * 4);
    }
}

/// SceUID sceKernelCreateThread(const char *name, SceKernelThreadEntry entry,
///     int initPriority, SceSize stackSize, SceUInt attr, int cpuAffinityMask,
///     const SceKernelThreadOptParam *option)
/// The last three args sit past r3 on the stack; `#[hostcall]` reads them there.
#[hostcall]
pub(super) fn create_thread(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    entry: Ptr,
    prio: i32,
    stack_size: u32,
    attr: u32,
    cpu: i32,
    _opt: Ptr,
) -> i32 {
    let thid = st.create_thread(entry.addr(), stack_size, prio, attr, cpu);
    // Thread names are the fastest way to identify a worker's purpose when diagnosing
    // a boot stall (RUST_LOG=vitars::thread=debug): a pure-poll thread's name
    // ("Online", "Sync", ...) names the subsystem the title is waiting on.
    if !name.is_null() {
        let raw = ctx.read_bytes(name.addr(), 32);
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let nm = String::from_utf8_lossy(&raw[..end]);
        tracing::debug!(target: "vitars::thread", thid, entry = format_args!("{:#010x}", entry.addr()), prio, cpu = format_args!("{cpu:#x}"), name = %nm, flip = st.flip_count(), "createThread");
        st.set_thread_name(thid, &nm);
    }
    thid
}

/// int sceKernelStartThread(SceUID thid, SceSize arglen, void *argp)
/// Under the preemptive scheduler the worker runs later, not synchronously, so the
/// argument block must be *snapshotted now*: the kernel copies `arglen` bytes from
/// `argp` to the new thread before it runs, and callers rely on that - `argp` is
/// almost always a stack temporary in the caller's frame that is reused (overwritten)
/// long before the worker reads it. Copy it into a stable heap buffer and hand the
/// worker that copy; without this the worker reads garbage for its argument.
pub(super) fn start_thread(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let thid = ctx.arg(0) as i32;
    let arglen = ctx.arg(1);
    let argp = ctx.arg(2);
    // Refused before the argument block is copied: a running thread is not started again
    // (see `VitaState::start_thread`), and the copy would be a leaked allocation per refusal.
    if st.thread_running(thid) {
        ctx.ret(crate::host_calls::SCE_KERNEL_ERROR_NOT_DORMANT);
        return SvcOutcome::Continue;
    }
    let arg_ptr = if arglen > 0 && argp != 0 {
        let bytes = ctx.read_bytes(argp, arglen as usize);
        let buf = st.galloc(arglen, 8);
        ctx.write_bytes(buf, &bytes);
        buf
    } else {
        argp
    };
    let preempt = match st.start_thread(thid, arglen, arg_ptr) {
        Ok(p) => p,
        Err(e) => {
            ctx.ret(e);
            return SvcOutcome::Continue;
        }
    };
    ctx.ret(0);
    // The real kernel switches to the just-started thread immediately when it
    // outranks us, running it until it blocks before we continue. Reschedule so the
    // scheduler picks the highest-priority runnable thread (the new one).
    if preempt {
        SvcOutcome::Reschedule
    } else {
        SvcOutcome::Continue
    }
}

/// int sceKernelWaitThreadEnd(SceUID thid, int *stat, SceUInt *timeout)
///
/// Single-thread model: the worker already ran (synchronously at start), so its
/// exit code is available immediately - write it through `stat` and succeed.
/// Preemptive: if the target is still running, park the caller
/// ([`SvcOutcome::Block`]) until it ends or the timeout expires; `stat` and
/// the remaining timeout are written at wake time through the stat-write
/// channel. A zero timeout polls.
pub(super) fn wait_thread_end(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    callback: bool,
) -> SvcOutcome {
    let thid = ctx.arg(0) as i32;
    let stat = ctx.arg(1);
    let timeout_ptr = ctx.arg(2);
    let timeout_us = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    ctx.ret(0);
    if callback
        && st.is_preemptive()
        && st.cb_wait_start_thread(thid, stat, timeout_us, timeout_ptr)
    {
        return SvcOutcome::Block;
    }
    if st.is_preemptive() && timeout_us == Some(0) && st.join_would_block(thid) {
        ctx.write_u32(timeout_ptr, 0);
        ctx.ret(crate::host_calls::SCE_KERNEL_ERROR_WAIT_TIMEOUT);
        return SvcOutcome::Continue;
    }
    if st.is_preemptive()
        && !st.join_block_timed(
            thid,
            stat,
            timeout_us.map(|t| st.now_us() + t as u64),
            timeout_ptr,
            callback,
        )
    {
        // Parked; the target is still running. `join_block` recorded the waiter and
        // its `stat` pointer, so the exit code is delivered when the target ends (the
        // handler cannot re-run at wake time - see `VitaState::take_stat_writes`).
        return SvcOutcome::Block;
    }
    // Either single-thread (worker already ran) or the target was already finished.
    let code = st.thread_exit_code(thid).unwrap_or(0);
    if stat != 0 {
        ctx.write_u32(stat, code);
    }
    SvcOutcome::Continue
}

/// The id `sceKernelGetThreadId` reports, as ONE definition.
///
/// Two things compute this - the handler below and the host-mirror snapshot - and a
/// second implementation of a value is exactly how the two answers drift apart with
/// nothing in the system to notice. `mirror_matches_its_handlers` holds them to this
/// function.
pub(crate) fn thread_id(st: &VitaState) -> i32 {
    if st.is_preemptive() {
        // A fiber reports the thread that ran it, because on hardware it executes on
        // that thread - only its stack differs. A job system that keys per-worker state
        // off the thread id would otherwise see a new worker at every switch.
        st.logical_thread(st.current_thread())
    } else {
        MAIN_THREAD_ID
    }
}

/// SceUID sceKernelGetThreadId(void)
/// Reports the running thread's id: the scheduler's `current` under preemption, or
/// a fixed main-thread id in the single-thread-of-control bring-up.
#[hostcall]
pub(super) fn get_thread_id(st: &mut VitaState) -> i32 {
    thread_id(st)
}

/// int sceKernelGetThreadExitStatus(SceUID thid, int *pExitStatus)
/// Writes the thread's exit code and succeeds; a never-finished or unknown thread
/// reports 0. (Single-thread: workers already ran to completion by the time this is
/// asked.)
#[hostcall]
pub(super) fn get_thread_exit_status(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    thid: i32,
    out: Ptr,
) -> i32 {
    let code = st.thread_exit_code(thid).unwrap_or(0);
    if !out.is_null() {
        ctx.write_u32(out.addr(), code);
    }
    0
}

/// SceUInt64 sceKernelGetProcessTimeWide(void)
/// The 64-bit process-runtime clock in microseconds. Returned in r0 (low)/r1 (high),
/// so it is hand-written rather than `#[hostcall]`. Uses the virtual monotonic clock.
pub(super) fn get_process_time(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    // sceKernelGetProcessTime(SceKernelSysClock *pClock): write the 64-bit virtual
    // monotonic process time (microseconds) to *pClock and return 0. Same clock the
    // wide form returns in registers.
    let t = st.now_us();
    let ptr = ctx.regs[0];
    ctx.write_u32(ptr, t as u32);
    ctx.write_u32(ptr.wrapping_add(4), (t >> 32) as u32);
    ctx.regs[0] = 0;
    SvcOutcome::Continue
}

/// SceInt32 sceKernelGetRemoteProcessTime(SceUID processId, SceKernelSysClock *pClock): the
/// process time of a process named by id. There is one process (`sceKernelGetProcessId`), so
/// it is [`get_process_time`] for that id and UNKNOWN_UID for any other.
pub(super) fn get_remote_process_time(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    const SCE_KERNEL_ERROR_UNKNOWN_UID: u32 = 0x8002_8001;
    let (pid, clock) = (ctx.regs[0] as i32, ctx.regs[1]);
    if pid != super::threadmgr::PROCESS_ID && pid != 0 {
        ctx.regs[0] = SCE_KERNEL_ERROR_UNKNOWN_UID;
    } else {
        let t = st.now_us();
        ctx.write_u32(clock, t as u32);
        ctx.write_u32(clock.wrapping_add(4), (t >> 32) as u32);
        ctx.regs[0] = 0;
    }
    SvcOutcome::Continue
}

pub(super) fn get_process_time_wide(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    // The virtual monotonic clock the scheduler advances (jumping over idle waits),
    // so a timed wait loop reads real elapsed time instead of a frozen value.
    let t = st.now_us();
    ctx.regs[0] = t as u32;
    ctx.regs[1] = (t >> 32) as u32;
    SvcOutcome::Continue
}

/// Byte size of a guest `SceKernelThreadInfo` and the offsets past its 32-byte
/// `name` array. Layout from vitasdk `psp2common/kernel/threadmgr.h`, which asserts
/// the total at 0x80: size, processId, name[32], attr, status, entry, stack,
/// stackSize, initPriority, currentPriority, initCpuAffinityMask,
/// currentCpuAffinityMask, currentCpuId, lastExecutedCpuId, waitType, waitId,
/// exitStatus, runClocks (64-bit), intrPreemptCount, threadPreemptCount,
/// threadReleaseCount, changeCpuCount, ...
const THREAD_INFO_SIZE: u32 = 0x80;
const THREAD_INFO_NAME: u32 = 8;
const THREAD_INFO_ATTR: u32 = 40;

/// The one CPU this scheduler runs guest threads on. Reported for both `currentCpuId`
/// and `lastExecutedCpuId`: there is a single baton, so a thread has only ever run
/// here, and saying so is more truthful than leaving the fields at a value that names
/// a core the thread never touched.
const ONLY_CPU_ID: u32 = 0;

/// int sceKernelGetCpuId(void)
///
/// The CPU the calling thread is running on: [`ONLY_CPU_ID`], the same id
/// [`get_thread_info`] reports as both current and last-executed.
#[hostcall]
pub(super) fn get_cpu_id(_st: &mut VitaState) -> u32 {
    ONLY_CPU_ID
}

/// int sceKernelGetThreadInfo(SceUID thid, SceKernelThreadInfo *info)
///
/// Fill the guest's thread-info struct. `thid` 0 is the calling thread. Everything
/// this kernel actually models is real (name, attributes, run status, entry, stack,
/// both priorities, affinity, exit status); the counters it does not model
/// (preemption/release tallies, wait type/id, accumulated run clocks) are written as
/// zero rather than left holding whatever the guest buffer had, so a title reading
/// them sees a defined value.
#[hostcall]
pub(super) fn get_thread_info(ctx: &mut GuestCtx, st: &mut VitaState, thid: i32, info: Ptr) -> i32 {
    match st.thread_info(thid) {
        Some(t) if info.addr() != 0 => {
            let addr = info.addr();
            let mut name = [0u8; 32];
            let bytes = t.name.as_bytes();
            let n = bytes.len().min(31); // keep the terminating NUL
            name[..n].copy_from_slice(&bytes[..n]);

            ctx.write_u32(addr, THREAD_INFO_SIZE);
            ctx.write_u32(addr + 4, PROCESS_ID as u32);
            ctx.write_bytes(addr + THREAD_INFO_NAME, &name);
            let f = |i: u32| addr + THREAD_INFO_ATTR + i * 4;
            ctx.write_u32(f(0), t.attr);
            ctx.write_u32(f(1), t.status);
            ctx.write_u32(f(2), t.entry);
            ctx.write_u32(f(3), t.stack_base);
            ctx.write_u32(f(4), t.stack_size as u32);
            ctx.write_u32(f(5), t.init_priority as u32);
            ctx.write_u32(f(6), t.current_priority as u32);
            ctx.write_u32(f(7), t.cpu_affinity as u32);
            ctx.write_u32(f(8), t.cpu_affinity as u32);
            ctx.write_u32(f(9), ONLY_CPU_ID); // currentCpuId
            ctx.write_u32(f(10), ONLY_CPU_ID); // lastExecutedCpuId
            ctx.write_u32(f(11), 0); // waitType
            ctx.write_u32(f(12), 0); // waitId
            ctx.write_u32(f(13), t.exit_status as u32);
            // runClocks (64-bit) then the four preempt/release/changeCpu counters and
            // the trailing notify-callback fields: not modelled, defined as zero.
            for i in 14..(THREAD_INFO_SIZE - THREAD_INFO_ATTR) / 4 {
                ctx.write_u32(f(i), 0);
            }
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID as i32,
    }
}

/// int _sceKernelGetThreadInfo(SceUID thread_id, SceKernelThreadInfo *info,
///     const _sceKernelGetThreadInfo_opt *opt)
///
/// The underscore spelling of the query above. The published declaration
/// requires the 0x8-byte opt block, whose `info_size` is the number of
/// bytes to copy to and from `info` and whose unused word is ignored.
/// Only the full [`THREAD_INFO_SIZE`] copy is answered: the partial and
/// oversized copy semantics are not published, so they are refused with
/// nothing written rather than guessed, as a null opt block is. A valid
/// call is the sce form exactly, unknown-id answer included.
pub(super) fn get_thread_info_underscore(ctx: &mut GuestCtx, st: &mut VitaState) {
    let opt = ctx.arg(2);
    if opt == 0 || ctx.read_u32(opt) != THREAD_INFO_SIZE {
        ctx.ret(SCE_KERNEL_ERROR_INVALID_ARGUMENT);
        return;
    }
    get_thread_info(ctx, st);
}

/// The single process this kernel runs, matching `sceKernelGetProcessId`.
const PROCESS_ID: i32 = 0x1000;

/// `SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID`.
const SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID: u32 = 0x8002_8021;

/// int sceKernelSendSignal(SceUID threadId)
///
/// Deliver one signal to a thread. Counted rather than latched, so a producer that
/// signals twice before the consumer runs does not lose one - a lost signal here is
/// exactly the hazard the primitive exists to avoid.
#[hostcall]
pub(super) fn send_signal(st: &mut VitaState, thid: i32) -> i32 {
    match st.send_signal(thid) {
        Ok(()) => 0,
        Err(e) => e as i32,
    }
}

/// int sceKernelWaitSignal(SceUInt32 unk0, SceUInt32 delay, SceUInt32 *timeout)
///
/// Consume one signal sent to the calling thread, parking until one arrives. The
/// first argument is unused by the kernel's own callers and the delay/timeout pair
/// arms a deadline exactly as the other timed waits do.
///
/// Under the single-thread bring-up there is no sibling to signal us, so an
/// unsatisfied wait cannot be made to succeed by waiting; it returns at once, which
/// is the same choice the other primitives make there.
pub(super) fn wait_signal(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    ctx.ret(0);
    let thid = st.current_thread();
    if st.take_signal(thid) || !st.is_preemptive() {
        SvcOutcome::Continue
    } else {
        st.signal_block();
        SvcOutcome::Block
    }
}

/// SceUInt32 sceKernelGetProcessTimeLow(void)
///
/// The low 32 bits of the same microsecond process clock the wide form returns. It is
/// a separate export rather than a convenience wrapper because callers use it for
/// cheap interval timing, and it must come off the SAME clock as the wide one or two
/// timings of the same interval disagree.
#[hostcall]
pub(super) fn get_process_time_low(st: &mut VitaState) -> u32 {
    st.now_us() as u32
}

/// The 16-byte OpenPSID this console reports. It is a per-console identifier, so
/// there is no "correct" value to reproduce - what matters is that it is STABLE
/// (a title keying save data or a local profile on it must see the same bytes on
/// every boot) and constant across runs, which determinism requires anyway. Titles
/// also reject an all-zero id as "not provisioned", so it is not zero.
const OPEN_PS_ID: [u8; 16] = [
    0x76, 0x69, 0x74, 0x61, 0x73, 0x6C, 0x6F, 0x70, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
];

/// int sceKernelGetOpenPsId(SceKernelOpenPsId *id)
#[hostcall]
pub(super) fn get_open_ps_id(ctx: &mut GuestCtx, out: Ptr) -> i32 {
    if out.is_null() {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    } else {
        ctx.write_bytes(out.addr(), &OPEN_PS_ID);
        0
    }
}

/// int sceSblACMgrIsGameProgram(SceBool *result), and the underscore
/// spelling `_sceSblACMgrIsGameProgram(int *result)` it wraps.
///
/// Whether the calling process is a game program, written through the
/// four-byte result: 1 here, the same fact `sceAppMgrIsGameProgram`
/// reports, since this runtime boots a retail game dump. A null result
/// pointer is the published refusal, 0x800F0916.
#[hostcall]
pub(super) fn sbl_acmgr_is_game_program(ctx: &mut GuestCtx, result: Ptr) -> i32 {
    if result.is_null() {
        0x800F_0916u32 as i32
    } else {
        ctx.write_u32(result.addr(), 1);
        0
    }
}

/// int _sceUlobjMgrRegisterLibultProtocolRevision(SceUInt32 revision)
///
/// FW 3.60 only validates the value and keeps no revision state: the
/// revision must be at least 0x01800000 and its low 16 bits must not
/// all be zero, and anything else is refused with
/// `SCE_KERNEL_ERROR_INVALID_ARGUMENT`. Nothing is registered, so a
/// valid revision succeeds every time it is presented.
#[hostcall]
pub(super) fn ulobj_register_protocol_revision(_st: &mut VitaState, revision: u32) -> i32 {
    if revision >= 0x0180_0000 && revision & 0xFFFF != 0 {
        0
    } else {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    }
}

/// int _sceUlobjMgrStopSupportingUserlevelObject(void)
///
/// Destroy the calling process's user-level object registry. No
/// registry exists in this runtime - starting one is unhandled, so
/// none can have been created - and FW 3.60 answers
/// `SCE_KERNEL_ERROR_INVALID_PID` for a process with no registry,
/// so every call answers that code and nothing is read or written.
#[hostcall]
pub(super) fn ulobj_stop_supporting_userlevel_object(_st: &mut VitaState) -> i32 {
    0x8002_9001u32 as i32
}

/// int sceSblQafManagerDeleteQafTokenForUser(void)
///
/// FW 3.60 does nothing in this export - it does not delete a legacy
/// QAF token - and always answers 0x80010058. There is no token state
/// to clear and nothing to validate, so every call answers the same.
#[hostcall]
pub(super) fn sbl_qaf_delete_token_for_user(_st: &mut VitaState) -> i32 {
    0x8001_0058u32 as i32
}

/// int _sceErrorHistoryGetError(SceUInt32 error_idx,
///     SceErrorHistoryInfo *info)
///
/// One of the ten error-history slots (0 newest, 9 oldest). No error
/// history exists in this runtime - posting an entry is unhandled, so
/// no slot can hold one - and FW 3.60 returns an empty slot as a
/// zero-filled 0x1B0-byte record. A NULL output or an index above 9
/// answers 0x80010016, and the invalid index still zero-fills a
/// non-NULL output before answering.
#[hostcall]
pub(super) fn error_history_get_error(ctx: &mut GuestCtx, error_idx: u32, info: Ptr) -> i32 {
    if info.is_null() {
        0x8001_0016u32 as i32
    } else {
        ctx.write_bytes(info.addr(), &[0u8; 0x1B0]);
        if error_idx > 9 {
            0x8001_0016u32 as i32
        } else {
            0
        }
    }
}

/// int _sceErrorHistoryUpdateSequenceInfo(
///     const SceErrorSequenceInfo *info, int zero)
///
/// Update the flags of the error-history entry matched by sequence_id
/// and time. No error history exists in this runtime - posting an
/// entry is unhandled, so no entry can match - and FW 3.60 answers
/// 0x80010016 for a NULL record, a nonzero reserved argument, and no
/// matching entry alike, so every call answers that code and nothing
/// is read or written.
#[hostcall]
pub(super) fn error_history_update_sequence_info(
    _st: &mut VitaState,
    _info: Ptr,
    _zero: i32,
) -> i32 {
    0x8001_0016u32 as i32
}

/// int _sceErrorHistoryClearError(int zero)
///
/// Clear the in-memory error history and remove its `vd0:` file. No
/// error history exists in this runtime - posting an entry is
/// unhandled and no `vd0:` history file is modelled - so the history
/// is already empty and FW 3.60's published answers are the whole
/// behaviour: 0 for the reserved argument 0, 0x80010016 for a
/// nonzero one, and nothing is read or written.
#[hostcall]
pub(super) fn error_history_clear_error(_st: &mut VitaState, zero: i32) -> i32 {
    if zero == 0 { 0 } else { 0x8001_0016u32 as i32 }
}

/// int _sceErrorHistorySetDefaultFormat(
///     const SceErrorDefaultFormat *format)
///
/// Install the default network status for error-history entries
/// posted later (`psp2/error.h` lines 124-134): the record is
/// the published eight-byte layout, an unvalidated
/// `network_status` word then an `enable` word that must be
/// exactly 1, and FW 3.60 answers 0x80010016 for a NULL record
/// or any other enable value and 0 on success, with no call to
/// disable the default once enabled. The status is recorded in
/// the runtime state for the posting path that consumes it,
/// and nothing is written in guest memory.
#[hostcall]
pub(super) fn error_history_set_default_format(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    format: Ptr,
) -> i32 {
    if format.is_null() || ctx.read_u32(format.addr().wrapping_add(4)) != 1 {
        0x8001_0016u32 as i32
    } else {
        st.error_history_default_network_status = Some(ctx.read_u32(format.addr()) as i32);
        0
    }
}

/// int sceLsdbClose(void)
///
/// Close the process's shared AppDB connection and release its model
/// helpers. The published wrapper returns 0, including when the
/// connection is already closed. No connection can be open in this
/// runtime - `sceLsdbOpen` is unhandled, so none can have been opened -
/// so every call is the already-closed case and answers 0, and nothing
/// is read or written.
#[hostcall]
pub(super) fn lsdb_close(_st: &mut VitaState) -> i32 {
    0
}

/// void sceShaccCgReleaseCompiler(void)
///
/// Release the shader compiler. The published declaration takes no
/// arguments and returns nothing. No compiler can exist in this
/// runtime - `sceShaccCgCompileProgram` is unhandled, so none can
/// have been created - so every call releases nothing and does
/// nothing a title can observe, like the debug LED invoke pair.
#[hostcall]
pub(super) fn shacccg_release_compiler() {}

/// int sceLsdbIconLayoutClose(void)
///
/// Decrement the icon-layout open count and release the INI context at
/// zero. The published header says calling this at open count zero
/// returns -1. The count cannot rise in this runtime -
/// `sceLsdbIconLayoutOpen` is unhandled, so no open can have succeeded -
/// so every call is the count-zero case and answers -1, and nothing is
/// read or written.
#[hostcall]
pub(super) fn lsdb_icon_layout_close(_st: &mut VitaState) -> i32 {
    -1
}

/// SceInt32 sceLsdbParseVersion(const SceLsdbString *version)
///
/// Parse an exact `NN.NN` version string: the four digits are returned
/// as one decimal integer (`01.04` is 104), and an invalid length,
/// digit or separator answers -1. The string object is the published
/// SceLsdbString layout - data pointer, then length excluding the
/// terminating NUL, then a reserved word that is not read - and
/// nothing is written. A missing string object or data reads as an
/// invalid length or digits in this memory model, so it answers the
/// same published -1.
#[hostcall]
pub(super) fn lsdb_parse_version(ctx: &mut GuestCtx, version: Ptr) -> i32 {
    if ctx.read_u32(version.addr().wrapping_add(4)) != 5 {
        -1
    } else {
        let data = ctx.read_u32(version.addr());
        let text = ctx.read_bytes(data, 5);
        let digit = |byte: u8| byte.is_ascii_digit().then(|| i32::from(byte - b'0'));
        match text.as_slice() {
            [a, b, b'.', c, d] => match (digit(*a), digit(*b), digit(*c), digit(*d)) {
                (Some(a), Some(b), Some(c), Some(d)) => a * 1000 + b * 100 + c * 10 + d,
                _ => -1,
            },
            _ => -1,
        }
    }
}

/// int sceLsdbQueryContextTestAndClearFlag(
///     SceLsdbQueryContext *context, SceBool clear)
///
/// Test the query-context AppInfo-change flag and optionally clear
/// it. The published header says every AppInfo observer event sets
/// the flag to 1, a nonzero `clear` atomically changes the exact
/// value 1 to 0, a zero `clear` only tests it, and a detached
/// context returns 0. No context can be attached in this runtime -
/// attaching one is unhandled, so no observer was ever registered
/// and no flag was ever set - so every call is the detached case
/// and answers 0, whatever context and clear value it carries, and
/// nothing is read or written.
#[hostcall]
pub(super) fn lsdb_query_context_test_and_clear_flag(
    _st: &mut VitaState,
    _context: Ptr,
    _clear: i32,
) -> i32 {
    0
}

/// SceLsdbQueryContext *sceLsdbQueryContextEnd(
///     SceLsdbQueryContext *context) and its End2 twin
///
/// Detach and release a query-context object. The published header
/// says both entry points perform the same cleanup as
/// `sceLsdbQueryContextClose` - unregister the context's internal
/// AppInfo observer, release its four-byte state object and set
/// `SceLsdbQueryContext::state` to NULL, succeeding when the
/// context is already detached - but return the context. No
/// context can be attached in this runtime - attaching one is
/// unhandled, so no observer was ever registered and no state
/// object was ever allocated - so every call is the detached
/// cleanup: the state word is cleared and the context pointer is
/// returned unchanged. A NULL context returns NULL and writes
/// nothing, as no error choice is published for it.
#[hostcall]
pub(super) fn lsdb_query_context_end(ctx: &mut GuestCtx, _st: &mut VitaState, context: Ptr) -> u32 {
    if !context.is_null() {
        ctx.write_u32(context.addr(), 0);
    }
    context.addr()
}

/// SceLsdbAppDatabase *sceLsdbAppDatabaseEnd(
///     SceLsdbAppDatabase *database) and its End2 twin
///
/// Release an AppDB wrapper's ownership token. The published
/// header says both entry points free a non-NULL token and return
/// the wrapper, and that they do not close the process's shared
/// AppDB or clear `SceLsdbAppDatabase::token`. No token can exist
/// in this runtime - allocating one is unhandled, so no wrapper
/// was ever initialized - so there is nothing to free, the shared
/// connection is already closed here, and every call returns the
/// wrapper unchanged with its token word intact. A NULL wrapper
/// returns NULL and writes nothing, as no error choice is
/// published for it.
#[hostcall]
pub(super) fn lsdb_app_database_end(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    database: Ptr,
) -> u32 {
    database.addr()
}

/// SceInt64 sceLsdbQueryGetConfigInt64(SceLsdbQueryContext *context,
///     SceUInt32 key, SceInt64 default_value)
///
/// Return a 64-bit config value, or the caller's default value when
/// the key is absent or the query context is detached. No context
/// can be attached in this runtime - attaching one is unhandled -
/// so every call is the detached case and answers the default
/// value unchanged, whatever context and key it carries, and
/// nothing is read or written. The 64-bit default arrives in the
/// even-aligned r2:r3 pair after the context and key words and
/// the answer goes in r0:r1; the hostcall macro cannot express a
/// 64-bit value, so it is marshalled by hand.
pub(super) fn lsdb_query_get_config_int64(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.regs[0] = ctx.arg(2);
    ctx.regs[1] = ctx.arg(3);
}

/// SceInt64 sceLsdbGetConfigInt64FromDatabase(
///     SceLsdbAppDatabase *database, SceUInt32 key,
///     SceInt64 default_value)
///
/// Return a 64-bit config value, or the caller's default value when
/// the key or the process's shared database is unavailable; the
/// wrapper does not select a separate connection. The shared AppDB
/// connection is already closed in this runtime and opening it is
/// unhandled, so every call is the unavailable case and answers
/// the default value unchanged, whatever wrapper and key it
/// carries, and nothing is read or written. The marshalling is
/// the query form's: the 64-bit default arrives in the
/// even-aligned r2:r3 pair and the answer goes in r0:r1.
pub(super) fn lsdb_get_config_int64_from_database(ctx: &mut GuestCtx, st: &mut VitaState) {
    lsdb_query_get_config_int64(ctx, st);
}

/// SceLsdbContentRatingCallback
/// sceLsdbSetContentRatingCallback(
///     SceLsdbContentRatingCallback callback)
///
/// Install the callback used when obtaining content-rating
/// information. The published header says the supplied callback is
/// stored process-wide and is also returned, and that the previous
/// callback is not returned. The callback address is recorded in
/// the runtime state for the rating query that consumes it, the
/// supplied value comes back unchanged, and nothing is read or
/// written in guest memory.
#[hostcall]
pub(super) fn lsdb_set_content_rating_callback(st: &mut VitaState, callback: u32) -> u32 {
    st.lsdb_content_rating_callback = callback;
    callback
}

/// SceUInt32 sceLsdbGetLiveAreaActivityDisabled(
///     SceLsdbAppInfo *app_info) and
/// int sceLsdbGetLiveAreaPreviewDisabled(SceLsdbAppInfo *app_info)
///
/// The two LiveArea disabled-flag getters (`psp2/lsdb.h` lines
/// 1875-1886 and 1912-1924): each answers its ATTRIBUTE bit (15
/// for LiveArea activities, 16 for the cached LiveArea preview)
/// as 0 or 1, and 0 when ATTRIBUTE is absent or not an integer.
/// No initialized AppInfo object can be obtained in this runtime
/// - every AppInfo producer is unhandled - so ATTRIBUTE is absent
/// on every reachable call and both getters answer 0, reading and
/// writing no guest memory.
#[hostcall]
pub(super) fn lsdb_livearea_disabled_flag(_st: &mut VitaState, _app_info: Ptr) -> u32 {
    0
}

/// SceInt64 sceLsdbGetParentalLevel(const SceLsdbAppInfo *app_info)
/// and SceInt64 sceLsdbGetBootable(const SceLsdbAppInfo *app_info)
///
/// The two AppInfo integer getters (`psp2/lsdb.h` lines 1865-1869):
/// each answers its field (PARENTAL_LEVEL, BOOTABLE), or -1 when
/// the field is absent or is not an integer. No initialized
/// AppInfo object can be obtained in this runtime - every AppInfo
/// producer is unhandled - so both fields are absent on every
/// reachable call and both getters answer -1, reading and writing
/// no guest memory. The 64-bit answer goes in r0:r1; the hostcall
/// macro cannot express a 64-bit value, so it is marshalled by
/// hand like the config-int64 getters.
pub(super) fn lsdb_parental_bootable(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.regs[0] = 0xFFFF_FFFF;
    ctx.regs[1] = 0xFFFF_FFFF;
}

/// SceInt64 sceLsdbGetExtendedMemoryMode(
///     const SceLsdbAppInfo *app_info) and
/// SceInt32 sceLsdbGetType(const SceLsdbAppInfo *app_info)
///
/// The extended-memory mode reads ATTRIBUTE bits 34 through 36
/// and answers 0 when ATTRIBUTE is absent or not an integer
/// (`psp2/lsdb.h` lines 1932-1947); the type is game_plugin's
/// application-type classification, and a missing game_plugin
/// interface or a failed interface call produces 0 (lines
/// 1841-1850). No initialized AppInfo object can be obtained in
/// this runtime - every AppInfo producer is unhandled - so
/// ATTRIBUTE is absent on every reachable call, and the runtime
/// has no game_plugin interface, so both getters answer 0,
/// reading and writing no guest memory. The mode is a 64-bit
/// answer in r0:r1 and the type a 32-bit answer in r0; the
/// hostcall macro cannot express a 64-bit value, so both words
/// are marshalled by hand like the config-int64 getters, which
/// also clears the caller-saved high word for the type answer.
pub(super) fn lsdb_extended_memory_type(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.regs[0] = 0;
    ctx.regs[1] = 0;
}

/// int sceLsdbIsLiveAreaActivitySupported(
///     const SceLsdbAppInfo *app_info)
///
/// The LiveArea activity support check (`psp2/lsdb.h` lines
/// 1896-1906): it answers 1 only when `sceLsdbGetType` returns
/// 1 and `sceLsdbGetLiveAreaActivityDisabled` returns 0, and 0
/// otherwise. The type getter answers 0 in this runtime - it
/// has no game_plugin interface, and a missing interface
/// produces 0 (lines 1841-1850) - so the type is never 1 and
/// the check answers 0 on every reachable call, reading and
/// writing no guest memory. The disabled flag also answers 0
/// here (ATTRIBUTE absent, lines 1875-1886), but the type
/// alone already decides the published composition.
#[hostcall]
pub(super) fn lsdb_is_livearea_activity_supported(_st: &mut VitaState, _app_info: Ptr) -> i32 {
    0
}

/// int sceLsdbAppInfoExists(SceLsdbAppDatabase *database,
///     const SceLsdbString *title_id) and
/// int sceLsdbQueryAppInfoExists(SceLsdbQueryContext *context,
///     const SceLsdbString *title_id)
///
/// The AppInfo existence checks (`psp2/lsdb.h` lines 1327-1331
/// and 1625-1629): each answers nonzero when a title has AppInfo
/// rows, and 0 rather than `SCE_LSDB_ERROR_INVALID_HANDLE` when
/// the AppDB is closed or the query context is detached. No
/// AppDB can be open in this runtime - `sceLsdbOpen` is
/// unhandled - and no context can be attached, because
/// `sceLsdbQueryContextOpen` is unhandled too, so every call is
/// the closed or detached case and answers 0, whatever wrapper,
/// context and title pointers it carries, reading and writing
/// no guest memory.
#[hostcall]
pub(super) fn lsdb_appinfo_exists(_st: &mut VitaState, _wrapper: Ptr, _title_id: Ptr) -> i32 {
    0
}

/// int sceLsdbAppDatabaseBeginTransaction(SceLsdbAppDatabase *database)
/// and int sceLsdbAppDatabaseEndTransaction(
///     SceLsdbAppDatabase *database,
///     SceInt32 database_version_or_rollback)
///
/// The AppDB transaction pair (`psp2/lsdb.h` lines 1504-1511 and
/// 1513-1533): each answers `SCE_LSDB_ERROR_INVALID_HANDLE` when
/// the database is not open. No AppDB can be open in this runtime
/// - `sceLsdbOpen` is unhandled - so every call is the not-open
/// case and answers that error, whatever wrapper pointer and
/// version or rollback value it carries, reading and writing no
/// guest memory.
#[hostcall]
pub(super) fn lsdb_app_database_transaction(
    _st: &mut VitaState,
    _wrapper: Ptr,
    _version_or_rollback: i32,
) -> i32 {
    0x8010_1003u32 as i32
}

/// int sceLsdbQueryContextOpen(SceLsdbQueryContext *context)
/// and int sceLsdbNewEventDatabaseOpen(
///     SceLsdbNewEventDatabase *database)
///
/// The AppDB attach pair (`psp2/lsdb.h` lines 1598-1612 and
/// 2144-2158): each attaches its wrapper to the process's
/// already-open shared AppDB and answers
/// `SCE_LSDB_ERROR_INVALID_HANDLE` when that shared AppDB is
/// not open. No AppDB can be open in this runtime -
/// `sceLsdbOpen` is unhandled - so every call is the not-open
/// case and answers that error, whatever wrapper pointer it
/// carries, reading and writing no guest memory.
#[hostcall]
pub(super) fn lsdb_attach(_st: &mut VitaState, _wrapper: Ptr) -> i32 {
    0x8010_1003u32 as i32
}

/// SceLsdbLiveAreaCompatibilityMode
/// sceLsdbGetLiveAreaCompatibilityMode(const char *title_id)
///
/// Select the LiveArea compatibility mode for a title
/// (`psp2/lsdb.h` lines 1950-1961): the default is
/// `SCE_LSDB_LIVEAREA_COMPATIBILITY_MODE_UNSPECIFIED` (1, line
/// 907), and FW 3.60 departs from it only for a title accepted
/// by the PSP compatibility layer, answering the on mode when
/// its plugin state is zero and the off mode only for a `jp`
/// NP country when that state is nonzero or unavailable. No
/// such title, layer or country configuration exists in this
/// runtime, so every call keeps the published default and
/// answers the unspecified mode, whatever title pointer it
/// carries, reading and writing no guest memory.
#[hostcall]
pub(super) fn lsdb_livearea_compatibility_mode(_st: &mut VitaState, _title_id: Ptr) -> i32 {
    1
}

/// int sceLsdbUnregisterAppInfoObserver(
///     SceLsdbAppInfoObserver *observer)
///
/// Unregister an AppInfo observer and clear its two fields
/// (`psp2/lsdb.h` lines 1563-1570): the observer record is the
/// published eight-byte layout (lines 186-190), a callback word
/// then a user-data word, it may already be empty, and the
/// published answer is 0. No observer can be registered in this
/// runtime - registering one is unhandled, so no registration
/// exists to remove - so every call is the already-empty case:
/// both fields are cleared and 0 is answered, and nothing past
/// the record is written. The header requires a non-NULL
/// observer and publishes no null answer, so a NULL observer
/// writes nothing and answers 0 here, stated plainly as the
/// model rather than a published rule.
#[hostcall]
pub(super) fn lsdb_unregister_app_info_observer(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    observer: Ptr,
) -> i32 {
    if !observer.is_null() {
        ctx.write_bytes(observer.addr(), &[0u8; 8]);
    }
    0
}

/// SceLsdbLiveAreaFrameItem *sceLsdbLiveAreaFrameGetItem(
///     const SceLsdbLiveAreaFrame *frame, SceSize index)
///
/// Return one indexed liveitem from a parsed frame, or NULL
/// (`psp2/lsdb.h` lines 2336-2337). The frame record is the
/// published 0x48-byte layout (lines 998-1011): its liveitem
/// vector pointer and count are the record's last-but-one
/// fields, at byte offsets 56 and 60 once the eight-byte
/// revision field's alignment is honoured, which is also the
/// only placement that reaches the published record size. An
/// index inside the count answers that vector entry unchanged
/// and every other index answers NULL, reading only the two
/// tail words and the selected entry and writing nothing. The
/// header publishes no null-frame answer, so a NULL frame
/// answers NULL here, stated plainly as the model rather than
/// a published rule.
#[hostcall]
pub(super) fn lsdb_livearea_frame_get_item(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    frame: Ptr,
    index: u32,
) -> u32 {
    if frame.is_null() || index >= ctx.read_u32(frame.addr().wrapping_add(60)) {
        0
    } else {
        let items = ctx.read_u32(frame.addr().wrapping_add(56));
        ctx.read_u32(items.wrapping_add(index.wrapping_mul(4)))
    }
}

/// int sceAVConfigMuteOn(void)
///
/// Turns mute on (`psp2/avconfig.h` lines 67-73): the published
/// answer is 0 on success and a negative value on error, and the
/// call takes no argument that could fail validation. The mute
/// state is recorded in the runtime state for the audio path that
/// consumes it, and nothing is read or written in guest memory.
#[hostcall]
pub(super) fn avconfig_mute_on(st: &mut VitaState) -> i32 {
    st.avconfig_mute_on = true;
    0
}

/// int sceSblQafMgrIsAllow*(void) and
/// int sceSblQafManagerIsAllowKernelDebugForUser(void)
///
/// The ten QA-flag queries (`psp2/sblqafmgr.h` lines 58-128): each
/// published answer is 1 when its QA flag bit is set and 0
/// otherwise (the NP-test query also reads the system NP-test
/// flag). No QAF token can be installed in this runtime - the
/// token install exports are unhandled - so no QA flag is ever set
/// and every query answers 0, reading and writing no guest memory.
#[hostcall]
pub(super) fn sbl_qaf_is_allow(_st: &mut VitaState) -> i32 {
    0
}

/// int sceCompatIsPocketStationTitle(void)
///
/// Check whether the current title is a PocketStation game. The
/// published header answers 1 when true, 0 when false and a
/// negative value on error. The title running in this runtime is
/// a Vita title: no PSP compatibility session is ever started
/// here, so the current title is never a PocketStation game and
/// every call answers 0, reading and writing nothing.
#[hostcall]
pub(super) fn compat_is_pocket_station_title(_st: &mut VitaState) -> i32 {
    0
}

/// int sceSblUsInformUpdateOngoing(SceUInt32 task,
///     SceUInt32 percentage)
///
/// Report that an update is ongoing. The published header forwards
/// both arguments unchanged to the registered system-root callback
/// and, with no callback registered, the call succeeds without
/// otherwise using the values. No system-root callback can be
/// registered in this runtime - no registration export is handled
/// and the modelled process is a retail game, not the system root -
/// so every call is the no-callback case and answers 0, whatever
/// task and percentage it carries, and nothing is read or written.
#[hostcall]
pub(super) fn sbl_us_inform_update_ongoing(
    _st: &mut VitaState,
    _task: u32,
    _percentage: u32,
) -> i32 {
    0
}

/// `SCE_KERNEL_ERROR_INVALID_ARGUMENT`.
const SCE_KERNEL_ERROR_INVALID_ARGUMENT: u32 = 0x8002_0005;
/// `SCE_KERNEL_ERROR_MODULEMGR_NOENT`: no loaded module covers the address.
const SCE_KERNEL_ERROR_MODULEMGR_NOENT: u32 = 0x8002_D082;

/// Guest `SceKernelModuleInfo` layout (vitasdk `psp2common/kernel/modulemgr.h`,
/// asserted there at 0x1B8): size, modid, modattr(u16), modver[2], module_name[28],
/// unk28, start/stop/exit entries, exidx/extab bounds, tlsInit + two sizes,
/// path[256], segments[4] (0x18 each), state.
const MODULE_INFO_SIZE: u32 = 0x1B8;
const MODULE_INFO_NAME: u32 = 12;
const MODULE_INFO_START_ENTRY: u32 = 44;
const MODULE_INFO_STOP_ENTRY: u32 = 48;
const MODULE_INFO_EXIT_ENTRY: u32 = 52;
const MODULE_INFO_EXIDX_TOP: u32 = 56;
const MODULE_INFO_EXIDX_BOTTOM: u32 = 60;
const MODULE_INFO_EXTAB_TOP: u32 = 64;
const MODULE_INFO_EXTAB_BOTTOM: u32 = 68;
const MODULE_INFO_TLS_INIT: u32 = 72;
const MODULE_INFO_TLS_INIT_SIZE: u32 = 76;
const MODULE_INFO_TLS_AREA_SIZE: u32 = 80;
const MODULE_INFO_PATH: u32 = 84;
const MODULE_INFO_SEGMENTS: u32 = MODULE_INFO_PATH + 256;
const SEGMENT_INFO_SIZE: u32 = 0x18;
/// `SceKernelModuleInfo::segments` is a fixed array of four.
const MODULE_INFO_MAX_SEGMENTS: usize = 4;
/// `SCE_KERNEL_MODULE_STATE_STARTED`: every module in the image was started before
/// the guest's main entry ran, which is the only state one can be observed in here.
const MODULE_STATE_STARTED: u32 = 1 | 4 | 8;

/// int sceKernelGetModuleInfoByAddr(const void *addr, SceKernelModuleInfo *info)
///
/// Identify the module a code or data address belongs to and describe it. This is how
/// a title turns a return address into "which module faulted" for its own crash
/// reporting, so the answer has to be the real module and the real segment bounds -
/// the linker records where each one was actually placed (see
/// [`crate::link::LoadedModule`]).
///
/// An address in no module (the heap, a thread stack, a memory block) is not an error
/// case to paper over: the kernel reports NOENT and so do we.
#[hostcall]
pub(super) fn get_module_info_by_addr(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    addr: Ptr,
    info: Ptr,
) -> i32 {
    write_module_info(ctx, st.module_by_addr(addr.addr()), info)
}

/// int sceKernelGetModuleInfo(SceUID uid, SceKernelModuleInfo *info)
///
/// Describe the module `uid` names: the same SceKernelModuleInfo
/// [`get_module_info_by_addr`] writes for an address in it, through the one
/// writer below, so the SceUID that query reports in its `modid` field (and
/// [`get_module_id_by_addr`] answers) round-trips back to the same
/// description. An id naming no loaded module is the same NOENT, and a null
/// info pointer the same invalid argument, as the by-address query answers.
#[hostcall]
pub(super) fn get_module_info(ctx: &mut GuestCtx, st: &mut VitaState, uid: i32, info: Ptr) -> i32 {
    write_module_info(ctx, st.module_by_uid(uid), info)
}

/// Write `found`'s SceKernelModuleInfo at `info`, or answer the module
/// queries' refusals: NOENT when nothing was found, invalid argument when
/// the info pointer is null.
fn write_module_info(
    ctx: &mut GuestCtx,
    found: Option<(i32, &crate::link::LoadedModule)>,
    info: Ptr,
) -> i32 {
    match found {
        Some((uid, m)) if info.addr() != 0 => {
            let base = info.addr();
            // The name field is 28 bytes and the path 256; both are NUL-terminated, and
            // the whole struct is written (not just the fields we know) so the guest
            // never reads its own stale buffer back as module state.
            let mut buf = vec![0u8; MODULE_INFO_SIZE as usize];
            let put = |buf: &mut [u8], off: u32, v: u32| {
                buf[off as usize..off as usize + 4].copy_from_slice(&v.to_le_bytes());
            };
            let put_str = |buf: &mut [u8], off: u32, cap: usize, s: &str| {
                let b = s.as_bytes();
                let n = b.len().min(cap - 1); // keep the terminating NUL
                buf[off as usize..off as usize + n].copy_from_slice(&b[..n]);
            };
            put(&mut buf, 0, MODULE_INFO_SIZE);
            put(&mut buf, 4, uid as u32);
            put_str(&mut buf, MODULE_INFO_NAME, 28, &m.name);
            put(&mut buf, MODULE_INFO_START_ENTRY, m.entry);
            put(&mut buf, MODULE_INFO_STOP_ENTRY, m.stop_entry);
            // No exit entry is recorded for a module here; it stays zero.
            put(&mut buf, MODULE_INFO_EXIT_ENTRY, 0);
            put(&mut buf, MODULE_INFO_EXIDX_TOP, m.exidx_top);
            put(&mut buf, MODULE_INFO_EXIDX_BOTTOM, m.exidx_bottom);
            put(&mut buf, MODULE_INFO_EXTAB_TOP, m.extab_top);
            put(&mut buf, MODULE_INFO_EXTAB_BOTTOM, m.extab_bottom);
            put(&mut buf, MODULE_INFO_TLS_INIT, m.tls_vaddr);
            put(&mut buf, MODULE_INFO_TLS_INIT_SIZE, m.tls_filesz);
            put(&mut buf, MODULE_INFO_TLS_AREA_SIZE, m.tls_memsz);
            // The module was loaded from the title's own directory; report the name as
            // its path, which is what a module loaded by the process shows.
            put_str(&mut buf, MODULE_INFO_PATH, 256, &m.name);
            for (i, &(vaddr, mem_size, file_size, exec, write)) in
                m.segments.iter().take(MODULE_INFO_MAX_SEGMENTS).enumerate()
            {
                let seg = MODULE_INFO_SEGMENTS + i as u32 * SEGMENT_INFO_SIZE;
                // `perms` is rwx in the low bits, in the usual ELF order.
                let perms = 4 | u32::from(write) << 1 | u32::from(exec);
                put(&mut buf, seg, SEGMENT_INFO_SIZE);
                put(&mut buf, seg + 4, perms);
                put(&mut buf, seg + 8, vaddr);
                put(&mut buf, seg + 12, mem_size);
                put(&mut buf, seg + 16, file_size);
            }
            put(&mut buf, MODULE_INFO_SIZE - 4, MODULE_STATE_STARTED);
            ctx.write_bytes(base, &buf);
            0
        }
        Some(_) => SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32,
        None => SCE_KERNEL_ERROR_MODULEMGR_NOENT as i32,
    }
}

/// SceUID sceKernelGetModuleIdByAddr(void *addr)
///
/// The module an address belongs to, named by the same SceUID
/// [`get_module_info_by_addr`] reports in its `modid` field: both answer
/// from the one segment lookup, so a title can turn an address into a
/// module id and back into that module's description. An address in no
/// module is the same NOENT the info query answers.
#[hostcall]
pub(super) fn get_module_id_by_addr(_ctx: &mut GuestCtx, st: &mut VitaState, addr: Ptr) -> i32 {
    match st.module_by_addr(addr.addr()) {
        Some((uid, _)) => uid,
        None => SCE_KERNEL_ERROR_MODULEMGR_NOENT as i32,
    }
}

/// `SCE_KERNEL_ERROR_MODULEMGR_NOENT` (`psp2/kernel/error.h`): no such module.
const SCE_KERNEL_ERROR_LOAD_MODULE_NOENT: u32 = 0x8002_D01C;

/// SceUID sceKernelLoadStartModule(const char *path, SceSize args, void *argp,
///                                 int flags, SceKernelLMOption *option, int *status)
///
/// Load a module file and start it. This engine has no kernel-module loader: the
/// modules a title runs are the ones the loader placed before its main entry, and
/// no path the guest names can be opened as one. So every path answers NOENT, the
/// code the kernel gives for a module file that is not there, and `*status` is
/// left alone - it only carries the start routine's return on success. A null
/// path is the caller's error.
#[hostcall]
pub(super) fn load_start_module(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    path: Ptr,
    _args: u32,
    _argp: Ptr,
    _flags: i32,
    _option: Ptr,
    _status: Ptr,
) -> i32 {
    if path.is_null() {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    } else {
        SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
    }
}

/// int sceKernelCallModuleExit(...)
///
/// Run the process's registered module-exit handlers. On hardware this is part of
/// shutting the process down: the kernel walks the loaded modules calling each
/// `module_stop`, and the process is torn down afterwards. Ending the run is exactly
/// what this engine's process teardown does, so it is reported as a clean halt rather
/// than allowed to return to a guest that expects never to be resumed.
pub(super) fn call_module_exit(ctx: &mut GuestCtx, _st: &mut VitaState) -> SvcOutcome {
    ctx.ret(0);
    tracing::info!(target: "vitars::exit", "sceKernelCallModuleExit - process teardown");
    SvcOutcome::Halt
}

/// void __sce_aeabi_idiv0(int return_value) / long long __sce_aeabi_ldiv0(long long)
///
/// The ARM EABI division-by-zero hook: the compiler's `__aeabi_idiv`/`__aeabi_ldiv`
/// call it when the divisor is zero, passing the value the division will yield, and
/// the default implementation RETURNS THAT VALUE UNCHANGED (a hook exists so a program
/// can raise SIGFPE instead; the SCE runtime's does not). The value is already in
/// r0 (and r0:r1 for the long form) on entry, so returning is the whole behaviour -
/// and it must not be clobbered, which is why this writes no return value at all.
pub(super) fn aeabi_div0(_ctx: &mut GuestCtx, _st: &mut VitaState) -> SvcOutcome {
    SvcOutcome::Continue
}

/// `__aeabi_idiv` / `__aeabi_uidiv` and their `divmod` forms, as exported
/// by SceLibKernel and SceSysmem: the compiler's
/// integer division on a core with no hardware divide. The quotient truncates
/// toward zero and the remainder takes the dividend's sign; `INT_MIN / -1`
/// wraps. A zero divisor yields the RTABI div0 value the default
/// [`aeabi_div0`] hook returns unchanged - 0 for a zero dividend, otherwise
/// the type's extreme on the dividend's side - with the dividend itself as
/// the remainder.
pub(super) fn aeabi_idiv(ctx: &mut GuestCtx, signed: bool, divmod: bool) {
    let (a, b) = (ctx.regs[0], ctx.regs[1]);
    let (quot, rem) = if signed {
        let (a, b) = (a as i32, b as i32);
        if b == 0 {
            let quot = match a.cmp(&0) {
                std::cmp::Ordering::Greater => i32::MAX,
                std::cmp::Ordering::Less => i32::MIN,
                std::cmp::Ordering::Equal => 0,
            };
            (quot as u32, a as u32)
        } else {
            (a.wrapping_div(b) as u32, a.wrapping_rem(b) as u32)
        }
    } else {
        match a.checked_div(b) {
            Some(quot) => (quot, a % b),
            None => (if a == 0 { 0 } else { u32::MAX }, a),
        }
    };
    ctx.regs[0] = quot;
    if divmod {
        ctx.regs[1] = rem;
    }
}

/// `__aeabi_ldivmod` / `__aeabi_uldivmod`, as exported by SceLibKernel
/// and SceSysmem: the 64-bit form. The dividend is
/// r0:r1 and the divisor r2:r3; the quotient returns in r0:r1 and the
/// remainder in r2:r3, with the same truncation, wrap and div0 rules as
/// [`aeabi_idiv`].
pub(super) fn aeabi_ldivmod(ctx: &mut GuestCtx, signed: bool) {
    let a = (ctx.regs[0] as u64) | ((ctx.regs[1] as u64) << 32);
    let b = (ctx.regs[2] as u64) | ((ctx.regs[3] as u64) << 32);
    let (quot, rem) = if signed {
        let (a, b) = (a as i64, b as i64);
        if b == 0 {
            let quot = match a.cmp(&0) {
                std::cmp::Ordering::Greater => i64::MAX,
                std::cmp::Ordering::Less => i64::MIN,
                std::cmp::Ordering::Equal => 0,
            };
            (quot as u64, a as u64)
        } else {
            (a.wrapping_div(b) as u64, a.wrapping_rem(b) as u64)
        }
    } else {
        match a.checked_div(b) {
            Some(quot) => (quot, a % b),
            None => (if a == 0 { 0 } else { u64::MAX }, a),
        }
    };
    ctx.regs[0] = quot as u32;
    ctx.regs[1] = (quot >> 32) as u32;
    ctx.regs[2] = rem as u32;
    ctx.regs[3] = (rem >> 32) as u32;
}

// 64-bit pair in r0:r1 / r2:r3, little-endian halves.
fn aeabi_pair(ctx: &GuestCtx, lo: usize) -> u64 {
    (ctx.regs[lo] as u64) | ((ctx.regs[lo + 1] as u64) << 32)
}

fn aeabi_ret_pair(ctx: &mut GuestCtx, value: u64) {
    ctx.regs[0] = value as u32;
    ctx.regs[1] = (value >> 32) as u32;
}

/// `__aeabi_lmul`, as exported by SceLibKernel and SceSysmem: the
/// wrapping 64-bit product of r0:r1 and r2:r3.
pub(super) fn aeabi_lmul(ctx: &mut GuestCtx) {
    let product = aeabi_pair(ctx, 0).wrapping_mul(aeabi_pair(ctx, 2));
    aeabi_ret_pair(ctx, product);
}

/// `__aeabi_llsl` / `llsr` / `lasr`, as exported by SceLibKernel and
/// SceSysmem: shift r0:r1 by the count in r2. A
/// count of 64 or more shifts the value out entirely (a negative count
/// reads as a huge one and does the same); `lasr` keeps the sign.
pub(super) fn aeabi_lshift(ctx: &mut GuestCtx, left: bool, arithmetic: bool) {
    let value = aeabi_pair(ctx, 0);
    let count = ctx.regs[2];
    let shifted = if count >= 64 {
        if arithmetic && (value as i64) < 0 {
            u64::MAX
        } else {
            0
        }
    } else if left {
        value << count
    } else if arithmetic {
        ((value as i64) >> count) as u64
    } else {
        value >> count
    };
    aeabi_ret_pair(ctx, shifted);
}

/// `__aeabi_lcmp` / `ulcmp`, as exported by SceLibKernel and
/// SceSysmem: compare r0:r1 with r2:r3, returning -1, 0
/// or 1 in r0.
pub(super) fn aeabi_lcmp(ctx: &mut GuestCtx, signed: bool) {
    let (a, b) = (aeabi_pair(ctx, 0), aeabi_pair(ctx, 2));
    let ordering = if signed {
        (a as i64).cmp(&(b as i64))
    } else {
        a.cmp(&b)
    };
    ctx.regs[0] = match ordering {
        std::cmp::Ordering::Less => u32::MAX,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
}

/// `__aeabi_f2lz` / `f2ulz` / `d2lz` / `d2ulz`: convert to a 64-bit
/// integer in r0:r1, truncating toward zero; NaN yields 0 and an
/// out-of-range value saturates at the type's extreme. The RTABI passes
/// the float's bits in r0 and the double's in r0:r1, in core registers
/// even under the VFP procedure call standard.
pub(super) fn aeabi_float_to_long(ctx: &mut GuestCtx, double: bool, signed: bool) {
    let value = if double {
        let v = f64::from_bits(aeabi_pair(ctx, 0));
        if signed { v as i64 as u64 } else { v as u64 }
    } else {
        let v = f32::from_bits(ctx.regs[0]);
        if signed { v as i64 as u64 } else { v as u64 }
    };
    aeabi_ret_pair(ctx, value);
}

/// void *sceKernelGetTLSAddr(int key)
/// Returns this thread's storage slot for `key`, word `key` of a stable zero-initialized
/// per-thread array (see [`VitaState::tls_addr_of`]).
#[hostcall]
pub(super) fn get_tls_addr(st: &mut VitaState, key: u32) -> u32 {
    tls_slot_or_null(st.tls_addr(key), "sceKernelGetTLSAddr", 0, key)
}

/// void *sceKernelGetThreadTLSAddr(SceUID thid, int key)
#[hostcall]
pub(super) fn get_thread_tls_addr(st: &mut VitaState, thid: i32, key: u32) -> u32 {
    tls_slot_or_null(
        st.tls_addr_of(thid, key),
        "sceKernelGetThreadTLSAddr",
        thid,
        key,
    )
}

/// A key with no slot gets NULL, which is the kernel's answer to a bad key - said LOUDLY, once,
/// because a title that dereferences it faults somewhere that no longer names the call. Not a
/// FATAL: both calls stay on the fast `cont!` path (they are among the hottest a title makes).
fn tls_slot_or_null(slot: Option<u32>, name: &str, thid: i32, key: u32) -> u32 {
    slot.unwrap_or_else(|| {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::error!(
                target: "vitars::err",
                "{name}(thid={thid:#x}, key={key:#x}): NO SLOT - keys run 0..={:#x} (or guest memory ran                  out allocating the thread's slot array). Returned NULL; a fault that follows is this call",
                crate::host_calls::TLS_KEY_MAX
            );
        }
        0
    })
}

/// int sceKernelGetRandomNumber(void *buf, SceSize size)
/// Fills `buf` from the world's random source - the same one every other random
/// read goes through, so a recorded run replays the same bytes.
#[hostcall]
pub(super) fn get_random_number(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    buf: Ptr,
    size: u32,
) -> i32 {
    if buf.addr() == 0 && size > 0 {
        -1
    } else {
        let mut bytes = vec![0u8; size.min(64 * 1024) as usize];
        st.world.fill_random(&mut bytes);
        ctx.write_bytes(buf.addr(), &bytes);
        0
    }
}

/// int _sceKernelGetRandomNumber(void *dst, SceSize length,
///                                const SceKernelGetRandomNumberParam *param)
///
/// The raw form behind the sce wrapper, which sets both sizes equal: generate
/// `length` bytes (at most 0x40) from the same random source, copy
/// `param.dst_size` of them (also at most 0x40) to `dst`, and zero-fill any
/// part of `dst_size` past `length`. The parameter block's reserved word is
/// ignored. A refused call writes nothing and consumes no random bytes.
#[hostcall]
pub(super) fn get_random_number_underscore(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    buf: Ptr,
    length: u32,
    param: Ptr,
) -> i32 {
    let dst_size = if param.addr() == 0 { u32::MAX } else { ctx.read_u32(param.addr()) };
    if length > 0x40 || dst_size > 0x40 || (buf.addr() == 0 && dst_size > 0) {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    } else {
        let mut bytes = vec![0u8; length as usize];
        st.world.fill_random(&mut bytes);
        let mut out = vec![0u8; dst_size as usize];
        let n = bytes.len().min(out.len());
        out[..n].copy_from_slice(&bytes[..n]);
        ctx.write_bytes(buf.addr(), &out);
        0
    }
}

/// `SCE_KERNEL_MSG_PIPE_MODE_*` bits of a send/receive's mode word, as a fighting title's own call sites
/// use them (a FULL receive of one 4-byte message that dereferences what it got with no
/// error check; a send of mode `0x11` from a path that must not stall). The low bit asks for
/// the WHOLE size (FULL) rather than whatever is there (ASAP), and `0x10` is DONT_WAIT.
const MPP_MODE_FULL: u32 = 0x01;
const MPP_MODE_DONT_WAIT: u32 = 0x10;
/// `SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID` (`psp2/kernel/error.h`).
const SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID: u32 = 0x8002_8221;

/// SceUID sceKernelCreateMsgPipe(const char *name, int type, int attr, unsigned int bufSize, void *opt)
/// A byte FIFO between threads. Receives BLOCK (see [`msg_pipe_receive`]); sends always
/// complete at once, because the buffer is not bounded here - a sender that relies on a full
/// pipe parking it is not modelled, and would show up as a pipe that only ever grows.
pub(super) fn msg_pipe_create(ctx: &mut GuestCtx, st: &mut VitaState) {
    let name = if ctx.arg(0) == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, ctx.arg(0))
    };
    let uid = st.new_uid();
    st.msg_pipe_create(uid, &name, ctx.arg(2), ctx.arg(3));
    ctx.ret(uid as u32);
}

/// SceUID sceKernelOpenMsgPipe(const char *name)
///
/// Resolve an existing openable message pipe by name; it does NOT create one, as
/// for every other sync family. A name that names nothing is refused with
/// UNKNOWN_MSG_PIPE_ID.
pub(super) fn msg_pipe_open(ctx: &mut GuestCtx, st: &mut VitaState) {
    let name = if ctx.arg(0) == 0 {
        String::new()
    } else {
        super::iofilemgr::read_cstr(ctx, ctx.arg(0))
    };
    ctx.ret(
        st.open_msg_pipe(&name)
            .map_or(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID, |uid| uid as u32),
    );
}

/// int sceKernelDeleteMsgPipe(SceUID uid)
///
/// Ends the creating UID; opened UIDs keep the pipe live. When it was the
/// last UID, a receiver still parked is woken with
/// `SCE_KERNEL_ERROR_WAIT_DELETE`, as for every other deleted waitable here.
pub(super) fn msg_pipe_delete(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let canonical = st.sync_canonical(uid);
    ctx.ret(match st.delete_msg_pipe(uid) {
        Some(true) => {
            st.msgpipe_release(canonical, crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE);
            0
        }
        Some(false) => 0,
        None => SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID,
    });
}

/// int sceKernelCloseMsgPipe(SceUID uid)
///
/// Close ends an opened UID, as for every other sync family; ending the
/// last UID destroys the pipe and releases its receivers. An id naming no
/// pipe, or the creating UID, is refused with UNKNOWN_MSG_PIPE_ID.
pub(super) fn msg_pipe_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    ctx.ret(if st.close_msg_pipe(uid) {
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
    });
}

/// Layout of `SceKernelMppInfo`: `{ size, mppId, name[32], attr, bufSize,
/// freeSize, numSendWaitThreads, numReceiveWaitThreads }` - 0x3C bytes.
const MSG_PIPE_INFO_SIZE: u32 = 0x3C;
const MSG_PIPE_INFO_NAME: u32 = 8;
const MSG_PIPE_INFO_ATTR: u32 = 40;

/// int sceKernelGetMsgPipeInfo(SceUID uid, SceKernelMppInfo *info)
///
/// The [`super::sync::get_sema_info`] shape: creation name, attr and bufSize
/// plus live free space and receive waiters. Senders never park here (the
/// buffer is unbounded, see [`msg_pipe_create`]), so the send-wait count is a
/// true 0 and freeSize floors at 0 once buffered bytes pass bufSize. An id
/// naming no pipe, or a NULL info, is refused with UNKNOWN_MSG_PIPE_ID, as
/// for the other sync families' info calls.
pub(super) fn msg_pipe_info(ctx: &mut GuestCtx, st: &mut VitaState) {
    let (uid, info) = (ctx.arg(0) as i32, ctx.arg(1));
    let code = match st.msg_pipe_info(uid) {
        Some((name, attr, buf_size, free_size, receive_waiters)) if info != 0 => {
            let mut name_buf = [0u8; 32];
            let bytes = name.as_bytes();
            let n = bytes.len().min(31);
            name_buf[..n].copy_from_slice(&bytes[..n]);
            ctx.write_u32(info, MSG_PIPE_INFO_SIZE);
            ctx.write_u32(info + 4, uid as u32);
            ctx.write_bytes(info + MSG_PIPE_INFO_NAME, &name_buf);
            ctx.write_u32(info + MSG_PIPE_INFO_ATTR, attr);
            ctx.write_u32(info + MSG_PIPE_INFO_ATTR + 4, buf_size);
            ctx.write_u32(info + MSG_PIPE_INFO_ATTR + 8, free_size);
            ctx.write_u32(info + MSG_PIPE_INFO_ATTR + 12, 0);
            ctx.write_u32(info + MSG_PIPE_INFO_ATTR + 16, receive_waiters);
            0
        }
        _ => SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID,
    };
    ctx.ret(code);
}

/// `SCE_KERNEL_BACKTRACE_MODE_DONT_EXCEED` (henkaku wiki, SceKernelModulemgr): stop at the end
/// of the buffer and return SCE_OK instead of the stack depth.
const BACKTRACE_MODE_DONT_EXCEED: i32 = 0x2;
/// `SceKernelCallFrame`: `{ sp, pc }`, 8 bytes.
const CALL_FRAME_SIZE: u32 = 8;

/// SceInt32 sceKernelBacktraceSelf(SceKernelCallFrame *pCallFrameBuffer, SceSize numBytesBuffer,
///                                 SceUInt32 *pNumReturn, SceInt32 mode)
///
/// The henkaku wiki's prototype: walk the calling thread's stack into `{ sp, pc }` frames, put
/// how many were filled in `*pNumReturn`, and return the call-stack depth - or SCE_OK under
/// DONT_EXCEED. The one title seen calling it prints the frames' `pc` words into a crash report
/// on its fatal out-of-memory path, after checking the return is positive.
///
/// ONE FRAME, BECAUSE ONE FRAME IS ALL THAT IS KNOWN. The console unwinds through each
/// module's ARM exception-index tables; this engine runs the guest as recompiled code whose
/// frames the host cannot walk, and parses no unwind tables. What it DOES know exactly is the
/// innermost frame: the caller's stack pointer and the address the call returns to (`sp` and
/// `lr` at the call). So that frame is reported, and the depth is reported as 1 - a short
/// stack, never a frame read off a guessed stack word. (`guest_return_trail` is that guess,
/// and it stays a diagnostic.)
pub(super) fn backtrace_self(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let (buf, size, pnum, mode) = (ctx.arg(0), ctx.arg(1), ctx.arg(2), ctx.arg(3) as i32);
    // The published buffer rules, as [`backtrace_impl`] applies them: a
    // null buffer only with zero size, a non-null buffer holding at
    // least one frame, and an optional frame-count pointer.
    if (buf == 0 && size != 0) || (buf != 0 && size < CALL_FRAME_SIZE) {
        ctx.ret(SCE_KERNEL_ERROR_INVALID_ARGUMENT);
        return;
    }
    if buf != 0 {
        let (sp, lr) = (ctx.regs[13], ctx.regs[14]);
        ctx.write_u32(buf, sp);
        ctx.write_u32(buf + 4, lr);
    }
    if pnum != 0 {
        ctx.write_u32(pnum, u32::from(buf != 0));
    }
    ctx.ret(if mode & BACKTRACE_MODE_DONT_EXCEED != 0 {
        0
    } else {
        1
    });
}

/// How far a [`backtrace`] scan walks up a thread's stack, in words (1 MiB). A
/// real stack is far shallower; the bound is there so a stack pointer that points
/// somewhere odd cannot turn a diagnostic call into a walk over the whole region.
const BACKTRACE_SCAN_WORDS: u32 = 262_144;

/// SceInt32 sceKernelBacktrace(SceUID thread_id, SceKernelCallFrame *call_frame_buffer,
///                             SceSize num_bytes_buffer, SceUInt32 *num_frames, SceInt32 mode)
///
/// Walk a thread's stack into `{ sp, pc }` frames, put how many were filled in
/// `*num_frames`, and return the call-stack depth - or SCE_OK under DONT_EXCEED
/// (`psp2/kernel/libkernel.h`, `psp2common/kernel/backtrace.h`). `thread_id` 0 is
/// the calling thread; any other id must be a thread this kernel knows, or the call
/// reports UNKNOWN_THREAD_ID. A NULL buffer is allowed when `num_bytes_buffer` is
/// 0; a non-NULL buffer must hold at least one frame.
///
/// A STACK SCAN, NOT AN UNWIND. The console unwinds through each module's ARM
/// exception-index tables; this engine runs the guest as recompiled code whose
/// frames the host cannot walk, and parses no unwind tables. The scan is the shape
/// `sceKernelBacktraceSelf` uses: every word in the code range, innermost
/// first - a set of candidates ordered by depth, not proof, and a stale slot can
/// appear. The code range here is the whole loaded image (`IMAGE_BASE` to the top
/// of the guest region), not the profiler's `CALLSITE_CODE_RANGE`: a title's own
/// `.text` starts at `IMAGE_BASE` (0x81000000), and the profiler's window starts a
/// megabyte above it, so it would miss the title's own frames. `mode`'s KERNEL bit
/// is ignored: there is no kernel-mode stack here to unwind. The
/// depth returned is the total found in the scanned window, even when the buffer
/// holds fewer frames - that is what the header promises.
pub(super) fn backtrace(ctx: &mut GuestCtx, st: &mut VitaState) {
    backtrace_impl(
        ctx,
        st,
        ctx.arg(0) as i32,
        ctx.arg(1),
        ctx.arg(2),
        ctx.arg(3),
        ctx.arg(4) as i32,
    );
}

/// SceInt32 _sceKernelBacktrace(SceUID thread_id, SceKernelCallFrame *call_frame_buffer,
///                               SceSize num_bytes_buffer, const SceBacktraceArgs *args)
///
/// The underscore spelling of the walk above. The published declaration
/// requires the 0x10-byte args block, whose num_frames (which may be null)
/// and mode are the sce form's last two arguments and whose reserved words
/// are unused, so a null args block is refused and a valid call is the sce
/// form exactly.
pub(super) fn backtrace_underscore(ctx: &mut GuestCtx, st: &mut VitaState) {
    let args = ctx.arg(3);
    if args == 0 {
        ctx.ret(SCE_KERNEL_ERROR_INVALID_ARGUMENT);
        return;
    }
    let (pnum, mode) = (ctx.read_u32(args), ctx.read_u32(args + 4) as i32);
    backtrace_impl(
        ctx,
        st,
        ctx.arg(0) as i32,
        ctx.arg(1),
        ctx.arg(2),
        pnum,
        mode,
    );
}

fn backtrace_impl(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    thread_id: i32,
    buf: u32,
    size: u32,
    pnum: u32,
    mode: i32,
) {
    if (buf == 0 && size != 0) || (buf != 0 && size < CALL_FRAME_SIZE) {
        ctx.ret(SCE_KERNEL_ERROR_INVALID_ARGUMENT);
        return;
    }
    let Some((stack_base, stack_top)) = st.thread_stack_bounds(thread_id) else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID);
        return;
    };
    let current = thread_id == 0 || thread_id == st.current_thread();
    // The calling thread's scan starts at its live stack pointer; another
    // thread's saved pointer is not kept, so its whole stack is scanned.
    let scan_from = if current { ctx.regs[13] } else { stack_base };
    let code_lo = crate::link::IMAGE_BASE;
    let code_hi = st.base.wrapping_add(st.mem_bytes);
    let capacity = size / CALL_FRAME_SIZE;
    let mut depth: u32 = 0;
    let mut addr = scan_from;
    let mut words: u32 = 0;
    while addr < stack_top && words < BACKTRACE_SCAN_WORDS {
        let v = ctx.read_u32(addr);
        if (code_lo..code_hi).contains(&v) {
            if depth < capacity && buf != 0 {
                ctx.write_u32(buf + depth * CALL_FRAME_SIZE, addr);
                ctx.write_u32(buf + depth * CALL_FRAME_SIZE + 4, v);
            }
            depth += 1;
        }
        addr = addr.wrapping_add(4);
        words += 1;
    }
    if pnum != 0 {
        ctx.write_u32(pnum, depth.min(capacity));
    }
    ctx.ret(if (mode & BACKTRACE_MODE_DONT_EXCEED) != 0 {
        0
    } else {
        depth
    });
}

/// `SCE_KERNEL_ERROR_WAIT_CANCEL` (`psp2/kernel/error.h`): the wait was cancelled.
const SCE_KERNEL_ERROR_WAIT_CANCEL: u32 = 0x8002_8007;

/// int sceKernelCancelMsgPipe(SceUID uid, int *psend, int *precv)
///
/// Releases every thread waiting on the pipe with `SCE_KERNEL_ERROR_WAIT_CANCEL` and reports
/// how many were waiting to send and to receive (`psp2/kernel/threadmgr/msgpipe.h`; either
/// pointer may be NULL). Senders never park here - the buffer is unbounded, see
/// [`msg_pipe_create`] - so the send count is a true 0, and the receive count is the receivers
/// actually woken. The pipe's buffered bytes are discarded, which is what a cancel does to the
/// PSP kernel's message pipe this one descends from: the pipe is left as freshly created.
pub(super) fn msg_pipe_cancel(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let (psend, precv) = (ctx.arg(1), ctx.arg(2));
    let code = match st.msg_pipe_mut(uid) {
        None => SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID,
        Some(pipe) => {
            pipe.clear();
            let woken = st.msgpipe_release(uid, SCE_KERNEL_ERROR_WAIT_CANCEL);
            if psend != 0 {
                ctx.write_u32(psend, 0);
            }
            if precv != 0 {
                ctx.write_u32(precv, woken);
            }
            0
        }
    };
    ctx.ret(code);
}

/// int sceKernelSendMsgPipe(SceUID uid, const void *buf, unsigned int size, int mode, unsigned int *result, unsigned int *timeout)
///
/// Appends the bytes, then hands them to any receiver parked on the pipe.
pub(super) fn msg_pipe_send(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let (buf, size, result) = (ctx.arg(1), ctx.arg(2), ctx.arg(4));
    let Some(pipe) = st.msg_pipe_mut(uid) else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        return;
    };
    let bytes = ctx.read_bytes(buf, size as usize);
    pipe.extend(bytes);
    if result != 0 {
        ctx.write_u32(result, size);
    }
    st.msgpipe_service(ctx, uid);
    ctx.ret(0);
}

/// int sceKernelReceiveMsgPipe(SceUID uid, void *buf, unsigned int size, int mode, unsigned int *result, unsigned int *timeout)
/// int sceKernelTryReceiveMsgPipe(SceUID uid, void *buf, unsigned int size, int mode, unsigned int *result)
///
/// Satisfied at once when the pipe holds what the mode asks for (FULL: `size` bytes; ASAP:
/// any). Otherwise the TRY form, a DONT_WAIT mode, or the single-thread model report
/// WAIT_TIMEOUT with nothing received; the blocking form PARKS until a send satisfies it
/// (or its `*timeout`, in microseconds, passes).
pub(super) fn msg_pipe_receive(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    try_form: bool,
) -> SvcOutcome {
    let uid = ctx.arg(0) as i32;
    let (buf, size, mode, result) = (ctx.arg(1), ctx.arg(2), ctx.arg(3), ctx.arg(4));
    let timeout_ptr = if try_form { 0 } else { ctx.arg(5) };
    let full = mode & MPP_MODE_FULL != 0;
    let Some(pipe) = st.msg_pipe_mut(uid) else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        return SvcOutcome::Continue;
    };
    let ready = if full {
        pipe.len() >= size as usize
    } else {
        !pipe.is_empty()
    };
    if ready {
        let n = (size as usize).min(pipe.len());
        let bytes: Vec<u8> = pipe.drain(..n).collect();
        ctx.write_bytes(buf, &bytes);
        if result != 0 {
            ctx.write_u32(result, n as u32);
        }
        ctx.ret(0);
        return SvcOutcome::Continue;
    }
    let timeout = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    if try_form || mode & MPP_MODE_DONT_WAIT != 0 || !st.is_preemptive() || timeout == Some(0) {
        if result != 0 {
            ctx.write_u32(result, 0);
        }
        ctx.ret(0x8002_8005); // SCE_KERNEL_ERROR_WAIT_TIMEOUT
        return SvcOutcome::Continue;
    }
    st.msgpipe_block(uid, buf, size, full, result, timeout);
    ctx.ret(0);
    SvcOutcome::Block
}

/// The `{ message, size }` entries a vector message-pipe call names: `count` of them at
/// `table`, each a pointer and a byte count (the kernel form's `MsgPipeSendData` /
/// `MsgPipeRecvData`, `psp2kern/kernel/threadmgr/msg_pipe.h`). A table running past the
/// end of guest memory reads short, like every other guest read here.
fn msg_pipe_segments(ctx: &GuestCtx, table: u32, count: u32) -> Vec<(u32, u32)> {
    let bytes = ctx.read_bytes(table, (count as usize).saturating_mul(8));
    bytes
        .chunks_exact(8)
        .map(|e| {
            (
                u32::from_le_bytes(e[..4].try_into().expect("8-byte entry")),
                u32::from_le_bytes(e[4..].try_into().expect("8-byte entry")),
            )
        })
        .collect()
}

/// int sceKernelSendMsgPipeVector(SceUID uid, const MsgPipeSendData *v, unsigned int n, int mode, unsigned int *result, unsigned int *timeout)
///
/// The gather form of [`msg_pipe_send`]: every segment's bytes enter the pipe in order,
/// as one send, and `result` reports their total. The TRY and callback spellings share
/// it - sends never park here, the buffer being unbounded (see [`msg_pipe_create`]).
pub(super) fn msg_pipe_send_vector(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let (table, count, result) = (ctx.arg(1), ctx.arg(2), ctx.arg(4));
    if st.msg_pipe(uid).is_none() {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        return;
    }
    let segs = msg_pipe_segments(ctx, table, count);
    let mut total = 0u32;
    let mut bytes = Vec::new();
    for (buf, size) in segs {
        total = total.saturating_add(size);
        bytes.extend(ctx.read_bytes(buf, size as usize));
    }
    st.msg_pipe_mut(uid).expect("checked above").extend(bytes);
    if result != 0 {
        ctx.write_u32(result, total);
    }
    st.msgpipe_service(ctx, uid);
    ctx.ret(0);
}

/// int sceKernelReceiveMsgPipeVector(SceUID uid, const MsgPipeRecvData *v, unsigned int n, int mode, unsigned int *result, unsigned int *timeout)
/// int sceKernelTryReceiveMsgPipeVector(SceUID uid, const MsgPipeRecvData *v, unsigned int n, int mode, unsigned int *result)
///
/// The scatter form of [`msg_pipe_receive`]: the segments' total is what the mode asks
/// for (FULL: all of it; ASAP: any), and the bytes received fill the segments in order.
/// A blocking receive that cannot be satisfied parks with its segment list, so a later
/// send scatters into it exactly as an immediate receive would.
pub(super) fn msg_pipe_receive_vector(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    try_form: bool,
) -> SvcOutcome {
    let uid = ctx.arg(0) as i32;
    let (table, count, mode, result) = (ctx.arg(1), ctx.arg(2), ctx.arg(3), ctx.arg(4));
    let timeout_ptr = if try_form { 0 } else { ctx.arg(5) };
    let full = mode & MPP_MODE_FULL != 0;
    let Some(pipe) = st.msg_pipe_mut(uid) else {
        ctx.ret(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        return SvcOutcome::Continue;
    };
    let segs = msg_pipe_segments(ctx, table, count);
    let size = segs.iter().fold(0u32, |a, &(_, s)| a.saturating_add(s));
    let ready = if full {
        pipe.len() >= size as usize
    } else {
        !pipe.is_empty()
    };
    if ready {
        let n = (size as usize).min(pipe.len());
        let bytes: Vec<u8> = pipe.drain(..n).collect();
        let mut off = 0usize;
        for (buf, seg) in &segs {
            let take = (*seg as usize).min(bytes.len() - off);
            ctx.write_bytes(*buf, &bytes[off..off + take]);
            off += take;
            if off == bytes.len() {
                break;
            }
        }
        if result != 0 {
            ctx.write_u32(result, n as u32);
        }
        ctx.ret(0);
        return SvcOutcome::Continue;
    }
    let timeout = (timeout_ptr != 0).then(|| ctx.read_u32(timeout_ptr));
    if try_form || mode & MPP_MODE_DONT_WAIT != 0 || !st.is_preemptive() || timeout == Some(0) {
        if result != 0 {
            ctx.write_u32(result, 0);
        }
        ctx.ret(0x8002_8005); // SCE_KERNEL_ERROR_WAIT_TIMEOUT
        return SvcOutcome::Continue;
    }
    st.msgpipe_block_vector(uid, segs, size, full, result, timeout);
    ctx.ret(0);
    SvcOutcome::Block
}

/// The read-modify-write each `sceKernelAtomic<Op><8|16|32>` performs (psp2/kernel/cpu.h).
/// `XAndGet` returns the NEW value, `GetAndX` the OLD one; `Clear` is `& !value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Set,
    CompareAndSet,
    AddAndGet,
    SubAndGet,
    AndAndGet,
    OrAndGet,
    XorAndGet,
    ClearAndGet,
    GetAndSet,
    GetAndAdd,
    GetAndSub,
    GetAndAnd,
    GetAndOr,
    GetAndXor,
    GetAndClear,
    ClearMask,
    AddUnless,
}

/// `sceKernelAtomic<op><bits>(store, value[, third])` for 8-, 16- and 32-bit stores.
///
/// One compare-and-swap loop on the aligned word holding the store, for every width: under
/// SMP guest code on other workers writes the same word concurrently (its own `ldrex`/
/// `strex`, or a neighbouring byte), and [`GuestWords::cas_word`] is the one primitive both
/// engines make atomic against it - the same one the lightweight mutex races the guest on. A
/// narrow store changes only its own bytes of the word, and a concurrent write to the rest
/// fails the swap and retries rather than being overwritten.
///
/// Signed results (`SceInt8`/`SceInt16`) come back sign-extended, as AAPCS returns them;
/// `AddUnless` returns `SceBool` - true when it added, i.e. the store did not hold `cmpv`.
/// A NULL or misaligned store stops the run by name: the console faults there, and a
/// handler that quietly read zero would hand the title a lock it does not hold.
///
/// (The 64-bit members need a 64-bit swap neither engine's memory offers yet, and
/// `DecIfPositive` does not say whether it returns the old value or the decremented one;
/// both stay unimplemented rather than guessed.)
pub(super) fn atomic(ctx: &mut GuestCtx, op: AtomicOp, bits: u32) -> SvcOutcome {
    use crate::host_calls::GuestWords;
    let (addr, value, third) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    let size = bits / 8;
    if addr == 0 || addr % size != 0 {
        return SvcOutcome::Fatal(format!(
            "sceKernelAtomic{op:?}{bits}: store {addr:#010x} is NULL or not {size}-byte aligned - the console \
             faults here (no silent stub)"
        ));
    }
    let word_addr = addr & !3;
    let ret = loop {
        let cur = ctx.word(word_addr);
        let (new_word, ret) = atomic_step(op, bits, addr, cur, value, third);
        let Some(new_word) = new_word else { break ret };
        if ctx.cas_word(word_addr, cur, new_word) == cur {
            break ret;
        }
    };
    if let Some(ret) = ret {
        ctx.ret(ret);
    }
    SvcOutcome::Continue
}

/// One atomic step over the aligned word `cur` holding the
/// store at `addr`: the word to swap in (`None` when the
/// operation stores nothing - a failed compare, an
/// `AddUnless` that met its comparand) and the return value
/// (`None` for `Set`/`ClearMask`, which write no return).
/// The handler loops this under its CAS; the fast form plans
/// one step and falls back whole when its CAS loses, so the
/// two cannot disagree on old/new, sign extension, the
/// `AddUnless` boolean or the narrow field's neighbours.
pub(crate) fn atomic_step(
    op: AtomicOp,
    bits: u32,
    addr: u32,
    cur: u32,
    value: u32,
    third: u32,
) -> (Option<u32>, Option<u32>) {
    let width_mask: u32 = if bits == 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    };
    let shift = (addr & 3) * 8;
    let field = width_mask << shift;
    let (v, c) = (value & width_mask, third & width_mask);
        let old = (cur & field) >> shift;
        let new = match op {
            AtomicOp::Set | AtomicOp::GetAndSet => Some(v),
            AtomicOp::CompareAndSet => (old == v).then_some(c),
            AtomicOp::AddAndGet | AtomicOp::GetAndAdd => Some(old.wrapping_add(v)),
            AtomicOp::SubAndGet | AtomicOp::GetAndSub => Some(old.wrapping_sub(v)),
            AtomicOp::AndAndGet | AtomicOp::GetAndAnd => Some(old & v),
            AtomicOp::OrAndGet | AtomicOp::GetAndOr => Some(old | v),
            AtomicOp::XorAndGet | AtomicOp::GetAndXor => Some(old ^ v),
            AtomicOp::ClearAndGet | AtomicOp::GetAndClear | AtomicOp::ClearMask => Some(old & !v),
            AtomicOp::AddUnless => (old != c).then_some(old.wrapping_add(v)),
        }
        .map(|n| n & width_mask);
    let sign_extend = |x: u32| ((x << (32 - bits)) as i32 >> (32 - bits)) as u32;
    let ret = match op {
        AtomicOp::Set | AtomicOp::ClearMask => None,
        AtomicOp::AddUnless => Some((old != c) as u32),
        AtomicOp::CompareAndSet
        | AtomicOp::GetAndSet
        | AtomicOp::GetAndAdd
        | AtomicOp::GetAndSub
        | AtomicOp::GetAndAnd
        | AtomicOp::GetAndOr
        | AtomicOp::GetAndXor
        | AtomicOp::GetAndClear => Some(sign_extend(old)),
        _ => Some(sign_extend(new.unwrap_or(old))),
    };
    (new.map(|n| (cur & !field) | (n << shift)), ret)
}

/// End the run as a guest abort; hardware does not return.
pub(super) fn clib_abort(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let message = format!(
        "sceClibAbort: thread {:#x} called abort, returning to {:#010x}",
        st.current_thread(),
        ctx.regs[14]
    );
    st.record_fault(
        crate::fault::FaultKind::GuestAbort,
        st.current_thread() as u32,
        Some(st.cur_frame()),
        format!("{:#010x}", ctx.regs[14]),
        message.clone(),
    );
    SvcOutcome::Fatal(message)
}

/// int sceClibPrintf(const char *fmt, ...)
/// Formats to the debug console. Returns the number of bytes produced.
pub(super) fn clib_printf(ctx: &mut GuestCtx, st: &mut VitaState) {
    let fmt_addr = ctx.arg(0);
    let mut out = Vec::new();
    // The format string is word 0; the variadic tail begins at word 1.
    cfmt::format_into(&mut out, ctx, fmt_addr, 1);
    let n = out.len() as u32;
    st.write_stdout(&out);
    ctx.ret(n);
}

/// int sceClibSnprintf(char *dst, SceSize dst_max, const char *fmt, ...)
/// int sce_paf_snprintf(char *dst, unsigned int max, const char *fmt, ...)
/// int snprintf(char *dst, unsigned int max, const char *fmt, ...) (SceSysmem)
/// Writes at most dst_max-1 bytes plus a NUL. Returns the length that would have
/// been written had the buffer been unbounded (C99 semantics).
pub(super) fn clib_snprintf(ctx: &mut GuestCtx, _st: &mut VitaState) {
    // dst, dst_max, fmt are words 0..2; the variadic tail begins at word 3.
    clib_snprintf_at(ctx, ctx.arg(0), ctx.arg(1), ctx.arg(2), 3);
}

/// [`clib_snprintf`] with the format and variadic tail at the given words,
/// for the checked form whose flags and capacity sit between them.
fn clib_snprintf_at(ctx: &mut GuestCtx, dst: u32, dst_max: u32, fmt_addr: u32, tail: usize) {
    let mut out = Vec::new();
    cfmt::format_into(&mut out, ctx, fmt_addr, tail);
    let full_len = out.len();
    if dst_max > 0 {
        let n = (dst_max as usize - 1).min(full_len);
        let mut written = out[..n].to_vec();
        written.push(0); // NUL terminator
        ctx.write_bytes(dst, &written);
    }
    ctx.ret(full_len as u32);
}

/// int sceClibVsnprintf(char *dst, SceSize dst_max, const char *fmt, va_list ap)
/// int sce_paf_vsnprintf(char *dst, unsigned int max, const char *fmt, va_list arg)
/// int vsnprintf(char *dst, unsigned int max, const char *fmt, va_list arg) (SceSysmem)
///
/// The `va_list` spelling of [`clib_snprintf`], and the one a title's OWN logging wrapper
/// calls: the wrapper takes `(...)`, and hands the list on. Same C99 semantics - at most
/// `dst_max - 1` bytes plus a NUL, and the return is the length that WOULD have been written
/// - and the same formatter, so a message cannot format differently depending on which of
/// the two a title happened to route it through.
///
/// On ARM EABI a `va_list` is a pointer into the caller's argument area, which is what `ap`
/// is here; [`cfmt::format_into_va`] walks it.
pub(super) fn clib_vsnprintf(ctx: &mut GuestCtx, _st: &mut VitaState) {
    clib_vsnprintf_at(ctx, ctx.arg(0), ctx.arg(1), ctx.arg(2), ctx.arg(3));
}

/// [`clib_vsnprintf`] with the format and list at the given words.
fn clib_vsnprintf_at(ctx: &mut GuestCtx, dst: u32, dst_max: u32, fmt_addr: u32, ap: u32) {
    let mut out = Vec::new();
    cfmt::format_into_va(&mut out, ctx, fmt_addr, ap);
    let full_len = out.len();
    if dst_max > 0 {
        let n = (dst_max as usize - 1).min(full_len);
        let mut written = out[..n].to_vec();
        written.push(0); // NUL terminator
        ctx.write_bytes(dst, &written);
    }
    ctx.ret(full_len as u32);
}

/// int sceClibVprintf(const char *fmt, va_list ap)
///
/// [`clib_printf`] over a caller-built list, in the same relationship [`clib_vsnprintf`] has
/// to [`clib_snprintf`]. Registered alongside it because a title with one logging wrapper
/// usually has both, and discovering the second one boot later is the cost this whole
/// exercise exists to avoid.
pub(super) fn clib_vprintf(ctx: &mut GuestCtx, st: &mut VitaState) {
    let fmt_addr = ctx.arg(0);
    let ap = ctx.arg(1);
    let mut out = Vec::new();
    cfmt::format_into_va(&mut out, ctx, fmt_addr, ap);
    let n = out.len() as u32;
    st.write_stdout(&out);
    ctx.ret(n);
}

/// Writes formatted output to `fd`; returns bytes written, or EBADF.
fn clib_write_formatted(ctx: &mut GuestCtx, st: &mut VitaState, fd: i32, out: &[u8]) {
    match st.io_write(fd, out) {
        Some(n) => ctx.ret(n as u32),
        None => ctx.ret(0x8001_0009),
    }
}

pub(super) fn clib_dprintf(ctx: &mut GuestCtx, st: &mut VitaState) {
    let mut out = Vec::new();
    cfmt::format_into(&mut out, ctx, ctx.arg(1), 2);
    clib_write_formatted(ctx, st, ctx.arg(0) as i32, &out);
}

pub(super) fn clib_vdprintf(ctx: &mut GuestCtx, st: &mut VitaState) {
    let mut out = Vec::new();
    cfmt::format_into_va(&mut out, ctx, ctx.arg(1), ctx.arg(2));
    clib_write_formatted(ctx, st, ctx.arg(0) as i32, &out);
}

/// void *sceClibMemcpy(void *dst, const void *src, SceSize len)
/// void *memcpy(void *dst, const void *src, unsigned int len) (SceSysmem)
/// void *memmove(void *dst, const void *src, unsigned int len) (SceSysmem)
/// void *sce_paf_memcpy(void *dst, const void *src, SceSize len)
/// void *sce_paf_memmove(void *dst, const void *src, SceSize len)
/// void *sce_paf_bcopy(void *dst, const void *src, SceSize n)
#[hostcall]
pub(super) fn clib_memcpy(ctx: &mut GuestCtx, dst: Ptr, src: Ptr, len: u32) -> Ptr {
    let bytes = ctx.read_bytes(src.addr(), len as usize);
    ctx.write_bytes(dst.addr(), &bytes);
    dst
}

/// void *sceClibMemset(void *dst, int ch, SceSize len)
/// void *memset(void *dst, int ch, unsigned int len) (SceSysmem)
/// void *sce_paf_memset(void *dst, int ch, SceSize len)
#[hostcall]
pub(super) fn clib_memset(ctx: &mut GuestCtx, dst: Ptr, ch: i32, len: u32) -> Ptr {
    let fill = vec![ch as u8; len as usize];
    ctx.write_bytes(dst.addr(), &fill);
    dst
}

/// void *sce_paf_bzero(void *dst, SceSize n)
///
/// Zeroes exactly `n` bytes at `dst` and answers `dst`,
/// the memset sibling with the fill byte fixed at zero.
#[hostcall]
pub(super) fn paf_bzero(ctx: &mut GuestCtx, dst: Ptr, len: u32) -> Ptr {
    let fill = vec![0u8; len as usize];
    ctx.write_bytes(dst.addr(), &fill);
    dst
}

/// int sceDmacMemcpy(void *dst, const void *src, SceSize size)
///
/// The DMA copy: exactly `size` bytes, success reported as 0. The source is
/// read whole before anything is written, so an overlapping copy sees the
/// source as it was. A null pointer or a range that runs out of guest
/// memory is refused with nothing written; a zero size moves nothing and
/// succeeds.
#[hostcall]
pub(super) fn dmac_memcpy(ctx: &mut GuestCtx, dst: Ptr, src: Ptr, size: u32) -> i32 {
    if size == 0 {
        0
    } else if dst.is_null()
        || src.is_null()
        || !ctx.maps_range(dst.addr(), size as usize)
        || !ctx.maps_range(src.addr(), size as usize)
    {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    } else {
        let bytes = ctx.read_bytes(src.addr(), size as usize);
        ctx.write_bytes(dst.addr(), &bytes);
        0
    }
}

/// int sceDmacMemset(void *dst, int ch, SceSize size)
///
/// The DMA fill: exactly `size` bytes of the low byte of `ch`, success
/// reported as 0, written in chunks so a large fill allocates nothing. A
/// null pointer or a range that runs out of guest memory is refused with
/// nothing written; a zero size fills nothing and succeeds.
#[hostcall]
pub(super) fn dmac_memset(ctx: &mut GuestCtx, dst: Ptr, ch: i32, size: u32) -> i32 {
    if size == 0 {
        0
    } else if dst.is_null() || !ctx.maps_range(dst.addr(), size as usize) {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    } else {
        let fill = [ch as u8; 4096];
        let mut done = 0u32;
        while done < size {
            let n = (size - done).min(fill.len() as u32) as usize;
            ctx.write_bytes(dst.addr() + done, &fill[..n]);
            done += n as u32;
        }
        0
    }
}

/// `memcmp` over two byte slices: the first differing byte decides, as the
/// difference of the zero-extended bytes - `0xff` against `0x01` is +254, not
/// -2 - which is what C requires the sign of. The shorter slice bounds the
/// comparison, matching the clamped reads [`clib_memcmp`] feeds it.
fn mem_compare(a: &[u8], b: &[u8]) -> i32 {
    for (p, q) in a.iter().zip(b.iter()) {
        if p != q {
            return *p as i32 - *q as i32;
        }
    }
    0
}

/// int sceClibMemcmp(const void *a, const void *b, SceSize len)
/// int memcmp(const void *s1, const void *s2, unsigned int len) (SceSysmem)
/// int sce_paf_memcmp(const void *s1, const void *s2, SceSize n)
/// int sce_paf_bcmp(const void *ptr1, const void *ptr2, SceSize num)
///
/// Expression-bodied (no early `return`): `#[hostcall]` inlines the body into a
/// `()` wrapper, so a `return` would escape the wrapper, not this handler.
#[hostcall]
pub(super) fn clib_memcmp(ctx: &mut GuestCtx, a: Ptr, b: Ptr, len: u32) -> i32 {
    // `read_bytes` CLAMPS at the end of guest memory and returns short, so a pointer with
    // fewer than `len` bytes in front of it compares only what is there.
    let x = ctx.read_bytes(a.addr(), len as usize);
    let y = ctx.read_bytes(b.addr(), len as usize);
    mem_compare(&x, &y)
}

/// SceSize sceClibStrnlen(const char *s, SceSize maxlen)
/// unsigned int strnlen(const char *s, unsigned int n) (SceSysmem)
#[hostcall]
pub(super) fn clib_strnlen(ctx: &mut GuestCtx, s: Ptr, maxlen: u32) -> u32 {
    let bytes = ctx.read_bytes(s.addr(), maxlen as usize);
    bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len()) as u32
}

/// size_t sce_paf_strlen(const char *s)
/// unsigned int strlen(const char *s) (SceSysmem)
/// The number of bytes before the terminator; the terminator is not counted.
#[hostcall]
pub(super) fn paf_strlen(ctx: &mut GuestCtx, s: Ptr) -> u32 {
    read_cstr_bytes(ctx, s.addr()).len() as u32
}

/// char *sceClibStrncpy(char *dst, const char *src, SceSize len)
/// char *sce_paf_strncpy(char *dst, const char *src, SceSize len)
/// char *strncpy(char *dst, const char *src, unsigned int n) (SceSysmem)
/// Copies up to len bytes, zero-filling the remainder if src is shorter.
#[hostcall]
pub(super) fn clib_strncpy(ctx: &mut GuestCtx, dst: Ptr, src: Ptr, len: u32) -> Ptr {
    let src_bytes = ctx.read_bytes(src.addr(), len as usize);
    let nul = src_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(src_bytes.len());
    let mut out = vec![0u8; len as usize];
    out[..nul].copy_from_slice(&src_bytes[..nul]);
    ctx.write_bytes(dst.addr(), &out);
    dst
}

/// int sceClibStrncmp(const char *a, const char *b, SceSize len)
/// int sce_paf_strncmp(const char *s1, const char *s2, SceSize len)
/// int strncmp(const char *s1, const char *s2, unsigned int n) (SceSysmem)
#[hostcall]
pub(super) fn clib_strncmp(ctx: &mut GuestCtx, a: Ptr, b: Ptr, len: u32) -> i32 {
    let x = ctx.read_bytes(a.addr(), len as usize);
    let y = ctx.read_bytes(b.addr(), len as usize);
    let mut result = 0i32;
    for i in 0..len as usize {
        let p = x.get(i).copied().unwrap_or(0);
        let q = y.get(i).copied().unwrap_or(0);
        if p != q {
            result = p as i32 - q as i32;
            break;
        }
        if p == 0 {
            break;
        }
    }
    result
}

/// int sceClibStrcmp(const char *a, const char *b)
/// int sce_paf_strcmp(const char *s1, const char *s2)
/// int strcmp(const char *s1, const char *s2) (SceSysmem)
#[hostcall]
pub(super) fn clib_strcmp(ctx: &mut GuestCtx, a: Ptr, b: Ptr) -> i32 {
    let x = read_cstr_bytes(ctx, a.addr());
    let y = read_cstr_bytes(ctx, b.addr());
    let mut result = 0i32;
    for i in 0..=x.len().max(y.len()) {
        let p = x.get(i).copied().unwrap_or(0);
        let q = y.get(i).copied().unwrap_or(0);
        if p != q {
            result = p as i32 - q as i32;
            break;
        }
        if p == 0 {
            break;
        }
    }
    result
}

/// char *sceClibStrrchr(const char *s, int c)
/// char *sce_paf_strrchr(const char *s, int ch)
/// The LAST occurrence of `c` in `s`, or NULL. Expression-bodied (no early `return`):
/// `#[hostcall]` inlines the body into a `()` wrapper.
#[hostcall]
pub(super) fn clib_strrchr(ctx: &mut GuestCtx, s: Ptr, c: i32) -> Ptr {
    let bytes = read_cstr_bytes(ctx, s.addr());
    let needle = c as u8;
    match needle {
        // Searching for the terminator finds it, as C specifies.
        0 => Ptr(s.addr() + bytes.len() as u32),
        _ => match bytes.iter().rposition(|&b| b == needle) {
            Some(i) => Ptr(s.addr() + i as u32),
            None => Ptr(0),
        },
    }
}

/// int sceClibStrncasecmp(const char *a, const char *b, SceSize n)
/// int sce_paf_strncasecmp(const char *s1, const char *s2, SceSize len)
/// Compare at most `n` bytes, case-insensitively for ASCII. Like the other clib compares
/// the result is the difference of the first differing (folded) bytes.
#[hostcall]
pub(super) fn clib_strncasecmp(ctx: &mut GuestCtx, a: Ptr, b: Ptr, n: u32) -> i32 {
    let x = read_cstr_bytes(ctx, a.addr());
    let y = read_cstr_bytes(ctx, b.addr());
    let mut result = 0;
    for i in 0..n as usize {
        let p = x.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        let q = y.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        if p != q {
            result = p as i32 - q as i32;
            break;
        }
        if p == 0 {
            break;
        }
    }
    result
}

/// int sce_paf_strcasecmp(const char *s1, const char *s2)
/// Compare whole strings, case-insensitively for ASCII. Like the other compares
/// the result is the difference of the first differing (folded) bytes.
#[hostcall]
pub(super) fn paf_strcasecmp(ctx: &mut GuestCtx, a: Ptr, b: Ptr) -> i32 {
    let x = read_cstr_bytes(ctx, a.addr());
    let y = read_cstr_bytes(ctx, b.addr());
    let mut result = 0i32;
    for i in 0..=x.len().max(y.len()) {
        let p = x.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        let q = y.get(i).copied().unwrap_or(0).to_ascii_lowercase();
        if p != q {
            result = p as i32 - q as i32;
            break;
        }
        if p == 0 {
            break;
        }
    }
    result
}

/// One SHA-1 compression over a 64-byte block (FIPS 180-1).
fn sha1_compress(h: &mut [u32; 5], block: &[u8; 64]) {
    let mut w = [0u32; 80];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[i * 4],
            block[i * 4 + 1],
            block[i * 4 + 2],
            block[i * 4 + 3],
        ]);
    }
    for i in 16..80 {
        w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
    }
    let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
    for (i, &word) in w.iter().enumerate() {
        let (f, k) = match i {
            0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
            20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
            40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
            _ => (b ^ c ^ d, 0xCA62_C1D6),
        };
        let next = a
            .rotate_left(5)
            .wrapping_add(f)
            .wrapping_add(e)
            .wrapping_add(k)
            .wrapping_add(word);
        e = d;
        d = c;
        c = b.rotate_left(30);
        b = a;
        a = next;
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
}

/// The ScePaf SHA-1 state kept inside the caller's context: the five
/// published state words first, then this engine's partial block,
/// byte total and buffered count in the unpublished remainder of
/// the 0x68-byte `ScePafSha1Context` (`psp2/paf/misc.h`).
struct PafSha1 {
    h: [u32; 5],
    block: [u8; 64],
    total: u64,
    buffered: usize,
}

impl PafSha1 {
    fn load(ctx: &GuestCtx, context: Ptr) -> Self {
        let mut h = [0u32; 5];
        for (i, word) in h.iter_mut().enumerate() {
            *word = ctx.read_u32(context.addr() + i as u32 * 4);
        }
        let mut block = [0u8; 64];
        block.copy_from_slice(&ctx.read_bytes(context.addr() + 20, 64));
        let total = ctx.read_u32(context.addr() + 84) as u64
            | (ctx.read_u32(context.addr() + 88) as u64) << 32;
        let buffered = (ctx.read_u32(context.addr() + 92) as usize).min(63);
        Self {
            h,
            block,
            total,
            buffered,
        }
    }

    fn store(&self, ctx: &mut GuestCtx, context: Ptr) {
        for (i, word) in self.h.iter().enumerate() {
            ctx.write_u32(context.addr() + i as u32 * 4, *word);
        }
        ctx.write_bytes(context.addr() + 20, &self.block);
        ctx.write_u32(context.addr() + 84, self.total as u32);
        ctx.write_u32(context.addr() + 88, (self.total >> 32) as u32);
        ctx.write_u32(context.addr() + 92, self.buffered as u32);
    }
}

/// int scePafSha1Init(ScePafSha1Context *context)
/// Start a SHA-1 digest in the caller's context, answering 0.
#[hostcall]
pub(super) fn paf_sha1_init(ctx: &mut GuestCtx, context: Ptr) -> i32 {
    if !context.is_null() {
        ctx.write_bytes(context.addr(), &[0u8; 0x68]);
        PafSha1 {
            h: [
                0x6745_2301,
                0xEFCD_AB89,
                0x98BA_DCFE,
                0x1032_5476,
                0xC3D2_E1F0,
            ],
            block: [0u8; 64],
            total: 0,
            buffered: 0,
        }
        .store(ctx, context);
    }
    0
}

/// int scePafSha1Update(ScePafSha1Context *context, const void *data,
///                       SceSize length)
/// Feed `length` bytes into the digest, answering 0. A null context
/// or data pointer, or a zero length, changes nothing.
#[hostcall]
pub(super) fn paf_sha1_update(ctx: &mut GuestCtx, context: Ptr, data: Ptr, length: u32) -> i32 {
    if !context.is_null() && !data.is_null() && length > 0 {
        let mut state = PafSha1::load(ctx, context);
        let mut done = 0u32;
        while done < length {
            let take = (64 - state.buffered).min((length - done) as usize);
            let bytes = ctx.read_bytes(data.addr() + done, take);
            state.block[state.buffered..state.buffered + take].copy_from_slice(&bytes);
            state.buffered += take;
            done += take as u32;
            if state.buffered == 64 {
                let block = state.block;
                sha1_compress(&mut state.h, &block);
                state.buffered = 0;
            }
        }
        state.total = state.total.wrapping_add(length as u64);
        state.store(ctx, context);
    }
    0
}

/// int scePafSha1Result(ScePafSha1Context *context, void *dst)
/// Write the 20-byte SHA-1 digest of everything fed through Update
/// to `dst`, answering 0. The context is left as it was, so the
/// same digest can be read again; a null context or destination
/// writes nothing.
#[hostcall]
pub(super) fn paf_sha1_result(ctx: &mut GuestCtx, context: Ptr, dst: Ptr) -> i32 {
    if !context.is_null() && !dst.is_null() {
        let state = PafSha1::load(ctx, context);
        let mut h = state.h;
        let mut tail = [0u8; 128];
        tail[..state.buffered].copy_from_slice(&state.block[..state.buffered]);
        tail[state.buffered] = 0x80;
        let tail_len = if state.buffered < 56 { 64 } else { 128 };
        tail[tail_len - 8..tail_len].copy_from_slice(&state.total.wrapping_mul(8).to_be_bytes());
        let mut block = [0u8; 64];
        block.copy_from_slice(&tail[..64]);
        sha1_compress(&mut h, &block);
        if tail_len == 128 {
            block.copy_from_slice(&tail[64..]);
            sha1_compress(&mut h, &block);
        }
        let mut digest = [0u8; 20];
        for (i, word) in h.iter().enumerate() {
            digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        ctx.write_bytes(dst.addr(), &digest);
    }
    0
}

/// char *sceClibStrncat(char *dst, const char *src, SceSize len), and the
/// plain `strncat` exports of SceLibc and SceSysmem (`psp2/libc.h`)
/// Append at most `len` bytes of `src`, then a terminator; returns `dst`.
#[hostcall]
pub(super) fn clib_strncat(ctx: &mut GuestCtx, dst: Ptr, src: Ptr, len: u32) -> Ptr {
    let dst_len = read_cstr_bytes(ctx, dst.addr()).len();
    let src_bytes = ctx.read_bytes(src.addr(), len as usize);
    let take = src_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(src_bytes.len());
    let mut out = src_bytes[..take].to_vec();
    out.push(0);
    ctx.write_bytes(dst.addr() + dst_len as u32, &out);
    dst
}

/// Bounded copy into a `size`-byte destination; returns the source length.
#[hostcall]
pub(super) fn clib_strlcpy(ctx: &mut GuestCtx, dst: Ptr, src: Ptr, size: u32) -> u32 {
    let bytes = read_cstr_bytes(ctx, src.addr());
    if size > 0 {
        let take = bytes.len().min((size - 1) as usize);
        let mut out = bytes[..take].to_vec();
        out.push(0);
        ctx.write_bytes(dst.addr(), &out);
    }
    bytes.len() as u32
}

/// Bounded append within a `size`-byte destination; returns the attempted length.
#[hostcall]
pub(super) fn clib_strlcat(ctx: &mut GuestCtx, dst: Ptr, src: Ptr, size: u32) -> u32 {
    let existing = ctx.read_bytes(dst.addr(), size as usize);
    let bytes = read_cstr_bytes(ctx, src.addr());
    let dst_len = existing.iter().position(|&b| b == 0).unwrap_or(size as usize);
    if dst_len < size as usize {
        let take = bytes.len().min(size as usize - dst_len - 1);
        let mut out = bytes[..take].to_vec();
        out.push(0);
        ctx.write_bytes(dst.addr() + dst_len as u32, &out);
    }
    (dst_len + bytes.len()) as u32
}

// The checked clib forms (`sceClib*Chk`): each takes the destination's
// capacity beside the plain form's arguments and stops the process when
// the copy would overrun it, then runs the plain form. The checks are
// the firmware's own, including their edges: StrcpyChk runs
// strncpy(capacity), so a source filling the capacity exactly leaves no
// terminator, and StrncatChk compares only its count with the capacity.

/// Stop the run for a checked form whose capacity check failed.
fn clib_chk_fail(ctx: &GuestCtx, st: &VitaState, name: &str) -> SvcOutcome {
    SvcOutcome::Fatal(format!(
        "{name}: thread {:#x} would overrun its destination buffer, returning to {:#010x}",
        st.current_thread(),
        ctx.regs[14],
    ))
}

/// The fatal outcome when `count` exceeds `capacity`, if it does.
fn chk_overrun(
    ctx: &GuestCtx,
    st: &VitaState,
    name: &str,
    count: u32,
    capacity: u32,
) -> Option<SvcOutcome> {
    (capacity < count).then(|| clib_chk_fail(ctx, st, name))
}

/// void *sceClibMemcpyChk(void *dst, const void *src, SceSize size, SceSize capacity)
pub(super) fn clib_memcpy_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibMemcpyChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_memcpy(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// void *sceClibMemmoveChk(void *dst, const void *src, SceSize size, SceSize capacity)
pub(super) fn clib_memmove_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibMemmoveChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_memcpy(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// void *sceClibMemsetChk(void *dst, int c, SceSize size, SceSize capacity)
pub(super) fn clib_memset_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibMemsetChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_memset(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// char *sceClibStrcpyChk(char *dst, const char *src, SceSize capacity)
///
/// Runs strncpy(dst, src, capacity): the firmware check compares the
/// capacity with the source length bounded by it, which never trips, so
/// an overlong source is truncated without a terminator, not stopped.
pub(super) fn clib_strcpy_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    clib_strncpy(ctx, st);
    SvcOutcome::Continue
}

/// char *sceClibStrncpyChk(char *dst, const char *src, SceSize count, SceSize capacity)
pub(super) fn clib_strncpy_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibStrncpyChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_strncpy(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// char *sceClibStrcatChk(char *dst, const char *src, SceSize capacity)
///
/// Stops when dst holds no terminator within the capacity or the source
/// does not fit the room left, then appends through strncat(capacity).
pub(super) fn clib_strcat_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let (dst, src, capacity) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    // Bounded lengths, scanned in chunks: the capacity can name a huge
    // object, and the scan stops at the terminator either way.
    let bounded_len = |ctx: &GuestCtx, addr: u32| {
        let mut done = 0u32;
        while done < capacity {
            let take = (capacity - done).min(4096);
            let bytes = ctx.read_bytes(addr.wrapping_add(done), take as usize);
            if let Some(at) = bytes.iter().position(|&b| b == 0) {
                return done + at as u32;
            }
            if (bytes.len() as u32) < take {
                return done + bytes.len() as u32;
            }
            done += take;
        }
        capacity
    };
    let used = bounded_len(ctx, dst);
    let source = bounded_len(ctx, src);
    if capacity <= used || source >= capacity - used {
        clib_chk_fail(ctx, st, "sceClibStrcatChk")
    } else {
        clib_strncat(ctx, st);
        SvcOutcome::Continue
    }
}

/// char *sceClibStrncatChk(char *dst, const char *src, SceSize count, SceSize capacity)
pub(super) fn clib_strncat_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibStrncatChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_strncat(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// SceSize sceClibStrlcpyChk(char *dst, const char *src, SceSize count, SceSize capacity)
pub(super) fn clib_strlcpy_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibStrlcpyChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_strlcpy(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// SceSize sceClibStrlcatChk(char *dst, const char *src, SceSize count, SceSize capacity)
pub(super) fn clib_strlcat_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibStrlcatChk", ctx.arg(2), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_strlcat(ctx, st);
            SvcOutcome::Continue
        }
    }
}

/// int sceClibSnprintfChk(char *dst, SceSize size, int flags,
///                        SceSize destinationSize, const char *fmt, ...)
///
/// Stops when size exceeds the destination's size; flags are ignored.
pub(super) fn clib_snprintf_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibSnprintfChk", ctx.arg(1), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_snprintf_at(ctx, ctx.arg(0), ctx.arg(1), ctx.arg(4), 5);
            SvcOutcome::Continue
        }
    }
}

/// int sceClibVsnprintfChk(char *dst, SceSize size, int flags,
///                         SceSize destinationSize, const char *fmt, va_list ap)
pub(super) fn clib_vsnprintf_chk(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    match chk_overrun(ctx, st, "sceClibVsnprintfChk", ctx.arg(1), ctx.arg(3)) {
        Some(fatal) => fatal,
        None => {
            clib_vsnprintf_at(ctx, ctx.arg(0), ctx.arg(1), ctx.arg(4), ctx.arg(5));
            SvcOutcome::Continue
        }
    }
}

/// Parse a signed 64-bit integer; overflow saturates and no conversion leaves `endptr` at `str`.
/// `long long sceClibStrtoll(const char *str, char **endptr, int base)`
/// `long long strtoll(const char *str, char **endptr, int base)` (SceSysmem)
pub(super) fn clib_strtoll(ctx: &mut GuestCtx, _st: &mut VitaState) -> SvcOutcome {
    let (str_addr, endptr, base_arg) = (ctx.arg(0), ctx.arg(1), ctx.arg(2) as i32);
    let bytes = read_cstr_bytes(ctx, str_addr);
    let mut value = 0i64;
    let mut end = str_addr;
    if base_arg == 0 || (2..=36).contains(&base_arg) {
        let mut i = 0;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t'..=b'\r') {
            i += 1;
        }
        let negative = i < bytes.len() && bytes[i] == b'-';
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let digit = |b: u8| match b {
            b'0'..=b'9' => Some((b - b'0') as u64),
            b'a'..=b'z' => Some((b - b'a' + 10) as u64),
            b'A'..=b'Z' => Some((b - b'A' + 10) as u64),
            _ => None,
        };
        let mut base = base_arg as u64;
        if (base == 0 || base == 16)
            && bytes.get(i) == Some(&b'0')
            && matches!(bytes.get(i + 1), Some(b'x' | b'X'))
            && bytes.get(i + 2).is_some_and(|&b| digit(b).is_some_and(|d| d < 16))
        {
            base = 16;
            i += 2;
        } else if base == 0 {
            base = if bytes.get(i) == Some(&b'0') { 8 } else { 10 };
        }
        let limit = if negative {
            1u64 << 63
        } else {
            i64::MAX as u64
        };
        let (mut magnitude, mut overflow, mut any) = (0u64, false, false);
        while i < bytes.len() {
            let Some(d) = digit(bytes[i]).filter(|&d| d < base) else {
                break;
            };
            any = true;
            if !overflow {
                match magnitude
                    .checked_mul(base)
                    .and_then(|m| m.checked_add(d))
                    .filter(|&m| m <= limit)
                {
                    Some(m) => magnitude = m,
                    None => overflow = true,
                }
            }
            i += 1;
        }
        if any {
            end = str_addr + i as u32;
            value = if overflow {
                if negative { i64::MIN } else { i64::MAX }
            } else if negative {
                (magnitude as i64).wrapping_neg()
            } else {
                magnitude as i64
            };
        }
    }
    if endptr != 0 {
        ctx.write_u32(endptr, end);
    }
    ctx.regs[0] = value as u32;
    ctx.regs[1] = (value >> 32) as u32;
    SvcOutcome::Continue
}

/// `long strtol(const char *str, char **endptr, int base)` (SceSysmem)
/// The 32-bit `long` form of the scan above: the
/// saturated 64-bit value clamped to the `long` limits,
/// with `endptr` written by the shared scan.
pub(super) fn sysmem_strtol(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let outcome = clib_strtoll(ctx, st);
    let value = ((ctx.regs[1] as u64) << 32 | ctx.regs[0] as u64) as i64;
    ctx.regs[0] = value.clamp(i32::MIN as i64, i32::MAX as i64) as u32;
    outcome
}

/// `unsigned long strtoul(const char *str, char **endptr, int base)` (SceSysmem)
/// The 32-bit `unsigned long` form of the scan above: a
/// negative value inside the range wraps modulo 2^32,
/// and anything past either end of the range saturates,
/// with `endptr` written by the shared scan. The scan's
/// own saturation keeps an over-range magnitude on the
/// saturating side of both checks.
pub(super) fn sysmem_strtoul(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let outcome = clib_strtoll(ctx, st);
    let value = ((ctx.regs[1] as u64) << 32 | ctx.regs[0] as u64) as i64;
    ctx.regs[0] = if value > u32::MAX as i64 || value < -(u32::MAX as i64) {
        u32::MAX
    } else {
        value as u32
    };
    outcome
}

/// char *sceClibStrchr(const char *s, int ch)
/// char *sce_paf_strchr(const char *s, int ch)
/// char *strchr(const char *src, int ch) (SceSysmem)
/// The FIRST occurrence of `ch` in `s`, or NULL; the terminator is searchable.
#[hostcall]
pub(super) fn clib_strchr(ctx: &mut GuestCtx, s: Ptr, c: i32) -> Ptr {
    let bytes = read_cstr_bytes(ctx, s.addr());
    let needle = c as u8;
    match needle {
        0 => Ptr(s.addr() + bytes.len() as u32),
        _ => match bytes.iter().position(|&b| b == needle) {
            Some(i) => Ptr(s.addr() + i as u32),
            None => Ptr(0),
        },
    }
}

/// char *sceClibStrstr(const char *s1, const char *s2)
/// char *strstr(const char *s1, const char *s2) (SceSysmem)
/// The first occurrence of `s2` in `s1`, or NULL; an empty `s2` matches at once.
#[hostcall]
pub(super) fn clib_strstr(ctx: &mut GuestCtx, s1: Ptr, s2: Ptr) -> Ptr {
    let haystack = read_cstr_bytes(ctx, s1.addr());
    let needle = read_cstr_bytes(ctx, s2.addr());
    if needle.is_empty() {
        s1
    } else {
        match haystack
            .windows(needle.len())
            .position(|window| window == needle.as_slice())
        {
            Some(i) => Ptr(s1.addr() + i as u32),
            None => Ptr(0),
        }
    }
}

/// void *sceClibMemchr(const void *src, int ch, SceSize len)
/// void *sce_paf_memchr(const void *src, int ch, SceSize length)
/// void *memchr(const void *src, int ch, unsigned int n) (SceSysmem)
/// The first occurrence of `ch` within `len` raw bytes, or NULL.
#[hostcall]
pub(super) fn clib_memchr(ctx: &mut GuestCtx, src: Ptr, c: i32, len: u32) -> Ptr {
    let bytes = ctx.read_bytes(src.addr(), len as usize);
    match bytes.iter().position(|&b| b == c as u8) {
        Some(i) => Ptr(src.addr() + i as u32),
        None => Ptr(0),
    }
}

/// char sceClibLookCtypeTable(char ch)
/// char look_ctype_table(char ch) (SceSysmem)
/// Return the ASCII class bits for `ch`, or 0 outside ASCII.
#[hostcall]
pub(super) fn clib_look_ctype_table(_ctx: &mut GuestCtx, ch: i32) -> i32 {
    match ch {
        0..=8 | 14..=31 | 127 => 0x20,
        9..=13 => 0x08,
        32 => 0x18,
        48..=57 => 0x04,
        65..=70 => 0x41,
        71..=90 => 0x01,
        97..=102 => 0x42,
        103..=122 => 0x02,
        33..=47 | 58..=64 | 91..=96 | 123..=126 => 0x10,
        _ => 0,
    }
}

/// int sceClibTolower(char ch)
#[hostcall]
pub(super) fn clib_tolower(_ctx: &mut GuestCtx, ch: i32) -> i32 {
    (ch as u8).to_ascii_lowercase() as i32
}

/// int sceClibToupper(char ch)
#[hostcall]
pub(super) fn clib_toupper(_ctx: &mut GuestCtx, ch: i32) -> i32 {
    (ch as u8).to_ascii_uppercase() as i32
}

/// int tolower(int ch) (SceSysmem)
/// The plain int form, unlike the char form above: an
/// uppercase ASCII letter answers its lowercase form and
/// every other int, EOF included, answers unchanged.
#[hostcall]
pub(super) fn sysmem_tolower(_ctx: &mut GuestCtx, ch: i32) -> i32 {
    if (65..=90).contains(&ch) {
        ch + 32
    } else {
        ch
    }
}

/// int toupper(int ch) (SceSysmem)
/// The plain int form, unlike the char form above: a
/// lowercase ASCII letter answers its uppercase form and
/// every other int, EOF included, answers unchanged.
#[hostcall]
pub(super) fn sysmem_toupper(_ctx: &mut GuestCtx, ch: i32) -> i32 {
    if (97..=122).contains(&ch) {
        ch - 32
    } else {
        ch
    }
}

// sceClibMspace*: a general allocator over a block of the title's OWN memory.
//
// A title that manages its own heap hands the system a block and asks for an allocator
// over it. The allocator is real (see [`crate::mspace`]) and lives entirely inside the
// block the guest provided, so nothing here can collide with anything else in the guest
// address space - the failure mode `vitars-galloc-vs-main-stack` records.

/// void *sceClibMspaceCreate(void *base, SceSize capacity, SceUInt32 flag)
/// Create a memory space over the caller's block and return its handle. The handle is
/// the block's own base address, exactly as hardware's returns it, so a title that
/// stores and passes the handle around always resolves to the same space.
///
/// A degenerate request (null base, or a capacity too small to allocate anything from)
/// returns NULL, which is what a caller checks for.
#[hostcall]
pub(super) fn clib_mspace_create(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    base: Ptr,
    capacity: u32,
    _flag: u32,
) -> Ptr {
    match st.mspaces.create(base.addr(), capacity) {
        Some(handle) => {
            tracing::debug!(
                target: "vitars::cb",
                base = format_args!("{:#x}", base.addr()),
                capacity,
                "sceClibMspaceCreate"
            );
            Ptr(handle)
        }
        None => {
            tracing::warn!(
                target: "vitars::err",
                thid = st.current_thread(),
                base = format_args!("{:#x}", base.addr()),
                capacity,
                "sceClibMspaceCreate: degenerate space -> NULL"
            );
            Ptr(0)
        }
    }
}

/// void sceClibMspaceDestroy(void *msp)
/// Drop a space. The guest owns the memory it was built over and reclaims it itself, so
/// there is nothing to release here beyond the bookkeeping.
#[hostcall]
pub(super) fn clib_mspace_destroy(_ctx: &mut GuestCtx, st: &mut VitaState, msp: Ptr) {
    if !st.mspaces.destroy(msp.addr()) {
        tracing::warn!(
            target: "vitars::err",
            thid = st.current_thread(),
            msp = format_args!("{:#x}", msp.addr()),
            "sceClibMspaceDestroy: no such memory space"
        );
    }
}

/// void *sceClibMspaceMalloc(void *msp, SceSize size)
/// Allocate from a space. Returns NULL when the space is exhausted - the honest result,
/// and one the caller is written to handle. An unknown space is reported: it means a
/// handle the guest holds is not one we created, which is a bug worth seeing rather than
/// an allocation to invent.
#[hostcall]
pub(super) fn clib_mspace_malloc(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    size: u32,
) -> Ptr {
    Ptr(mspace_alloc(st, msp, size, 0, "sceClibMspaceMalloc"))
}

/// void *sceClibMspaceMemalign(void *msp, SceSize alignment, SceSize size)
#[hostcall]
pub(super) fn clib_mspace_memalign(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    alignment: u32,
    size: u32,
) -> Ptr {
    Ptr(mspace_alloc(
        st,
        msp,
        size,
        alignment,
        "sceClibMspaceMemalign",
    ))
}

fn mspace_alloc(st: &mut VitaState, msp: Ptr, size: u32, align: u32, what: &str) -> u32 {
    let Some(space) = st.mspaces.get_mut(msp.addr()) else {
        tracing::warn!(
            target: "vitars::err",
            thid = st.current_thread(),
            msp = format_args!("{:#x}", msp.addr()),
            "{what}: no such memory space -> NULL"
        );
        return 0;
    };
    match space.alloc(size, align) {
        Some(p) => p,
        None => {
            // REPORTED ONCE PER SPACE, NOT ONCE PER FAILURE.
            //
            // A full mspace returning NULL is a NORMAL outcome that the guest handles: a
            // title that queues work into a fixed pool allocates until the pool is full and
            // retries, which is its own back-pressure. Logging every one of those at `warn`
            // produced thousands of identical lines on a device - enough that the on-screen
            // diagnostics panel reported "855 earlier DISTINCT line(s) dropped" and pushed
            // every real finding out of the one report a person can actually read.
            //
            // The first failure is worth saying: it is where a pool that is too small, or a
            // leak, first shows. After that the COUNT is the only new information, and it
            // is folded into the same line at the end of a run rather than repeated.
            space.note_failure();
            let (used, capacity) = (space.used_bytes(), space.capacity());
            let first = st.mspace_exhausted.insert(msp.addr());
            if first {
                // STATUS, not a warning: the text below says it - this is the guest's own
                // pool and a NULL is an outcome it handles. A title that fills a pool is
                // running as designed, and the panel is where the count is read.
                tracing::info!(
                    target: "vitars::status",
                    msp = format_args!("{:#x}", msp.addr()),
                    size,
                    align,
                    used,
                    capacity,
                    "{what}: memory space exhausted -> NULL. This is the guest's OWN pool and a NULL is an outcome it handles, so this says it ONCE per space; a run that does it constantly is a pool the guest is filling faster than it drains, which shows as guest CPU, not as an error."
                );
            }
            0
        }
    }
}

/// void sceClibMspaceFree(void *msp, void *ptr)
/// Free a pointer back to its space. Freeing NULL is a no-op, as it is in C; freeing
/// anything the space did not hand out is reported rather than absorbed, because a double
/// free or a foreign pointer is a real defect that silence would hide until the heap
/// misbehaves somewhere unrelated.
#[hostcall]
pub(super) fn clib_mspace_free(_ctx: &mut GuestCtx, st: &mut VitaState, msp: Ptr, ptr: Ptr) {
    if ptr.is_null() {
        return;
    }
    let freed = st
        .mspaces
        .get_mut(msp.addr())
        .is_some_and(|s| s.free(ptr.addr()));
    if !freed {
        tracing::warn!(
            target: "vitars::err",
            thid = st.current_thread(),
            msp = format_args!("{:#x}", msp.addr()),
            ptr = format_args!("{:#x}", ptr.addr()),
            "sceClibMspaceFree: pointer is not a live allocation of this space"
        );
    }
}

/// void *sceClibMspaceCalloc(SceClibMspace mspace, SceSize num, SceSize size)
#[hostcall]
pub(super) fn clib_mspace_calloc(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    num: u32,
    size: u32,
) -> Ptr {
    match num.checked_mul(size) {
        Some(total) => {
            let ptr = mspace_alloc(st, msp, total, 0, "sceClibMspaceCalloc");
            if ptr != 0 && total != 0 {
                let zeros = [0u8; 4096];
                let mut written = 0u32;
                while written < total {
                    let chunk = (total - written).min(zeros.len() as u32);
                    ctx.write_bytes(ptr + written, &zeros[..chunk as usize]);
                    written += chunk;
                }
            }
            Ptr(ptr)
        }
        None => Ptr(0),
    }
}

fn mspace_realloc(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    ptr: Ptr,
    size: u32,
    align: u32,
    what: &str,
) -> u32 {
    if ptr.is_null() {
        return mspace_alloc(st, msp, size, align, what);
    }
    let Some(old_size) = st
        .mspaces
        .get(msp.addr())
        .and_then(|space| space.usable_size(ptr.addr()))
    else {
        tracing::warn!(
            target: "vitars::err",
            thid = st.current_thread(),
            msp = format_args!("{:#x}", msp.addr()),
            ptr = format_args!("{:#x}", ptr.addr()),
            "{what}: pointer is not a live allocation of this space -> NULL"
        );
        return 0;
    };
    if size == 0 {
        let freed = st
            .mspaces
            .get_mut(msp.addr())
            .is_some_and(|space| space.free(ptr.addr()));
        debug_assert!(freed);
        return 0;
    }
    let new_ptr = mspace_alloc(st, msp, size, align, what);
    if new_ptr == 0 {
        return 0;
    }
    let bytes = ctx.read_bytes(ptr.addr(), old_size.min(size) as usize);
    ctx.write_bytes(new_ptr, &bytes);
    let freed = st
        .mspaces
        .get_mut(msp.addr())
        .is_some_and(|space| space.free(ptr.addr()));
    debug_assert!(freed);
    new_ptr
}

/// void *sceClibMspaceRealloc(SceClibMspace mspace, void *ptr, SceSize size)
#[hostcall]
pub(super) fn clib_mspace_realloc(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    ptr: Ptr,
    size: u32,
) -> Ptr {
    Ptr(mspace_realloc(
        ctx,
        st,
        msp,
        ptr,
        size,
        0,
        "sceClibMspaceRealloc",
    ))
}

/// void *sceClibMspaceReallocalign(SceClibMspace mspace, void *ptr, SceSize size,
///     SceSize alignment)
#[hostcall]
pub(super) fn clib_mspace_reallocalign(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    ptr: Ptr,
    size: u32,
    alignment: u32,
) -> Ptr {
    Ptr(mspace_realloc(
        ctx,
        st,
        msp,
        ptr,
        size,
        alignment,
        "sceClibMspaceReallocalign",
    ))
}

/// SceSize sceClibMspaceMallocUsableSize(void *ptr)
#[hostcall]
pub(super) fn clib_mspace_malloc_usable_size(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    ptr: Ptr,
) -> u32 {
    match st.mspaces.usable_size(ptr.addr()) {
        Some(size) => size,
        None => {
            if !ptr.is_null() {
                tracing::warn!(
                    target: "vitars::err",
                    thid = st.current_thread(),
                    ptr = format_args!("{:#x}", ptr.addr()),
                    "sceClibMspaceMallocUsableSize: not a live mspace allocation -> 0"
                );
            }
            0
        }
    }
}

/// SceBool sceClibMspaceIsHeapEmpty(SceClibMspace mspace)
#[hostcall]
pub(super) fn clib_mspace_is_heap_empty(_ctx: &mut GuestCtx, st: &mut VitaState, msp: Ptr) -> i32 {
    match st.mspaces.get(msp.addr()) {
        Some(space) => i32::from(space.is_empty()),
        None => {
            tracing::warn!(
                target: "vitars::err",
                thid = st.current_thread(),
                msp = format_args!("{:#x}", msp.addr()),
                "sceClibMspaceIsHeapEmpty: no such memory space -> false"
            );
            0
        }
    }
}

/// void sceClibMspaceMallocStats(SceClibMspace mspace, SceClibMspaceStats *stats)
/// void sceClibMspaceMallocStatsFast(SceClibMspace mspace, SceClibMspaceStats *stats)
#[hostcall]
pub(super) fn clib_mspace_malloc_stats(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    msp: Ptr,
    stats: Ptr,
) {
    match st.mspaces.get(msp.addr()) {
        Some(space) if !stats.is_null() => {
            let (capacity, peak, current) = space.stats();
            ctx.write_u32(stats.addr(), capacity);
            ctx.write_u32(stats.addr().wrapping_add(4), capacity);
            ctx.write_u32(stats.addr().wrapping_add(8), peak);
            ctx.write_u32(stats.addr().wrapping_add(12), current);
        }
        _ => {
            tracing::warn!(
                target: "vitars::err",
                thid = st.current_thread(),
                msp = format_args!("{:#x}", msp.addr()),
                stats = format_args!("{:#x}", stats.addr()),
                "sceClibMspaceMallocStats: unknown space or null stats"
            );
        }
    }
}

/// Read a bounded NUL-terminated byte string from guest memory.
pub(super) fn read_cstr_bytes(ctx: &GuestCtx, addr: u32) -> Vec<u8> {
    let bytes = ctx.read_bytes(addr, MAX_STR);
    let n = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    bytes[..n].to_vec()
}

/// void __stack_chk_fail(void), and its SceLibSsp alias `sceLibSspStackChkFail`.
/// A stack-protector epilogue found its frame's canary overwritten: the guest smashed its own
/// stack (or we corrupted it). The device terminates the process, so the run stops here, naming
/// the function whose check failed - `lr` is the return address inside it.
pub(super) fn stack_chk_fail(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    SvcOutcome::Fatal(format!(
        "__stack_chk_fail: thread {:#x} found its stack canary overwritten in the function \
         returning to {:#010x} - a buffer overran a stack frame there",
        st.current_thread(),
        ctx.regs[14],
    ))
}

#[cfg(test)]
#[path = "libkernel_tests.rs"]
mod tests;
