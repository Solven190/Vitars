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

/// Diagnostic (`RUST_LOG=vitaslop::exit=debug`): when the guest calls
/// `sceKernelExitProcess`, dump the exit code, the immediate caller (LR), and a
/// window of the stack top. Return addresses saved on the stack (even words that
/// point into the code image) reveal the call chain that decided to quit, so the
/// deciding function can be disassembled. Zero cost when the log target is off.
pub(super) fn trace_exit(ctx: &mut GuestCtx, st: &VitaState) {
    if !tracing::enabled!(target: "vitaslop::exit", tracing::Level::DEBUG) {
        return;
    }
    macro_rules! exit_log {
        ($($arg:tt)*) => { tracing::debug!(target: "vitaslop::exit", $($arg)*) };
    }
    // The last serviced calls, tagged by thread, so the exiting (main) thread's final
    // decisions are legible apart from any worker's interleaved calls.
    let trace = &st.capture.trace;
    let thids = &st.capture.trace_thid;
    // Optionally write the WHOLE thread-tagged trace to a file (VITASLOP_TRACE_FILE) so
    // the pre-exit decision region can be examined, not just the exit-machinery tail.
    if let Ok(path) = std::env::var("VITASLOP_TRACE_FILE") {
        let mut out = String::new();
        for i in 0..trace.len() {
            let thid = thids.get(i).copied().unwrap_or(0);
            out.push_str(&format!("{i} t{thid:#x} {}\n", crate::nid::name(trace[i])));
        }
        let _ = std::fs::write(&path, out);
    }
    let start = trace.len().saturating_sub(30);
    exit_log!("last {} calls (idx thid name):", trace.len() - start);
    for i in start..trace.len() {
        let thid = thids.get(i).copied().unwrap_or(0);
        exit_log!("  {i} t{thid:#x} {}", crate::nid::name(trace[i]));
    }
    let r0 = ctx.regs[0];
    let lr = ctx.regs[14];
    let sp = ctx.regs[13];
    exit_log!(
        "code={r0:#x} (r0={} signed) lr={lr:#010x} sp={sp:#010x}",
        r0 as i32
    );
    // >>> r4..r12 ARE NOT MARSHALLED INTO A HOST CALL, so they are not printed as if they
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
    // a boot stall (RUST_LOG=vitaslop::thread=debug): a pure-poll thread's name
    // ("Online", "Sync", ...) names the subsystem the title is waiting on.
    if !name.is_null() {
        let raw = ctx.read_bytes(name.addr(), 32);
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let nm = String::from_utf8_lossy(&raw[..end]);
        tracing::debug!(target: "vitaslop::thread", thid, entry = format_args!("{:#010x}", entry.addr()), prio, cpu = format_args!("{cpu:#x}"), name = %nm, flip = st.flip_count(), "createThread");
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
/// ([`SvcOutcome::Block`]) until it ends; the wake means it has finished. NOTE:
/// `stat` is written only when the target had already finished at the call - the
/// blocked path cannot write it at wake time (the handler does not re-run and has
/// no memory access there), so a caller needing the code across a real wait should
/// read it another way. Callers that pass NULL (the common case) are unaffected.
pub(super) fn wait_thread_end(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let thid = ctx.arg(0) as i32;
    let stat = ctx.arg(1);
    ctx.ret(0);
    if st.is_preemptive() && !st.join_block(thid, stat) {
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
    tracing::info!(target: "vitaslop::exit", "sceKernelCallModuleExit - process teardown");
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
                target: "vitaslop::err",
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
        st.msg_pipe_by_name(&name)
            .map_or(SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID, |uid| uid as u32),
    );
}

/// int sceKernelDeleteMsgPipe(SceUID uid)
///
/// A receiver still parked on the pipe is woken with `SCE_KERNEL_ERROR_WAIT_DELETE`: the
/// object it waited on is gone and nothing else would ever release it, as for every other
/// deleted waitable here.
pub(super) fn msg_pipe_delete(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    ctx.ret(if st.msg_pipe_remove(uid) {
        st.msgpipe_release(uid, crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE);
        0
    } else {
        SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
    });
}

/// int sceKernelCloseMsgPipe(SceUID uid)
///
/// Close releases a reference, not the pipe: references are not counted here, so a
/// live pipe stays live, as for every other sync family. An id naming no pipe is
/// refused with UNKNOWN_MSG_PIPE_ID.
pub(super) fn msg_pipe_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    ctx.ret(if st.msg_pipe(uid).is_some() {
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
/// >>> ONE FRAME, BECAUSE ONE FRAME IS ALL THAT IS KNOWN. The console unwinds through each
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
/// >>> A STACK SCAN, NOT AN UNWIND. The console unwinds through each module's ARM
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
pub(super) enum AtomicOp {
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
    let width_mask: u32 = if bits == 32 {
        u32::MAX
    } else {
        (1 << bits) - 1
    };
    let shift = (addr & 3) * 8;
    let field = width_mask << shift;
    let word_addr = addr & !3;
    let (v, c) = (value & width_mask, third & width_mask);
    let (old, ret) = loop {
        let cur = ctx.word(word_addr);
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
        let Some(new) = new else { break (old, old) };
        if ctx.cas_word(word_addr, cur, (cur & !field) | (new << shift)) == cur {
            break (old, new);
        }
    };
    let sign_extend = |x: u32| ((x << (32 - bits)) as i32 >> (32 - bits)) as u32;
    match op {
        AtomicOp::Set | AtomicOp::ClearMask => {}
        AtomicOp::AddUnless => ctx.ret((old != c) as u32),
        AtomicOp::CompareAndSet
        | AtomicOp::GetAndSet
        | AtomicOp::GetAndAdd
        | AtomicOp::GetAndSub
        | AtomicOp::GetAndAnd
        | AtomicOp::GetAndOr
        | AtomicOp::GetAndXor
        | AtomicOp::GetAndClear => ctx.ret(sign_extend(old)),
        _ => ctx.ret(sign_extend(ret)),
    }
    SvcOutcome::Continue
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
    let dst = ctx.arg(0);
    let dst_max = ctx.arg(1);
    let fmt_addr = ctx.arg(2);
    let mut out = Vec::new();
    // dst, dst_max, fmt are words 0..2; the variadic tail begins at word 3.
    cfmt::format_into(&mut out, ctx, fmt_addr, 3);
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
    let dst = ctx.arg(0);
    let dst_max = ctx.arg(1);
    let fmt_addr = ctx.arg(2);
    let ap = ctx.arg(3);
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

// ---------------------------------------------------------------------------
// sceClibMspace*: a general allocator over a block of the title's OWN memory.
//
// A title that manages its own heap hands the system a block and asks for an allocator
// over it. The allocator is real (see [`crate::mspace`]) and lives entirely inside the
// block the guest provided, so nothing here can collide with anything else in the guest
// address space - the failure mode `vitaslop-galloc-vs-main-stack` records.
// ---------------------------------------------------------------------------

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
                target: "vitaslop::cb",
                base = format_args!("{:#x}", base.addr()),
                capacity,
                "sceClibMspaceCreate"
            );
            Ptr(handle)
        }
        None => {
            tracing::warn!(
                target: "vitaslop::err",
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
            target: "vitaslop::err",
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
            target: "vitaslop::err",
            thid = st.current_thread(),
            msp = format_args!("{:#x}", msp.addr()),
            "{what}: no such memory space -> NULL"
        );
        return 0;
    };
    match space.alloc(size, align) {
        Some(p) => p,
        None => {
            // >>> REPORTED ONCE PER SPACE, NOT ONCE PER FAILURE.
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
                    target: "vitaslop::status",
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
            target: "vitaslop::err",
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
            target: "vitaslop::err",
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
                    target: "vitaslop::err",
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
                target: "vitaslop::err",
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
                target: "vitaslop::err",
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
mod atomic_tests {
    //! `sceKernelAtomic*` against guest memory: the value each form returns (new vs old,
    //! sign-extended), and that a narrow store leaves the rest of its word alone.
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const WORD: u32 = 0x100;

    /// Run one op on a fresh context over `bytes`; returns (r0, outcome was Continue).
    fn op(bytes: &mut [u8], o: AtomicOp, bits: u32, args: [u32; 3]) -> (u32, bool) {
        let mut regs = [0u32; REG_COUNT];
        regs[..3].copy_from_slice(&args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        let out = atomic(&mut ctx, o, bits);
        (ctx.regs[0], matches!(out, SvcOutcome::Continue))
    }

    fn word(bytes: &[u8]) -> u32 {
        u32::from_le_bytes(bytes[WORD as usize..WORD as usize + 4].try_into().unwrap())
    }

    fn set_word(bytes: &mut [u8], v: u32) {
        bytes[WORD as usize..WORD as usize + 4].copy_from_slice(&v.to_le_bytes());
    }

    #[test]
    fn thirty_two_bit_forms_return_new_or_old_as_named() {
        let mut b = vec![0u8; 0x200];
        set_word(&mut b, 10);
        assert_eq!(op(&mut b, AtomicOp::AddAndGet, 32, [WORD, 5, 0]).0, 15);
        assert_eq!(op(&mut b, AtomicOp::GetAndSub, 32, [WORD, 3, 0]).0, 15);
        assert_eq!(word(&b), 12);
        assert_eq!(op(&mut b, AtomicOp::GetAndClear, 32, [WORD, 4, 0]).0, 12);
        assert_eq!(word(&b), 8);
        assert_eq!(op(&mut b, AtomicOp::OrAndGet, 32, [WORD, 3, 0]).0, 11);
        assert_eq!(op(&mut b, AtomicOp::XorAndGet, 32, [WORD, 1, 0]).0, 10);
        assert_eq!(
            op(&mut b, AtomicOp::GetAndSet, 32, [WORD, 0xFFFF_FFFF, 0]).0,
            10
        );
        assert_eq!(op(&mut b, AtomicOp::AndAndGet, 32, [WORD, 0xF0, 0]).0, 0xF0);
    }

    #[test]
    fn compare_and_set_and_add_unless_store_only_on_their_condition() {
        let mut b = vec![0u8; 0x200];
        set_word(&mut b, 7);
        // A mismatch returns the current value and stores nothing.
        assert_eq!(op(&mut b, AtomicOp::CompareAndSet, 32, [WORD, 6, 99]).0, 7);
        assert_eq!(word(&b), 7);
        assert_eq!(op(&mut b, AtomicOp::CompareAndSet, 32, [WORD, 7, 99]).0, 7);
        assert_eq!(word(&b), 99);
        // AddUnless: false (nothing added) when the store holds `cmpv`.
        assert_eq!(op(&mut b, AtomicOp::AddUnless, 32, [WORD, 1, 99]).0, 0);
        assert_eq!(word(&b), 99);
        assert_eq!(op(&mut b, AtomicOp::AddUnless, 32, [WORD, 1, 5]).0, 1);
        assert_eq!(word(&b), 100);
    }

    #[test]
    fn narrow_stores_touch_only_their_bytes_and_sign_extend() {
        let mut b = vec![0u8; 0x200];
        set_word(&mut b, 0x1122_3344);
        // Byte 2 (0x22) + 0x70 = 0x92, a negative SceInt8: returned sign-extended.
        assert_eq!(
            op(&mut b, AtomicOp::AddAndGet, 8, [WORD + 2, 0x70, 0]).0,
            0xFFFF_FF92
        );
        assert_eq!(word(&b), 0x1192_3344);
        // The high halfword, wrapping: 0x1192 - 0x1193 = 0xFFFF = -1.
        assert_eq!(
            op(&mut b, AtomicOp::SubAndGet, 16, [WORD + 2, 0x1193, 0]).0,
            0xFFFF_FFFF
        );
        assert_eq!(word(&b), 0xFFFF_3344);
        // The low byte's CompareAndSet compares only its own bits.
        assert_eq!(
            op(&mut b, AtomicOp::CompareAndSet, 8, [WORD, 0x44, 0x55]).0,
            0x44
        );
        assert_eq!(word(&b), 0xFFFF_3355);
        // ClearMask is void: it changes the store and leaves r0 as the call left it.
        op(&mut b, AtomicOp::ClearMask, 16, [WORD, 0x3300, 0]);
        assert_eq!(word(&b), 0xFFFF_0055);
    }

    #[test]
    fn a_null_or_misaligned_store_stops_the_run() {
        let mut b = vec![0u8; 0x200];
        assert!(!op(&mut b, AtomicOp::AddAndGet, 32, [0, 1, 0]).1);
        assert!(!op(&mut b, AtomicOp::AddAndGet, 32, [WORD + 2, 1, 0]).1);
        assert!(!op(&mut b, AtomicOp::AddAndGet, 16, [WORD + 1, 1, 0]).1);
        assert!(op(&mut b, AtomicOp::AddAndGet, 8, [WORD + 3, 1, 0]).1);
    }
}

#[cfg(test)]
mod clib_search_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn clib_search_and_case_forms_follow_c_semantics() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x10a].copy_from_slice(b"AbcaBC\0xyz");
        b[0x120..0x123].copy_from_slice(b"BC\0");
        b[0x140..0x141].copy_from_slice(b"\0");
        b[0x160..0x165].copy_from_slice(b"dst\0\0");
        b[0x180..0x186].copy_from_slice(b"append");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };
        // sceClibStrchr: first match, terminator, and absence.
        assert_eq!(run(&mut b, 0x6140_76B7, [0x100, b'c' as u32, 0]), 0x102);
        assert_eq!(run(&mut b, 0x6140_76B7, [0x100, 0, 0]), 0x106);
        assert_eq!(run(&mut b, 0x6140_76B7, [0x100, b'z' as u32, 0]), 0);
        // sceClibStrstr: substring, empty needle, and absence.
        assert_eq!(run(&mut b, 0xE265_498B, [0x100, 0x120, 0]), 0x104);
        assert_eq!(run(&mut b, 0xE265_498B, [0x100, 0x140, 0]), 0x100);
        assert_eq!(run(&mut b, 0xE265_498B, [0x120, 0x100, 0]), 0);
        // sceClibMemchr searches raw bytes only within the given length.
        assert_eq!(run(&mut b, 0x407D_6153, [0x100, 0, 10]), 0x106);
        assert_eq!(run(&mut b, 0x407D_6153, [0x100, b'x' as u32, 6]), 0);
        // sceClibStrncat appends at most len bytes and always terminates.
        assert_eq!(run(&mut b, 0xA37E_6383, [0x160, 0x180, 3]), 0x160);
        assert_eq!(&b[0x160..0x168], b"dstapp\0\0");
        // sceClibTolower / sceClibToupper fold ASCII and leave other bytes alone.
        assert_eq!(run(&mut b, 0x4C54_71BC, [b'Q' as u32, 0, 0]), b'q' as u32);
        assert_eq!(run(&mut b, 0xB033_5388, [b'q' as u32, 0, 0]), b'Q' as u32);
        assert_eq!(run(&mut b, 0x4C54_71BC, [0xC3, 0, 0]), 0xC3);
        assert_eq!(run(&mut b, 0xB033_5388, [b'7' as u32, 0, 0]), b'7' as u32);
    }
}

#[cfg(test)]
mod clib_strl_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn strl_forms_bound_and_terminate() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abcdefg\0");
        b[0x140..0x145].copy_from_slice(b"xy\0zz");
        b[0x180..0x184].copy_from_slice(b"abcd");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };
        assert_eq!(run(&mut b, 0x2CDF_CD1C, [0x140, 0x100, 4]), 7);
        assert_eq!(&b[0x140..0x147], b"abc\0z\xee\xee");
        assert_eq!(run(&mut b, 0x2CDF_CD1C, [0x140, 0x100, 0]), 7);
        assert_eq!(&b[0x140..0x144], b"abc\0");
        assert_eq!(run(&mut b, 0x70CB_C2D5, [0x140, 0x100, 6]), 10);
        assert_eq!(&b[0x140..0x147], b"abcab\0\xee");
        assert_eq!(run(&mut b, 0x70CB_C2D5, [0x180, 0x100, 4]), 11);
        assert_eq!(&b[0x180..0x184], b"abcd");
    }
}

#[cfg(test)]
mod clib_strtoll_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn strtoll_parses_bases_signs_and_saturates() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let put = |b: &mut [u8], at: usize, s: &[u8]| {
            b[at..at + s.len()].copy_from_slice(s);
            b[at + s.len()] = 0;
        };
        put(&mut b, 0x100, b"  -0x1Fz");
        put(&mut b, 0x140, b"9223372036854775808");
        put(&mut b, 0x180, b"-9223372036854775809");
        put(&mut b, 0x1c0, b"  +1012");
        put(&mut b, 0x200, b"xyz");
        put(&mut b, 0x240, b"010");
        put(&mut b, 0x280, b"0x");
        let mut run = |b: &mut [u8], args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, 0x2E58_1B88, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            ((ctx.regs[1] as u64) << 32 | ctx.regs[0] as u64) as i64
        };
        let end = |b: &[u8]| u32::from_le_bytes(b[0x300..0x304].try_into().unwrap());
        assert_eq!(run(&mut b, [0x100, 0x300, 0]), -31);
        assert_eq!(end(&b), 0x107);
        assert_eq!(run(&mut b, [0x140, 0x300, 10]), i64::MAX);
        assert_eq!(end(&b), 0x153);
        assert_eq!(run(&mut b, [0x180, 0x300, 10]), i64::MIN);
        assert_eq!(end(&b), 0x194);
        assert_eq!(run(&mut b, [0x1c0, 0x300, 2]), 5);
        assert_eq!(end(&b), 0x1c6);
        assert_eq!(run(&mut b, [0x200, 0x300, 10]), 0);
        assert_eq!(end(&b), 0x200);
        assert_eq!(run(&mut b, [0x240, 0, 0]), 8);
        assert_eq!(run(&mut b, [0x280, 0x300, 0]), 0);
        assert_eq!(end(&b), 0x281);
        assert_eq!(run(&mut b, [0x240, 0x300, 1]), 0);
        assert_eq!(end(&b), 0x240);
    }
}

#[cfg(test)]
mod aeabi_div_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn aeabi_division_helpers_follow_rtabi() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        // __aeabi_idiv / __aeabi_idivmod: truncating quotient, remainder
        // takes the dividend's sign.
        assert_eq!(
            run(&mut b, 0x38D6_2D60, [(-7i32) as u32, 2, 0, 0])[0],
            (-3i32) as u32
        );
        assert_eq!(
            run(&mut b, 0x6710_4054, [(-7i32) as u32, 2, 0, 0])[..2],
            [(-3i32) as u32, (-1i32) as u32]
        );
        assert_eq!(
            run(&mut b, 0x6710_4054, [7, (-2i32) as u32, 0, 0])[..2],
            [(-3i32) as u32, 1]
        );
        // INT_MIN / -1 wraps to INT_MIN with remainder 0.
        assert_eq!(
            run(&mut b, 0x6710_4054, [0x8000_0000, 0xFFFF_FFFF, 0, 0])[..2],
            [0x8000_0000, 0]
        );
        // __aeabi_uidiv / __aeabi_uidivmod.
        assert_eq!(
            run(&mut b, 0xFB31_1F87, [0xFFFF_FFFF, 3, 0, 0])[0],
            0x5555_5555
        );
        assert_eq!(run(&mut b, 0xC333_91D1, [10, 3, 0, 0])[..2], [3, 1]);
        // Division by zero: the RTABI div0 value (0, or the type's extreme
        // on the dividend's side) and the dividend as remainder.
        assert_eq!(
            run(&mut b, 0x6710_4054, [5, 0, 0, 0])[..2],
            [0x7FFF_FFFF, 5]
        );
        assert_eq!(
            run(&mut b, 0x6710_4054, [(-5i32) as u32, 0, 0, 0])[..2],
            [0x8000_0000, (-5i32) as u32]
        );
        assert_eq!(run(&mut b, 0x6710_4054, [0, 0, 0, 0])[..2], [0, 0]);
        assert_eq!(
            run(&mut b, 0xC333_91D1, [5, 0, 0, 0])[..2],
            [0xFFFF_FFFF, 5]
        );
        assert_eq!(run(&mut b, 0x38D6_2D60, [5, 0, 0, 0])[0], 0x7FFF_FFFF);
        // __aeabi_ldivmod / __aeabi_uldivmod: quotient in r0:r1,
        // remainder in r2:r3.
        let lo = |v: i64| v as u32;
        let hi = |v: i64| (v >> 32) as u32;
        assert_eq!(
            run(&mut b, 0x6CBB_0E84, [lo(-7), hi(-7), 2, 0]),
            [lo(-3), hi(-3), lo(-1), hi(-1)]
        );
        assert_eq!(
            run(
                &mut b,
                0x6CBB_0E84,
                [0, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF]
            ),
            [0, 0x8000_0000, 0, 0]
        );
        assert_eq!(
            run(&mut b, 0x6CBB_0E84, [lo(-5), hi(-5), 0, 0]),
            [0, 0x8000_0000, lo(-5), hi(-5)]
        );
        assert_eq!(run(&mut b, 0xCDF7_708E, [10, 0, 3, 0]), [3, 0, 1, 0]);
        assert_eq!(
            run(&mut b, 0xCDF7_708E, [5, 0, 0, 0]),
            [0xFFFF_FFFF, 0xFFFF_FFFF, 5, 0]
        );
    }

    #[test]
    fn aeabi_long_long_and_conversion_helpers_follow_rtabi() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        let pair = |v: u64| [v as u32, (v >> 32) as u32];
        let two = |a: u64, c: u64| [pair(a)[0], pair(a)[1], pair(c)[0], pair(c)[1]];
        // __aeabi_lmul: wrapping 64-bit product in r0:r1.
        assert_eq!(
            run(&mut b, 0x141B_C4CE, two(0x1_0000_0001, 3))[..2],
            pair(0x3_0000_0003)
        );
        assert_eq!(
            run(&mut b, 0x141B_C4CE, two(u64::MAX, u64::MAX))[..2],
            pair(1)
        );
        assert_eq!(
            run(&mut b, 0x141B_C4CE, two(0x8000_0000_0000_0000, u64::MAX))[..2],
            pair(0x8000_0000_0000_0000)
        );
        // __aeabi_llsl / llsr / lasr: value in r0:r1, count in r2. A count
        // of 64 or more (a negative count reads the same way) shifts the
        // value out entirely; lasr keeps the sign.
        let shift = |v: u64, n: i32| [pair(v)[0], pair(v)[1], n as u32, 0];
        assert_eq!(run(&mut b, 0xA5DB_3A86, shift(1, 63))[..2], pair(1 << 63));
        assert_eq!(
            run(&mut b, 0xA5DB_3A86, shift(0xFFFF_FFFF, 32))[..2],
            pair(0xFFFF_FFFF_0000_0000)
        );
        assert_eq!(run(&mut b, 0xA5DB_3A86, shift(1, 64))[..2], pair(0));
        assert_eq!(run(&mut b, 0xA5DB_3A86, shift(1, -1))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0xCBDA_815C, shift(0x8000_0000_0000_0000, 63))[..2],
            pair(1)
        );
        assert_eq!(
            run(&mut b, 0xCBDA_815C, shift(u64::MAX - 7, 2))[..2],
            pair(0x3FFF_FFFF_FFFF_FFFE)
        );
        assert_eq!(run(&mut b, 0xCBDA_815C, shift(u64::MAX, 64))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(u64::MAX - 7, 2))[..2],
            pair(u64::MAX - 1)
        );
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(0x8000_0000_0000_0000, 63))[..2],
            pair(u64::MAX)
        );
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(u64::MAX, 64))[..2],
            pair(u64::MAX)
        );
        assert_eq!(
            run(&mut b, 0x21FF_67B9, shift(0x7FFF_FFFF_FFFF_FFFF, 64))[..2],
            pair(0)
        );
        // __aeabi_lcmp / ulcmp: -1, 0 or 1 in r0.
        assert_eq!(run(&mut b, 0x0D4F_0635, two(u64::MAX, 1))[0], u32::MAX);
        assert_eq!(run(&mut b, 0x0D4F_0635, two(5, 5))[0], 0);
        assert_eq!(run(&mut b, 0x0D4F_0635, two(6, 5))[0], 1);
        assert_eq!(
            run(
                &mut b,
                0x0D4F_0635,
                two(0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF)
            )[0],
            u32::MAX
        );
        assert_eq!(run(&mut b, 0x317B_3774, two(u64::MAX, 1))[0], 1);
        assert_eq!(run(&mut b, 0x317B_3774, two(5, 5))[0], 0);
        assert_eq!(run(&mut b, 0x317B_3774, two(0, u64::MAX))[0], u32::MAX);
        // __aeabi_f2lz / f2ulz: the float's bits arrive in r0 (the RTABI
        // core-register convention, not s0), the result returns in r0:r1.
        // Truncation toward zero, NaN to 0, saturation at the extremes.
        let farg = |v: f32| [v.to_bits(), 0, 0, 0];
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(-2.9))[..2],
            pair(u64::MAX - 1)
        );
        assert_eq!(run(&mut b, 0xAA1F_1B50, farg(f32::NAN))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(f32::INFINITY))[..2],
            pair(0x7FFF_FFFF_FFFF_FFFF)
        );
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(f32::NEG_INFINITY))[..2],
            pair(0x8000_0000_0000_0000)
        );
        assert_eq!(
            run(&mut b, 0xAA1F_1B50, farg(1e30))[..2],
            pair(0x7FFF_FFFF_FFFF_FFFF)
        );
        assert_eq!(run(&mut b, 0x609C_A961, farg(-1.5))[..2], pair(0));
        assert_eq!(run(&mut b, 0x609C_A961, farg(3.9))[..2], pair(3));
        assert_eq!(
            run(&mut b, 0x609C_A961, farg(f32::INFINITY))[..2],
            pair(u64::MAX)
        );
        assert_eq!(run(&mut b, 0x609C_A961, farg(f32::NAN))[..2], pair(0));
        // __aeabi_d2lz / d2ulz: the double's bits arrive in r0:r1.
        let darg = |v: f64| [pair(v.to_bits())[0], pair(v.to_bits())[1], 0, 0];
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(-2.9))[..2],
            pair(u64::MAX - 1)
        );
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(4611686018427387904.0))[..2],
            pair(1 << 62)
        );
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(-9223372036854775808.0))[..2],
            pair(0x8000_0000_0000_0000)
        );
        assert_eq!(
            run(&mut b, 0x5024_AB91, darg(1e30))[..2],
            pair(0x7FFF_FFFF_FFFF_FFFF)
        );
        assert_eq!(run(&mut b, 0x5024_AB91, darg(f64::NAN))[..2], pair(0));
        assert_eq!(run(&mut b, 0x6BB8_38EF, darg(-0.5))[..2], pair(0));
        assert_eq!(
            run(&mut b, 0x6BB8_38EF, darg(9223372036854775808.0))[..2],
            pair(0x8000_0000_0000_0000)
        );
        assert_eq!(
            run(&mut b, 0x6BB8_38EF, darg(18446744073709551616.0))[..2],
            pair(u64::MAX)
        );
        assert_eq!(
            run(&mut b, 0x6BB8_38EF, darg(f64::NEG_INFINITY))[..2],
            pair(0)
        );
    }
}

#[cfg(test)]
mod clib_abort_ctype_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn abort_is_fatal_and_ctype_lookup_classifies_ascii() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg;
            regs[14] = 0x1234;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            (outcome, ctx.regs[0])
        };
        for (ch, class) in [
            (0, 0x20),
            (b'\t' as u32, 0x08),
            (b' ' as u32, 0x18),
            (b'!' as u32, 0x10),
            (b'5' as u32, 0x04),
            (b'A' as u32, 0x41),
            (b'G' as u32, 0x01),
            (b'a' as u32, 0x42),
            (b'g' as u32, 0x02),
            (127, 0x20),
            (128, 0),
            (u32::MAX, 0),
        ] {
            let (outcome, got) = run(&mut b, 0xD8EB_BB7E, ch);
            assert!(matches!(outcome, SvcOutcome::Continue), "{ch}");
            assert_eq!(got, class, "{ch}");
        }
        let (outcome, _) = run(&mut b, 0x2F2C_6046, 0);
        assert!(matches!(
            outcome,
            SvcOutcome::Fatal(message) if message.starts_with("sceClibAbort:")
        ));
        let summary = st.faults.summary();
        assert!(summary.contains("guest abort"), "{summary}");
        assert!(summary.contains("at 0x00001234: sceClibAbort:"), "{summary}");
    }
}

#[cfg(test)]
mod clib_dprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn dprintf_forms_write_to_the_named_descriptor() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x109].copy_from_slice(b"n=%d %s\n\0");
        b[0x140..0x143].copy_from_slice(b"ok\0");
        b[0x180..0x186].copy_from_slice(b"v=%d\n\0");
        b[0x1c0..0x1c4].copy_from_slice(&7u32.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };

        assert_eq!(run(&mut st, &mut b, 0x4340_EF77, [2, 0x100, 42, 0x140]), 8);
        assert_eq!(st.capture.stderr, b"n=42 ok\n");
        assert_eq!(run(&mut st, &mut b, 0xABC6_893C, [1, 0x180, 0x1c0, 0]), 4);
        assert_eq!(st.capture.stdout, b"v=7\n");
        assert_eq!(run(&mut st, &mut b, 0x4340_EF77, [0x7777, 0x100, 1, 0x140]), 0x8001_0009);
        assert_eq!(st.capture.stdout, b"v=7\n");
        assert_eq!(st.capture.stderr, b"n=42 ok\n");
    }
}

#[cfg(test)]
mod clib_mspace_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn remaining_mspace_forms_allocate_report_and_refuse() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x4000];
        b[0x1000..0x1800].fill(0xAA);
        b[0x80..0x90].fill(0x5A);
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0]
        };
        let word = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());

        assert_eq!(run(&mut b, 0x3B9E_301A, [0x1000, 0x800, 0, 0]), 0x1000);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 1);

        let p = run(&mut b, 0x6783_74AD, [0x1000, 4, 8, 0]) as usize;
        assert_ne!(p, 0);
        assert!(b[p..p + 32].iter().all(|&x| x == 0));
        assert_eq!(run(&mut b, 0x46A0_2279, [p as u32, 0, 0, 0]), 32);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 0);
        for i in 0..32 {
            b[p + i] = i as u8;
        }
        run(&mut b, 0x8CC1_D38E, [0x1000, 0x80, 0, 0]);
        assert_eq!(
            [
                word(&b, 0x80),
                word(&b, 0x84),
                word(&b, 0x88),
                word(&b, 0x8c)
            ],
            [0x800, 0x800, 32, 32]
        );

        let q = run(&mut b, 0x7748_91D6, [0x1000, p as u32, 64, 0]) as usize;
        assert_ne!(q, 0);
        assert_eq!(&b[q..q + 32], &(0u8..32).collect::<Vec<_>>()[..]);
        assert_eq!(run(&mut b, 0x46A0_2279, [q as u32, 0, 0, 0]), 64);

        let r = run(&mut b, 0x586A_C68D, [0x1000, q as u32, 48, 256]) as usize;
        assert_ne!(r, 0);
        assert_eq!(r % 256, 0);
        assert_eq!(&b[r..r + 32], &(0u8..32).collect::<Vec<_>>()[..]);

        assert_eq!(run(&mut b, 0x6783_74AD, [0x1000, 0x4000_0001, 4, 0]), 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, 0x3000, 16, 0]), 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, r as u32, 0x1_0000, 0]), 0);
        assert_eq!(run(&mut b, 0x46A0_2279, [r as u32, 0, 0, 0]), 48);
        assert_eq!(run(&mut b, 0x6783_74AD, [0x1000, 1, 0xFFFF_FFFF, 0]), 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, r as u32, 0xFFFF_FFFF, 0]), 0);
        assert_eq!(
            run(&mut b, 0x586A_C68D, [0x1000, r as u32, 16, 0x8000_0001]),
            0
        );
        assert_eq!(
            run(&mut b, 0x586A_C68D, [0x1000, r as u32, 16, 0x8000_0000]),
            0
        );
        assert_eq!(run(&mut b, 0x46A0_2279, [r as u32, 0, 0, 0]), 48);
        run(&mut b, 0x8CC1_D38E, [0x1000, 0xFFFF_FFF8, 0, 0]);
        assert_eq!(run(&mut b, 0x46A0_2279, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut b, 0x46A0_2279, [0x3000, 0, 0, 0]), 0);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x9999, 0, 0, 0]), 0);
        b[0x80..0x90].fill(0x5A);
        run(&mut b, 0x738E_0322, [0x9999, 0x80, 0, 0]);
        assert!(b[0x80..0x90].iter().all(|&x| x == 0x5A));

        run(&mut b, 0x9C56_B4D1, [0x1000, r as u32, 0, 0]);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 1);
        run(&mut b, 0x738E_0322, [0x1000, 0x80, 0, 0]);
        assert_eq!(
            [word(&b, 0x80), word(&b, 0x84), word(&b, 0x8c)],
            [0x800, 0x800, 0]
        );
        assert!(word(&b, 0x88) >= 64);

        let s = run(&mut b, 0x7748_91D6, [0x1000, 0, 16, 0]);
        assert_ne!(s, 0);
        assert_eq!(run(&mut b, 0x7748_91D6, [0x1000, s, 0, 0]), 0);
        assert_eq!(run(&mut b, 0xD1D5_9701, [0x1000, 0, 0, 0]), 1);
        assert_eq!(run(&mut b, 0x3B9E_301A, [0xFFFF_FFF0, 0x20, 0, 0]), 0);
        assert_eq!(run(&mut b, 0x3B9E_301A, [1, 0xFFFF_FFFE, 0, 0]), 1);
        assert_eq!(run(&mut b, 0x6783_74AD, [1, 1, 0xFFFF_FFFE, 0]), 0);
    }
}

#[cfg(test)]
mod msg_pipe_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    const COUNTS: u32 = 0x100;

    fn call(
        st: &mut VitaState,
        bytes: &mut [u8],
        f: fn(&mut GuestCtx, &mut VitaState),
        args: &[u32],
    ) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..args.len()].copy_from_slice(args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, st);
        ctx.regs[0]
    }

    /// The backtrace is the caller's own frame - `sp` and the return address - counted, with
    /// the depth (or SCE_OK under DONT_EXCEED) returned; a buffer too small for a frame gets
    /// none.
    #[test]
    fn backtrace_self_reports_the_callers_frame() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x3F0;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            backtrace_self(&mut ctx, &mut st);
            ctx.regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        assert_eq!(run(&mut b, [0x100, 0x100, 0x200, 0]), 1);
        assert_eq!((w(&b, 0x100), w(&b, 0x104), w(&b, 0x200)), (0x3F0, 0x8100_1235, 1));
        assert_eq!(run(&mut b, [0x100, 0x100, 0x200, 2]), 0, "DONT_EXCEED returns SCE_OK");
        assert_eq!(run(&mut b, [0, 0x100, 0x200, 0]), SCE_KERNEL_ERROR_INVALID_ARGUMENT);
    }

    /// `sceKernelBacktraceSelf`, dispatched by its raw NID: the published
    /// declaration allows a null buffer when the size is zero and an
    /// optional frame-count pointer, and requires a non-null buffer to
    /// hold at least one frame.
    #[test]
    fn backtrace_self_honours_published_buffer_rules() {
        const BACKTRACE_SELF: u32 = 0xD16C_03B0;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x3F0;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, BACKTRACE_SELF, &mut ctx, &mut st);
            assert!(matches!(out, SvcOutcome::Continue));
            regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Null buffer, zero size: depth only, zero frames written.
        put(&mut b, 0x200, 0xDEAD_BEEF);
        assert_eq!(run(&mut b, [0, 0, 0x200, 0]), 1, "depth with no buffer");
        assert_eq!(w(&b, 0x200), 0, "no frames written");
        assert_eq!(
            run(&mut b, [0, 0, 0, 2]),
            0,
            "DONT_EXCEED, no count pointer"
        );
        // The frame-count pointer is optional with a real buffer too.
        assert_eq!(run(&mut b, [0x100, 8, 0, 0]), 1);
        assert_eq!((w(&b, 0x100), w(&b, 0x104)), (0x3F0, 0x8100_1235));
        // A non-null buffer too small for one frame is refused and
        // writes nothing, count pointer included.
        put(&mut b, 0x100, 0xDEAD_BEEF);
        put(&mut b, 0x200, 0xDEAD_BEEF);
        for size in [0, 4, 7] {
            assert_eq!(
                run(&mut b, [0x100, size, 0x200, 0]),
                SCE_KERNEL_ERROR_INVALID_ARGUMENT,
                "buffer size {size}"
            );
            assert_eq!(w(&b, 0x100), 0xDEAD_BEEF, "buffer untouched");
            assert_eq!(w(&b, 0x200), 0xDEAD_BEEF, "count untouched");
        }
        // A null buffer with a nonzero size stays refused.
        assert_eq!(
            run(&mut b, [0, 8, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(w(&b, 0x200), 0xDEAD_BEEF, "count untouched");
    }

    /// The backtrace scans the caller's stack for return addresses in the loaded
    /// image, writes `{ sp, pc }` frames, counts the full depth even when the
    /// buffer is too small, and returns SCE_OK under DONT_EXCEED.
    #[test]
    fn backtrace_scans_the_callers_stack() {
        // The code range is the guest region, so the state stands at IMAGE_BASE.
        // The region is 2 MiB so the planted 0x8112xxxx return address falls
        // inside it - with a 0x4000 region it would be out of range and uncounted.
        let mut st = VitaState::new(0x8100_0000, 0x200_000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        // Fake return addresses on the stack, with data words between them. The
        // output buffer (0x100) and the frame-count slot (0x120) sit BELOW sp
        // (0x180): the scan reads upward from sp, so the frames it writes can
        // never be re-read as stack words by a later run.
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut b, 0x190, 0x8100_1235);
        put(&mut b, 0x194, 0x0000_0042);
        put(&mut b, 0x198, 0x8112_c845);
        put(&mut b, 0x19c, 0x8105_a366);
        let mut run = |b: &mut [u8], args: [u32; 5]| {
            // The 5th argument is passed on the stack, per the ARM ABI (see
            // `GuestCtx::arg`): it sits at [sp], not in r4, so it is written
            // there before the call. Its value (0 or 2) is not a code address,
            // so the scan starting at sp does not count it as a frame.
            b[0x180..0x184].copy_from_slice(&args[4].to_le_bytes());
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            regs[13] = 0x180;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            backtrace(&mut ctx, &mut st);
            ctx.regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        // Three frames fit: depth 3, three frames written, count 3.
        assert_eq!(run(&mut b, [0, 0x100, 24, 0x120, 0]), 3);
        assert_eq!(
            (w(&b, 0x100), w(&b, 0x104), w(&b, 0x108), w(&b, 0x10c)),
            (0x190, 0x8100_1235, 0x198, 0x8112_c845)
        );
        assert_eq!((w(&b, 0x110), w(&b, 0x114)), (0x19c, 0x8105_a366));
        assert_eq!(w(&b, 0x120), 3);
        // One frame of room: depth is still 3, one frame written.
        assert_eq!(run(&mut b, [0, 0x100, 8, 0x120, 0]), 3);
        assert_eq!(w(&b, 0x120), 1);
        assert_eq!((w(&b, 0x100), w(&b, 0x104)), (0x190, 0x8100_1235));
        // DONT_EXCEED returns SCE_OK with the same count.
        assert_eq!(run(&mut b, [0, 0x100, 24, 0x120, 2]), 0);
        assert_eq!(w(&b, 0x120), 3);
        // No buffer and no size: depth only, nothing written.
        assert_eq!(run(&mut b, [0, 0, 0, 0x120, 0]), 3);
        assert_eq!(w(&b, 0x120), 0);
        // A NULL buffer with a size, and a too-small buffer, are invalid.
        assert_eq!(
            run(&mut b, [0, 0, 8, 0x120, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            run(&mut b, [0, 0x100, 4, 0x120, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        // An unknown thread id reports so.
        assert_eq!(
            run(&mut b, [0x777, 0x100, 24, 0x120, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID
        );
    }

    #[test]
    fn underscore_backtrace_unpacks_args() {
        // `_sceKernelBacktrace(thread_id, buffer, size, args)` requires the
        // args block, whose num_frames/mode are the sce form's last two
        // arguments and whose reserved words are unused; a null args block
        // is refused and num_frames may be null.
        let mut st = VitaState::new(0x8100_0000, 0x200_000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut b, 0x190, 0x8100_1235);
        put(&mut b, 0x194, 0x0000_0042);
        put(&mut b, 0x198, 0x8112_c845);
        put(&mut b, 0x19c, 0x8105_a366);
        // Args block below sp: { num_frames = 0x120, mode, reserved, reserved }.
        put(&mut b, 0x140, 0x120);
        put(&mut b, 0x148, 0xDEAD_BEEF);
        put(&mut b, 0x14c, 0xDEAD_BEEF);
        let mut run = |b: &mut [u8], args_ptr: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[0, 0x100, 24, args_ptr]);
            regs[13] = 0x180;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, 0xBF37_1A98, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "0xbf371a98 must dispatch, not stop the run"
            );
            regs[0]
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        assert_eq!(run(&mut b, 0), SCE_KERNEL_ERROR_INVALID_ARGUMENT);
        assert_eq!(w(&b, 0x120), 0, "nothing written on refusal");
        assert_eq!(run(&mut b, 0x140), 3);
        assert_eq!(
            (w(&b, 0x100), w(&b, 0x104), w(&b, 0x108), w(&b, 0x10c)),
            (0x190, 0x8100_1235, 0x198, 0x8112_c845)
        );
        assert_eq!(w(&b, 0x120), 3);
        // The args block is read, never written.
        assert_eq!((w(&b, 0x148), w(&b, 0x14c)), (0xDEAD_BEEF, 0xDEAD_BEEF));
        // DONT_EXCEED through the block's mode returns SCE_OK.
        put(&mut b, 0x144, 2);
        assert_eq!(run(&mut b, 0x140), 0);
        assert_eq!(w(&b, 0x120), 3);
        // A null num_frames is allowed, as the declaration promises.
        put(&mut b, 0x140, 0);
        put(&mut b, 0x144, 0);
        assert_eq!(run(&mut b, 0x140), 3);
    }

    #[test]
    fn underscore_get_thread_info_requires_full_info_size() {
        // `_sceKernelGetThreadInfo(id, info, opt)` requires the opt block,
        // whose info_size is the number of bytes to copy to and from info
        // and whose unused word is ignored; only the full 0x80-byte info
        // is answered, exactly as the sce form.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xA5u8; 0x1000];
        b[0x100..0x107].copy_from_slice(b"worker\0");
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        // Stack args for create: attr, cpu affinity mask, option.
        put(&mut b, 0x600, 1);
        put(&mut b, 0x604, 0x0001_0000);
        put(&mut b, 0x608, 0);
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x600;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        // sceKernelCreateThread: name, entry, priority, stack size.
        let id = run(&mut st, &mut b, 0xC5C1_1EE7, [0x100, 0x2000, 0x40, 0x4000]) as i32;
        assert!(id > 0, "create thread {id:#x}");
        // Opt block at 0x500: { info_size, unused sentinel }.
        put(&mut b, 0x504, 0xDEAD_BEEF);
        // A null opt block is refused, writing nothing.
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0x300, 0, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(&b[0x300..0x380], &[0xA5u8; 0x80]);
        // A partial or oversized info_size is refused, writing nothing.
        for size in [0x7Cu32, 0x84] {
            put(&mut b, 0x500, size);
            assert_eq!(
                run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0x300, 0x500, 0]),
                SCE_KERNEL_ERROR_INVALID_ARGUMENT
            );
            assert_eq!(&b[0x300..0x380], &[0xA5u8; 0x80]);
        }
        // The full size answers exactly as the sce form.
        put(&mut b, 0x500, 0x80);
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0x300, 0x500, 0]),
            0
        );
        assert_eq!((w(&b, 0x300), w(&b, 0x304)), (0x80, 0x1000));
        assert_eq!(&b[0x308..0x30F], b"worker\0");
        assert_eq!(
            (
                w(&b, 0x328),
                w(&b, 0x330),
                w(&b, 0x338),
                w(&b, 0x33C),
                w(&b, 0x340),
                w(&b, 0x344),
                w(&b, 0x348)
            ),
            (1, 0x2000, 0x4000, 0x40, 0x40, 0x0001_0000, 0x0001_0000),
            "attr, entry, stack size, priorities, affinity masks"
        );
        assert_eq!(b[0x380], 0xA5, "past the info is untouched");
        assert_eq!(w(&b, 0x504), 0xDEAD_BEEF, "unused word untouched");
        assert_eq!(
            run(&mut st, &mut b, 0x8D9C_5461, [id as u32, 0x400, 0, 0]),
            0
        );
        assert_eq!(&b[0x300..0x380], &b[0x400..0x480], "same bytes as sce");
        // An unknown id and a null info keep the sce form's answer.
        put(&mut b, 0x300, 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [0x7777, 0x300, 0x500, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID
        );
        assert_eq!(w(&b, 0x300), 0xA5A5_A5A5);
        assert_eq!(
            run(&mut st, &mut b, 0xB373_D8A1, [id as u32, 0, 0x500, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_THREAD_ID
        );
    }

    /// The callback spellings of send/receive move the same bytes through
    /// the same pipe; unknown ids refuse with the msg-pipe family error.
    #[test]
    fn msg_pipe_callback_spellings_move_the_same_bytes() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]) as i32;
        b[0x200..0x203].copy_from_slice(&[9u8, 8, 7]);
        // Stack args: result pointer at [sp], timeout pointer at [sp + 4].
        let dispatch6 = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            b[0x300..0x304].copy_from_slice(&0x210u32.to_le_bytes());
            b[0x304..0x308].copy_from_slice(&0u32.to_le_bytes());
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0])
        };
        // First call through dispatch with the raw NID: unhandled before this batch.
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0xA5CA_74AC, [uid as u32, 0x200, 3, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(u32::from_le_bytes(b[0x210..0x214].try_into().unwrap()), 3);
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x33AF_829B, [uid as u32, 0x220, 3, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(&b[0x220..0x223], &[9u8, 8, 7]);
        assert_eq!(u32::from_le_bytes(b[0x210..0x214].try_into().unwrap()), 3);
        for nid in [0xA5CA_74ACu32, 0x33AF_829B] {
            let (outcome, ret) = dispatch6(&mut st, &mut b, nid, [0x7777, 0x200, 3, 0]);
            assert!(matches!(outcome, SvcOutcome::Continue));
            assert_eq!(ret, SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        }
    }

    /// The vector forms gather on send and scatter on receive, in segment order, with
    /// the total in `result`; the callback and TRY spellings share them, a TRY receive
    /// on an empty pipe times out, and unknown ids refuse. A blocking vector receive
    /// parks and a later plain send scatters into its segments.
    #[test]
    fn msg_pipe_vector_forms_gather_and_scatter() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]) as i32;
        let put = |b: &mut [u8], a: usize, v: u32| {
            b[a..a + 4].copy_from_slice(&v.to_le_bytes());
        };
        let word = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());
        // Send table at 0x280: {0x200, 2}, {0x210, 3}. Receive table at 0x290:
        // {0x220, 4}, {0x230, 4}. Result at 0x2A0, stack args at 0x300.
        b[0x200..0x202].copy_from_slice(&[1u8, 2]);
        b[0x210..0x213].copy_from_slice(&[3u8, 4, 5]);
        for (a, v) in [(0x280, 0x200), (0x284, 2), (0x288, 0x210), (0x28c, 3)] {
            put(&mut b, a, v);
        }
        for (a, v) in [(0x290, 0x220), (0x294, 4), (0x298, 0x230), (0x29c, 4)] {
            put(&mut b, a, v);
        }
        let dispatch6 = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            b[0x300..0x304].copy_from_slice(&0x2A0u32.to_le_bytes());
            b[0x304..0x308].copy_from_slice(&0u32.to_le_bytes());
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0])
        };
        // First call through dispatch with the raw NID: unhandled before this batch.
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x94D5_06F7, [uid as u32, 0x280, 2, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        // ASAP scatter: 5 bytes fill the first segment and one byte of the second.
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x9F89_9087, [uid as u32, 0x290, 2, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        assert_eq!(&b[0x220..0x224], &[1u8, 2, 3, 4]);
        assert_eq!(b[0x230], 5);
        // Callback send, TRY receive; then TRY send, callback receive.
        let (_, ret) = dispatch6(&mut st, &mut b, 0x9C6F_7F79, [uid as u32, 0x280, 2, 0]);
        assert_eq!(ret, 0);
        let (_, ret) = dispatch6(&mut st, &mut b, 0x86EC_C0FF, [uid as u32, 0x290, 2, 0]);
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        let (_, ret) = dispatch6(&mut st, &mut b, 0x60DB_346F, [uid as u32, 0x280, 2, 0]);
        assert_eq!(ret, 0);
        let (_, ret) = dispatch6(&mut st, &mut b, 0xBE5B_3E27, [uid as u32, 0x290, 2, 0]);
        assert_eq!(ret, 0);
        assert_eq!(word(&b, 0x2A0), 5);
        // TRY receive on the now-empty pipe times out with nothing received.
        put(&mut b, 0x2A0, 0xFFFF);
        let (outcome, ret) = dispatch6(&mut st, &mut b, 0x86EC_C0FF, [uid as u32, 0x290, 2, 0]);
        assert!(matches!(outcome, SvcOutcome::Continue));
        assert_eq!(ret, 0x8002_8005);
        assert_eq!(word(&b, 0x2A0), 0);
        // Unknown ids refuse on both vector forms.
        for nid in [0x94D5_06F7u32, 0x9F89_9087] {
            let (outcome, ret) = dispatch6(&mut st, &mut b, nid, [0x7777, 0x280, 2, 0]);
            assert!(matches!(outcome, SvcOutcome::Continue));
            assert_eq!(ret, SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID);
        }
        // A FULL vector receive for 8 bytes parks on the empty pipe; a plain send of
        // 8 bytes then scatters across both segments and reports the total.
        b[0x220..0x238].fill(0);
        let (outcome, _) = dispatch6(&mut st, &mut b, 0x9F89_9087, [uid as u32, 0x290, 2, 1]);
        assert!(matches!(outcome, SvcOutcome::Block));
        b[0x200..0x208].copy_from_slice(&[10u8, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[uid as u32, 0x200, 8, 0]),
            0
        );
        assert_eq!(&b[0x220..0x224], &[10u8, 11, 12, 13]);
        assert_eq!(&b[0x230..0x234], &[14u8, 15, 16, 17]);
        assert_eq!(word(&b, 0x2A0), 8);
    }

    /// A cancel wakes each parked receiver with WAIT_CANCEL, counts them (and the senders,
    /// which never park), and empties the pipe; a delete wakes the rest with WAIT_DELETE.
    #[test]
    fn cancel_releases_receivers_and_empties_the_pipe() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]) as i32;
        st.msg_pipe_mut(uid).unwrap().extend([1u8, 2]);
        st.set_current(7);
        st.msgpipe_block(uid, 0x200, 4, true, 0, None);
        st.set_current(8);
        st.msgpipe_block(uid, 0x200, 4, true, 0, None);
        st.take_wakes();

        assert_eq!(
            call(&mut st, &mut b, msg_pipe_cancel, &[uid as u32, COUNTS, COUNTS + 4]),
            0
        );
        assert_eq!(u32::from_le_bytes(b[0x100..0x104].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(b[0x104..0x108].try_into().unwrap()), 2);
        assert_eq!(st.take_wakes(), vec![7, 8]);
        assert_eq!(st.take_resume_code(7), Some(SCE_KERNEL_ERROR_WAIT_CANCEL));
        assert_eq!(st.take_resume_code(8), Some(SCE_KERNEL_ERROR_WAIT_CANCEL));
        assert!(st.msg_pipe(uid).unwrap().is_empty());
        assert_eq!(b[0x200], 0xAA, "a cancelled receive writes nothing");

        // NULL count pointers are allowed; nothing is waiting now.
        assert_eq!(call(&mut st, &mut b, msg_pipe_cancel, &[uid as u32, 0, 0]), 0);
        assert!(st.take_wakes().is_empty());

        st.set_current(9);
        st.msgpipe_block(uid, 0x200, 4, true, 0, None);
        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid as u32]), 0);
        assert_eq!(
            st.take_resume_code(9),
            Some(crate::host_calls::SCE_KERNEL_ERROR_WAIT_DELETE)
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_cancel, &[uid as u32, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Every call on a pipe that does not exist - never created or already
    /// deleted - answers UNKNOWN_MSG_PIPE_ID, not a generic argument error;
    /// a live pipe still sends, receives, and deletes cleanly.
    #[test]
    fn unknown_message_pipe_is_refused_by_every_call() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let unknown = 0x7777u32;
        let receive = |st: &mut VitaState, b: &mut [u8], uid: u32, try_form: bool| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&[uid, 0x200, 4, 0]);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = msg_pipe_receive(&mut ctx, st, try_form);
            assert!(matches!(outcome, SvcOutcome::Continue));
            ctx.regs[0]
        };

        assert_eq!(
            call(&mut st, &mut b, msg_pipe_delete, &[unknown]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_cancel, &[unknown, 0, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[unknown, 0x200, 4, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            receive(&mut st, &mut b, unknown, false),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            receive(&mut st, &mut b, unknown, true),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]);
        b[0x200..0x204].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]),
            0
        );
        assert_eq!(receive(&mut st, &mut b, uid, true), 0);
        assert_eq!(&b[0x200..0x204], &[1, 2, 3, 4]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_delete, &[uid]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Closing a live pipe succeeds and leaves it usable; closing an id that
    /// names no pipe - never created, deleted, or another family's object -
    /// answers UNKNOWN_MSG_PIPE_ID.
    #[test]
    fn close_message_pipe_keeps_live_pipe_and_refuses_unknown() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[0x7777]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        let sema = st.create_sema("s", 0, 0, 1);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[sema as u32]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0, 0, 0, 0x100]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_close, &[uid]), 0);
        b[0x200..0x204].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        assert_eq!(st.msg_pipe(uid as i32).unwrap().len(), 4);

        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_close, &[uid]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Opening resolves only a live pipe created openable under that name: an
    /// unknown or null name, a non-openable pipe, another family's object with
    /// the same name, and a deleted pipe all answer UNKNOWN_MSG_PIPE_ID.
    #[test]
    fn open_message_pipe_resolves_only_openable_live_pipe() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x300..0x305].copy_from_slice(b"pipe\0");
        b[0x320..0x325].copy_from_slice(b"nope\0");
        b[0x340..0x345].copy_from_slice(b"shut\0");
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0x320]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let sema = st.create_sema("pipe", 0x80, 0, 1);
        let shut = call(&mut st, &mut b, msg_pipe_create, &[0x340, 0, 0, 0x100]);
        assert_ne!(shut, sema as u32);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0x340]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0x300, 0, 0x80, 0x100]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_open, &[0x300]), uid);
        b[0x200..0x204].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        assert_eq!(st.msg_pipe(uid as i32).unwrap().len(), 4);

        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_open, &[0x300]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }

    /// Info reports the creation name, attr and bufSize with live free space
    /// and receive waiters; freeSize floors at 0 past bufSize, and an unknown
    /// id, another family's object, a NULL info and a deleted pipe all answer
    /// UNKNOWN_MSG_PIPE_ID.
    #[test]
    fn message_pipe_info_reports_creation_and_live_state() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        b[0x300..0x305].copy_from_slice(b"pipe\0");
        let w = |b: &[u8], a: usize| u32::from_le_bytes(b[a..a + 4].try_into().unwrap());

        let sema = st.create_sema("pipe", 0x80, 0, 1);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[0x7777, 0x100]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[sema as u32, 0x100]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );

        let uid = call(&mut st, &mut b, msg_pipe_create, &[0x300, 0, 0x80, 0x10]);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[uid, 0]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
        b[0x200..0x204].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        st.set_current(7);
        st.msgpipe_block(uid as i32, 0x220, 4, true, 0, None);

        assert_eq!(call(&mut st, &mut b, msg_pipe_info, &[uid, 0x100]), 0);
        assert_eq!((w(&b, 0x100), w(&b, 0x104)), (0x3C, uid));
        assert_eq!(&b[0x108..0x10D], b"pipe\0");
        assert!(b[0x10D..0x128].iter().all(|&x| x == 0));
        // attr, bufSize, freeSize (0x10 - 4 buffered), send waiters, receive waiters.
        assert_eq!(
            (
                w(&b, 0x128),
                w(&b, 0x12C),
                w(&b, 0x130),
                w(&b, 0x134),
                w(&b, 0x138)
            ),
            (0x80, 0x10, 0xC, 0, 1)
        );

        // Buffered past bufSize: freeSize floors at 0, never wraps.
        assert_eq!(call(&mut st, &mut b, msg_pipe_cancel, &[uid, 0, 0]), 0);
        for _ in 0..5 {
            assert_eq!(call(&mut st, &mut b, msg_pipe_send, &[uid, 0x200, 4, 0]), 0);
        }
        assert_eq!(call(&mut st, &mut b, msg_pipe_info, &[uid, 0x100]), 0);
        assert_eq!(w(&b, 0x130), 0);

        assert_eq!(call(&mut st, &mut b, msg_pipe_delete, &[uid]), 0);
        assert_eq!(
            call(&mut st, &mut b, msg_pipe_info, &[uid, 0x100]),
            SCE_KERNEL_ERROR_UNKNOWN_MSG_PIPE_ID
        );
    }
}

#[cfg(test)]
mod module_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// No module loader exists, so every path answers NOENT and `*status` is
    /// left alone; a null path is the caller's error.
    #[test]
    fn load_start_module_always_reports_no_such_module() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x10F].copy_from_slice(b"app0:mod.suprx\0");
        b[0x200..0x204].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let mut run = |b: &mut [u8], args: [u32; 6]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            regs[13] = 0x300;
            b[0x300..0x304].copy_from_slice(&args[4].to_le_bytes());
            b[0x304..0x308].copy_from_slice(&args[5].to_le_bytes());
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            load_start_module(&mut ctx, &mut st);
            ctx.regs[0] as i32
        };
        assert_eq!(
            run(&mut b, [0x100, 0, 0, 0, 0, 0x200]),
            SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
        );
        assert_eq!(
            u32::from_le_bytes(b[0x200..0x204].try_into().unwrap()),
            0xDEAD_BEEF
        );
        assert_eq!(
            run(&mut b, [0, 0, 0, 0, 0, 0x200]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
        );
    }

    #[test]
    fn underscore_load_start_module_dispatches_like_sce_form() {
        // `_sceKernelLoadStartModule(path, args, argp, flags)` is the sce
        // form without its trailing option/status arguments, so it answers
        // the same NOENT (or invalid argument for a null path) and writes
        // nothing through the stack slots it does not provide.
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x10F].copy_from_slice(b"app0:mod.suprx\0");
        b[0x200..0x204].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        b[0x304..0x308].copy_from_slice(&0x200u32.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(
            run(&mut st, &mut b, 0x6064_7592, [0x100, 0, 0, 0]),
            SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
        );
        assert_eq!(
            run(&mut st, &mut b, 0x2DCC_4AFA, [0x100, 0, 0, 0]),
            SCE_KERNEL_ERROR_LOAD_MODULE_NOENT as i32
        );
        assert_eq!(
            run(&mut st, &mut b, 0x6064_7592, [0, 0, 0, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
        );
        assert_eq!(
            u32::from_le_bytes(b[0x200..0x204].try_into().unwrap()),
            0xDEAD_BEEF,
            "no status write"
        );
        assert_eq!(
            u32::from_le_bytes(b[0x304..0x308].try_into().unwrap()),
            0x200,
            "stack slots untouched"
        );
    }
}

#[cfg(test)]
mod random_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn underscore_get_random_number_honours_dst_size() {
        // `_sceKernelGetRandomNumber(dst, length, param)` generates `length`
        // bytes (at most 0x40) and copies `param.dst_size` of them (also at
        // most 0x40), zero-filling past `length`; the reserved word is
        // ignored. The sce form sets both sizes equal.
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x300;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        let fresh = || VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));

        // length 8, dst_size 4: four bytes land, all eight are consumed.
        let mut a = fresh();
        let mut ba = vec![0xA5u8; 0x400];
        ba[0x200..0x204].copy_from_slice(&4u32.to_le_bytes());
        ba[0x204..0x208].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut a, &mut ba, 0xC37E_818C, [0x100, 8, 0x200, 0]), 0);
        assert_eq!(run(&mut a, &mut ba, 0xB270_0165, [0x110, 8, 0, 0]), 0);
        let mut b = fresh();
        let mut bb = vec![0u8; 0x400];
        assert_eq!(run(&mut b, &mut bb, 0xB270_0165, [0x100, 8, 0, 0]), 0);
        assert_eq!(run(&mut b, &mut bb, 0xB270_0165, [0x110, 8, 0, 0]), 0);
        assert_eq!(&ba[0x100..0x104], &bb[0x100..0x104]);
        assert!(ba[0x104..0x110].iter().all(|&x| x == 0xA5), "past dst_size");
        assert_eq!(&ba[0x110..0x118], &bb[0x110..0x118], "length consumed");
        assert_eq!(&ba[0x204..0x208], &0xDEAD_BEEFu32.to_le_bytes());

        // length 4, dst_size 8: four random bytes, then zeros.
        let mut c = fresh();
        let mut bc = vec![0xA5u8; 0x400];
        bc[0x200..0x204].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(run(&mut c, &mut bc, 0xC37E_818C, [0x100, 4, 0x200, 0]), 0);
        assert_eq!(&bc[0x100..0x104], &bb[0x100..0x104]);
        assert!(bc[0x104..0x108].iter().all(|&x| x == 0), "zero fill");
        assert_eq!(bc[0x108], 0xA5, "past dst_size");

        // Over the 0x40 caps, a null param and a null dst are refused
        // without touching the buffer or consuming random bytes.
        let mut d = fresh();
        let mut bd = vec![0xA5u8; 0x400];
        bd[0x200..0x204].copy_from_slice(&65u32.to_le_bytes());
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0x100, 8, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        bd[0x200..0x204].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0x100, 65, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0x100, 4, 0, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(
            run(&mut d, &mut bd, 0xC37E_818C, [0, 4, 0x200, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert!(bd[0x100..0x110].iter().all(|&x| x == 0xA5), "refused writes");
        assert_eq!(run(&mut d, &mut bd, 0xB270_0165, [0x100, 4, 0, 0]), 0);
        assert_eq!(&bd[0x100..0x104], &bb[0x100..0x104], "no consumption");
    }
}

#[cfg(test)]
mod module_info_tests {
    use super::*;
    use crate::link::LoadedModule;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// Every field lands at its published offset: TLS at 72/76/80, the path at
    /// 84, the segment array at 340 and the state in the last word.
    #[test]
    fn module_info_fields_at_exact_offsets() {
        const INFO: u32 = 0x1000;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_modules(vec![LoadedModule {
            name: "eboot.bin".to_string(),
            module_nid: 0x1234,
            entry: 0x8100_0011,
            stop_entry: 0x8100_0021,
            exidx_top: 0x8100_0080,
            exidx_bottom: 0x8100_0090,
            extab_top: 0x8100_00a0,
            extab_bottom: 0x8100_00b0,
            tls_vaddr: 0x8100_0300,
            tls_filesz: 8,
            tls_memsz: 16,
            segments: vec![(0x8100_0000, 0x1000, 0x800, true, false)],
        }]);
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut bytes = vec![0u8; 0x4000];
        bytes[(INFO + MODULE_INFO_SIZE) as usize..(INFO + MODULE_INFO_SIZE) as usize + 4]
            .copy_from_slice(&0xdead_beefu32.to_le_bytes());
        let mut mem = SliceMemory(&mut bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        ctx.regs[0] = 0x8100_0100;
        ctx.regs[1] = INFO;
        get_module_info_by_addr(&mut ctx, &mut st);
        assert_eq!(ctx.regs[0], 0);
        let word = |ctx: &GuestCtx, off: u32| ctx.read_u32(INFO + off);
        assert_eq!(word(&ctx, 0), MODULE_INFO_SIZE);
        assert_eq!(word(&ctx, 44), 0x8100_0011, "start entry");
        assert_eq!(word(&ctx, 48), 0x8100_0021, "stop entry");
        assert_eq!(word(&ctx, 52), 0, "exit entry");
        assert_eq!(word(&ctx, 56), 0x8100_0080, "exidx top");
        assert_eq!(word(&ctx, 60), 0x8100_0090, "exidx bottom");
        assert_eq!(word(&ctx, 64), 0x8100_00a0, "extab top");
        assert_eq!(word(&ctx, 68), 0x8100_00b0, "extab bottom");
        assert_eq!(word(&ctx, 72), 0x8100_0300, "tls init");
        assert_eq!(word(&ctx, 76), 8, "tls init size");
        assert_eq!(word(&ctx, 80), 16, "tls area size");
        assert_eq!(ctx.read_bytes(INFO + 84, 10).as_slice(), b"eboot.bin\0", "path at 84");
        assert_eq!(word(&ctx, 340), SEGMENT_INFO_SIZE, "segments at 340");
        assert_eq!(word(&ctx, 340 + 8), 0x8100_0000, "segment vaddr");
        assert_eq!(word(&ctx, 340 + 12), 0x1000, "segment mem size");
        assert_eq!(word(&ctx, 340 + 16), 0x800, "segment file size");
        assert_eq!(word(&ctx, MODULE_INFO_SIZE - 4), MODULE_STATE_STARTED);
        assert_eq!(word(&ctx, MODULE_INFO_SIZE), 0xdead_beef, "nothing past the struct");
    }

    /// sceKernelGetModuleIdByAddr names the module an address belongs to with
    /// the same SceUID the info query reports in its modid field, and an
    /// address in no module is the family's NOENT.
    #[test]
    fn module_id_by_addr_matches_the_info_query_modid() {
        let module = |name: &str, base: u32| LoadedModule {
            name: name.to_string(),
            module_nid: 0,
            entry: base | 1,
            stop_entry: 0,
            exidx_top: 0,
            exidx_bottom: 0,
            extab_top: 0,
            extab_bottom: 0,
            tls_vaddr: 0,
            tls_filesz: 0,
            tls_memsz: 0,
            segments: vec![(base, 0x1000, 0x800, true, false)],
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_modules(vec![
            module("eboot.bin", 0x8100_0000),
            module("SceLibc", 0x8200_0000),
        ]);
        let mut b = vec![0u8; 0x4000];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        // Segment starts and last bytes belong to their module; the two
        // modules get distinct ids.
        let first = run(&mut b, 0xF579_8C7C, [0x8100_0000, 0]);
        let second = run(&mut b, 0xF579_8C7C, [0x8200_0FFF, 0]);
        assert_ne!(first, second);
        assert_eq!(run(&mut b, 0xF579_8C7C, [0x8100_0FFF, 0]), first);
        // The id is the modid sceKernelGetModuleInfoByAddr reports.
        assert_eq!(run(&mut b, 0xD11A_5103, [0x8200_0100, 0x1000]), 0);
        assert_eq!(
            u32::from_le_bytes(b[0x1004..0x1008].try_into().unwrap()),
            second,
            "modid field"
        );
        // Past a segment, between modules and null are in no module: NOENT.
        let noent = SCE_KERNEL_ERROR_MODULEMGR_NOENT;
        assert_eq!(run(&mut b, 0xF579_8C7C, [0x8100_1000, 0]), noent);
        assert_eq!(run(&mut b, 0xF579_8C7C, [0x8150_0000, 0]), noent);
        assert_eq!(run(&mut b, 0xF579_8C7C, [0, 0]), noent);
    }

    /// sceKernelGetModuleInfo describes the module its SceUID names with
    /// the same SceKernelModuleInfo the by-address query writes, so an id
    /// from sceKernelGetModuleIdByAddr round-trips back to its module; an
    /// id naming no loaded module is the family's NOENT and a null info
    /// pointer the by-address query's invalid argument.
    #[test]
    fn module_info_by_uid_matches_the_by_addr_query() {
        let module = |name: &str, base: u32| LoadedModule {
            name: name.to_string(),
            module_nid: 0,
            entry: base | 1,
            stop_entry: 0,
            exidx_top: 0,
            exidx_bottom: 0,
            extab_top: 0,
            extab_bottom: 0,
            tls_vaddr: 0,
            tls_filesz: 0,
            tls_memsz: 0,
            segments: vec![(base, 0x1000, 0x800, true, false)],
        };
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_modules(vec![
            module("eboot.bin", 0x8100_0000),
            module("SceLibc", 0x8200_0000),
        ]);
        let mut b = vec![0xEEu8; 0x4000];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        let size = MODULE_INFO_SIZE as usize;
        let uid = run(&mut b, 0xF579_8C7C, [0x8200_0100, 0]);
        assert_eq!(run(&mut b, 0xD11A_5103, [0x8200_0100, 0x1000]), 0);
        assert_eq!(run(&mut b, 0x3658_5DAF, [uid, 0x2000]), 0);
        assert_eq!(
            &b[0x2000..0x2000 + size],
            &b[0x1000..0x1000 + size],
            "by-uid info is the by-address info"
        );
        assert_eq!(
            u32::from_le_bytes(b[0x2004..0x2008].try_into().unwrap()),
            uid,
            "modid field"
        );
        // An id naming no loaded module is NOENT, writing nothing.
        let noent = SCE_KERNEL_ERROR_MODULEMGR_NOENT;
        for bad in [0, uid + 99, u32::MAX] {
            assert_eq!(run(&mut b, 0x3658_5DAF, [bad, 0x3000]), noent);
        }
        assert!(b[0x3000..0x3000 + size].iter().all(|&x| x == 0xEE));
        // A null info pointer is the by-address query's invalid argument,
        // and the valid query still answers afterwards.
        assert_eq!(
            run(&mut b, 0x3658_5DAF, [uid, 0]),
            SCE_KERNEL_ERROR_INVALID_ARGUMENT
        );
        assert_eq!(run(&mut b, 0x3658_5DAF, [uid, 0x2000]), 0);
    }
}

#[cfg(test)]
mod dmac_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn dmac_memcpy_and_memset_move_bytes() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for i in 0..0x40u8 {
            b[0x100 + i as usize] = i;
        }
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0]
        };
        // sceDmacMemcpy copies exactly size bytes and returns success.
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x200, 0x100, 0x40]), 0);
        assert_eq!(&b[0x200..0x240], &b[0x100..0x140]);
        assert!(b[0x240..0x280].iter().all(|&x| x == 0xEE));
        // An overlapping copy reads the source as it was before the call.
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x100, 0x102, 8]), 0);
        assert_eq!(&b[0x100..0x108], &[2, 3, 4, 5, 6, 7, 8, 9]);
        // sceDmacMemset fills with the low byte of ch, exactly size bytes.
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0x280, 0x1AB, 0x20]), 0);
        assert!(b[0x280..0x2A0].iter().all(|&x| x == 0xAB));
        assert!(b[0x2A0..0x2C0].iter().all(|&x| x == 0xEE));
        // A zero size is a successful no-op, null pointers included.
        assert_eq!(run(&mut b, 0x9B2F_F739, [0, 0, 0]), 0);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0, 0xAB, 0]), 0);
        // Null or out-of-range ranges are refused, writing nothing.
        let invalid = SCE_KERNEL_ERROR_INVALID_ARGUMENT;
        assert_eq!(run(&mut b, 0x9B2F_F739, [0, 0x100, 0x10]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x2C0, 0, 0x10]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x3F0, 0x100, 0x20]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x2C0, 0x3F0, 0x20]), invalid);
        assert_eq!(run(&mut b, 0x9B2F_F739, [0x2C0, 0x100, u32::MAX]), invalid);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0, 0xAB, 0x10]), invalid);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0x3F0, 0xAB, 0x20]), invalid);
        assert_eq!(run(&mut b, 0xA4C3_3F11, [0x2C0, 0xAB, u32::MAX]), invalid);
        assert!(b[0x2C0..0x400].iter().all(|&x| x == 0xEE));
    }
}

#[cfg(test)]
mod processtimecore_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn process_time_core_spellings_read_the_process_clock() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        // Past the 32-bit boundary, so low/high halves cannot be confused.
        let t: u64 = 0x1_2345_6789;
        st.advance_time_to(t);
        assert_eq!(st.now_us(), t);
        let mut b = vec![0xEEu8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            (regs[0], regs[1])
        };
        // sceKernelGetProcessTimeCore writes the 64-bit elapsed microseconds
        // through its pointer and returns success, writing nothing past it.
        assert_eq!(run(&mut st, &mut b, 0xD37A_8437, 0x100), (0, 0));
        assert_eq!(u64::from_le_bytes(b[0x100..0x108].try_into().unwrap()), t);
        assert!(b[0x108..0x110].iter().all(|&x| x == 0xEE));
        // sceKernelGetProcessTimeWideCore returns it in r0 (low) / r1 (high).
        assert_eq!(
            run(&mut st, &mut b, 0x89DA_0967, 0),
            (t as u32, (t >> 32) as u32)
        );
        // sceKernelGetProcessTimeLowCore returns the wrapping low 32 bits.
        assert_eq!(run(&mut st, &mut b, 0xF5D0_D4C6, 0).0, t as u32);
        // The Core spellings agree with the plain spellings on the same clock.
        assert_eq!(run(&mut st, &mut b, 0x4C46_72BF, 0x180).0, 0);
        assert_eq!(u64::from_le_bytes(b[0x180..0x188].try_into().unwrap()), t);
        assert_eq!(
            run(&mut st, &mut b, 0xB110_C123, 0),
            (t as u32, (t >> 32) as u32)
        );
        assert_eq!(run(&mut st, &mut b, 0xE9F9_73B1, 0).0, t as u32);
        // And they move with the clock, not a latched snapshot.
        st.advance_time_to(t + 1_000_000);
        assert_eq!(
            run(&mut st, &mut b, 0x89DA_0967, 0),
            ((t + 1_000_000) as u32, ((t + 1_000_000) >> 32) as u32)
        );
        assert_eq!(
            run(&mut st, &mut b, 0xF5D0_D4C6, 0).0,
            (t + 1_000_000) as u32
        );
    }
}

#[cfg(test)]
mod sblacmgrgameprogram_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn sbl_acmgr_is_game_program_spellings_report_a_game() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        // Both spellings write the four-byte result 1 (a game program, the
        // same answer sceAppMgrIsGameProgram gives) and return success,
        // writing nothing past the result.
        for (nid, at) in [(0x963F_4A99u32, 0x100usize), (0x3C17_A7F7, 0x180)] {
            assert_eq!(run(&mut st, &mut b, nid, at as u32), 0);
            assert_eq!(u32::from_le_bytes(b[at..at + 4].try_into().unwrap()), 1);
            assert!(b[at + 4..at + 8].iter().all(|&x| x == 0xEE));
        }
        // Agreement with the modelled AppMgr spelling on the same fact.
        assert_eq!(run(&mut st, &mut b, 0xFFF8_F7F0, 0), 1);
        // A null result pointer is the published refusal for both spellings.
        for nid in [0x963F_4A99u32, 0x3C17_A7F7] {
            assert_eq!(run(&mut st, &mut b, nid, 0), 0x800F_0916);
        }
    }
}

#[cfg(test)]
mod libssp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn libssp_stack_chk_fail_is_the_stack_chk_fail_alias() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            regs[14] = 0x8100_1235;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            match super::super::dispatch(0, nid, &mut ctx, st) {
                SvcOutcome::Fatal(msg) => msg,
                _ => panic!("{nid:#010x} must stop the run, not return"),
            }
        };
        // The SceLibSsp spelling is the same entry point as __stack_chk_fail:
        // both stop the run with the identical canary report naming lr.
        let alias = run(&mut st, &mut b, 0x39AD_080B);
        let plain = run(&mut st, &mut b, 0x3769_1BF8);
        assert_eq!(alias, plain);
        assert!(alias.contains("__stack_chk_fail"), "{alias}");
        assert!(alias.contains("0x81001235"), "{alias}");
        // Discovery stops after either spelling, as after a noreturn call.
        assert!(super::super::never_returns(0x39AD_080B));
        assert!(super::super::never_returns(0x3769_1BF8));
    }
}

#[cfg(test)]
mod getcpuid_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceKernelGetCpuId`, dispatched by its raw NID: it names the one CPU
    /// this scheduler runs guest threads on, the same id thread info reports
    /// as both the current and the last-executed CPU.
    #[test]
    fn get_cpu_id_names_the_one_modelled_cpu() {
        const GET_CPU_ID: u32 = 0x2704_CFEE;
        const CREATE_THREAD: u32 = 0xC5C1_1EE7;
        const GET_THREAD_INFO: u32 = 0x8D9C_5461;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xFFu8; 0x1000];
        b[0x100..0x107].copy_from_slice(b"worker\0");
        // Stack args for create: attr, cpu affinity mask, option.
        for (at, v) in [(0x600usize, 1u32), (0x604, 0x0001_0000), (0x608, 0)] {
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: &[u32]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..args.len()].copy_from_slice(args);
            regs[13] = 0x600;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, GET_CPU_ID, &[]), 0);
        assert_eq!(run(&mut st, &mut b, GET_CPU_ID, &[]), 0);
        // A created thread's info agrees, over the poisoned buffer:
        // currentCpuId and lastExecutedCpuId sit past the 32-byte name and
        // the nine words before them.
        let id = run(&mut st, &mut b, CREATE_THREAD, &[0x100, 0x2000, 0x40, 0x4000]);
        assert!(id > 0, "create thread {id:#x}");
        assert_eq!(run(&mut st, &mut b, GET_THREAD_INFO, &[id as u32, 0x300]), 0);
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(word(&b, 0x300 + 76), 0);
        assert_eq!(word(&b, 0x300 + 80), 0);
    }
}

#[cfg(test)]
mod ulobj_revision_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceUlobjMgrRegisterLibultProtocolRevision`, dispatched by its raw
    /// NID: FW 3.60 only validates the revision and keeps no state, so a
    /// revision at or above 0x01800000 with a nonzero low half succeeds
    /// (repeatedly, since nothing is registered), and every other value
    /// is refused with `SCE_KERNEL_ERROR_INVALID_ARGUMENT`.
    #[test]
    fn libult_protocol_revision_is_validated_not_stored() {
        const REGISTER_REVISION: u32 = 0x50F2_F2AA;
        const INVALID_ARGUMENT: i32 = 0x8002_0005u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], revision: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = revision;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, REGISTER_REVISION, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{REGISTER_REVISION:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // The smallest accepted revision, and one above it, twice: no
        // state is kept, so the second registration cannot conflict.
        assert_eq!(run(&mut st, &mut b, 0x0180_0001), 0);
        assert_eq!(run(&mut st, &mut b, 0x0180_0001), 0);
        assert_eq!(run(&mut st, &mut b, 0x0360_1234), 0);
        // Below the floor, a zero low half at and above the floor, and
        // zero itself are all the published refusal.
        assert_eq!(run(&mut st, &mut b, 0x017F_FFFF), INVALID_ARGUMENT);
        assert_eq!(run(&mut st, &mut b, 0x0180_0000), INVALID_ARGUMENT);
        assert_eq!(run(&mut st, &mut b, 0xFFFF_0000), INVALID_ARGUMENT);
        assert_eq!(run(&mut st, &mut b, 0), INVALID_ARGUMENT);
        // A refusal stores nothing either: a valid revision still passes.
        assert_eq!(run(&mut st, &mut b, 0x0180_0001), 0);
    }
}

#[cfg(test)]
mod ulobj_stop_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceUlobjMgrStopSupportingUserlevelObject`, dispatched by its
    /// raw NID: no user-level object registry exists in this runtime
    /// (starting one is unhandled), so FW 3.60's published answer for
    /// a process with no registry, `SCE_KERNEL_ERROR_INVALID_PID`,
    /// is the whole behaviour, repeatedly, writing nothing.
    #[test]
    fn ulobj_stop_without_a_registry_answers_invalid_pid() {
        const STOP: u32 = 0xEF09_284B;
        const INVALID_PID: i32 = 0x8002_9001u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STOP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STOP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), INVALID_PID);
        assert_eq!(run(&mut b), INVALID_PID);
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod qaf_delete_token_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceSblQafManagerDeleteQafTokenForUser`, dispatched by its raw
    /// NID: FW 3.60 does nothing in this export - it does not delete a
    /// legacy QAF token - and always answers 0x80010058, so repeated
    /// calls answer the same and guest memory is untouched.
    #[test]
    fn qaf_token_delete_always_answers_the_published_code() {
        const DELETE_QAF_TOKEN: u32 = 0xD542_583F;
        const ALWAYS: i32 = 0x8001_0058u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, DELETE_QAF_TOKEN, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{DELETE_QAF_TOKEN:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), ALWAYS);
        assert_eq!(run(&mut b), ALWAYS);
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod error_history_get_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistoryGetError`, dispatched by its raw NID: no error
    /// history exists in this runtime (posting one is unhandled), so
    /// every slot is the published empty one - a zero-filled 0x1B0-byte
    /// record. A NULL output and an index above 9 answer 0x80010016,
    /// and the invalid index still zero-fills a non-NULL output first.
    #[test]
    fn error_history_get_answers_the_empty_record() {
        const GET_ERROR: u32 = 0xF16D_F981;
        const INVALID: i32 = 0x8001_0016u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x800];
        let mut run = |b: &mut [u8], idx: u32, info: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = idx;
            regs[1] = info;
            regs[13] = 0x7F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, GET_ERROR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{GET_ERROR:#010x} must be handled"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0, 0x100), 0);
        assert!(
            b[0x100..0x100 + 0x1B0].iter().all(|&x| x == 0),
            "empty record"
        );
        assert_eq!(b[0x100 + 0x1B0], 0xEE, "nothing past the record");
        b.iter_mut().for_each(|x| *x = 0xEE);
        assert_eq!(run(&mut b, 9, 0x100), 0);
        assert!(
            b[0x100..0x100 + 0x1B0].iter().all(|&x| x == 0),
            "oldest slot"
        );
        b.iter_mut().for_each(|x| *x = 0xEE);
        assert_eq!(run(&mut b, 10, 0x100), INVALID);
        assert!(
            b[0x100..0x100 + 0x1B0].iter().all(|&x| x == 0),
            "invalid index still zero-fills"
        );
        b.iter_mut().for_each(|x| *x = 0xEE);
        assert_eq!(run(&mut b, 0, 0), INVALID);
        assert!(b.iter().all(|&x| x == 0xEE), "NULL writes nothing");
    }
}

#[cfg(test)]
mod error_history_update_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistoryUpdateSequenceInfo`, dispatched by its raw NID:
    /// no error history exists in this runtime (posting one is
    /// unhandled), so no entry can match the sequence record and every
    /// call answers the published 0x80010016 - a readable record with
    /// the reserved argument 0 (no matching entry), a nonzero reserved
    /// argument, and a NULL record alike - writing nothing.
    #[test]
    fn error_history_update_never_finds_an_entry() {
        const UPDATE_SEQUENCE: u32 = 0x6FBE_4BDC;
        const INVALID: i32 = 0x8001_0016u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        // A readable 0x20-byte SceErrorSequenceInfo: sequence_id 7,
        // flags 1, time at offset 8.
        b[0x100] = 7;
        b[0x101] = 1;
        b[0x108..0x110].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], info: u32, zero: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = info;
            regs[1] = zero;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, UPDATE_SEQUENCE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{UPDATE_SEQUENCE:#010x} must be handled"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0), INVALID, "no matching entry");
        assert_eq!(run(&mut b, 0x100, 1), INVALID, "reserved must be 0");
        assert_eq!(run(&mut b, 0x100, u32::MAX), INVALID);
        assert_eq!(run(&mut b, 0, 0), INVALID, "NULL record");
        assert_eq!(run(&mut b, 0, 1), INVALID);
        // A different sequence_id and time match nothing either.
        b[0x100] = 0;
        b[0x108..0x110].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(run(&mut b, 0x100, 0), INVALID);
        b[0x100] = 7;
        b[0x108..0x110].copy_from_slice(&0x0123_4567_89AB_CDEFu64.to_le_bytes());
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod error_history_clear_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistoryClearError`, dispatched by its raw NID: no
    /// error history exists in this runtime (posting an entry is
    /// unhandled, and no `vd0:` history file is modelled), so the
    /// published clear of an already-empty history succeeds with the
    /// reserved argument 0 - repeatedly - and a nonzero reserved
    /// argument answers the published 0x80010016, writing nothing.
    #[test]
    fn error_history_clear_succeeds_on_the_empty_history() {
        const CLEAR_ERROR: u32 = 0xC88F_479E;
        const INVALID: i32 = 0x8001_0016u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], zero: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = zero;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CLEAR_ERROR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CLEAR_ERROR:#010x} must be handled"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0), 0, "clearing the empty history");
        assert_eq!(run(&mut b, 0), 0, "and again");
        assert_eq!(run(&mut b, 1), INVALID, "reserved must be 0");
        assert_eq!(run(&mut b, u32::MAX), INVALID);
        assert_eq!(run(&mut b, 0), 0, "a refused clear changes nothing");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_close_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbClose`, dispatched by its raw NID: the published wrapper
    /// returns 0, including when the shared AppDB connection is already
    /// closed, and no connection can be open here (opening one is
    /// unhandled), so repeated calls answer 0 and guest memory is
    /// untouched.
    #[test]
    fn lsdb_close_answers_zero_when_already_closed() {
        const CLOSE: u32 = 0x8A28_8259;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x5A5A_5A5A;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CLOSE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CLOSE:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), 0);
        assert_eq!(run(&mut b), 0, "already closed still answers 0");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod shacccg_release_compiler_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceShaccCgReleaseCompiler`, dispatched by its raw NID: the
    /// published declaration is void with no arguments, and no compiler
    /// can exist here because compiling a program is unhandled, so
    /// repeated calls continue, leave the registers alone and write no
    /// guest memory.
    #[test]
    fn release_compiler_does_nothing_without_a_compiler() {
        const RELEASE: u32 = 0x95F5_7A23;
        assert_eq!(crate::nid::name(RELEASE), "sceShaccCgReleaseCompiler");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for _ in 0..2 {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x5A5A_5A5A;
            regs[1] = 0xA5A5_A5A5;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, RELEASE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{RELEASE:#010x} must dispatch, not stop the run"
            );
            assert_eq!(regs[0], 0x5A5A_5A5A, "void call leaves r0 alone");
            assert_eq!(regs[1], 0xA5A5_A5A5, "void call leaves r1 alone");
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_icon_layout_close_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbIconLayoutClose`, dispatched by its raw NID: the published
    /// header says calling it at icon-layout open count zero returns -1,
    /// and the count cannot rise here because opening the layout is
    /// unhandled, so repeated calls answer -1 and guest memory is
    /// untouched.
    #[test]
    fn icon_layout_close_answers_minus_one_at_open_count_zero() {
        const CLOSE: u32 = 0xE05F_71CB;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8]| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x5A5A_5A5A;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CLOSE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CLOSE:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b), -1);
        assert_eq!(run(&mut b), -1, "open count is still zero");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_parse_version_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbParseVersion`, dispatched by its raw NID: the published
    /// header parses an exact `NN.NN` SceLsdbString into the four digits
    /// as one decimal integer (`01.04` is 104) and answers -1 for an
    /// invalid length, digit or separator, writing nothing.
    #[test]
    fn parse_version_reads_exact_nn_dot_nn_and_refuses_the_rest() {
        const PARSE: u32 = 0x19BA_5A0A;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], version: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = version;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, PARSE, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{PARSE:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let mut case = |b: &mut [u8], text: &[u8], length: u32| {
            b[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
            b[0x104..0x108].copy_from_slice(&length.to_le_bytes());
            b[0x108..0x10C].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            b[0x200..0x200 + text.len()].copy_from_slice(text);
            let before = b.to_vec();
            let answer = run(b, 0x100);
            assert_eq!(b, before.as_slice(), "nothing is written");
            answer
        };
        assert_eq!(case(&mut b, b"01.04", 5), 104);
        assert_eq!(case(&mut b, b"00.00", 5), 0);
        assert_eq!(case(&mut b, b"99.99", 5), 9999);
        assert_eq!(case(&mut b, b"12.34", 5), 1234);
        assert_eq!(case(&mut b, b"01.04", 4), -1, "short length");
        assert_eq!(case(&mut b, b"01.040", 6), -1, "long length");
        assert_eq!(case(&mut b, b"", 0), -1, "empty");
        assert_eq!(case(&mut b, b"01-04", 5), -1, "separator");
        assert_eq!(case(&mut b, b"0a.04", 5), -1, "digit");
        assert_eq!(case(&mut b, b"01.0a", 5), -1, "digit");
        assert_eq!(run(&mut b, 0), -1, "no string object");
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(run(&mut b, 0x100), -1, "no string data");
    }
}

#[cfg(test)]
mod lsdb_parse_version2_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbParseVersion2`, dispatched by its raw NID: the published
    /// header declares it beside `sceLsdbParseVersion` and states both
    /// exports have identical behavior, parsing an exact `NN.NN`
    /// SceLsdbString into the four digits as one decimal integer
    /// (`01.04` is 104) and answering -1 for an invalid length, digit
    /// or separator, writing nothing.
    #[test]
    fn parse_version2_matches_parse_version_exactly() {
        const PARSE: u32 = 0x19BA_5A0A;
        const PARSE2: u32 = 0x8717_2F61;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, version: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = version;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let mut case = |b: &mut [u8], text: &[u8], length: u32| {
            b[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
            b[0x104..0x108].copy_from_slice(&length.to_le_bytes());
            b[0x108..0x10C].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            b[0x200..0x200 + text.len()].copy_from_slice(text);
            let before = b.to_vec();
            let first = run(b, PARSE, 0x100);
            assert_eq!(b, before.as_slice(), "nothing is written");
            let second = run(b, PARSE2, 0x100);
            assert_eq!(b, before.as_slice(), "nothing is written");
            assert_eq!(second, first, "identical behavior");
            second
        };
        assert_eq!(case(&mut b, b"01.04", 5), 104);
        assert_eq!(case(&mut b, b"00.00", 5), 0);
        assert_eq!(case(&mut b, b"99.99", 5), 9999);
        assert_eq!(case(&mut b, b"12.34", 5), 1234);
        assert_eq!(case(&mut b, b"01.04", 4), -1, "short length");
        assert_eq!(case(&mut b, b"01.040", 6), -1, "long length");
        assert_eq!(case(&mut b, b"", 0), -1, "empty");
        assert_eq!(case(&mut b, b"01-04", 5), -1, "separator");
        assert_eq!(case(&mut b, b"0a.04", 5), -1, "digit");
        assert_eq!(case(&mut b, b"01.0a", 5), -1, "digit");
        assert_eq!(run(&mut b, PARSE2, 0), -1, "no string object");
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(run(&mut b, PARSE2, 0x100), -1, "no string data");
    }
}

#[cfg(test)]
mod sbl_us_inform_update_ongoing_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceSblUsInformUpdateOngoing`, dispatched by its raw NID: the
    /// published header forwards both arguments unchanged to the
    /// registered system-root callback and, with no callback
    /// registered, succeeds without otherwise using the values. No
    /// system-root callback can be registered in this runtime, so
    /// every task and percentage pair answers 0, including values
    /// outside any update range, and guest memory is untouched.
    #[test]
    fn inform_update_ongoing_answers_zero_without_a_callback() {
        const INFORM: u32 = 0xD0CB_50AC;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], task: u32, percentage: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = task;
            regs[1] = percentage;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, INFORM, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{INFORM:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0, 0), 0);
        assert_eq!(run(&mut b, 1, 100), 0);
        assert_eq!(run(&mut b, u32::MAX, 101), 0, "no range is validated");
        assert_eq!(run(&mut b, 7, u32::MAX), 0, "values are not used");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_query_context_test_and_clear_flag_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryContextTestAndClearFlag`, dispatched by its raw
    /// NID: the published header tests the query-context AppInfo-change
    /// flag and optionally clears it, and a detached context returns
    /// 0. No context can be attached in this runtime - attaching one
    /// is unhandled, so no observer ever set a flag - so every call
    /// answers 0 whatever context word and clear value it carries,
    /// and guest memory is untouched.
    #[test]
    fn test_and_clear_flag_answers_zero_for_a_detached_context() {
        const TEST_CLEAR: u32 = 0x9249_13DF;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        // A context word naming no attached state, and one carrying a
        // value no attach in this runtime could have stored.
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        b[0x108..0x10C].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], context: u32, clear: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = context;
            regs[1] = clear;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, TEST_CLEAR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{TEST_CLEAR:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0, 0), 0, "no context is detached");
        assert_eq!(run(&mut b, 0x100, 0), 0, "a zero state word is detached");
        assert_eq!(run(&mut b, 0x100, 1), 0, "clearing a detached flag");
        assert_eq!(run(&mut b, 0x108, 1), 0, "no attach stored this word");
        assert_eq!(run(&mut b, 0x108, u32::MAX), 0, "any nonzero clear");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_query_get_config_int64_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryGetConfigInt64`, dispatched by its raw NID: the
    /// published header returns a 64-bit config value, or the
    /// caller's default value when the key is absent or the query
    /// context is detached. No context can be attached in this
    /// runtime - attaching one is unhandled - so every call is the
    /// detached case and answers the default value unchanged in
    /// r0:r1, whatever context and key it carries, and guest
    /// memory is untouched.
    #[test]
    fn query_get_config_int64_answers_default_for_a_detached_context() {
        const GET_CONFIG: u32 = 0x61F1_7FDA;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], context: u32, key: u32, default: i64| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = context;
            regs[1] = key;
            regs[2] = default as u32;
            regs[3] = (default >> 32) as u32;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, GET_CONFIG, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{GET_CONFIG:#010x} must dispatch, not stop the run"
            );
            (regs[0] as u64 | (regs[1] as u64) << 32) as i64
        };
        assert_eq!(run(&mut b, 0, 0, 0), 0, "no context is detached");
        assert_eq!(
            run(&mut b, 0x100, 1, -1),
            -1,
            "a zero state word is detached"
        );
        assert_eq!(
            run(&mut b, 0x100, u32::MAX, 0x1234_5678_9ABC_DEF0u64 as i64),
            0x1234_5678_9ABC_DEF0u64 as i64,
            "both default halves pass through"
        );
        assert_eq!(
            run(&mut b, 0xDEAD_BEEF, 7, i64::MIN),
            i64::MIN,
            "no attach stored this context"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_get_config_int64_from_database_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbGetConfigInt64FromDatabase`, dispatched by its raw
    /// NID: the published header returns a 64-bit config value, or
    /// the caller's default value when the key or the process's
    /// shared database is unavailable, and the wrapper does not
    /// select a separate connection. The shared AppDB connection
    /// is already closed in this runtime and opening it is
    /// unhandled, so every call is the unavailable case and
    /// answers the default value unchanged in r0:r1, whatever
    /// wrapper and key it carries, and guest memory is untouched.
    #[test]
    fn get_config_int64_from_database_answers_default_when_unavailable() {
        const GET_CONFIG: u32 = 0x3358_7611;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(&0u32.to_le_bytes());
        let before = b.clone();
        let mut run = |b: &mut [u8], database: u32, key: u32, default: i64| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = database;
            regs[1] = key;
            regs[2] = default as u32;
            regs[3] = (default >> 32) as u32;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, GET_CONFIG, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{GET_CONFIG:#010x} must dispatch, not stop the run"
            );
            (regs[0] as u64 | (regs[1] as u64) << 32) as i64
        };
        assert_eq!(run(&mut b, 0, 0, 0), 0, "no wrapper");
        assert_eq!(
            run(&mut b, 0x100, 1, -1),
            -1,
            "a zero state word selects no connection"
        );
        assert_eq!(
            run(&mut b, 0x100, u32::MAX, 0x1234_5678_9ABC_DEF0u64 as i64),
            0x1234_5678_9ABC_DEF0u64 as i64,
            "both default halves pass through"
        );
        assert_eq!(
            run(&mut b, 0xDEAD_BEEF, 7, i64::MIN),
            i64::MIN,
            "no open stored this wrapper"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod compat_is_pocket_station_title_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceCompatIsPocketStationTitle`, dispatched by its raw NID:
    /// the published header answers 1 when the current title is a
    /// PocketStation game and 0 when it is not. The title running
    /// in this runtime is a Vita title and no PSP compatibility
    /// session is ever started here, so every call answers 0,
    /// whatever the argument registers carry, and guest memory is
    /// untouched.
    #[test]
    fn is_pocket_station_title_answers_zero_for_a_vita_title() {
        const IS_POCKET_STATION: u32 = 0x7DCF_BCCE;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let before = b.clone();
        let mut run = |b: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, IS_POCKET_STATION, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{IS_POCKET_STATION:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(
            run(&mut b, [0, 0, 0, 0]),
            0,
            "a Vita title is not PocketStation"
        );
        assert_eq!(
            run(&mut b, [1, u32::MAX, 0xDEAD_BEEF, 0x100]),
            0,
            "args are unused"
        );
        assert_eq!(run(&mut b, [0, 0, 0, 0]), 0, "the answer is stable");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_memchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_memchr`, dispatched by its raw NID: the published
    /// declaration is the standard `memchr` shape, so it answers
    /// the first occurrence of the byte within the given length,
    /// with `ch` converted to an unsigned char, or NULL when the
    /// byte does not occur in that range. Guest memory is only
    /// read, never written.
    #[test]
    fn paf_memchr_finds_the_first_byte_within_the_length() {
        const MEMCHR: u32 = 0x1D28_6681;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abca\x00bca");
        let before = b.clone();
        let mut run = |b: &mut [u8], src: u32, ch: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = src;
            regs[1] = ch;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, MEMCHR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{MEMCHR:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100, u32::from(b'a'), 8), 0x100, "first byte");
        assert_eq!(
            run(&mut b, 0x100, 0x100 + u32::from(b'b'), 8),
            0x101,
            "ch converts to an unsigned char"
        );
        assert_eq!(run(&mut b, 0x100, 0, 8), 0x104, "a zero byte is found");
        assert_eq!(run(&mut b, 0x100, u32::from(b'z'), 8), 0, "absent byte");
        assert_eq!(
            run(&mut b, 0x100, u32::from(b'b'), 1),
            0,
            "the length bounds the search"
        );
        assert_eq!(run(&mut b, 0x100, u32::from(b'a'), 0), 0, "zero length");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strchr`, dispatched by its raw NID: the published
    /// declaration is the standard `strchr` shape, so it answers
    /// the first occurrence of `ch` in the string, with `ch`
    /// converted to a char, or NULL when it does not occur. The
    /// terminating null is part of the string, so searching for
    /// it finds the terminator. Guest memory is only read.
    #[test]
    fn paf_strchr_finds_the_first_occurrence_in_the_string() {
        const STRCHR: u32 = 0x1A22_784C;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x106].copy_from_slice(b"abca\x00z");
        b[0x200] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], s: u32, ch: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s;
            regs[1] = ch;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRCHR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRCHR:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100, u32::from(b'a')), 0x100, "first byte");
        assert_eq!(
            run(&mut b, 0x100, 0x100 + u32::from(b'b')),
            0x101,
            "ch converts to a char"
        );
        assert_eq!(run(&mut b, 0x100, 0), 0x104, "the terminator is found");
        assert_eq!(
            run(&mut b, 0x100, u32::from(b'z')),
            0,
            "past the terminator is not searched"
        );
        assert_eq!(run(&mut b, 0x100, u32::from(b'q')), 0, "absent byte");
        assert_eq!(run(&mut b, 0x200, u32::from(b'a')), 0, "empty string");
        assert_eq!(run(&mut b, 0x200, 0), 0x200, "empty string terminator");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strrchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strrchr`, dispatched by its raw NID: the published
    /// declaration is the standard `strrchr` shape, so it answers
    /// the last occurrence of `ch` in the string, with `ch`
    /// converted to a char, or NULL when it does not occur. The
    /// terminating null is part of the string, so searching for
    /// it finds the terminator. Guest memory is only read.
    #[test]
    fn paf_strrchr_finds_the_last_occurrence_in_the_string() {
        const STRRCHR: u32 = 0xFA2C_892F;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x106].copy_from_slice(b"abca\x00z");
        b[0x200] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], s: u32, ch: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s;
            regs[1] = ch;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRRCHR, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRRCHR:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100, u32::from(b'a')), 0x103, "last byte");
        assert_eq!(
            run(&mut b, 0x100, 0x100 + u32::from(b'b')),
            0x101,
            "ch converts to a char"
        );
        assert_eq!(run(&mut b, 0x100, 0), 0x104, "the terminator is found");
        assert_eq!(
            run(&mut b, 0x100, u32::from(b'z')),
            0,
            "past the terminator is not searched"
        );
        assert_eq!(run(&mut b, 0x100, u32::from(b'q')), 0, "absent byte");
        assert_eq!(run(&mut b, 0x200, u32::from(b'a')), 0, "empty string");
        assert_eq!(run(&mut b, 0x200, 0), 0x200, "empty string terminator");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strcmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strcmp`, dispatched by its raw NID: the published
    /// declaration is the standard `strcmp` shape, so it answers
    /// zero for equal strings and the sign of the first differing
    /// byte, compared as unsigned char, otherwise. Bytes past a
    /// terminating null are not part of either string. Guest
    /// memory is only read.
    #[test]
    fn paf_strcmp_compares_strings_by_first_differing_byte() {
        const STRCMP: u32 = 0x5CD0_8A47;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"abc\x00");
        b[0x110..0x114].copy_from_slice(b"abd\x00");
        b[0x120..0x123].copy_from_slice(b"ab\x00");
        b[0x130] = 0;
        b[0x140..0x142].copy_from_slice(b"a\x00");
        b[0x150..0x152].copy_from_slice(b"\xff\x00");
        b[0x160..0x164].copy_from_slice(b"a\x00z\x00");
        b[0x170..0x174].copy_from_slice(b"a\x00y\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], s1: u32, s2: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s1;
            regs[1] = s2;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRCMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRCMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0x100), 0, "equal strings");
        assert!(run(&mut b, 0x100, 0x110) < 0, "c sorts before d");
        assert!(run(&mut b, 0x110, 0x100) > 0, "d sorts after c");
        assert!(run(&mut b, 0x120, 0x100) < 0, "prefix sorts first");
        assert!(run(&mut b, 0x100, 0x120) > 0, "longer sorts after");
        assert_eq!(run(&mut b, 0x130, 0x130), 0, "empty strings");
        assert!(run(&mut b, 0x130, 0x140) < 0, "empty sorts first");
        assert!(
            run(&mut b, 0x150, 0x140) > 0,
            "bytes compare as unsigned char"
        );
        assert_eq!(
            run(&mut b, 0x160, 0x170),
            0,
            "past the terminator is not compared"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strncmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strncmp`, dispatched by its raw NID: the published
    /// declaration is the standard `strncmp` shape, so it compares
    /// at most `len` bytes, answers zero when the compared bytes
    /// are equal, and otherwise the sign of the first differing
    /// byte, compared as unsigned char. Bytes past a terminating
    /// null are not part of either string. Guest memory is only
    /// read.
    #[test]
    fn paf_strncmp_compares_at_most_len_bytes() {
        const STRNCMP: u32 = 0x1E1E_A818;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"abc\x00");
        b[0x110..0x114].copy_from_slice(b"abd\x00");
        b[0x120..0x124].copy_from_slice(b"ab\x00x");
        b[0x130] = 0;
        b[0x140..0x142].copy_from_slice(b"a\x00");
        b[0x150..0x152].copy_from_slice(b"\xff\x00");
        b[0x160..0x164].copy_from_slice(b"a\x00z\x00");
        b[0x170..0x174].copy_from_slice(b"a\x00y\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], s1: u32, s2: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s1;
            regs[1] = s2;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRNCMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRNCMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0x100, 4), 0, "equal strings");
        assert_eq!(run(&mut b, 0x100, 0x110, 2), 0, "difference past len");
        assert!(run(&mut b, 0x100, 0x110, 3) < 0, "c sorts before d");
        assert!(run(&mut b, 0x110, 0x100, 3) > 0, "d sorts after c");
        assert_eq!(run(&mut b, 0x100, 0x110, 0), 0, "zero length");
        assert_eq!(run(&mut b, 0x120, 0x100, 2), 0, "shared prefix only");
        assert!(run(&mut b, 0x120, 0x100, 3) < 0, "prefix sorts first");
        assert!(run(&mut b, 0x100, 0x120, 3) > 0, "longer sorts after");
        assert_eq!(run(&mut b, 0x130, 0x130, 1), 0, "empty strings");
        assert!(run(&mut b, 0x130, 0x140, 1) < 0, "empty sorts first");
        assert!(
            run(&mut b, 0x150, 0x140, 1) > 0,
            "bytes compare as unsigned char"
        );
        assert_eq!(
            run(&mut b, 0x160, 0x170, 4),
            0,
            "past the terminator is not compared"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strncpy_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strncpy`, dispatched by its raw NID: the published
    /// declaration is the standard `strncpy` shape, so it copies
    /// up to `len` bytes, zero-fills the rest of the `len` bytes
    /// when the source is shorter, adds no terminator when the
    /// copy reaches `len`, writes nothing outside `len`, and
    /// returns `dst`.
    #[test]
    fn paf_strncpy_copies_and_zero_fills_to_len() {
        const STRNCPY: u32 = 0xE29D_A0BF;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x106].copy_from_slice(b"abc\x00zz");
        b[0x110..0x116].copy_from_slice(b"abcdef");
        b[0x120] = 0;
        let src_before = b[0x100..0x130].to_vec();
        let mut run = |b: &mut [u8], dst: u32, src: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = dst;
            regs[1] = src;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRNCPY, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRNCPY:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x200, 0x100, 6), 0x200, "returns dst");
        assert_eq!(&b[0x200..0x206], b"abc\x00\x00\x00", "short src zero-fills");
        assert_eq!(b[0x1FF], 0xEE, "byte before dst untouched");
        assert_eq!(b[0x206], 0xEE, "byte after len untouched");
        assert_eq!(run(&mut b, 0x210, 0x110, 4), 0x210, "returns dst");
        assert_eq!(&b[0x210..0x214], b"abcd", "long src truncated to len");
        assert_eq!(b[0x214], 0xEE, "no terminator added past len");
        assert_eq!(run(&mut b, 0x220, 0x110, 6), 0x220, "returns dst");
        assert_eq!(&b[0x220..0x226], b"abcdef", "exact len copies all");
        assert_eq!(b[0x226], 0xEE, "exact len adds no terminator");
        assert_eq!(run(&mut b, 0x230, 0x120, 3), 0x230, "returns dst");
        assert_eq!(&b[0x230..0x233], b"\x00\x00\x00", "empty src zero-fills");
        assert_eq!(run(&mut b, 0x240, 0x100, 0), 0x240, "returns dst");
        assert_eq!(&b[0x240..0x244], &[0xEE; 4], "zero len writes nothing");
        assert_eq!(&b[0x100..0x130], &src_before[..], "src unchanged");
    }
}

#[cfg(test)]
mod paf_strncasecmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strncasecmp`, dispatched by its raw NID: the
    /// published declaration is the standard `strncasecmp`
    /// shape, so it compares at most `len` bytes with ASCII
    /// letters folded to lower case, answers zero when the
    /// compared bytes are equal, takes the sign of the first
    /// differing folded byte, never compares past the
    /// terminator, and writes nothing.
    #[test]
    fn paf_strncasecmp_folds_ascii_case_within_len() {
        const STRNCASECMP: u32 = 0xA601_4289;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"AbC\x00");
        b[0x110..0x114].copy_from_slice(b"aBc\x00");
        b[0x120..0x124].copy_from_slice(b"abx\x00");
        b[0x130..0x134].copy_from_slice(b"ABY\x00");
        b[0x140..0x142].copy_from_slice(b"B\x00");
        b[0x150..0x152].copy_from_slice(b"a\x00");
        b[0x160..0x163].copy_from_slice(b"ab\x00");
        b[0x170..0x174].copy_from_slice(b"ABC\x00");
        b[0x180] = 0;
        b[0x190..0x194].copy_from_slice(b"A\x00z\x00");
        b[0x1A0..0x1A4].copy_from_slice(b"a\x00y\x00");
        b[0x1B0..0x1B2].copy_from_slice(b"[\x00");
        b[0x1C0..0x1C2].copy_from_slice(b"\xC0\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], a: u32, c: u32, len: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = a;
            regs[1] = c;
            regs[2] = len;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRNCASECMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRNCASECMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x100, 0x110, 3), 0, "case-only difference");
        assert_eq!(run(&mut b, 0x120, 0x130, 2), 0, "difference past len");
        assert!(run(&mut b, 0x120, 0x130, 3) < 0, "x sorts before y");
        assert!(run(&mut b, 0x130, 0x120, 3) > 0, "y sorts after x");
        assert!(run(&mut b, 0x140, 0x150, 1) > 0, "folded b sorts after a");
        assert!(run(&mut b, 0x150, 0x140, 1) < 0, "a sorts before folded b");
        assert_eq!(run(&mut b, 0x120, 0x130, 0), 0, "zero length");
        assert_eq!(run(&mut b, 0x160, 0x170, 2), 0, "shared prefix only");
        assert!(run(&mut b, 0x160, 0x170, 3) < 0, "prefix sorts first");
        assert!(run(&mut b, 0x170, 0x160, 3) > 0, "longer sorts after");
        assert_eq!(run(&mut b, 0x180, 0x180, 1), 0, "empty strings");
        assert!(run(&mut b, 0x180, 0x150, 1) < 0, "empty sorts first");
        assert_eq!(
            run(&mut b, 0x190, 0x1A0, 3),
            0,
            "past the terminator is not compared"
        );
        assert!(
            run(&mut b, 0x1B0, 0x150, 1) < 0,
            "non-letters are not folded"
        );
        assert!(
            run(&mut b, 0x1C0, 0x150, 1) > 0,
            "bytes compare as unsigned char"
        );
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strlen_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strlen`, dispatched by its raw NID: the
    /// published declaration is the standard `strlen`
    /// shape, so it answers the number of bytes before
    /// the terminator, the terminator itself is not
    /// counted, bytes past it are ignored, and nothing
    /// is written.
    #[test]
    fn paf_strlen_counts_bytes_before_terminator() {
        const STRLEN: u32 = 0xF5A2_AA0C;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100] = 0;
        b[0x110..0x112].copy_from_slice(b"a\x00");
        b[0x120..0x126].copy_from_slice(b"hello\x00");
        b[0x130..0x136].copy_from_slice(b"ab\x00xyz");
        b[0x140..0x143].copy_from_slice(b"\xC0\xFF\x00");
        b[0x150..0x158].copy_from_slice(b"a b\tc\nd\x00");
        for i in 0..300 {
            b[0x200 + i] = b'x';
        }
        b[0x200 + 300] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], s: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRLEN, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRLEN:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, 0x100), 0, "empty string");
        assert_eq!(run(&mut b, 0x110), 1, "one byte");
        assert_eq!(run(&mut b, 0x120), 5, "hello");
        assert_eq!(run(&mut b, 0x130), 2, "bytes past terminator ignored");
        assert_eq!(run(&mut b, 0x140), 2, "high bytes count as bytes");
        assert_eq!(run(&mut b, 0x150), 7, "spaces and controls count");
        assert_eq!(run(&mut b, 0x200), 300, "longer string");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_strcasecmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_strcasecmp`, dispatched by its raw NID: the
    /// published declaration is the standard `strcasecmp`
    /// shape, so ASCII case is folded before comparing, the
    /// answer is the difference of the first differing
    /// folded bytes, and nothing is written.
    #[test]
    fn paf_strcasecmp_folds_ascii_case() {
        const STRCASECMP: u32 = 0x70A4_59B2;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100] = 0;
        b[0x110..0x116].copy_from_slice(b"Hello\x00");
        b[0x120..0x126].copy_from_slice(b"hELLo\x00");
        b[0x130..0x132].copy_from_slice(b"a\x00");
        b[0x140..0x144].copy_from_slice(b"abc\x00");
        b[0x150..0x154].copy_from_slice(b"abd\x00");
        b[0x160..0x164].copy_from_slice(b"ABC\x00");
        b[0x170..0x173].copy_from_slice(b"ab\x00");
        b[0x180..0x183].copy_from_slice(b"AB\x00");
        b[0x190..0x192].copy_from_slice(b"\xC0\x00");
        b[0x1A0..0x1A2].copy_from_slice(b"\xE0\x00");
        b[0x1B0..0x1B4].copy_from_slice(b"a1!\x00");
        b[0x1C0..0x1C4].copy_from_slice(b"A1!\x00");
        b[0x1D0..0x1D3].copy_from_slice(b"a[\x00");
        b[0x1E0..0x1E3].copy_from_slice(b"A{\x00");
        b[0x1F0..0x1F4].copy_from_slice(b"ab\x00Z");
        b[0x200..0x204].copy_from_slice(b"AB\x00q");
        let before = b.clone();
        let mut run = |b: &mut [u8], s1: u32, s2: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = s1;
            regs[1] = s2;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, STRCASECMP, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{STRCASECMP:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 0x110, 0x120), 0, "case-only difference");
        assert_eq!(run(&mut b, 0x100, 0x100), 0, "both empty");
        assert_eq!(run(&mut b, 0x100, 0x130), -97, "empty against a");
        assert_eq!(run(&mut b, 0x130, 0x100), 97, "a against empty");
        assert_eq!(run(&mut b, 0x140, 0x150), -1, "first differing byte");
        assert_eq!(run(&mut b, 0x160, 0x150), -1, "folded before differing");
        assert_eq!(run(&mut b, 0x170, 0x140), -99, "shorter prefix");
        assert_eq!(run(&mut b, 0x180, 0x140), -99, "folded shorter prefix");
        assert_eq!(run(&mut b, 0x190, 0x1A0), -32, "high bytes not folded");
        assert_eq!(run(&mut b, 0x1B0, 0x1C0), 0, "digits and punct match");
        assert_eq!(run(&mut b, 0x1D0, 0x1E0), -32, "no fold past Z");
        assert_eq!(run(&mut b, 0x1F0, 0x200), 0, "past terminator ignored");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_snprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_snprintf`, dispatched by its raw NID: the
    /// published declaration is the standard `snprintf`
    /// shape, so at most `max - 1` bytes plus a terminator
    /// are written and the answer is the length that would
    /// have been written unbounded.
    #[test]
    fn paf_snprintf_formats_and_bounds_the_write() {
        const SNPRINTF: u32 = 0x4E0D_907E;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x200..0x206].copy_from_slice(b"%s=%d\x00");
        b[0x220..0x223].copy_from_slice(b"hp\x00");
        b[0x230] = 0;
        b[0x240..0x249].copy_from_slice(b"%u %x %%\x00");
        b[0x250..0x255].copy_from_slice(b"%.1f\x00");
        b[0x260..0x263].copy_from_slice(b"%c\x00");
        let fmt_area = b[0x200..0x280].to_vec();
        let mut run = |b: &mut [u8], max: u32, fmt: u32, word3: u32, stack: [u32; 4]| {
            for byte in &mut b[0x100..0x140] {
                *byte = 0xEE;
            }
            for (i, word) in stack.iter().enumerate() {
                b[0x3C0 + i * 4..0x3C4 + i * 4].copy_from_slice(&word.to_le_bytes());
            }
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = max;
            regs[2] = fmt;
            regs[3] = word3;
            regs[13] = 0x3C0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, SNPRINTF, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{SNPRINTF:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(
            run(&mut b, 32, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "full length"
        );
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "formatted bytes");
        assert_eq!(b[0x106], 0xEE, "nothing past the terminator");
        assert_eq!(
            run(&mut b, 4, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "truncated length"
        );
        assert_eq!(&b[0x100..0x104], b"hp=\x00", "truncated write");
        assert_eq!(b[0x104], 0xEE, "nothing past the bound");
        assert_eq!(
            run(&mut b, 1, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "max one length"
        );
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "max one writes only the terminator"
        );
        assert_eq!(
            run(&mut b, 0, 0x200, 0x220, [(-7i32) as u32, 0, 0, 0]),
            5,
            "max zero length"
        );
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "max zero writes nothing"
        );
        assert_eq!(run(&mut b, 8, 0x230, 0, [0, 0, 0, 0]), 0, "empty format");
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "empty format writes the terminator"
        );
        assert_eq!(
            run(&mut b, 32, 0x240, 42, [0xAB, 0, 0, 0]),
            7,
            "unsigned hex percent"
        );
        assert_eq!(
            &b[0x100..0x108],
            b"42 ab %\x00",
            "unsigned hex percent bytes"
        );
        let bits = 2.5f64.to_bits();
        assert_eq!(
            run(
                &mut b,
                32,
                0x250,
                0xDEAD_BEEF,
                [bits as u32, (bits >> 32) as u32, 0, 0]
            ),
            3,
            "double length"
        );
        assert_eq!(
            &b[0x100..0x104],
            b"2.5\x00",
            "double in the aligned stack slot"
        );
        assert_eq!(
            run(&mut b, 32, 0x260, u32::from(b'A'), [0, 0, 0, 0]),
            1,
            "char length"
        );
        assert_eq!(&b[0x100..0x102], b"A\x00", "char bytes");
        assert_eq!(&b[0x200..0x280], &fmt_area[..], "format area unchanged");
    }
}

#[cfg(test)]
mod paf_vsnprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sce_paf_vsnprintf`, dispatched by its raw NID: the
    /// published declaration is the standard `vsnprintf`
    /// shape, so the arguments come from the caller's
    /// `va_list`, at most `max - 1` bytes plus a terminator
    /// are written and the answer is the length that would
    /// have been written unbounded.
    #[test]
    fn paf_vsnprintf_formats_from_the_va_list_and_bounds_the_write() {
        const VSNPRINTF: u32 = 0x51C6_6C6E;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x200..0x206].copy_from_slice(b"%s=%d\x00");
        b[0x220..0x223].copy_from_slice(b"hp\x00");
        b[0x230] = 0;
        b[0x240..0x249].copy_from_slice(b"%u %x %%\x00");
        b[0x250..0x255].copy_from_slice(b"%.1f\x00");
        b[0x260..0x263].copy_from_slice(b"%c\x00");
        let words: [(usize, u32); 5] = [
            (0x300, 0x220),
            (0x304, (-7i32) as u32),
            (0x310, 42),
            (0x314, 0xAB),
            (0x340, u32::from(b'A')),
        ];
        for (at, word) in words {
            b[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let bits = 2.5f64.to_bits();
        // Odd-word va_list base: the double sits at the next
        // 8-byte aligned address, past one padding word.
        b[0x324..0x328].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        b[0x328..0x330].copy_from_slice(&bits.to_le_bytes());
        // Even va_list base: the double starts at the base.
        b[0x330..0x338].copy_from_slice(&bits.to_le_bytes());
        let fmt_area = b[0x200..0x280].to_vec();
        let va_area = b[0x300..0x380].to_vec();
        let mut run = |b: &mut [u8], max: u32, fmt: u32, ap: u32| {
            for byte in &mut b[0x100..0x140] {
                *byte = 0xEE;
            }
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = max;
            regs[2] = fmt;
            regs[3] = ap;
            regs[13] = 0x3C0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, VSNPRINTF, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{VSNPRINTF:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, 32, 0x200, 0x300), 5, "full length");
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "formatted bytes");
        assert_eq!(b[0x106], 0xEE, "nothing past the terminator");
        assert_eq!(run(&mut b, 4, 0x200, 0x300), 5, "truncated length");
        assert_eq!(&b[0x100..0x104], b"hp=\x00", "truncated write");
        assert_eq!(b[0x104], 0xEE, "nothing past the bound");
        assert_eq!(run(&mut b, 1, 0x200, 0x300), 5, "max one length");
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "max one writes only the terminator"
        );
        assert_eq!(run(&mut b, 0, 0x200, 0x300), 5, "max zero length");
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "max zero writes nothing"
        );
        assert_eq!(run(&mut b, 8, 0x230, 0x300), 0, "empty format");
        assert_eq!(
            &b[0x100..0x102],
            b"\x00\xEE",
            "empty format writes the terminator"
        );
        assert_eq!(run(&mut b, 32, 0x240, 0x310), 7, "unsigned hex percent");
        assert_eq!(
            &b[0x100..0x108],
            b"42 ab %\x00",
            "unsigned hex percent bytes"
        );
        assert_eq!(
            run(&mut b, 32, 0x250, 0x324),
            3,
            "double past the padding word"
        );
        assert_eq!(
            &b[0x100..0x104],
            b"2.5\x00",
            "double at the aligned address"
        );
        assert_eq!(run(&mut b, 32, 0x250, 0x330), 3, "double at the base");
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "double at the base bytes");
        assert_eq!(run(&mut b, 32, 0x260, 0x340), 1, "char length");
        assert_eq!(&b[0x100..0x102], b"A\x00", "char bytes");
        assert_eq!(&b[0x200..0x280], &fmt_area[..], "format area unchanged");
        assert_eq!(&b[0x300..0x380], &va_area[..], "va_list area unchanged");
    }
}

#[cfg(test)]
mod paf_sha1_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ScePaf SHA-1 trio, dispatched by raw NID: the published
    /// context is 0x68 bytes with the five state words first, and
    /// the digest is the standard SHA-1 of the bytes fed through
    /// Update, however they are split across calls.
    #[test]
    fn paf_sha1_hashes_bytes_fed_through_update() {
        const INIT: u32 = 0xB38C_53C0;
        const UPDATE: u32 = 0xE6BB_459E;
        const RESULT: u32 = 0xB3BF_59FC;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x800];
        let ctx_addr = 0x100u32;
        let data = 0x200u32;
        let dst = 0x400u32;
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x7F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let digest = |b: &[u8]| -> Vec<u8> { b[dst as usize..dst as usize + 20].to_vec() };
        // Empty input.
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "init");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result");
        assert_eq!(
            digest(&b),
            vec![
                0xda, 0x39, 0xa3, 0xee, 0x5e, 0x6b, 0x4b, 0x0d, 0x32, 0x55, 0xbf, 0xef, 0x95, 0x60,
                0x18, 0x90, 0xaf, 0xd8, 0x07, 0x09
            ],
            "sha1 of empty"
        );
        // "abc" in one update, after reusing the same context.
        b[data as usize..data as usize + 3].copy_from_slice(b"abc");
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "re-init");
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, data, 3]), 0, "update abc");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result abc");
        assert_eq!(
            digest(&b),
            vec![
                0xa9, 0x99, 0x3e, 0x36, 0x47, 0x06, 0x81, 0x6a, 0xba, 0x3e, 0x25, 0x71, 0x78, 0x50,
                0xc2, 0x6c, 0x9c, 0xd0, 0xd8, 0x9d
            ],
            "sha1 of abc"
        );
        // The 56-byte FIPS vector, split across the block boundary.
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        b[data as usize..data as usize + msg.len()].copy_from_slice(msg);
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "init 56");
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, data, 55]), 0, "first 55");
        assert_eq!(
            run(&mut b, UPDATE, [ctx_addr, data + 55, 1]),
            0,
            "last byte"
        );
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, data, 0]), 0, "zero length");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result 56");
        assert_eq!(
            digest(&b),
            vec![
                0x84, 0x98, 0x3e, 0x44, 0x1c, 0x3b, 0xd2, 0x6e, 0xba, 0xae, 0x4a, 0xa1, 0xf9, 0x51,
                0x29, 0xe5, 0xe5, 0x46, 0x70, 0xf1
            ],
            "sha1 of the 56-byte vector"
        );
        // A longer run fed one byte at a time crosses many blocks.
        for i in 0..1000usize {
            b[data as usize + i] = b'a';
        }
        assert_eq!(run(&mut b, INIT, [ctx_addr, 0, 0]), 0, "init long");
        for i in 0..1000u32 {
            assert_eq!(run(&mut b, UPDATE, [ctx_addr, data + i, 1]), 0);
        }
        assert_eq!(run(&mut b, RESULT, [ctx_addr, dst, 0]), 0, "result long");
        assert_eq!(
            digest(&b),
            vec![
                0x29, 0x1e, 0x9a, 0x6c, 0x66, 0x99, 0x49, 0x49, 0xb5, 0x7b, 0xa5, 0xe6, 0x50, 0x36,
                0x1e, 0x98, 0xfc, 0x36, 0xb1, 0xba
            ],
            "sha1 of 1000 a bytes"
        );
        // Null context, data or destination answers 0, writes nothing.
        let before = b.clone();
        assert_eq!(run(&mut b, INIT, [0, 0, 0]), 0, "null context init");
        assert_eq!(run(&mut b, UPDATE, [0, data, 3]), 0, "null context update");
        assert_eq!(run(&mut b, UPDATE, [ctx_addr, 0, 3]), 0, "null data");
        assert_eq!(run(&mut b, RESULT, [0, dst, 0]), 0, "null context result");
        assert_eq!(run(&mut b, RESULT, [ctx_addr, 0, 0]), 0, "null destination");
        assert_eq!(b, before, "null calls write nothing");
    }
}

#[cfg(test)]
mod lsdb_query_context_end_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryContextEnd` and `sceLsdbQueryContextEnd2`,
    /// dispatched by their raw NIDs: the published header performs
    /// the query-context cleanup - unregister the internal observer,
    /// release its state object and set the context state word to
    /// NULL - and returns the context. No context can be attached in
    /// this runtime, so the cleanup is the detached case: the state
    /// word is cleared, the context pointer comes back unchanged,
    /// and a NULL context returns NULL and writes nothing.
    #[test]
    fn query_context_end_returns_context_and_clears_state() {
        const END: u32 = 0xE210_1B03;
        const END2: u32 = 0xD13C_E1CD;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, context: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = context;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let word =
            |b: &[u8], addr: usize| u32::from_le_bytes(b[addr..addr + 4].try_into().unwrap());
        // A context carrying a state word is detached and cleared.
        b[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end returns the context");
        assert_eq!(word(&b, 0x100), 0, "end clears the state word");
        assert_eq!(b[0x104], 0xEE, "nothing past the state word is written");
        // Ending an already detached context is the same cleanup.
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end again returns it");
        assert_eq!(word(&b, 0x100), 0, "state stays clear");
        // The second entry point performs the same cleanup.
        b[0x108..0x10C].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 returns the context");
        assert_eq!(word(&b, 0x108), 0, "end2 clears the state word");
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 again returns it");
        // A NULL context returns NULL and writes nothing.
        let before = b.clone();
        assert_eq!(run(&mut b, END, 0), 0, "null context end");
        assert_eq!(run(&mut b, END2, 0), 0, "null context end2");
        assert_eq!(b, before, "null calls write nothing");
    }
}

#[cfg(test)]
mod lsdb_app_database_end_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbAppDatabaseEnd` and `sceLsdbAppDatabaseEnd2`,
    /// dispatched by their raw NIDs: the published header frees a
    /// non-NULL ownership token and returns the wrapper, without
    /// closing the shared AppDB or clearing the token word. No
    /// token can exist in this runtime - allocating one is
    /// unhandled - so the wrapper comes back unchanged with its
    /// token word intact, and a NULL wrapper returns NULL and
    /// writes nothing.
    #[test]
    fn app_database_end_returns_wrapper_and_keeps_token() {
        const END: u32 = 0x56D8_DCF0;
        const END2: u32 = 0x571A_CD2D;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, database: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = database;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let word =
            |b: &[u8], addr: usize| u32::from_le_bytes(b[addr..addr + 4].try_into().unwrap());
        // A wrapper carrying a token word returns itself, token intact:
        // the header does not clear the token word.
        b[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end returns the wrapper");
        assert_eq!(word(&b, 0x100), 0xDEAD_BEEF, "token word is not cleared");
        assert_eq!(b[0x104], 0xEE, "nothing past the token word is written");
        // Ending again is the same answer.
        assert_eq!(run(&mut b, END, 0x100), 0x100, "end again returns it");
        assert_eq!(word(&b, 0x100), 0xDEAD_BEEF, "token word still intact");
        // The second entry point performs the same release.
        b[0x108..0x10C].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 returns the wrapper");
        assert_eq!(word(&b, 0x108), 0x1234_5678, "end2 keeps the token word");
        assert_eq!(run(&mut b, END2, 0x108), 0x108, "end2 again returns it");
        // A wrapper with no token at all ends the same way.
        b[0x110..0x114].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(run(&mut b, END, 0x110), 0x110, "tokenless wrapper");
        assert_eq!(word(&b, 0x110), 0, "tokenless word stays clear");
        // A NULL wrapper returns NULL and writes nothing.
        let before = b.clone();
        assert_eq!(run(&mut b, END, 0), 0, "null wrapper end");
        assert_eq!(run(&mut b, END2, 0), 0, "null wrapper end2");
        assert_eq!(b, before, "null calls write nothing");
    }
}

#[cfg(test)]
mod lsdb_set_content_rating_callback_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbSetContentRatingCallback`, dispatched by its raw NID:
    /// the published header stores the supplied callback process-wide
    /// and returns it, never the previous callback, and writes
    /// nothing to guest memory.
    #[test]
    fn content_rating_callback_is_stored_and_returned() {
        const SET: u32 = 0xAADC_DCFC;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let run = |b: &mut [u8], st: &mut VitaState, callback: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = callback;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, SET, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{SET:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(st.lsdb_content_rating_callback, 0, "none installed yet");
        assert_eq!(
            run(&mut b, &mut st, 0x1001),
            0x1001,
            "supplied callback returned"
        );
        assert_eq!(st.lsdb_content_rating_callback, 0x1001, "and stored");
        assert_eq!(
            run(&mut b, &mut st, 0x2001),
            0x2001,
            "previous callback is not returned"
        );
        assert_eq!(st.lsdb_content_rating_callback, 0x2001, "replaced");
        assert_eq!(run(&mut b, &mut st, 0), 0, "null callback returned");
        assert_eq!(st.lsdb_content_rating_callback, 0, "null is stored");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod avconfig_mute_on_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceAVConfigMuteOn`, dispatched by its raw NID: the published
    /// header turns mute on and answers 0 on success, and writes
    /// nothing to guest memory.
    #[test]
    fn mute_on_answers_zero_and_records_the_flag() {
        const MUTE_ON: u32 = 0xA16F_1898;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let run = |b: &mut [u8], st: &mut VitaState| {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, MUTE_ON, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{MUTE_ON:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert!(!st.avconfig_mute_on, "mute starts off");
        assert_eq!(run(&mut b, &mut st), 0, "turning mute on succeeds");
        assert!(st.avconfig_mute_on, "mute is recorded");
        assert_eq!(run(&mut b, &mut st), 0, "turning it on again succeeds");
        assert!(st.avconfig_mute_on, "mute stays on");
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod sbl_qaf_is_allow_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ten `sceSblQafMgrIsAllow*` queries (and the
    /// `sceSblQafManagerIsAllowKernelDebugForUser` form), dispatched
    /// by their raw NIDs: each published header answers 1 only when
    /// its QA flag bit is set and 0 otherwise, and no QAF token can
    /// be installed in this runtime, so every query answers 0 and
    /// writes nothing to guest memory.
    #[test]
    fn qaf_is_allow_queries_answer_zero_without_a_token() {
        const QUERIES: [u32; 10] = [
            0x11D3_0766,
            0x6684_3305,
            0x63F2_9BA0,
            0xC456_212D,
            0xA156_BBD2,
            0xB562_1615,
            0x7216_8C6E,
            0xA9EB_CBAC,
            0xF45A_A706,
            0xD22A_8731,
        ];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for query in QUERIES {
            for _ in 0..2 {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = 0xDEAD_BEEF;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::dispatch(0, query, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{query:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0] as i32, 0, "{query:#010x} answers 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_livearea_disabled_flag_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The two `sceLsdbGetLiveArea*Disabled` getters, dispatched by
    /// their raw NIDs: each published header answers its ATTRIBUTE
    /// bit (15 for activity, 16 for preview) as 0 or 1, and 0 when
    /// ATTRIBUTE is absent or not an integer. No AppInfo object can
    /// be produced in this runtime - every producer is unhandled -
    /// so ATTRIBUTE is absent and both getters answer 0, whatever
    /// app_info pointer they carry, writing nothing.
    #[test]
    fn livearea_disabled_flag_getters_answer_zero_without_appinfo() {
        const GETTERS: [u32; 2] = [0x85B7_A172, 0xC80B_07C3];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in GETTERS {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0, "{getter:#010x} answers 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_parental_bootable_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The `sceLsdbGetParentalLevel` and `sceLsdbGetBootable`
    /// getters, dispatched by their raw NIDs: each published header
    /// answers its field, or -1 when the field is absent or not an
    /// integer. No AppInfo object can be produced in this runtime -
    /// every producer is unhandled - so both fields are absent and
    /// both getters answer the 64-bit -1 in r0:r1, whatever
    /// app_info pointer they carry, writing nothing.
    #[test]
    fn parental_level_and_bootable_answer_minus_one_without_appinfo() {
        const GETTERS: [u32; 2] = [0x226B_12F7, 0x46BF_2766];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in GETTERS {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[1] = 0x1234_5678;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0xFFFF_FFFF, "{getter:#010x} low word is -1");
                assert_eq!(regs[1], 0xFFFF_FFFF, "{getter:#010x} high word is -1");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_extended_memory_type_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The `sceLsdbGetExtendedMemoryMode` and `sceLsdbGetType`
    /// getters, dispatched by their raw NIDs: the published header
    /// answers 0 for the extended-memory mode when ATTRIBUTE is
    /// absent, and 0 for the type when the game_plugin interface
    /// is missing or its call fails. No AppInfo object can be
    /// produced in this runtime and it has no game_plugin
    /// interface, so both getters answer 0, whatever app_info
    /// pointer they carry, writing nothing. The mode is a 64-bit
    /// answer, so r1 is preloaded with a sentinel and must come
    /// back cleared; the shared handler clears it for the 32-bit
    /// type answer too.
    #[test]
    fn extended_memory_mode_and_type_answer_zero_without_appinfo() {
        const GETTERS: [u32; 2] = [0x4315_3457, 0xDEC3_58E4];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in GETTERS {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[1] = 0x1234_5678;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0, "{getter:#010x} answers 0");
                assert_eq!(regs[1], 0, "{getter:#010x} high word is 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_livearea_activity_supported_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbIsLiveAreaActivitySupported`, dispatched by its raw
    /// NID: the published header answers 1 only when
    /// `sceLsdbGetType` returns 1 and
    /// `sceLsdbGetLiveAreaActivityDisabled` returns 0, and 0
    /// otherwise. In this runtime the type getter answers 0 (no
    /// game_plugin interface) and the disabled flag answers 0
    /// (ATTRIBUTE absent, no AppInfo producible), so the type is
    /// never 1 and the check answers 0, whatever app_info pointer
    /// it carries, writing nothing. The two component getters are
    /// dispatched first so the composition inputs are pinned.
    #[test]
    fn livearea_activity_supported_answers_zero_without_appinfo() {
        const SUPPORTED: u32 = 0xF432_5AD0;
        const COMPONENTS: [u32; 2] = [0xDEC3_58E4, 0x85B7_A172];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for getter in COMPONENTS.into_iter().chain([SUPPORTED]) {
            for app_info in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = app_info;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::dispatch(0, getter, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{getter:#010x} must dispatch, not stop the run"
                );
                assert_eq!(regs[0], 0, "{getter:#010x} answers 0");
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_appinfo_exists_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbAppInfoExists` and `sceLsdbQueryAppInfoExists`,
    /// dispatched by their raw NIDs: the published header answers
    /// nonzero when a title has AppInfo rows, and 0 rather than
    /// `SCE_LSDB_ERROR_INVALID_HANDLE` when the AppDB is closed or
    /// the query context is detached. No AppDB can be open and no
    /// context can be attached in this runtime, so both checks
    /// answer 0 whatever wrapper, context and title pointers they
    /// carry, writing nothing.
    #[test]
    fn appinfo_exists_answers_zero_when_database_closed() {
        const CHECKS: [u32; 2] = [0x76EC_65E3, 0x9B5A_BE3E];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for check in CHECKS {
            for wrapper in [0x100u32, 0, 0xDEAD_BEEF] {
                for title_id in [0x180u32, 0, 0xDEAD_BEEF] {
                    let mut regs = [0u32; REG_COUNT];
                    regs[0] = wrapper;
                    regs[1] = title_id;
                    regs[13] = 0x3F0;
                    let mut vfp = [0u32; VFP_ARG_COUNT];
                    let mut mem = SliceMemory(&mut b);
                    let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                    let out = super::super::dispatch(0, check, &mut ctx, &mut st);
                    assert!(
                        matches!(out, SvcOutcome::Continue),
                        "{check:#010x} must dispatch, not stop the run"
                    );
                    assert_eq!(regs[0], 0, "{check:#010x} answers 0");
                }
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_transaction_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbAppDatabaseBeginTransaction` and
    /// `sceLsdbAppDatabaseEndTransaction`, dispatched by their raw
    /// NIDs: the published header answers
    /// `SCE_LSDB_ERROR_INVALID_HANDLE` when the database is not
    /// open, and no AppDB can be open in this runtime, so both
    /// answer that error whatever wrapper pointer and version or
    /// rollback value they carry, writing nothing.
    #[test]
    fn transaction_pair_answers_invalid_handle_when_closed() {
        const CALLS: [u32; 2] = [0xC525_B99E, 0xF406_822E];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for call in CALLS {
            for wrapper in [0x100u32, 0, 0xDEAD_BEEF] {
                for version in [59u32, 0, u32::MAX] {
                    let mut regs = [0u32; REG_COUNT];
                    regs[0] = wrapper;
                    regs[1] = version;
                    regs[13] = 0x3F0;
                    let mut vfp = [0u32; VFP_ARG_COUNT];
                    let mut mem = SliceMemory(&mut b);
                    let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                    let out = super::super::dispatch(0, call, &mut ctx, &mut st);
                    assert!(
                        matches!(out, SvcOutcome::Continue),
                        "{call:#010x} must dispatch, not stop the run"
                    );
                    assert_eq!(
                        regs[0], 0x8010_1003,
                        "{call:#010x} answers the invalid-handle error"
                    );
                }
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_attach_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbQueryContextOpen` and
    /// `sceLsdbNewEventDatabaseOpen`, dispatched by their raw
    /// NIDs: the published header answers
    /// `SCE_LSDB_ERROR_INVALID_HANDLE` when the process's shared
    /// AppDB is not open, and no AppDB can be open in this
    /// runtime, so both answer that error whatever wrapper
    /// pointer they carry, writing nothing.
    #[test]
    fn attach_pair_answers_invalid_handle_when_closed() {
        const CALLS: [u32; 2] = [0xE90B_81CD, 0x4C13_7FCC];
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for call in CALLS {
            for wrapper in [0x100u32, 0, 0xDEAD_BEEF] {
                let mut regs = [0u32; REG_COUNT];
                regs[0] = wrapper;
                regs[13] = 0x3F0;
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut mem = SliceMemory(&mut b);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
                let out = super::super::dispatch(0, call, &mut ctx, &mut st);
                assert!(
                    matches!(out, SvcOutcome::Continue),
                    "{call:#010x} must dispatch, not stop the run"
                );
                assert_eq!(
                    regs[0], 0x8010_1003,
                    "{call:#010x} answers the invalid-handle error"
                );
            }
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_compat_mode_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbGetLiveAreaCompatibilityMode`, dispatched by its
    /// raw NID: the published header makes the unspecified mode
    /// the default, departing from it only for a title accepted
    /// by the PSP compatibility layer, and no such title or
    /// layer exists in this runtime, so the call answers the
    /// unspecified mode whatever title pointer it carries,
    /// writing nothing.
    #[test]
    fn livearea_compatibility_mode_answers_unspecified() {
        const CALL: u32 = 0xBE72_A404;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        for title_id in [0x100u32, 0, 0xDEAD_BEEF] {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = title_id;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CALL, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            assert_eq!(regs[0], 1, "{CALL:#010x} answers the unspecified mode");
        }
        assert!(b.iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod error_history_default_format_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceErrorHistorySetDefaultFormat`, dispatched by its raw
    /// NID: the published header answers 0x80010016 for a NULL
    /// record or an enable value other than 1, and 0 on success,
    /// recording the unvalidated network status as the default
    /// for entries posted later. Nothing is written.
    #[test]
    fn error_history_default_format_records_network_status() {
        const CALL: u32 = 0xB94D_AA2F;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let call = |st: &mut VitaState, b: &mut [u8], format: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = format;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CALL, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(st.error_history_default_network_status, None);
        assert_eq!(call(&mut st, &mut b, 0), 0x8001_0016, "NULL record");
        for enable in [0i32, 2, -1] {
            b[0x100..0x104].copy_from_slice(&5i32.to_le_bytes());
            b[0x104..0x108].copy_from_slice(&enable.to_le_bytes());
            assert_eq!(
                call(&mut st, &mut b, 0x100),
                0x8001_0016,
                "enable {enable} is refused"
            );
            assert_eq!(st.error_history_default_network_status, None);
        }
        b[0x100..0x104].copy_from_slice(&5i32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&1i32.to_le_bytes());
        assert_eq!(call(&mut st, &mut b, 0x100), 0, "enable 1 succeeds");
        assert_eq!(st.error_history_default_network_status, Some(5));
        b[0x100..0x104].copy_from_slice(&(-7i32).to_le_bytes());
        b[0x104..0x108].copy_from_slice(&0i32.to_le_bytes());
        assert_eq!(
            call(&mut st, &mut b, 0x100),
            0x8001_0016,
            "no call disables the default"
        );
        assert_eq!(st.error_history_default_network_status, Some(5));
        assert!(b[0x108..].iter().all(|&x| x == 0xEE), "nothing is written");
    }
}

#[cfg(test)]
mod lsdb_unregister_observer_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbUnregisterAppInfoObserver`, dispatched by its raw
    /// NID: the published header clears the observer's two fields
    /// (callback, then user data, in the eight-byte record) and
    /// answers 0, including when the observer is already empty.
    /// Nothing past the record is written.
    #[test]
    fn lsdb_unregister_observer_clears_both_fields() {
        const CALL: u32 = 0x5FCA_F61C;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let call = |st: &mut VitaState, b: &mut [u8], observer: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = observer;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CALL, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        b[0x100..0x104].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&0x9ABC_DEF0u32.to_le_bytes());
        assert_eq!(call(&mut st, &mut b, 0x100), 0, "unregister succeeds");
        assert_eq!(&b[0x100..0x108], &[0u8; 8], "both fields are cleared");
        assert_eq!(call(&mut st, &mut b, 0x100), 0, "already empty succeeds");
        assert_eq!(&b[0x100..0x108], &[0u8; 8], "still cleared");
        assert!(
            b[0x108..].iter().all(|&x| x == 0xEE),
            "nothing past the record is written"
        );
        assert!(
            b[..0x100].iter().all(|&x| x == 0xEE),
            "nothing before the record is written"
        );
    }
}

#[cfg(test)]
mod lsdb_frame_get_item_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceLsdbLiveAreaFrameGetItem`, dispatched by its raw NID:
    /// the published header returns one indexed liveitem from a
    /// parsed frame, or NULL. The frame record carries its item
    /// vector and count at the published layout's tail, so an
    /// in-range index answers that item pointer and every other
    /// index answers NULL, writing nothing.
    #[test]
    fn lsdb_frame_get_item_returns_indexed_liveitem_or_null() {
        const CALL: u32 = 0x92D3_A2EA;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        // Frame at 0x100: items vector at +56, item count at +60.
        b[0x138..0x13C].copy_from_slice(&0x180u32.to_le_bytes());
        b[0x13C..0x140].copy_from_slice(&2u32.to_le_bytes());
        b[0x180..0x184].copy_from_slice(&0x200u32.to_le_bytes());
        b[0x184..0x188].copy_from_slice(&0x240u32.to_le_bytes());
        let before = b.clone();
        let call = |st: &mut VitaState, b: &mut [u8], frame: u32, index: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = frame;
            regs[1] = index;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CALL, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{CALL:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(call(&mut st, &mut b, 0x100, 0), 0x200, "first liveitem");
        assert_eq!(call(&mut st, &mut b, 0x100, 1), 0x240, "second liveitem");
        assert_eq!(call(&mut st, &mut b, 0x100, 2), 0, "past the count is NULL");
        assert_eq!(
            call(&mut st, &mut b, 0x100, u32::MAX),
            0,
            "huge index is NULL"
        );
        assert_eq!(call(&mut st, &mut b, 0, 0), 0, "null frame is NULL");
        assert_eq!(b, before, "guest memory is byte-identical");
    }
}

#[cfg(test)]
mod exit_process_for_user_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `_sceKernelExitProcessForUser`, dispatched by its raw
    /// NID: the published header terminates the calling
    /// process through the raw user export and does not
    /// return, so dispatch answers Halt with the exit status
    /// left as the guest set it and writes nothing.
    #[test]
    fn exit_process_for_user_halts_the_run() {
        const CALL: u32 = 0xC053_DC6B;
        assert_eq!(crate::nid::name(CALL), "_sceKernelExitProcessForUser");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let before = b.clone();
        for status in [0u32, 7, u32::MAX] {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = status;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, CALL, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Halt),
                "{CALL:#010x} must halt the run, not continue or fail"
            );
            assert_eq!(regs[0], status, "exit status left as the guest set it");
        }
        assert_eq!(b, before, "guest memory is byte-identical");
    }
}

#[cfg(test)]
mod libc_strncat_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// Plain `strncat`, dispatched by both raw NIDs (the SceLibc
    /// and SceSysmem exports): the published header appends at
    /// most `count` source characters to the destination string,
    /// always writes a NUL after the appended characters, and
    /// returns the destination.
    #[test]
    fn plain_strncat_appends_at_most_count_and_terminates() {
        const LIBC: u32 = 0xFBA6_9BC2;
        const SYSMEM: u32 = 0xA1D1_C32C;
        assert_eq!(crate::nid::name(LIBC), "strncat");
        assert_eq!(crate::nid::name(SYSMEM), "strncat");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        for nid in [LIBC, SYSMEM] {
            let mut b = vec![0xEEu8; 0x400];
            b[0x100..0x104].copy_from_slice(b"dst\0");
            b[0x180..0x187].copy_from_slice(b"append\0");
            // At most count characters, then the terminator.
            assert_eq!(run(&mut st, &mut b, nid, [0x100, 0x180, 3]), 0x100);
            assert_eq!(&b[0x100..0x109], b"dstapp\0\xEE\xEE");
            // Count past the source end appends the whole source.
            assert_eq!(run(&mut st, &mut b, nid, [0x100, 0x180, 99]), 0x100);
            assert_eq!(&b[0x100..0x10E], b"dstappappend\0\xEE");
            // A zero count appends nothing and keeps the terminator.
            let before = b.clone();
            assert_eq!(run(&mut st, &mut b, nid, [0x100, 0x180, 0]), 0x100);
            assert_eq!(b, before, "zero count writes only the terminator");
            // Empty destination and empty source.
            b[0x200] = 0;
            b[0x220] = 0;
            assert_eq!(run(&mut st, &mut b, nid, [0x200, 0x180, 2]), 0x200);
            assert_eq!(&b[0x200..0x204], b"ap\0\xEE");
            assert_eq!(run(&mut st, &mut b, nid, [0x200, 0x220, 5]), 0x200);
            assert_eq!(&b[0x200..0x204], b"ap\0\xEE");
            // A source NUL inside the count stops the append there.
            b[0x240..0x245].copy_from_slice(b"ab\0cd");
            assert_eq!(run(&mut st, &mut b, nid, [0x200, 0x240, 5]), 0x200);
            assert_eq!(&b[0x200..0x206], b"apab\0\xEE");
            // Nothing outside the destination strings was written.
            assert!(b[..0x100].iter().all(|&x| x == 0xEE));
            assert!(b[0x10E..0x180].iter().all(|&x| x == 0xEE));
            assert_eq!(&b[0x180..0x187], b"append\0");
        }
    }
}

#[cfg(test)]
mod sysmem_aeabi_div_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem exports of the ARM EABI integer division
    /// helpers, dispatched by their raw NIDs: the same RTABI
    /// semantics as the SceLibKernel exports, truncating
    /// quotient, remainder with the dividend's sign, wrap on
    /// the most negative dividend over -1, and the div0 value
    /// for a zero divisor.
    #[test]
    fn sysmem_aeabi_division_helpers_follow_rtabi() {
        const IDIV: u32 = 0x2518_CD9E;
        const IDIVMOD: u32 = 0xAC86_B4BA;
        const UIDIV: u32 = 0xA9FF_1205;
        const UIDIVMOD: u32 = 0xA46C_B7DE;
        const LDIVMOD: u32 = 0x7554_AB04;
        const ULDIVMOD: u32 = 0x9D14_8CDE;
        assert_eq!(crate::nid::name(IDIV), "__aeabi_idiv");
        assert_eq!(crate::nid::name(IDIVMOD), "__aeabi_idivmod");
        assert_eq!(crate::nid::name(UIDIV), "__aeabi_uidiv");
        assert_eq!(crate::nid::name(UIDIVMOD), "__aeabi_uidivmod");
        assert_eq!(crate::nid::name(LDIVMOD), "__aeabi_ldivmod");
        assert_eq!(crate::nid::name(ULDIVMOD), "__aeabi_uldivmod");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        assert_eq!(
            run(&mut b, IDIV, [(-7i32) as u32, 2, 0, 0])[0],
            (-3i32) as u32
        );
        assert_eq!(
            run(&mut b, IDIVMOD, [(-7i32) as u32, 2, 0, 0])[..2],
            [(-3i32) as u32, (-1i32) as u32]
        );
        assert_eq!(
            run(&mut b, IDIVMOD, [0x8000_0000, 0xFFFF_FFFF, 0, 0])[..2],
            [0x8000_0000, 0]
        );
        assert_eq!(run(&mut b, UIDIV, [0xFFFF_FFFF, 3, 0, 0])[0], 0x5555_5555);
        assert_eq!(run(&mut b, UIDIVMOD, [10, 3, 0, 0])[..2], [3, 1]);
        assert_eq!(run(&mut b, IDIVMOD, [5, 0, 0, 0])[..2], [0x7FFF_FFFF, 5]);
        assert_eq!(
            run(&mut b, IDIVMOD, [(-5i32) as u32, 0, 0, 0])[..2],
            [0x8000_0000, (-5i32) as u32]
        );
        assert_eq!(run(&mut b, UIDIVMOD, [0, 0, 0, 0])[..2], [0, 0]);
        let lo = |v: i64| v as u32;
        let hi = |v: i64| (v >> 32) as u32;
        assert_eq!(
            run(&mut b, LDIVMOD, [lo(-7), hi(-7), 2, 0]),
            [lo(-3), hi(-3), lo(-1), hi(-1)]
        );
        assert_eq!(
            run(&mut b, LDIVMOD, [0, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF]),
            [0, 0x8000_0000, 0, 0]
        );
        assert_eq!(run(&mut b, ULDIVMOD, [10, 0, 3, 0]), [3, 0, 1, 0]);
        assert_eq!(
            run(&mut b, ULDIVMOD, [5, 0, 0, 0]),
            [0xFFFF_FFFF, 0xFFFF_FFFF, 5, 0]
        );
    }
}

#[cfg(test)]
mod sysmem_aeabi_long_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem exports of the ARM EABI 64-bit multiply,
    /// shift and compare helpers, dispatched by their raw NIDs:
    /// the same RTABI semantics as the SceLibKernel exports,
    /// wrapping product, shifts that empty the value at a count
    /// of 64 or more with `lasr` keeping the sign, and compares
    /// answering -1, 0 or 1.
    #[test]
    fn sysmem_aeabi_long_helpers_follow_rtabi() {
        const LMUL: u32 = 0xFEE5_E751;
        const LLSL: u32 = 0x72D3_1F9D;
        const LLSR: u32 = 0xE46C_47E6;
        const LASR: u32 = 0x1D89_F6C0;
        const LCMP: u32 = 0x7090_77A1;
        const ULCMP: u32 = 0xFE90_0DE8;
        assert_eq!(crate::nid::name(LMUL), "__aeabi_lmul");
        assert_eq!(crate::nid::name(LLSL), "__aeabi_llsl");
        assert_eq!(crate::nid::name(LLSR), "__aeabi_llsr");
        assert_eq!(crate::nid::name(LASR), "__aeabi_lasr");
        assert_eq!(crate::nid::name(LCMP), "__aeabi_lcmp");
        assert_eq!(crate::nid::name(ULCMP), "__aeabi_ulcmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            [ctx.regs[0], ctx.regs[1], ctx.regs[2], ctx.regs[3]]
        };
        let lo = |v: i64| v as u32;
        let hi = |v: i64| (v >> 32) as u32;
        assert_eq!(
            run(&mut b, LMUL, [lo(-2), hi(-2), 3, 0])[..2],
            [lo(-6), hi(-6)]
        );
        assert_eq!(
            run(&mut b, LMUL, [0xFFFF_FFFF, 0xFFFF_FFFF, 2, 0])[..2],
            [0xFFFF_FFFE, 0xFFFF_FFFF]
        );
        assert_eq!(run(&mut b, LLSL, [1, 0, 63, 0])[..2], [0, 0x8000_0000]);
        assert_eq!(
            run(&mut b, LLSL, [0xFFFF_FFFF, 0xFFFF_FFFF, 64, 0])[..2],
            [0, 0]
        );
        assert_eq!(run(&mut b, LLSR, [0, 0x8000_0000, 63, 0])[..2], [1, 0]);
        assert_eq!(
            run(&mut b, LLSR, [0xFFFF_FFFF, 0xFFFF_FFFF, 64, 0])[..2],
            [0, 0]
        );
        assert_eq!(
            run(&mut b, LASR, [lo(-16), hi(-16), 2, 0])[..2],
            [lo(-4), hi(-4)]
        );
        assert_eq!(
            run(&mut b, LASR, [0xFFFF_FFFF, 0xFFFF_FFFF, 64, 0])[..2],
            [0xFFFF_FFFF, 0xFFFF_FFFF]
        );
        assert_eq!(run(&mut b, LASR, [0, 0x4000_0000, 64, 0])[..2], [0, 0]);
        assert_eq!(run(&mut b, LCMP, [lo(-1), hi(-1), 1, 0])[0], 0xFFFF_FFFF);
        assert_eq!(run(&mut b, LCMP, [5, 0, 5, 0])[0], 0);
        assert_eq!(run(&mut b, LCMP, [2, 0, lo(-5), hi(-5)])[0], 1);
        assert_eq!(run(&mut b, ULCMP, [0xFFFF_FFFF, 0xFFFF_FFFF, 1, 0])[0], 1);
        assert_eq!(
            run(&mut b, ULCMP, [1, 0, 0xFFFF_FFFF, 0xFFFF_FFFF])[0],
            0xFFFF_FFFF
        );
        assert_eq!(run(&mut b, ULCMP, [7, 0, 7, 0])[0], 0);
    }
}

#[cfg(test)]
mod sysmem_strlen_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strlen` and `strnlen` exports,
    /// dispatched by their raw NIDs: bytes before the
    /// terminator, with `strnlen` examining at most the
    /// given number of bytes, and nothing written.
    #[test]
    fn sysmem_strlen_and_strnlen_count_bytes() {
        const STRLEN: u32 = 0xCFC6_A9AC;
        const STRNLEN: u32 = 0xCD4B_D884;
        assert_eq!(crate::nid::name(STRLEN), "strlen");
        assert_eq!(crate::nid::name(STRNLEN), "strnlen");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100] = 0;
        b[0x110..0x116].copy_from_slice(b"hello\x00");
        b[0x120..0x124].copy_from_slice(b"\xC0\xFFa\x00");
        b[0x130..0x136].copy_from_slice(b"ab\x00xyz");
        for i in 0..300 {
            b[0x200 + i] = b'x';
        }
        b[0x200 + 300] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, STRLEN, [0x100, 0]), 0, "empty string");
        assert_eq!(run(&mut b, STRLEN, [0x110, 0]), 5, "hello");
        assert_eq!(run(&mut b, STRLEN, [0x120, 0]), 3, "high bytes count");
        assert_eq!(run(&mut b, STRLEN, [0x130, 0]), 2, "past terminator");
        assert_eq!(run(&mut b, STRLEN, [0x200, 0]), 300, "longer string");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 0]), 0, "zero limit");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 3]), 3, "limit inside string");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 5]), 5, "limit at terminator");
        assert_eq!(run(&mut b, STRNLEN, [0x110, 99]), 5, "limit past end");
        assert_eq!(run(&mut b, STRNLEN, [0x100, 99]), 0, "empty string");
        assert_eq!(run(&mut b, STRNLEN, [0x130, 99]), 2, "end inside limit");
        assert_eq!(run(&mut b, STRNLEN, [0x200, 300]), 300, "no end in limit");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod sysmem_strcmp_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strcmp` and `strncmp` exports,
    /// dispatched by their raw NIDs: zero for equal strings
    /// and the sign of the first differing byte, compared
    /// as unsigned char, otherwise; `strncmp` compares at
    /// most the given number of bytes. Bytes past a
    /// terminator are not compared, and nothing is written.
    #[test]
    fn sysmem_strcmp_and_strncmp_compare_bytes() {
        const STRCMP: u32 = 0x0B33_BC43;
        const STRNCMP: u32 = 0x12CE_E649;
        assert_eq!(crate::nid::name(STRCMP), "strcmp");
        assert_eq!(crate::nid::name(STRNCMP), "strncmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x104].copy_from_slice(b"abc\x00");
        b[0x110..0x114].copy_from_slice(b"abd\x00");
        b[0x120..0x124].copy_from_slice(b"ab\x00x");
        b[0x130] = 0;
        b[0x140..0x142].copy_from_slice(b"a\x00");
        b[0x150..0x152].copy_from_slice(b"\xff\x00");
        b[0x160..0x164].copy_from_slice(b"a\x00z\x00");
        b[0x170..0x174].copy_from_slice(b"a\x00y\x00");
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut b, STRCMP, [0x100, 0x100, 0]), 0, "equal");
        assert!(run(&mut b, STRCMP, [0x100, 0x110, 0]) < 0, "c before d");
        assert!(run(&mut b, STRCMP, [0x110, 0x100, 0]) > 0, "d after c");
        assert!(run(&mut b, STRCMP, [0x120, 0x100, 0]) < 0, "prefix first");
        assert!(run(&mut b, STRCMP, [0x100, 0x120, 0]) > 0, "longer after");
        assert_eq!(run(&mut b, STRCMP, [0x130, 0x130, 0]), 0, "empty");
        assert!(run(&mut b, STRCMP, [0x130, 0x140, 0]) < 0, "empty first");
        assert!(run(&mut b, STRCMP, [0x150, 0x140, 0]) > 0, "unsigned");
        assert_eq!(run(&mut b, STRCMP, [0x160, 0x170, 0]), 0, "past end");
        assert_eq!(run(&mut b, STRNCMP, [0x100, 0x100, 4]), 0, "equal");
        assert_eq!(run(&mut b, STRNCMP, [0x100, 0x110, 2]), 0, "past len");
        assert!(run(&mut b, STRNCMP, [0x100, 0x110, 3]) < 0, "c before d");
        assert!(run(&mut b, STRNCMP, [0x110, 0x100, 3]) > 0, "d after c");
        assert_eq!(run(&mut b, STRNCMP, [0x100, 0x110, 0]), 0, "zero len");
        assert!(run(&mut b, STRNCMP, [0x120, 0x100, 3]) < 0, "prefix first");
        assert!(run(&mut b, STRNCMP, [0x100, 0x120, 3]) > 0, "longer after");
        assert_eq!(run(&mut b, STRNCMP, [0x130, 0x130, 1]), 0, "empty");
        assert!(run(&mut b, STRNCMP, [0x130, 0x140, 1]) < 0, "empty first");
        assert!(run(&mut b, STRNCMP, [0x150, 0x140, 1]) > 0, "unsigned");
        assert_eq!(run(&mut b, STRNCMP, [0x160, 0x170, 4]), 0, "past end");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod sysmem_strchr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strchr` and `memchr` exports,
    /// dispatched by their raw NIDs: the first occurrence
    /// of the byte, converted to a character, or NULL;
    /// `strchr` stops at the terminator, which is itself
    /// searchable, and `memchr` searches at most the given
    /// number of raw bytes, terminators included. Nothing
    /// is written.
    #[test]
    fn sysmem_strchr_and_memchr_find_first_byte() {
        const STRCHR: u32 = 0x3846_3759;
        const MEMCHR: u32 = 0x60DA_EA30;
        assert_eq!(crate::nid::name(STRCHR), "strchr");
        assert_eq!(crate::nid::name(MEMCHR), "memchr");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x107].copy_from_slice(b"abca\x00zz");
        b[0x110] = 0;
        b[0x120..0x124].copy_from_slice(b"\x00a\x00b");
        b[0x130..0x134].copy_from_slice(b"\xffa\xff\x00");
        let before = b.clone();
        let mut r = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let (s, m) = (STRCHR, MEMCHR);
        assert_eq!(r(&mut b, s, [0x100, b'a' as u32, 0]), 0x100, "first");
        assert_eq!(r(&mut b, s, [0x100, b'c' as u32, 0]), 0x102, "later");
        assert_eq!(r(&mut b, s, [0x100, b'z' as u32, 0]), 0, "past end");
        assert_eq!(r(&mut b, s, [0x100, b'd' as u32, 0]), 0, "absent");
        assert_eq!(r(&mut b, s, [0x100, 0, 0]), 0x104, "terminator");
        assert_eq!(r(&mut b, s, [0x110, 0, 0]), 0x110, "empty term");
        assert_eq!(r(&mut b, s, [0x110, b'a' as u32, 0]), 0, "empty");
        assert_eq!(r(&mut b, s, [0x120, b'a' as u32, 0]), 0, "term first");
        assert_eq!(r(&mut b, s, [0x130, 0xFF, 0]), 0x130, "high byte");
        assert_eq!(r(&mut b, s, [0x100, 0x162, 0]), 0x101, "char conv");
        assert_eq!(r(&mut b, m, [0x100, b'a' as u32, 7]), 0x100, "first");
        assert_eq!(r(&mut b, m, [0x100, b'z' as u32, 7]), 0x105, "past term");
        assert_eq!(r(&mut b, m, [0x100, b'z' as u32, 5]), 0, "past len");
        assert_eq!(r(&mut b, m, [0x100, b'a' as u32, 0]), 0, "zero len");
        assert_eq!(r(&mut b, m, [0x120, 0, 4]), 0x120, "nul byte");
        assert_eq!(r(&mut b, m, [0x120, b'b' as u32, 4]), 0x123, "raw scan");
        assert_eq!(r(&mut b, m, [0x130, 0xFF, 4]), 0x130, "high byte");
        assert_eq!(r(&mut b, m, [0x100, 0x163, 7]), 0x102, "char conv");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod sysmem_strstr_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strstr` and `strncpy` exports,
    /// dispatched by their raw NIDs: `strstr` answers the
    /// first occurrence of the needle string in the
    /// haystack, an empty needle matching at once, or
    /// NULL, writing nothing; `strncpy` copies at most
    /// the given number of bytes, zero-filling the rest
    /// when the source is shorter, adding no terminator
    /// when it is not, and answers the destination.
    #[test]
    fn sysmem_strstr_and_strncpy_find_and_copy() {
        const STRSTR: u32 = 0x1304_A69D;
        const STRNCPY: u32 = 0x6D28_6146;
        assert_eq!(crate::nid::name(STRSTR), "strstr");
        assert_eq!(crate::nid::name(STRNCPY), "strncpy");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"abcabc\x00z");
        b[0x110..0x113].copy_from_slice(b"bc\x00");
        b[0x118..0x11C].copy_from_slice(b"abc\x00");
        b[0x120] = 0;
        b[0x128..0x12D].copy_from_slice(b"abcd\x00");
        b[0x130..0x134].copy_from_slice(b"\xffa\xff\x00");
        b[0x138..0x13B].copy_from_slice(b"a\xff\x00");
        b[0x180..0x188].copy_from_slice(b"hi\x00junk\x00");
        b[0x190..0x197].copy_from_slice(b"abcdef\x00");
        b[0x1A0] = 0;
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x110, 0]), 0x101, "first bc");
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x118, 0]), 0x100, "first abc");
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x128, 0]), 0, "absent abcd");
        assert_eq!(run(&mut b, STRSTR, [0x100, 0x120, 0]), 0x100, "empty ndl");
        assert_eq!(run(&mut b, STRSTR, [0x120, 0x120, 0]), 0x120, "both empty");
        assert_eq!(run(&mut b, STRSTR, [0x120, 0x110, 0]), 0, "empty haystack");
        assert_eq!(run(&mut b, STRSTR, [0x118, 0x128, 0]), 0, "needle longer");
        assert_eq!(run(&mut b, STRSTR, [0x118, 0x118, 0]), 0x118, "whole");
        assert_eq!(run(&mut b, STRSTR, [0x130, 0x138, 0]), 0x131, "high byte");
        assert_eq!(b, before, "strstr writes nothing");
        assert_eq!(run(&mut b, STRNCPY, [0x140, 0x180, 5]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x146], b"hi\x00\x00\x00\xEE", "zero fill");
        assert_eq!(run(&mut b, STRNCPY, [0x150, 0x190, 3]), 0x150, "dst answer");
        assert_eq!(&b[0x150..0x154], b"abc\xEE", "no terminator added");
        assert_eq!(run(&mut b, STRNCPY, [0x160, 0x180, 0]), 0x160, "zero len");
        assert_eq!(&b[0x160..0x164], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, STRNCPY, [0x168, 0x1A0, 4]), 0x168, "empty src");
        assert_eq!(&b[0x168..0x16D], b"\x00\x00\x00\x00\xEE", "all zero fill");
        assert_eq!(run(&mut b, STRNCPY, [0x170, 0x180, 3]), 0x170, "exact fit");
        assert_eq!(&b[0x170..0x174], b"hi\x00\xEE", "terminator in length");
        assert_eq!(&b[0x180..0x188], b"hi\x00junk\x00", "source unchanged");
    }
}

#[cfg(test)]
mod sysmem_memcpy_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `memcpy` and `memmove` exports,
    /// dispatched by their raw NIDs: each copies exactly
    /// the given number of bytes and answers the
    /// destination; `memmove` copies as if through a
    /// temporary, so overlapping ranges in either
    /// direction keep the source bytes as they were.
    #[test]
    fn sysmem_memcpy_and_memmove_copy_bytes() {
        const MEMCPY: u32 = 0x40C8_8316;
        const MEMMOVE: u32 = 0x6CC9_C1A1;
        assert_eq!(crate::nid::name(MEMCPY), "memcpy");
        assert_eq!(crate::nid::name(MEMMOVE), "memmove");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x180..0x188].copy_from_slice(b"abcdefgh");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, MEMCPY, [0x140, 0x100, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "source unchanged");
        assert_eq!(run(&mut b, MEMCPY, [0x150, 0x100, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMCPY, [0x100, 0x100, 8]), 0x100, "self copy");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "self copy keeps bytes");
        assert_eq!(run(&mut b, MEMCPY, [0x160, 0x100, 1]), 0x160, "one byte");
        assert_eq!(&b[0x160..0x163], b"a\xEE\xEE", "one byte only");
        assert_eq!(run(&mut b, MEMMOVE, [0x1A0, 0x100, 8]), 0x1A0, "dst answer");
        assert_eq!(&b[0x1A0..0x1A9], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(run(&mut b, MEMMOVE, [0x1B0, 0x100, 0]), 0x1B0, "zero len");
        assert_eq!(&b[0x1B0..0x1B4], b"\xEE\xEE\xEE\xEE", "nothing written");
        // Overlap with the destination above the source.
        assert_eq!(run(&mut b, MEMMOVE, [0x182, 0x180, 6]), 0x182, "shift right");
        assert_eq!(&b[0x180..0x189], b"ababcdef\xEE", "as if through a temporary");
        // Overlap with the destination below the source.
        assert_eq!(run(&mut b, MEMMOVE, [0x180, 0x182, 6]), 0x180, "shift left");
        assert_eq!(&b[0x180..0x189], b"abcdefef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, MEMMOVE, [0x180, 0x180, 8]), 0x180, "self move");
        assert_eq!(&b[0x180..0x188], b"abcdefef", "self move keeps bytes");
    }
}

#[cfg(test)]
mod sysmem_memset_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `memset` and `memcmp` exports,
    /// dispatched by their raw NIDs: `memset` fills exactly
    /// the given number of bytes with the low byte of its
    /// character argument and answers the destination;
    /// `memcmp` answers zero for equal ranges and the sign
    /// of the first differing byte, compared as unsigned
    /// char, otherwise, comparing at most the given number
    /// of bytes and writing nothing.
    #[test]
    fn sysmem_memset_and_memcmp_fill_and_compare() {
        const MEMSET: u32 = 0x0AB9_BF5C;
        const MEMCMP: u32 = 0xF939_E83D;
        assert_eq!(crate::nid::name(MEMSET), "memset");
        assert_eq!(crate::nid::name(MEMCMP), "memcmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x110..0x118].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x120..0x128].copy_from_slice(b"ab\x00\x01cd\x00z");
        b[0x130..0x138].copy_from_slice(b"ab\x00\xffce\x00a");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, MEMSET, [0x140, 0x41, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"AAAAAAAA\xEE", "exact fill");
        assert_eq!(run(&mut b, MEMSET, [0x150, 0x41, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMSET, [0x160, 0x1AB, 4]), 0x160, "dst answer");
        assert_eq!(&b[0x160..0x165], b"\xAB\xAB\xAB\xAB\xEE", "low byte only");
        assert_eq!(run(&mut b, MEMSET, [0x170, 0xFFFF_FFFF, 3]), 0x170, "dst");
        assert_eq!(&b[0x170..0x174], b"\xFF\xFF\xFF\xEE", "minus one fills ff");
        assert_eq!(run(&mut b, MEMSET, [0x180, 0x100, 3]), 0x180, "dst answer");
        assert_eq!(&b[0x180..0x184], b"\x00\x00\x00\xEE", "wraps to zero");
        assert_eq!(run(&mut b, MEMSET, [0x190, 0x42, 1]), 0x190, "one byte");
        assert_eq!(&b[0x190..0x193], b"B\xEE\xEE", "one byte only");
        let before = b.clone();
        let cmp =
            |b: &mut [u8], args: [u32; 3], run: &mut dyn FnMut(&mut [u8], u32, [u32; 3]) -> u32| {
                run(b, MEMCMP, args) as i32
            };
        assert_eq!(cmp(&mut b, [0x100, 0x110, 8], &mut run), 0, "equal");
        assert_eq!(cmp(&mut b, [0x100, 0x100, 8], &mut run), 0, "self equal");
        assert!(cmp(&mut b, [0x100, 0x120, 8], &mut run) > 0, "unsigned ff");
        assert!(cmp(&mut b, [0x120, 0x100, 8], &mut run) < 0, "unsigned 01");
        assert_eq!(cmp(&mut b, [0x100, 0x120, 3], &mut run), 0, "past len");
        assert_eq!(cmp(&mut b, [0x100, 0x120, 0], &mut run), 0, "zero len");
        assert!(cmp(&mut b, [0x100, 0x130, 8], &mut run) < 0, "first diff");
        assert!(
            cmp(&mut b, [0x130, 0x100, 8], &mut run) > 0,
            "first diff rev"
        );
        assert_eq!(cmp(&mut b, [0x100, 0x130, 5], &mut run), 0, "diff past len");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_memory_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ScePaf plain memory forms, dispatched by their
    /// raw NIDs: `sce_paf_memcpy` and `sce_paf_memmove`
    /// copy exactly the given number of bytes and answer
    /// the destination, with `memmove` copying as if
    /// through a temporary; `sce_paf_memset` fills exactly
    /// the given number of bytes with the low byte of its
    /// character argument and answers the destination;
    /// `sce_paf_memcmp` answers zero for equal ranges and
    /// the sign of the first differing byte, compared as
    /// unsigned char, otherwise, writing nothing.
    #[test]
    fn paf_memory_forms_copy_fill_and_compare() {
        const MEMCPY: u32 = 0x2C5B_6F9C;
        const MEMMOVE: u32 = 0x0156_6828;
        const MEMSET: u32 = 0xE148_AF94;
        const MEMCMP: u32 = 0x79DF_A2A2;
        assert_eq!(crate::nid::name(MEMCPY), "sce_paf_memcpy");
        assert_eq!(crate::nid::name(MEMMOVE), "sce_paf_memmove");
        assert_eq!(crate::nid::name(MEMSET), "sce_paf_memset");
        assert_eq!(crate::nid::name(MEMCMP), "sce_paf_memcmp");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x110..0x118].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x120..0x128].copy_from_slice(b"ab\x00\x01cd\x00z");
        b[0x180..0x188].copy_from_slice(b"abcdefgh");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        assert_eq!(run(&mut b, MEMCPY, [0x140, 0x100, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "source unchanged");
        assert_eq!(run(&mut b, MEMCPY, [0x150, 0x100, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMMOVE, [0x1A0, 0x100, 8]), 0x1A0, "dst answer");
        assert_eq!(&b[0x1A0..0x1A9], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(run(&mut b, MEMMOVE, [0x182, 0x180, 6]), 0x182, "shift right");
        assert_eq!(&b[0x180..0x189], b"ababcdef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, MEMMOVE, [0x180, 0x182, 6]), 0x180, "shift left");
        assert_eq!(&b[0x180..0x189], b"abcdefef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, MEMSET, [0x1C0, 0x41, 8]), 0x1C0, "dst answer");
        assert_eq!(&b[0x1C0..0x1C9], b"AAAAAAAA\xEE", "exact fill");
        assert_eq!(run(&mut b, MEMSET, [0x1D0, 0x41, 0]), 0x1D0, "zero len");
        assert_eq!(&b[0x1D0..0x1D4], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, MEMSET, [0x1E0, 0x1AB, 4]), 0x1E0, "dst answer");
        assert_eq!(&b[0x1E0..0x1E5], b"\xAB\xAB\xAB\xAB\xEE", "low byte only");
        let before = b.clone();
        assert_eq!(run(&mut b, MEMCMP, [0x100, 0x110, 8]) as i32, 0, "equal");
        assert!((run(&mut b, MEMCMP, [0x100, 0x120, 8]) as i32) > 0, "unsigned ff");
        assert!((run(&mut b, MEMCMP, [0x120, 0x100, 8]) as i32) < 0, "unsigned 01");
        assert_eq!(run(&mut b, MEMCMP, [0x100, 0x120, 3]) as i32, 0, "past len");
        assert_eq!(run(&mut b, MEMCMP, [0x100, 0x120, 0]) as i32, 0, "zero len");
        assert_eq!(b, before, "nothing is written");
    }
}

#[cfg(test)]
mod paf_bsd_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The ScePaf BSD memory trio, dispatched by their
    /// raw NIDs: `sce_paf_bcmp` answers zero for equal
    /// ranges and nonzero otherwise, writing nothing;
    /// `sce_paf_bcopy` copies exactly the given number
    /// of bytes to the destination as if through a
    /// temporary and answers it; `sce_paf_bzero` zeroes
    /// exactly the given number of bytes and answers
    /// the destination.
    #[test]
    fn paf_bsd_trio_compares_copies_and_zeroes() {
        const BCMP: u32 = 0x1076_722F;
        const BCOPY: u32 = 0x44C0_825D;
        const BZERO: u32 = 0xD214_42B4;
        assert_eq!(crate::nid::name(BCMP), "sce_paf_bcmp");
        assert_eq!(crate::nid::name(BCOPY), "sce_paf_bcopy");
        assert_eq!(crate::nid::name(BZERO), "sce_paf_bzero");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x108].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x110..0x118].copy_from_slice(b"ab\x00\xffcd\x00z");
        b[0x120..0x128].copy_from_slice(b"ab\x00\x01cd\x00z");
        b[0x180..0x188].copy_from_slice(b"abcdefgh");
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0]
        };
        let before = b.clone();
        assert_eq!(run(&mut b, BCMP, [0x100, 0x110, 8]) as i32, 0, "equal");
        assert_ne!(run(&mut b, BCMP, [0x100, 0x120, 8]) as i32, 0, "differ");
        assert_ne!(run(&mut b, BCMP, [0x120, 0x100, 8]) as i32, 0, "differ rev");
        assert_eq!(run(&mut b, BCMP, [0x100, 0x120, 3]) as i32, 0, "past len");
        assert_eq!(run(&mut b, BCMP, [0x100, 0x120, 0]) as i32, 0, "zero len");
        assert_eq!(b, before, "nothing is written");
        assert_eq!(run(&mut b, BCOPY, [0x140, 0x100, 8]), 0x140, "dst answer");
        assert_eq!(&b[0x140..0x149], b"ab\x00\xffcd\x00z\xEE", "exact bytes");
        assert_eq!(&b[0x100..0x108], b"ab\x00\xffcd\x00z", "source unchanged");
        assert_eq!(run(&mut b, BCOPY, [0x150, 0x100, 0]), 0x150, "zero len");
        assert_eq!(&b[0x150..0x154], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, BCOPY, [0x182, 0x180, 6]), 0x182, "shift right");
        assert_eq!(&b[0x180..0x189], b"ababcdef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, BCOPY, [0x180, 0x182, 6]), 0x180, "shift left");
        assert_eq!(&b[0x180..0x189], b"abcdefef\xEE", "as if through a temporary");
        assert_eq!(run(&mut b, BZERO, [0x1C0, 8, 0]), 0x1C0, "dst answer");
        assert_eq!(&b[0x1C0..0x1C9], b"\x00\x00\x00\x00\x00\x00\x00\x00\xEE", "exact zeroing");
        assert_eq!(run(&mut b, BZERO, [0x1D0, 0, 0]), 0x1D0, "zero len");
        assert_eq!(&b[0x1D0..0x1D4], b"\xEE\xEE\xEE\xEE", "nothing written");
        assert_eq!(run(&mut b, BZERO, [0x1E0, 1, 0]), 0x1E0, "one byte");
        assert_eq!(&b[0x1E0..0x1E3], b"\x00\xEE\xEE", "one byte only");
    }
}

#[cfg(test)]
mod sysmem_snprintf_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `snprintf` and `vsnprintf`
    /// exports, dispatched by their raw NIDs: at most
    /// `max - 1` bytes plus a terminator are written and
    /// the answer is the length that would have been
    /// written unbounded, with `vsnprintf` taking its
    /// arguments from the caller's `va_list`.
    #[test]
    fn sysmem_snprintf_and_vsnprintf_format_and_bound() {
        const SNPRINTF: u32 = 0xAE7A_8981;
        const VSNPRINTF: u32 = 0x3DDB_E2E1;
        assert_eq!(crate::nid::name(SNPRINTF), "snprintf");
        assert_eq!(crate::nid::name(VSNPRINTF), "vsnprintf");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x200..0x206].copy_from_slice(b"%s=%d\x00");
        b[0x220..0x223].copy_from_slice(b"hp\x00");
        b[0x230] = 0;
        b[0x240..0x249].copy_from_slice(b"%u %x %%\x00");
        b[0x250..0x255].copy_from_slice(b"%.1f\x00");
        b[0x260..0x263].copy_from_slice(b"%c\x00");
        let words: [(usize, u32); 5] = [
            (0x300, 0x220),
            (0x304, (-7i32) as u32),
            (0x310, 42),
            (0x314, 0xAB),
            (0x340, u32::from(b'A')),
        ];
        for (at, word) in words {
            b[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
        let bits = 2.5f64.to_bits();
        b[0x324..0x328].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        b[0x328..0x330].copy_from_slice(&bits.to_le_bytes());
        b[0x330..0x338].copy_from_slice(&bits.to_le_bytes());
        let fmt_area = b[0x200..0x280].to_vec();
        let va_area = b[0x300..0x380].to_vec();
        let mut run = |b: &mut [u8], nid: u32, max: u32, fmt: u32, word3: u32, stack: [u32; 4]| {
            for byte in &mut b[0x100..0x140] {
                *byte = 0xEE;
            }
            for (i, word) in stack.iter().enumerate() {
                b[0x3C0 + i * 4..0x3C4 + i * 4].copy_from_slice(&word.to_le_bytes());
            }
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = max;
            regs[2] = fmt;
            regs[3] = word3;
            regs[13] = 0x3C0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(out, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let neg = [(-7i32) as u32, 0, 0, 0];
        // snprintf: variadic tail starts at word 3.
        assert_eq!(run(&mut b, SNPRINTF, 32, 0x200, 0x220, neg), 5, "full len");
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "formatted bytes");
        assert_eq!(b[0x106], 0xEE, "nothing past the terminator");
        assert_eq!(run(&mut b, SNPRINTF, 6, 0x200, 0x220, neg), 5, "exact fit");
        assert_eq!(&b[0x100..0x107], b"hp=-7\x00\xEE", "exact fit bytes");
        assert_eq!(run(&mut b, SNPRINTF, 5, 0x200, 0x220, neg), 5, "one short");
        assert_eq!(&b[0x100..0x106], b"hp=-\x00\xEE", "one short bytes");
        assert_eq!(run(&mut b, SNPRINTF, 1, 0x200, 0x220, neg), 5, "max one");
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "only the terminator");
        assert_eq!(run(&mut b, SNPRINTF, 0, 0x200, 0x220, neg), 5, "max zero");
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "nothing written"
        );
        assert_eq!(run(&mut b, SNPRINTF, 8, 0x230, 0, [0; 4]), 0, "empty fmt");
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "empty writes terminator");
        assert_eq!(
            run(&mut b, SNPRINTF, 32, 0x240, 42, [0xAB, 0, 0, 0]),
            7,
            "u x pct"
        );
        assert_eq!(&b[0x100..0x108], b"42 ab %\x00", "u x pct bytes");
        assert_eq!(
            run(
                &mut b,
                SNPRINTF,
                32,
                0x250,
                0xDEAD_BEEF,
                [bits as u32, (bits >> 32) as u32, 0, 0]
            ),
            3,
            "double length"
        );
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "double stack slot");
        assert_eq!(
            run(&mut b, SNPRINTF, 32, 0x260, u32::from(b'A'), [0; 4]),
            1,
            "char"
        );
        assert_eq!(&b[0x100..0x102], b"A\x00", "char bytes");
        // vsnprintf: arguments come from the va_list.
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x200, 0x300, [0; 4]),
            5,
            "va full"
        );
        assert_eq!(&b[0x100..0x106], b"hp=-7\x00", "va formatted bytes");
        assert_eq!(b[0x106], 0xEE, "va nothing past terminator");
        assert_eq!(
            run(&mut b, VSNPRINTF, 4, 0x200, 0x300, [0; 4]),
            5,
            "va trunc"
        );
        assert_eq!(&b[0x100..0x105], b"hp=\x00\xEE", "va truncated write");
        assert_eq!(
            run(&mut b, VSNPRINTF, 1, 0x200, 0x300, [0; 4]),
            5,
            "va max one"
        );
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "va only terminator");
        assert_eq!(
            run(&mut b, VSNPRINTF, 0, 0x200, 0x300, [0; 4]),
            5,
            "va max zero"
        );
        assert!(
            b[0x100..0x140].iter().all(|&x| x == 0xEE),
            "va nothing written"
        );
        assert_eq!(
            run(&mut b, VSNPRINTF, 8, 0x230, 0x300, [0; 4]),
            0,
            "va empty"
        );
        assert_eq!(&b[0x100..0x102], b"\x00\xEE", "va empty terminator");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x240, 0x310, [0; 4]),
            7,
            "va u x pct"
        );
        assert_eq!(&b[0x100..0x108], b"42 ab %\x00", "va u x pct bytes");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x250, 0x324, [0; 4]),
            3,
            "va double pad"
        );
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "va double aligned");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x250, 0x330, [0; 4]),
            3,
            "va double base"
        );
        assert_eq!(&b[0x100..0x104], b"2.5\x00", "va double base bytes");
        assert_eq!(
            run(&mut b, VSNPRINTF, 32, 0x260, 0x340, [0; 4]),
            1,
            "va char"
        );
        assert_eq!(&b[0x100..0x102], b"A\x00", "va char bytes");
        assert_eq!(&b[0x200..0x280], &fmt_area[..], "format area unchanged");
        assert_eq!(&b[0x300..0x380], &va_area[..], "va_list area unchanged");
    }
}

#[cfg(test)]
mod sysmem_strto_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `strtol`, `strtoll` and
    /// `strtoul` exports, dispatched by their raw NIDs:
    /// standard parsing with bases, signs and prefixes,
    /// saturation at the 32-bit or 64-bit limits, the
    /// unsigned negative wrap, and `endptr` left at the
    /// first unconverted byte (the string itself when
    /// nothing converts).
    #[test]
    fn sysmem_strtol_strtoll_and_strtoul_parse_and_saturate() {
        const STRTOL: u32 = 0xAB77_C5AA;
        const STRTOLL: u32 = 0x87AA_AFA2;
        const STRTOUL: u32 = 0x4E50_42DA;
        assert_eq!(crate::nid::name(STRTOL), "strtol");
        assert_eq!(crate::nid::name(STRTOLL), "strtoll");
        assert_eq!(crate::nid::name(STRTOUL), "strtoul");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x800];
        let put = |b: &mut [u8], at: usize, s: &[u8]| {
            b[at..at + s.len()].copy_from_slice(s);
            b[at + s.len()] = 0;
        };
        put(&mut b, 0x100, b"  -0x1Fz");
        put(&mut b, 0x140, b"2147483647");
        put(&mut b, 0x180, b"2147483648");
        put(&mut b, 0x1c0, b"-2147483648");
        put(&mut b, 0x200, b"-2147483649");
        put(&mut b, 0x240, b"99999999999999999999999");
        put(&mut b, 0x280, b"010");
        put(&mut b, 0x2c0, b"0x");
        put(&mut b, 0x300, b"xyz");
        put(&mut b, 0x340, b"\t\n+1012");
        put(&mut b, 0x380, b"z");
        put(&mut b, 0x3c0, b"4294967295");
        put(&mut b, 0x400, b"4294967296");
        put(&mut b, 0x440, b"-1");
        put(&mut b, 0x480, b"-2");
        put(&mut b, 0x4c0, b"-4294967296");
        put(&mut b, 0x500, b"-4294967295");
        put(&mut b, 0x540, b"0xffffffff");
        put(&mut b, 0x580, b"-9223372036854775808");
        put(&mut b, 0x5c0, b"9223372036854775808");
        put(&mut b, 0x600, b"  +0X10");
        let src_area = b[0x100..0x640].to_vec();
        let mut run = |b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            [ctx.regs[0], ctx.regs[1]]
        };
        let end = |b: &[u8]| u32::from_le_bytes(b[0x700..0x704].try_into().unwrap());
        // strtol: 32-bit long, saturation both ways.
        assert_eq!(run(&mut b, STRTOL, [0x100, 0x700, 0])[0], (-31i32) as u32);
        assert_eq!(end(&b), 0x107);
        assert_eq!(run(&mut b, STRTOL, [0x140, 0x700, 10])[0], i32::MAX as u32);
        assert_eq!(end(&b), 0x14a);
        assert_eq!(run(&mut b, STRTOL, [0x180, 0x700, 10])[0], i32::MAX as u32);
        assert_eq!(end(&b), 0x18a);
        assert_eq!(run(&mut b, STRTOL, [0x1c0, 0x700, 10])[0], i32::MIN as u32);
        assert_eq!(run(&mut b, STRTOL, [0x200, 0x700, 10])[0], i32::MIN as u32);
        assert_eq!(end(&b), 0x20b);
        assert_eq!(run(&mut b, STRTOL, [0x240, 0x700, 10])[0], i32::MAX as u32);
        assert_eq!(end(&b), 0x257);
        assert_eq!(run(&mut b, STRTOL, [0x280, 0, 0])[0], 8);
        assert_eq!(run(&mut b, STRTOL, [0x2c0, 0x700, 0])[0], 0);
        assert_eq!(end(&b), 0x2c1);
        assert_eq!(run(&mut b, STRTOL, [0x300, 0x700, 10])[0], 0);
        assert_eq!(end(&b), 0x300);
        assert_eq!(run(&mut b, STRTOL, [0x340, 0x700, 2])[0], 5);
        assert_eq!(end(&b), 0x346);
        assert_eq!(run(&mut b, STRTOL, [0x380, 0x700, 36])[0], 35);
        assert_eq!(run(&mut b, STRTOL, [0x280, 0x700, 1])[0], 0);
        assert_eq!(end(&b), 0x280);
        assert_eq!(run(&mut b, STRTOL, [0x280, 0x700, 37])[0], 0);
        assert_eq!(end(&b), 0x280);
        // strtoul: 32-bit unsigned long, negative wraps,
        // magnitude past the range saturates.
        assert_eq!(run(&mut b, STRTOUL, [0x3c0, 0x700, 10])[0], u32::MAX);
        assert_eq!(end(&b), 0x3ca);
        assert_eq!(run(&mut b, STRTOUL, [0x400, 0x700, 10])[0], u32::MAX);
        assert_eq!(run(&mut b, STRTOUL, [0x440, 0x700, 10])[0], u32::MAX);
        assert_eq!(end(&b), 0x442);
        assert_eq!(run(&mut b, STRTOUL, [0x480, 0x700, 10])[0], 0xFFFF_FFFE);
        assert_eq!(run(&mut b, STRTOUL, [0x4c0, 0x700, 10])[0], u32::MAX);
        assert_eq!(end(&b), 0x4cb);
        assert_eq!(run(&mut b, STRTOUL, [0x500, 0x700, 10])[0], 1);
        assert_eq!(run(&mut b, STRTOUL, [0x540, 0, 0])[0], u32::MAX);
        assert_eq!(run(&mut b, STRTOUL, [0x300, 0x700, 10])[0], 0);
        assert_eq!(end(&b), 0x300);
        assert_eq!(run(&mut b, STRTOUL, [0x280, 0x700, 1])[0], 0);
        assert_eq!(end(&b), 0x280);
        // strtoll: the 64-bit answer in r0:r1.
        assert_eq!(run(&mut b, STRTOLL, [0x580, 0x700, 10]), [0, 0x8000_0000]);
        assert_eq!(end(&b), 0x594);
        assert_eq!(
            run(&mut b, STRTOLL, [0x5c0, 0x700, 10]),
            [u32::MAX, 0x7FFF_FFFF]
        );
        assert_eq!(run(&mut b, STRTOLL, [0x600, 0x700, 16]), [16, 0]);
        assert_eq!(end(&b), 0x607);
        assert_eq!(&b[0x100..0x640], &src_area[..], "source area unchanged");
    }
}

#[cfg(test)]
mod sysmem_ctype_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// The SceSysmem plain `look_ctype_table`, `tolower`
    /// and `toupper` exports, dispatched by their raw
    /// NIDs: the class table answers the published
    /// SceCTypeFlag bits for ASCII and 0 outside it, and
    /// the case pair converts ASCII letters and answers
    /// every other int unchanged, EOF included.
    #[test]
    fn sysmem_ctype_and_case_exports_classify_and_convert() {
        const LOOK_CTYPE_TABLE: u32 = 0xCDF7_F155;
        const TOLOWER: u32 = 0x0021_DAF9;
        const TOUPPER: u32 = 0xA685_DCB1;
        assert_eq!(crate::nid::name(LOOK_CTYPE_TABLE), "look_ctype_table");
        assert_eq!(crate::nid::name(TOLOWER), "tolower");
        assert_eq!(crate::nid::name(TOUPPER), "toupper");
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        let before = b.clone();
        let mut run = |b: &mut [u8], nid: u32, arg: i32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg as u32;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(matches!(outcome, SvcOutcome::Continue), "{nid:#010x}");
            ctx.regs[0] as i32
        };
        for (ch, class) in [
            (0, 0x20),
            (9, 0x08),
            (32, 0x18),
            (33, 0x10),
            (48, 0x04),
            (57, 0x04),
            (65, 0x41),
            (70, 0x41),
            (71, 0x01),
            (90, 0x01),
            (97, 0x42),
            (102, 0x42),
            (103, 0x02),
            (122, 0x02),
            (127, 0x20),
            (128, 0),
            (255, 0),
            (-1, 0),
            (-128, 0),
        ] {
            assert_eq!(run(&mut b, LOOK_CTYPE_TABLE, ch), class, "class {ch}");
        }
        for (ch, lower, upper) in [
            (65, 97, 65),
            (90, 122, 90),
            (97, 97, 65),
            (122, 122, 90),
            (64, 64, 64),
            (91, 91, 91),
            (96, 96, 96),
            (123, 123, 123),
            (48, 48, 48),
            (0, 0, 0),
            (127, 127, 127),
            (128, 128, 128),
            (255, 255, 255),
            (-1, -1, -1),
            (321, 321, 321),
            (353, 353, 353),
        ] {
            assert_eq!(run(&mut b, TOLOWER, ch), lower, "tolower {ch}");
            assert_eq!(run(&mut b, TOUPPER, ch), upper, "toupper {ch}");
        }
        assert_eq!(&b[..], &before[..], "guest memory unchanged");
    }
}
