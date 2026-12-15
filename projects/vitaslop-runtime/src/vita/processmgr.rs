//! SceProcessmgr: process parameters and the standard IO handles the libc crt
//! reads while starting up.
//!
//! `sceKernelGetProcessParam` is the important one: libc's `module_start` calls it
//! to find the main module's `SceProcessParam` (the "PSP2" block), then follows its
//! `SceLibcParam` pointer to size the heap. The linker locates that block in the
//! image ([`crate::link::LinkedProgram::process_param`]); the host holds its address
//! and hands it back here. Returning 0 would make the crt dereference NULL.

use crate::SvcOutcome;
use crate::host_calls::{FD_STDERR, FD_STDOUT, GuestCtx, VitaState};
use crate::hostcall;

/// The fd reported for stdin. Reads from it hit the empty console input.
const FD_STDIN: i32 = 0;

/// SceKernelProcessParam *sceKernelGetProcessParam(void)
/// Returns the main module's `SceProcessParam` address (0 if the title has none).
#[hostcall]
pub(super) fn get_process_param(st: &mut VitaState) -> u32 {
    st.process_param()
}

/// int sceKernelGetStdin(void) / Stdout / Stderr - the standard IO fds. These map
/// onto the same fds the virtual filesystem and console capture already use.
#[hostcall]
pub(super) fn get_stdin(_st: &mut VitaState) -> i32 {
    FD_STDIN
}

#[hostcall]
pub(super) fn get_stdout(_st: &mut VitaState) -> i32 {
    FD_STDOUT
}

#[hostcall]
pub(super) fn get_stderr(_st: &mut VitaState) -> i32 {
    FD_STDERR
}

/// time_t sceKernelLibcTime(time_t *tloc)
/// Seconds since the Unix epoch from the host wall clock (0 under the deterministic
/// world), written through `tloc` when non-NULL and also returned.
#[hostcall]
pub(super) fn libc_time(ctx: &mut GuestCtx, st: &mut VitaState, tloc: Ptr) -> i32 {
    let secs = (st.guest_wall_us() / 1_000_000) as i32;
    if !tloc.is_null() {
        ctx.write_u32(tloc.addr(), secs as u32);
    }
    secs
}

/// The kernel's broken-down time: the nine `int` fields of `struct tm` (`sec min hour mday
/// mon(0-11) year wday(0=Sunday) yday isdst`) - but with the FULL year, not `year - 1900`.
/// MEASURED in the SceLibc module titles ship: its `gmtime_r` subtracts 1900 from the year the
/// kernel call wrote (only when it is at least 1900), and its `mktime` adds 1900 before the
/// call and takes it back off after.
fn write_kernel_tm(ctx: &mut GuestCtx, out: u32, secs: i64) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = super::services::rtc::civil_from_days(days);
    let yday = days - super::services::rtc::days_from_civil(year, 1, 1);
    let fields = [
        rem % 60,
        rem / 60 % 60,
        rem / 3_600,
        day,
        month - 1,
        year,
        (days + 4).rem_euclid(7),
        yday,
        0,
    ];
    for (i, v) in fields.iter().enumerate() {
        ctx.write_u32(out + 4 * i as u32, *v as i32 as u32);
    }
}

/// struct tm *sceKernelLibcGmtime_r(const time_t *t, struct tm *out) and its
/// `sceKernelLibcLocaltime_r` twin: the 32-bit seconds at `t` broken down into a kernel
/// `struct tm` ([`write_kernel_tm`]), returning `out`; NULL for a NULL pointer. Local time IS
/// UTC here - the console's zone is UTC with no DST rule, the same answer
/// `sceKernelLibcGettimeofday` gives - so the two are one function.
#[hostcall]
pub(super) fn libc_gmtime_r(ctx: &mut GuestCtx, t: Ptr, out: Ptr) -> u32 {
    if t.is_null() || out.is_null() {
        0
    } else {
        let secs = i64::from(ctx.read_u32(t.addr()));
        write_kernel_tm(ctx, out.addr(), secs);
        out.addr()
    }
}

/// int sceKernelLibcMktime(struct tm *tm, time_t *out, SceUInt64 *out64): the inverse of
/// [`libc_gmtime_r`], over the same full-year kernel `struct tm`. Fields may be out of range
/// (a month of 13, a day of 0) and are normalised as C's `mktime` does; the normalised fields,
/// with `wday` and `yday` filled in, are written back, the seconds land in `*out` (32-bit) and
/// `*out64`, and the answer is 0. That shape is MEASURED from the SceLibc module titles ship:
/// its `mktime` passes a stack copy with the year plus 1900 and two out pointers, treats a
/// negative answer as failure (-1), and returns the 32-bit result. A time the 32-bit result
/// cannot hold, and a NULL `tm`, are INVALID_ARGUMENT.
#[hostcall]
pub(super) fn libc_mktime(ctx: &mut GuestCtx, tm: Ptr, out: Ptr, out64: Ptr) -> i32 {
    const SCE_KERNEL_ERROR_INVALID_ARGUMENT: u32 = 0x8002_0005;
    if tm.is_null() {
        SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
    } else {
        let field = |i: u32| i64::from(ctx.read_u32(tm.addr() + 4 * i) as i32);
        let (sec, min, hour, mday, mon, year) =
            (field(0), field(1), field(2), field(3), field(4), field(5));
        let year = year + mon.div_euclid(12);
        let days = super::services::rtc::days_from_civil(year, mon.rem_euclid(12) + 1, 1) + mday - 1;
        let secs = days * 86_400 + hour * 3_600 + min * 60 + sec;
        if !(0..=i64::from(u32::MAX)).contains(&secs) {
            SCE_KERNEL_ERROR_INVALID_ARGUMENT as i32
        } else {
            write_kernel_tm(ctx, tm.addr(), secs);
            if !out.is_null() {
                ctx.write_u32(out.addr(), secs as u32);
            }
            if !out64.is_null() {
                ctx.write_u32(out64.addr(), secs as u32);
                ctx.write_u32(out64.addr() + 4, (secs >> 32) as u32);
            }
            0
        }
    }
}

/// int sceKernelLibcGettimeofday(struct timeval *tv, struct timezone *tz)
///
/// Wall-clock time as a `{ time_t tv_sec; suseconds_t tv_usec; }` pair, both 32-bit
/// here. Taken from the SAME world wall clock `sceKernelLibcTime` reads, so the two
/// cannot disagree about what time it is. `tz` is filled with zeroes when asked for:
/// the console reports UTC with no DST rule, and leaving the caller's struct
/// untouched would let it read its own stack as a timezone offset.
#[hostcall]
pub(super) fn libc_gettimeofday(ctx: &mut GuestCtx, st: &mut VitaState, tv: Ptr, tz: Ptr) -> i32 {
    let now_us = st.guest_wall_us();
    if !tv.is_null() {
        ctx.write_u32(tv.addr(), (now_us / 1_000_000) as u32);
        ctx.write_u32(tv.addr() + 4, (now_us % 1_000_000) as u32);
    }
    if !tz.is_null() {
        ctx.write_u32(tz.addr(), 0); // tz_minuteswest
        ctx.write_u32(tz.addr() + 4, 0); // tz_dsttime
    }
    0
}

/// int sceKernelCallAbortHandler(...)
///
/// Invoke the process's registered abort handler - the path libc's `abort()` takes
/// after flushing, and the last thing that runs before the process is killed. It does
/// not return on hardware, so it must not return here either: the run ends loudly with
/// the abort named, rather than the guest carrying on past its own abort() and
/// crashing later somewhere unrelated.
///
/// The fatal message carries the last serviced calls before the abort (the abort call
/// itself excluded): the deciding call is what the next fix needs.
pub(super) fn call_abort_handler(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let lr = ctx.regs[14];
    let mut message = String::from(
        "sceKernelCallAbortHandler: the guest called abort() - the title itself decided \
         it cannot continue. Look at what it printed or asserted just before this.",
    );
    // The abort's own address: the return address into the handler's caller, with
    // the module it lands in and the guest return trail. That address is inside the
    // libc abort() that called the handler, not the title's abort() call site itself.
    message.push_str(&super::caller_context(ctx, st));
    // Temporary comprehensive diagnostic (remove after the abort
    // cause is named): every distinct error-looking return since
    // boot, not only the recent window, plus outcomes, prior faults,
    // console sizes and bounded thread/module state.
    message.push_str(&format!(
        "\nDIAG summary: calls={} seq={} distinct_errors={} error_overflow={} outcomes continue={} flip={} block={} reschedule={} halt={} thread_exit={} fatal={} call_guest={} stdout_bytes={} stderr_bytes={}",
        st.capture.call_count, st.capture.diag_seq, st.capture.diag_errors.len(), st.capture.diag_error_overflow,
        st.capture.diag_outcomes[0], st.capture.diag_outcomes[1], st.capture.diag_outcomes[2], st.capture.diag_outcomes[3],
        st.capture.diag_outcomes[4], st.capture.diag_outcomes[5], st.capture.diag_outcomes[6], st.capture.diag_outcomes[7],
        st.capture.stdout.len(), st.capture.stderr.len()));
    if !st.capture.diag_errors.is_empty() {
        message.push_str("\nDIAG distinct error returns since boot:");
        for e in st.capture.diag_errors.iter() {
            let r = &e.first;
            message.push_str(&format!(
                "\n  seq={}..{} x{} frame={} t{:#x} {} lib={:#010x} nid={:#010x} args={:#010x},{:#010x},{:#010x},{:#010x} lr={:#010x} -> {:#010x}",
                r.seq, e.last.seq, e.count, r.frame, r.thid, crate::nid::name(r.func_nid), r.library_nid, r.func_nid,
                r.args[0], r.args[1], r.args[2], r.args[3], r.lr, r.ret.unwrap_or(0)));
        }
    }
    // Temporary A/B diagnostic: distinct call sites since boot.
    // Non-loop sites (the calls before the abort loop) print in
    // full with first/last args and returns; loop sites are named
    // with their count only, so the report stays bounded.
    message.push_str(&format!(
        "\nDIAG distinct_calls={} overflow={} cap={}",
        st.capture.diag_distinct_calls.len(),
        st.capture.diag_distinct_overflow,
        crate::capture::DIAG_DISTINCT_CALLS_CAP
    ));
    for e in st.capture.diag_distinct_calls.iter() {
        let r = &e.first;
        if e.count < 10 {
            message.push_str(&format!(
                "\n  DIAG call seq={}..{} x{} frame={} t{:#x} {} lib={:#010x} nid={:#010x} lr={:#010x} first_args={:#010x},{:#010x},{:#010x},{:#010x} -> {:#010x} last_args={:#010x},{:#010x},{:#010x},{:#010x} -> {:#010x}",
                r.seq, e.last.seq, e.count, r.frame, r.thid, crate::nid::name(r.func_nid),
                r.library_nid, r.func_nid, r.lr,
                r.args[0], r.args[1], r.args[2], r.args[3], r.ret.unwrap_or(0),
                e.last.args[0], e.last.args[1], e.last.args[2], e.last.args[3],
                e.last.ret.unwrap_or(0)));
        } else {
            message.push_str(&format!(
                "\n  DIAG loop_call seq={}..{} x{} {} lib={:#010x} nid={:#010x} lr={:#010x} last_args={:#010x},{:#010x},{:#010x},{:#010x} -> {:#010x}",
                r.seq, e.last.seq, e.count, crate::nid::name(r.func_nid),
                r.library_nid, r.func_nid, r.lr,
                e.last.args[0], e.last.args[1], e.last.args[2], e.last.args[3],
                e.last.ret.unwrap_or(0)));
        }
    }
    message.push_str(&format!("\nDIAG prior faults:\n{}", st.faults.summary()));
    for (lib, func, name) in st.capture.unimplemented.iter().take(32) {
        message.push_str(&format!(
            "\nDIAG called unimplemented lib={lib:#010x} nid={func:#010x} {name}"
        ));
    }
    message.push_str(&format!("\nDIAG {}", st.diag_state_summary()));
    message.push_str(&format!(
        "\nDIAG regs: {}",
        ctx.regs
            .iter()
            .enumerate()
            .map(|(i, v)| format!("r{i}={v:#010x}"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    message.push_str(&format!(
        "\nDIAG stack64: {}",
        (0..64)
            .map(|i| format!("{:#010x}", ctx.read_u32(ctx.regs[13].wrapping_add(i * 4))))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    // Temporary A/B diagnostic: bounded windows over the decisive
    // structures - the pointer arguments and returns of the last
    // calls (mutex work areas, TLS slots, table pointers) and the
    // register file. At most 16 windows of 16 words, mapped only.
    {
        let mut candidates: Vec<(String, u32)> = Vec::new();
        let calls = &st.capture.last_calls;
        let end = calls.len().saturating_sub(1);
        for record in calls[end.saturating_sub(10)..end].iter().rev() {
            for (i, &arg) in record.args.iter().enumerate() {
                candidates.push((format!("{} arg{i}", crate::nid::name(record.func_nid)), arg));
            }
            if let Some(ret) = record.ret {
                candidates.push((format!("{} ret", crate::nid::name(record.func_nid)), ret));
            }
        }
        for (i, &v) in ctx.regs.iter().enumerate() {
            candidates.push((format!("r{i}"), v));
        }
        let mut seen: Vec<u32> = Vec::new();
        let mut windows = 0usize;
        for (label, addr) in candidates {
            if windows >= 16 {
                break;
            }
            let addr = addr & !3;
            if addr == 0 || seen.contains(&addr) || !ctx.maps_range(addr, 64) {
                continue;
            }
            seen.push(addr);
            windows += 1;
            message.push_str(&format!(
                "\nDIAG mem {label} @{addr:#010x}: {}",
                (0..16)
                    .map(|i| format!("{:#010x}", ctx.read_u32(addr + i * 4)))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
        message.push_str(&format!(
            "\nDIAG vfp s0..s15: {}",
            ctx.vfp
                .iter()
                .enumerate()
                .map(|(i, v)| format!("s{i}={v:#010x}"))
                .collect::<Vec<_>>()
                .join(" ")
        ));
    }
    // Dispatch records each call before its handler runs, so the ring tail is the
    // abort call itself: drop it, then list the calls that decided the abort with
    // the arguments the guest passed and the value each handler returned. A name
    // alone cannot say whether a call answered what the guest expected.
    let calls = &st.capture.last_calls;
    let end = calls.len().saturating_sub(1);
    let start = end.saturating_sub(80);
    if end > start {
        message.push_str("\nLast calls before the abort:");
        for record in &calls[start..end] {
            let ret = match record.ret {
                Some(ret) => format!("{ret:#010x}"),
                None => "parked".to_string(),
            };
            message.push_str(&format!(
                "\n  seq={} frame={} t{:#x} {} lib={:#010x} nid={:#010x} args={:#010x},{:#010x},{:#010x},{:#010x} lr={:#010x} -> {ret}",
                record.seq, record.frame, record.thid,
                crate::nid::name(record.func_nid),
                record.library_nid,
                record.func_nid,
                record.args[0],
                record.args[1],
                record.args[2],
                record.args[3],
                record.lr,
            ));
        }
    }
    // Whatever the guest printed on its console before aborting: the assert or
    // malloc-corruption text that names the failing check.
    for (label, bytes) in [("stdout", &st.capture.stdout), ("stderr", &st.capture.stderr)] {
        if !bytes.is_empty() {
            let tail = &bytes[bytes.len().saturating_sub(2000)..];
            message.push_str(&format!(
                "
Guest console {label} tail:
{}",
                String::from_utf8_lossy(tail).trim_end()
            ));
        }
    }
    // Chunked DIAG lines for logcat, whose per-entry cap would
    // truncate the single Fatal message; the app log keeps it whole.
    for line in message.lines() {
        let mut rest = line;
        loop {
            let cut = rest.char_indices().nth(3000).map_or(rest.len(), |(i, _)| i);
            tracing::warn!(target: "vitaslop::status", "DIAG| {}", &rest[..cut]);
            if cut >= rest.len() {
                break;
            }
            rest = &rest[cut..];
        }
    }
    // One record for the abort, here: the same message flows on as the fiber error,
    // and the scheduler must not record it a second time as a trap.
    let first = message.lines().next().unwrap_or(&message).to_string();
    st.record_fault(
        crate::fault::FaultKind::GuestAbort,
        st.current_thread() as u32,
        Some(st.cur_frame()),
        format!("{lr:#010x}"),
        first,
    );
    SvcOutcome::Fatal(message)
}

/// SceBool sceKernelIsGameBudget(void): 1 - the modelled process is a
/// retail game on the built-in full-game budget, the same process
/// `sceAppMgrIsGameProgram` answers yes for and the budget info reports
/// with the game app mode.
#[hostcall]
pub(super) fn is_game_budget(_st: &mut VitaState) -> u32 {
    1
}

/// clock_t sceKernelLibcClock(void)
/// CPU time consumed by the process in CLOCKS_PER_SEC (1 MHz on the Vita's newlib) -
/// the virtual monotonic clock is the faithful stand-in. A title polls this every
/// frame for its delta-time, so a constant 0 freezes its animations.
#[hostcall]
pub(super) fn libc_clock(st: &mut VitaState) -> u32 {
    st.guest_mono_us() as u32
}

#[cfg(test)]
mod is_game_budget_tests {
    use super::*;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    /// `sceKernelIsGameBudget`, dispatched by its raw NID: the modelled
    /// process is a retail game on the full-game budget, so the answer is
    /// yes, agreeing with the game-program query and the budget info's
    /// game app mode.
    #[test]
    fn game_budget_is_the_modelled_budget() {
        const IS_GAME_BUDGET: u32 = 0xCE0F_02F0;
        const APP_MGR_IS_GAME_PROGRAM: u32 = 0xFFF8_F7F0;
        const APP_MGR_GET_BUDGET_INFO: u32 = 0x5F00_F261;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg0: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg0;
            regs[13] = 0x3F0;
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
        assert_eq!(run(&mut st, &mut b, IS_GAME_BUDGET, 0), 1);
        assert_eq!(run(&mut st, &mut b, IS_GAME_BUDGET, 0), 1);
        // The same process the game-program query describes.
        assert_eq!(run(&mut st, &mut b, APP_MGR_IS_GAME_PROGRAM, 0), 1);
        // And the budget info reports the game app mode for it.
        assert_eq!(run(&mut st, &mut b, APP_MGR_GET_BUDGET_INFO, 0x100), 0);
        let app_mode = u32::from_le_bytes(b[0x104..0x108].try_into().unwrap());
        assert_eq!(app_mode, 1);
    }
}
