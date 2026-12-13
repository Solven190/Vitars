//! SceLibDbg: the assertion and logging handlers behind the `SCE_DBG_ASSERT` /
//! `SCE_DBG_LOG` macros.
//!
//! These are the title's own diagnostics, and they are worth more here than they are
//! on hardware: a shipped title still calls them on the paths it considers
//! exceptional, so an assertion firing during bring-up names - in the title's own
//! words, with its own file and line - what it thinks went wrong. That message is
//! usually a better lead than anything the emulator can infer.
//!
//! Both are variadic, so they are hand-marshalled over the shared C formatter
//! (`vita::cfmt`) rather than written with `#[hostcall]`.

use crate::host_calls::{GuestCtx, VitaState};
use crate::vita::cfmt;

/// Read a bounded NUL-terminated string from guest memory, or `None` for a null
/// pointer. `component` is documented as optional and callers do pass NULL.
fn opt_cstr(ctx: &GuestCtx, addr: u32) -> Option<String> {
    (addr != 0).then(|| super::iofilemgr::read_cstr(ctx, addr))
}

/// The formatted output SceLibDbg truncates at, per the header's own note.
const MAX_OUTPUT: usize = 511;

/// int sceDbgAssertionHandler(const char *file, int line, int unk,
///                            const char *component, const char *msg, ...)
///
/// Report a failed assertion. It is a LOGGING handler, not a terminator: the
/// `SCE_DBG_ASSERT` macro calls it and only then decides whether to break, so
/// halting the run here would stop titles that assert-and-continue by design.
///
/// Returns `unk` verbatim, which the header documents as this function's return
/// value.
pub(super) fn assertion_handler(ctx: &mut GuestCtx, st: &mut VitaState) {
    let file = opt_cstr(ctx, ctx.arg(0));
    let line = ctx.arg(1);
    let unk = ctx.arg(2);
    let component = opt_cstr(ctx, ctx.arg(3));
    let fmt_addr = ctx.arg(4);
    let mut out = Vec::new();
    // file, line, unk, component, msg are words 0..4; the variadic tail is word 5.
    cfmt::format_into(&mut out, ctx, fmt_addr, 5);
    out.truncate(MAX_OUTPUT);
    let msg = String::from_utf8_lossy(&out).trim_end().to_string();
    tracing::error!(
        target: "vitaslop::err",
        file = file.as_deref().unwrap_or("?"),
        line,
        component = component.as_deref().unwrap_or(""),
        "GUEST ASSERTION FAILED: {msg}"
    );
    // Also into the captured console, so it lands beside the title's own printf
    // output in the order it actually happened.
    st.write_stdout(
        format!("ASSERT {}:{line}: {msg}\n", file.as_deref().unwrap_or("?")).as_bytes(),
    );
    ctx.ret(unk);
}

/// int sceDbgLoggingHandler(const char *file, int line, SceDbgLogLevel logLevel,
///                          const char *component, const char *msg, ...)
///
/// The title's own log line. A line break is appended by the real handler, and the
/// output is truncated at 511 characters; the return is 0, or negative if it had to
/// truncate. Same argument layout as [`assertion_handler`], with the log level where
/// its `unk` sits.
pub(super) fn logging_handler(ctx: &mut GuestCtx, st: &mut VitaState) {
    let file = opt_cstr(ctx, ctx.arg(0));
    let line = ctx.arg(1);
    let level = ctx.arg(2);
    // Below the minimum the title set, the line is not output at all. It was
    // not truncated either, so the return is the success value.
    if st
        .dbg_min_log_level
        .is_some_and(|minimum| (level as i32) < minimum)
    {
        ctx.ret(0);
        return;
    }
    let component = opt_cstr(ctx, ctx.arg(3));
    let fmt_addr = ctx.arg(4);
    let mut out = Vec::new();
    cfmt::format_into(&mut out, ctx, fmt_addr, 5);
    let truncated = out.len() > MAX_OUTPUT;
    out.truncate(MAX_OUTPUT);
    let msg = String::from_utf8_lossy(&out).trim_end().to_string();
    tracing::debug!(
        target: "vitaslop::guest",
        file = file.as_deref().unwrap_or("?"),
        line,
        level,
        component = component.as_deref().unwrap_or(""),
        "{msg}"
    );
    st.write_stdout(format!("{msg}\n").as_bytes());
    ctx.ret(if truncated { -1i32 as u32 } else { 0 });
}

/// void sceDbgSetMinimumLogLevel(SceDbgLogLevel level)
///
/// Set the floor [`logging_handler`] outputs at: TRACE 0 through ERROR 4, and
/// a line below the floor is not output. Stored as given; the handler compares
/// against it, so setting it back to TRACE lets every level through again.
pub(super) fn set_minimum_log_level(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.dbg_min_log_level = Some(ctx.arg(0) as i32);
}

#[cfg(test)]
mod razor_capture_tests {
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn razor_gpu_capture_hooks_dispatch_and_write_nothing() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xEEu8; 0x400];
        b[0x100..0x10B].copy_from_slice(b"capture.gpu");
        let mut run = |b: &mut [u8], nid: u32, filename: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = filename;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
        };
        // Both declared hooks take only a capture filename and return void; with
        // no debugger attached there is nothing to trigger or salvage into.
        run(&mut b, 0x9DAA_7E9C, 0x100);
        run(&mut b, 0xDFBD_CC4C, 0x100);
        run(&mut b, 0x9DAA_7E9C, 0);
        run(&mut b, 0xDFBD_CC4C, 0);
        assert_eq!(&b[0x100..0x10B], b"capture.gpu");
        assert!(b[..0x100].iter().all(|&x| x == 0xEE));
        assert!(b[0x10B..].iter().all(|&x| x == 0xEE));
    }
}

#[cfg(test)]
mod libdbg_setter_tests {
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn libdbg_setters_dispatch_and_minimum_level_filters_logging() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        for (at, msg) in [
            (0x100usize, &b"before\0"[..]),
            (0x120, &b"below\0"[..]),
            (0x140, &b"above\0"[..]),
            (0x160, &b"warn\0"[..]),
            (0x180, &b"trace\0"[..]),
        ] {
            b[at..at + msg.len()].copy_from_slice(msg);
        }
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 5]| -> u32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args[..4]);
            regs[13] = 0x3F0;
            // The fifth argument word sits on the guest stack.
            b[0x3F0..0x3F4].copy_from_slice(&args[4].to_le_bytes());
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
        // Levels: TRACE 0, DEBUG 1, INFO 2, WARNING 3, ERROR 4. The logging
        // handler's arguments are file, line, level, component, message.
        let log = |level: u32, msg: u32| [0, 1, level, 0, msg];
        assert_eq!(run(&mut st, &mut b, 0x6605_AB19, log(2, 0x100)), 0);
        assert_eq!(st.capture.stdout, b"before\n");
        // Raise the minimum to WARNING: an INFO line is not output, an ERROR
        // line is, and the filtered call still returns success.
        run(&mut st, &mut b, 0x9416_22FA, [3, 0, 0, 0, 0]);
        assert_eq!(run(&mut st, &mut b, 0x6605_AB19, log(2, 0x120)), 0);
        assert_eq!(st.capture.stdout, b"before\n");
        assert_eq!(run(&mut st, &mut b, 0x6605_AB19, log(4, 0x140)), 0);
        assert_eq!(st.capture.stdout, b"before\nabove\n");
        // Both break setters are void; enabling them must not stop a warning
        // or error line from dispatching and continuing here.
        run(&mut st, &mut b, 0xED4A_00BA, [1, 0, 0, 0, 0]);
        run(&mut st, &mut b, 0x3DEA_ECD3, [1, 0, 0, 0, 0]);
        assert_eq!(run(&mut st, &mut b, 0x6605_AB19, log(3, 0x160)), 0);
        assert_eq!(st.capture.stdout, b"before\nabove\nwarn\n");
        // Lowering the minimum back to TRACE lets the lowest level through.
        run(&mut st, &mut b, 0x9416_22FA, [0, 0, 0, 0, 0]);
        assert_eq!(run(&mut st, &mut b, 0x6605_AB19, log(0, 0x180)), 0);
        assert_eq!(st.capture.stdout, b"before\nabove\nwarn\ntrace\n");
    }
}
