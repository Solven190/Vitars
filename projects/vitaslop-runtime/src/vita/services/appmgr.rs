//! SceAppMgr: app state, budget, load-exec, plus the Fios2 overlay
//! scheduler query and LiveArea status that answer AppMgr questions.

use super::*;

/// int sceAppMgrGetBudgetInfo(SceAppMgrBudgetInfo *info)
/// The memory budget of the running application. The figures are the device's for a
/// game: 256 MB of USER_RW with most of it free, no extra memory, 32 MB of physically
/// contiguous memory and 112 MB of CDRAM. A homebrew uses them to size its heaps.
#[hostcall]
pub(in crate::vita) fn app_mgr_get_budget_info(ctx: &mut GuestCtx, st: &mut VitaState, info: Ptr) -> i32 {
    let a = info.addr();
    if a == 0 {
        -1
    } else {
        let mut w = [0u32; 0x88 / 4];
        w[0] = 0x88; // size
        w[1] = 1; // app_mode: a game
        w[3] = 0x1000_0000; // total_user_rw_mem
        w[4] = 0x0C00_0000; // free_user_rw
        // The SAME figures `sceKernelAllocMemBlock` enforces, and the free ones are what
        // is actually left - a budget report that disagrees with what the allocator does
        // is how a title sizes a pool it will never be given.
        w[11] = crate::vita::sysmem::PHYCONT_BUDGET_BYTES; // total_phycont_mem
        w[12] = crate::vita::sysmem::PHYCONT_BUDGET_BYTES - st.phycont_used(); // free_phycont_mem
        w[23] = crate::vita::sysmem::CDRAM_BUDGET_BYTES; // total_cdram_mem
        w[24] = crate::vita::sysmem::CDRAM_BUDGET_BYTES - st.cdram_used(); // free_cdram_mem
        for (i, v) in w.iter().enumerate() {
            ctx.write_u32(a + 4 * i as u32, *v);
        }
        0
    }
}

/// Size of SceAppMgrAppState (vitasdk asserts 0x80): {u32 systemEventNum, u32
/// appEventNum, SceBool isSystemUiOverlaid, u8 reserved[116]}.
const APP_MGR_APP_STATE_SIZE: usize = 0x80;

/// int _sceAppMgrGetAppState(SceAppMgrAppState *appState, SceSize len, uint32_t version)
/// Poll the app-lifecycle state. The title's main thread calls this every frame to learn
/// whether any system event (a notification, a resume, a system-UI overlay) is pending
/// before it drains them. Off-console the app runs foregrounded with no system shell
/// around it, so the honest state is zero pending system/app events and no overlay - the
/// title then skips its receive-event path (there is nothing to receive) rather than
/// reading stack garbage that could invent a phantom event count and loop draining events
/// that never arrive. Only `len` bytes are written (the caller-declared buffer size),
/// capped at the real struct size.
#[hostcall]
pub(in crate::vita) fn app_mgr_get_app_state(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    state: Ptr,
    len: u32,
    _version: u32,
) -> i32 {
    if !state.is_null() {
        let n = (len as usize).min(APP_MGR_APP_STATE_SIZE);
        ctx.write_bytes(state.addr(), &vec![0u8; n]);
    }
    0
}

/// int sceFiosOverlayGetRecommendedScheduler02(int avail, const char *path)
///
/// The scheduler index is the return value; there is no out-parameter. Writing
/// through the caller's third register would corrupt whatever it happens to hold.
#[hostcall]
pub(in crate::vita) fn fios_overlay_get_recommended_scheduler(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    avail: i32,
    path: Ptr,
) -> i32 {
    let path = if path.is_null() {
        String::new()
    } else {
        ctx.read_cstr(path.addr(), 0x400)
    };
    super::super::fios2::recommended_scheduler(avail, &path)
}

/// int sceAppMgrIsGameProgram(void)
/// Whether the running program is a GAME rather than a system application. We boot a
/// retail game dump, so this is a fact about the emulator and the answer is yes. Titles
/// gate game-only behaviour on it (savedata paths, trophy setup, the pause menu), so
/// answering 0 would quietly put a game into system-app mode.
#[hostcall]
pub(in crate::vita) fn app_mgr_is_game_program(_st: &mut VitaState) -> i32 {
    1
}

/// int sceLiveAreaGetStatus(...): query the app's LiveArea (its home-screen tile)
/// state. LiveArea lives on the system home screen, which does not exist off-console,
/// so the query simply succeeds and the title proceeds to its (no-op offline) LiveArea
/// update. The out-param layout (`SceLiveAreaStatus`) is undocumented in the permissive
/// headers; the caller passed a heap pointer in r0 but the observed boot advances with
/// it left untouched (the title reads the return code, not the struct), so we return 0
/// rather than fabricate a status word of unknown meaning. Revisit if a title is found
/// to branch on the struct contents.
#[hostcall]
pub(in crate::vita) fn live_area_get_status(_st: &mut VitaState) -> i32 {
    0
}

/// int sceAppMgrReceiveSystemEvent(SceAppMgrSystemEvent *event)
///
/// The system-event queue: the app being suspended, resumed, or asked to quit. The
/// emulator never suspends the title, so the queue is empty - and the struct is zeroed
/// for the same reason `sceAppUtilReceiveAppEvent` zeroes its own.
#[hostcall]
pub(in crate::vita) fn appmgr_receive_system_event(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    event: Ptr,
) -> i32 {
    if !event.is_null() {
        // `SceAppMgrSystemEvent` is `{ int systemEvent; uint8_t reserved[60]; }`.
        ctx.write_bytes(event.addr(), &[0u8; 64]);
    }
    0
}

/// `SCE_APPMGR_ERROR_PARAM`: invalid parameter.
const SCE_APPMGR_ERROR_PARAM: i32 = 0x8080_2002u32 as i32;

/// int _sceAppMgrSetNetworkDisconnectionWarningDialogState(SceBool enable,
///     const SceAppMgrNetworkDisconnectionWarningDialogStateOptParam *opt_param)
///
/// The underscore spelling of the network-disconnection warning switch. The
/// published declaration requires `opt_param` to be null, so a non-null one
/// is refused; with null, this is the sce form's accepted no-op: a
/// permission handed to the system's own UI, with no getter and nothing the
/// title can read back, and no network here to disconnect.
#[hostcall]
pub(in crate::vita) fn appmgr_set_network_dialog_state_underscore(
    _st: &mut VitaState,
    _enable: i32,
    opt_param: Ptr,
) -> i32 {
    if opt_param.is_null() {
        0
    } else {
        SCE_APPMGR_ERROR_PARAM
    }
}

/// int sceAppMgrLoadExec(const char *appPath, char *const argv[],
///     const SceAppMgrExecOptParam *optParam)
///
/// Replace the running process with another application. There is no second
/// application here, and there is no honest way to continue: the title has decided it
/// is done, and everything after this call in its own code is unreachable. So the run
/// ENDS, named, rather than returning a success the guest then runs on past its own
/// point of no return - or a failure it never expects and does not handle.
pub(in crate::vita) fn appmgr_load_exec(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let path_ptr = ctx.arg(0);
    let path = if path_ptr == 0 {
        String::new()
    } else {
        ctx.read_cstr(path_ptr, 256)
    };
    // >>> AN EXECUTABLE OF THIS SAME APP IS A PROCESS REPLACEMENT THIS ENGINE CAN PERFORM.
    // The run halts with the request recorded; the host that owns the process mounts the app
    // again with that executable as its main one (a launcher eboot whose only job is this call
    // - a 2011 adventure title's - boots its real executable that way). Anything outside
    // `app0:` is another application, which there is none of here.
    if path.starts_with("app0:") {
        st.exec_request = Some(path);
        return SvcOutcome::Halt;
    }
    SvcOutcome::Fatal(format!(
        "sceAppMgrLoadExec(\"{path}\"): the title asked to launch another application and \
         end itself; there is no second application to launch here"
    ))
}

/// int _sceAppMgrLoadExec(const char *app_path, char *const argv[],
///     const SceAppMgrLoadExecOptParam *opt_param, const SceAppMgrLoadExecOpt *opt)
///
/// The underscore spelling of the process replacement above. The published
/// declaration requires `opt_param` to be null and `opt` to be non-null,
/// with `opt`'s contents ignored, so a call breaking either rule is refused
/// with the invalid-parameter error and nothing is recorded or written;
/// a valid call is the sce form exactly, ending the run the same way.
pub(in crate::vita) fn appmgr_load_exec_underscore(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    if ctx.arg(2) != 0 || ctx.arg(3) == 0 {
        ctx.ret(SCE_APPMGR_ERROR_PARAM as u32);
        return SvcOutcome::Continue;
    }
    appmgr_load_exec(ctx, st)
}

#[cfg(test)]
mod network_dialog_tests {
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn underscore_network_dialog_state_requires_null_opt_param() {
        // `_sceAppMgrSetNetworkDisconnectionWarningDialogState(enable,
        // opt_param)` requires opt_param NULL; with it, the call is the
        // sce form's accepted no-op, and a non-null opt_param is refused
        // without writing through it.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut b = vec![0u8; 0x400];
        b[0x100..0x104].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = crate::vita::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, 0xD4B0_CDB4, [1, 0]), 0);
        assert_eq!(run(&mut st, &mut b, 0xD4B0_CDB4, [0, 0]), 0);
        assert_eq!(run(&mut st, &mut b, 0xE352_B29C, [1, 0]), 0);
        assert_eq!(
            run(&mut st, &mut b, 0xD4B0_CDB4, [1, 0x100]),
            0x8080_2002u32 as i32
        );
        assert_eq!(
            u32::from_le_bytes(b[0x100..0x104].try_into().unwrap()),
            0xDEAD_BEEF,
            "opt_param untouched"
        );
    }
}

#[cfg(test)]
mod load_exec_tests {
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn underscore_load_exec_requires_null_opt_param_and_opt() {
        // `_sceAppMgrLoadExec(app_path, argv, opt_param, opt)` requires
        // opt_param NULL and opt non-NULL (contents ignored); a valid call
        // is the sce form's process replacement, an invalid one is refused
        // without recording an exec request or writing through opt.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut b = vec![0u8; 0x400];
        let path = b"app0:eboot.bin\0";
        b[0x80..0x80 + path.len()].copy_from_slice(path);
        b[0x100..0x108].copy_from_slice(&0xDEAD_BEEF_CAFE_F00Du64.to_le_bytes());
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = crate::vita::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0] as i32)
        };
        // Non-null opt_param: refused, no exec request.
        let (out, code) = run(&mut st, &mut b, 0xDC2F_23E0, [0x80, 0, 0x100, 0x100]);
        assert!(
            matches!(out, SvcOutcome::Continue),
            "0xdc2f23e0 must dispatch, not stop the run"
        );
        assert_eq!(code, 0x8080_2002u32 as i32);
        assert!(st.exec_request.is_none());
        // Null opt: refused the same way.
        let (out, code) = run(&mut st, &mut b, 0xDC2F_23E0, [0x80, 0, 0, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(code, 0x8080_2002u32 as i32);
        assert!(st.exec_request.is_none());
        // Valid: halts with the exec request, exactly like the sce form.
        let (out, _) = run(&mut st, &mut b, 0xDC2F_23E0, [0x80, 0, 0, 0x100]);
        assert!(matches!(out, SvcOutcome::Halt));
        assert_eq!(st.exec_request.as_deref(), Some("app0:eboot.bin"));
        st.exec_request = None;
        let (out, _) = run(&mut st, &mut b, 0xE677_4ABC, [0x80, 0, 0, 0]);
        assert!(matches!(out, SvcOutcome::Halt));
        assert_eq!(st.exec_request.as_deref(), Some("app0:eboot.bin"));
        assert_eq!(
            u64::from_le_bytes(b[0x100..0x108].try_into().unwrap()),
            0xDEAD_BEEF_CAFE_F00D,
            "opt untouched"
        );
    }
}
