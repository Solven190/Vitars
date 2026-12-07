//! System and online services touched during boot: SceSysmodule, SceNet /
//! SceNetCtl, SceHttp, SceSsl, SceNpManager / SceNpBasic, SceRtc, the SceFios2
//! overlay list, and the libult object manager.
//!
//! None of these have a backing service off-console, and the engine is offline by
//! design. The faithful model is "initialized but offline": every init succeeds so
//! the title proceeds past its startup checks, connection state reads as
//! disconnected, and callback registration succeeds but the callback never fires
//! (there is no network event to deliver). This keeps a title on its offline path -
//! menus and gameplay - without waiting on a connection that will never come.

use crate::SvcOutcome;
use crate::host::{GuestCall, GuestCtx, Ptr, VitaState};
use crate::hostcall;

/// SceNetCtl connection state: disconnected (no link).
const SCE_NETCTL_STATE_DISCONNECTED: u32 = 0;
/// SceSysmodule "module is loaded" status.
const SCE_SYSMODULE_LOADED: i32 = 0;
/// The NP manager's "not signed up" error: what its identity calls answer on a console with
/// no account (the manager's block is 0x80550501..0x8055050B). The libraries with no sign-in
/// code of their own (auth, message, activity) answer with it too: what they lack is the
/// account the manager would hand them.
pub(super) const NP_MANAGER_ERROR_SIGNOUT: i32 = 0x8055_050Au32 as i32;
/// `SCE_NP_MATCHING2_ERROR_NOT_NP_SIGN_IN`: matching2's own "no account / not signed in".
pub(super) const NP_MATCHING2_ERROR_NOT_NP_SIGN_IN: i32 = 0x8055_0C34u32 as i32;

/// SceAppUtil system-parameter IDs (from the MIT `psp2/system_param.h`).
const SCE_SYSTEM_PARAM_ID_LANG: u32 = 1;
const SCE_SYSTEM_PARAM_ID_ENTER_BUTTON: u32 = 2;
/// The username system-parameter id (the sole string parameter).
const SCE_SYSTEM_PARAM_ID_USERNAME: u32 = 3;
/// Language: English (US) - a neutral Western default. The title id is a North
/// American release; the old blanket-0 reported `LANG = Japanese` (enum value 0).
const SCE_SYSTEM_PARAM_LANG_ENGLISH_US: u32 = 1;
/// Enter-button assignment: Cross. The Western "enter" is Cross (enum: Circle = 0,
/// Cross = 1); blanket-0 reported Circle, the Japanese assignment, which can swap a
/// title's confirm/cancel in any button-navigable menu.
const SCE_SYSTEM_PARAM_ENTER_BUTTON_CROSS: u32 = 1;

/// int sceAppUtilSystemParamGetInt(SceAppUtilSystemParamId id, SceInt32 *value)
/// Report a faithful default for each queried system parameter, written through
/// `value`. Language and the enter-button assignment are the two that actually
/// affect behaviour (locale selection, confirm/cancel mapping); everything else gets
/// a safe, in-range 0 rather than an uninitialized read. NOTE: this is a faithfulness
/// fix, not a fix for a touch-driven front-end (that is `sceTouchRead`'s job); on such
/// a title no button, Cross or Circle, drives a game-drawn touch dialog.
#[hostcall]
pub(super) fn apputil_system_param_get_int(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    id: u32,
    value: Ptr,
) -> i32 {
    if !value.is_null() {
        let v = match id {
            SCE_SYSTEM_PARAM_ID_LANG => SCE_SYSTEM_PARAM_LANG_ENGLISH_US,
            SCE_SYSTEM_PARAM_ID_ENTER_BUTTON => SCE_SYSTEM_PARAM_ENTER_BUTTON_CROSS,
            _ => 0,
        };
        ctx.write_u32(value.addr(), v);
    }
    0
}

/// A neutral account username, reported by `sceAppUtilSystemParamGetString`. Off
/// console there is no signed-in account; a short ASCII name keeps any title that
/// stamps the player's name into a save or HUD on its normal path (an empty string
/// can trip a "no name set" branch on some titles).
const DEFAULT_USERNAME: &[u8] = b"Player";

/// int sceAppUtilSystemParamGetString(SceUInt32 id, SceChar8 *buf, SceSize bufSize)
/// Write a NUL-terminated system-parameter string into the caller's buffer. The only
/// string parameter is the username; anything else yields an empty string. Truncates
/// to `bufSize` (always leaving room for the terminator), like the real call.
#[hostcall]
pub(super) fn apputil_system_param_get_string(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    id: u32,
    buf: Ptr,
    buf_size: u32,
) -> i32 {
    if !buf.is_null() && buf_size != 0 {
        let src: &[u8] = match id {
            SCE_SYSTEM_PARAM_ID_USERNAME => DEFAULT_USERNAME,
            _ => b"",
        };
        // Reserve one byte for the NUL terminator.
        let max = (buf_size as usize).saturating_sub(1).min(src.len());
        let mut out = src[..max].to_vec();
        out.push(0);
        ctx.write_bytes(buf.addr(), &out);
    }
    0
}

/// int sceSysmoduleIsLoaded(SceSysmoduleModuleId id)
/// Report every queried module as already loaded, so the title does not block on a
/// load we cannot perform (the modules it needs are linked in already).
#[hostcall]
pub(super) fn sysmodule_is_loaded(_st: &mut VitaState, _id: u32) -> i32 {
    SCE_SYSMODULE_LOADED
}

/// int sceNetCtlInetGetState(int *state)
/// Always disconnected: there is no network link.
#[hostcall]
pub(super) fn netctl_inet_get_state(ctx: &mut GuestCtx, _st: &mut VitaState, state: Ptr) -> i32 {
    if !state.is_null() {
        ctx.write_u32(state.addr(), SCE_NETCTL_STATE_DISCONNECTED);
    }
    0
}

/// `SCE_NET_CTL_ERROR_NOT_CONNECTED` - no network link to describe (psdevwiki error codes).
const SCE_NET_CTL_ERROR_NOT_CONNECTED: i32 = 0x8041_2108u32 as i32;

/// int sceNetCtlInetGetInfo(SceNetCtlInfoType code, SceNetCtlInfo *info)
/// Every query is about a connection that does not exist - [`netctl_inet_get_state`]
/// reports DISCONNECTED - so this reports NOT_CONNECTED, which is what a console with its
/// interface down answers.
///
/// The output union is deliberately left UNTOUCHED. Writing a zeroed IP address or an
/// empty SSID alongside an error is a lie a caller that ignores the return code cannot
/// detect, and "0.0.0.0" reads as a real answer; leaving the buffer alone means such a
/// caller sees whatever it initialized. The requested `code` is logged so a title that
/// needs a specific field answered shows up as a diagnostic rather than as a mystery.
#[hostcall]
pub(super) fn netctl_inet_get_info(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    code: u32,
    _info: Ptr,
) -> i32 {
    tracing::debug!(
        target: "vitaslop::err",
        code,
        "sceNetCtlInetGetInfo: no network link, reporting NOT_CONNECTED"
    );
    SCE_NET_CTL_ERROR_NOT_CONNECTED
}

/// int sceNetCtlAdhocGetInAddr(SceNetInAddr *inaddr)
/// The ad-hoc interface's IP address. There is no ad-hoc link off-console, so this reports
/// NOT_CONNECTED and leaves the output untouched, for the same reason
/// [`netctl_inet_get_info`] does: writing 0.0.0.0 beside an error is a lie a caller that
/// ignores the return code cannot detect.
#[hostcall]
pub(super) fn netctl_adhoc_get_in_addr(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _inaddr: Ptr,
) -> i32 {
    SCE_NET_CTL_ERROR_NOT_CONNECTED
}

/// int sceNetCtlAdhocGetState(int *state)
/// The ad-hoc link state, reported DISCONNECTED for the same reason
/// [`netctl_inet_get_state`] is: there is no radio here.
#[hostcall]
pub(super) fn netctl_adhoc_get_state(ctx: &mut GuestCtx, _st: &mut VitaState, state: Ptr) -> i32 {
    if !state.is_null() {
        ctx.write_u32(state.addr(), SCE_NETCTL_STATE_DISCONNECTED);
    }
    0
}

/// int sceNetCtlAdhocGetPeerList(unsigned int *buflen, void *buf)
///
/// The devices sharing this ad-hoc network. There is no radio here, so the list is EMPTY -
/// which is a real console state (a title that is first to a lobby sees exactly this), not
/// a failure, so it succeeds.
///
/// The API is the usual two-call shape: `buf == NULL` asks for the size needed, a non-null
/// `buf` fills it. Both answers are the same here - zero peers - so `*buflen` is set to 0
/// either way and `buf` is never written. Reporting a non-zero length and leaving the
/// buffer untouched would hand the caller stack garbage to iterate as peers.
#[hostcall]
pub(super) fn netctl_adhoc_get_peer_list(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    buflen: Ptr,
    _buf: Ptr,
) -> i32 {
    if !buflen.is_null() {
        ctx.write_u32(buflen.addr(), 0);
    }
    0
}

/// int sceNetCtlAdhocDisconnect(void)
/// Leave the ad-hoc network. Reported as success rather than an error, because success is
/// what the caller is asking for: its postcondition - not connected - already holds. This
/// is a teardown path, and a title that gets an error tearing down a link it never had
/// tends to treat it as a failure to clean up rather than as "there was nothing to do".
#[hostcall]
pub(super) fn netctl_adhoc_disconnect(_ctx: &mut GuestCtx, _st: &mut VitaState) -> i32 {
    0
}

/// int sceNetCtlInetRegisterCallback(SceNetCtlCallback func, void *arg, int *cid)
/// Records the callback so [`net_check_callback`] can deliver the one-time offline
/// state, and hands back a callback id.
#[hostcall]
pub(super) fn netctl_register_callback(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    func: Ptr,
    arg: Ptr,
    cid: Ptr,
) -> i32 {
    st.set_net_inet_callback(func.addr(), arg.addr());
    tracing::debug!(target: "vitaslop::cb", func = format_args!("{:#x}", func.addr()), arg = format_args!("{:#x}", arg.addr()), "netCtlRegisterCallback");
    if !cid.is_null() {
        ctx.write_u32(cid.addr(), 0);
    }
    0
}

/// SceNetCtlState the callback reports: no link off-console.
const SCE_NETCTL_STATE_DISCONNECTED_EVT: u32 = 0;

/// int sceNetCtlCheckCallback(void)
/// The per-frame pump. Delivers the registered inet callback once with the
/// disconnected state, so a title waiting for its network-state notification
/// before leaving its boot screen proceeds. The callback runs on its own fiber
/// under the preemptive scheduler (see [`VitaState::pump_net_callback`]).
#[hostcall]
pub(super) fn net_check_callback(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    st.pump_net_callback(SCE_NETCTL_STATE_DISCONNECTED_EVT);
    0
}

/// int sceNpRegisterServiceStateCallback(SceNpServiceStateCallback cb, void *userdata)
/// Records the callback so [`np_check_callback`] can deliver the one-time offline
/// (signed-out) service state a title's boot state machine waits for.
#[hostcall]
pub(super) fn np_register_service_state_callback(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    cb: Ptr,
    userdata: Ptr,
) -> i32 {
    st.set_np_service_callback(cb.addr(), userdata.addr());
    tracing::debug!(target: "vitaslop::cb", cb = format_args!("{:#x}", cb.addr()), userdata = format_args!("{:#x}", userdata.addr()), "npRegisterServiceStateCallback");
    0
}

/// SceNpServiceState: the account/service sign-in state. Off-console there is no
/// PSN account, so the faithful state is signed-out - a title then takes its
/// offline path (local play) instead of waiting on an online session. The enum
/// (0=UNKNOWN, 1=SIGNED_OUT, 2=SIGNED_IN, 3=ONLINE) is passed as the callback's
/// first argument; verified against the game's own handler, which does
/// `switch(state)` on it.
const SCE_NP_SERVICE_STATE_SIGNED_OUT: u32 = 1;

/// int sceNpCheckCallback(void)
/// The per-frame pump for the NP service-state callback. Delivers the callback
/// once with the signed-out state, so a title gating its boot on the PSN sign-in
/// notification proceeds to its offline menu. The callback receives the state enum
/// in its first argument and the registered userdata as its `this` (see the ABI
/// note on [`VitaState::pump_np_callback`]).
pub(super) fn np_check_callback(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.pump_np_callback(SCE_NP_SERVICE_STATE_SIGNED_OUT);
    ctx.ret(0);
}

/// int sceNpBasicGetFriendListEntryCount(SceUInt32 *count)
/// The number of PSN friends in the local NpBasic cache. Off-console there is no PSN
/// session and no friend list, so the faithful count is zero: a title enumerating
/// friends then retrieves none rather than reading stack garbage as a bogus count and
/// walking a friend array that was never filled. The kernel writes the count out-param;
/// an unwritten one would leave the title's loop bound undefined.
#[hostcall]
pub(super) fn np_basic_get_friend_list_entry_count(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    count: Ptr,
) -> i32 {
    if !count.is_null() {
        ctx.write_u32(count.addr(), 0);
    }
    0
}

// --- SceCommonDialog families -------------------------------------------------
//
// System-drawn dialogs (trophy setup, message boxes, the network check, savedata
// UI, ...). Off-console there is no system UI to draw, so the offline model is a
// dialog that completes ON ITS OWN: `Init` opens it, `GetStatus` reports RUNNING
// for [`dialog_running_us`] of guest time and FINISHED after that, and `Term`
// closes it. A title that opens one at boot (e.g. the trophy-setup dialog) and
// busy-waits on its status proceeds instead of spinning forever on a dialog no one
// can dismiss. `GetStatus` on a family that was never opened reports NONE, so a
// state machine polling before `Init` is not tricked into seeing a phantom close.

/// SceCommonDialogStatus: no dialog open / on screen / completed.
const DIALOG_STATUS_NONE: i32 = 0;
const DIALOG_STATUS_RUNNING: i32 = 1;
const DIALOG_STATUS_FINISHED: i32 = 2;

/// How many display flips an opened dialog reports RUNNING for before FINISHED
/// (`VITASLOP_DIALOG_RUNNING_FRAMES`, default 2; `0` is the old instant completion).
///
/// # Why a dialog that finishes INSTANTLY is not faithful
/// A console dialog is on screen for at least the frames it takes a person to press a
/// button, and titles are written against that. MEASURED on a fighting title's boot:
/// its scene opens the autosave notice and, on the NEXT frame, waits to see
/// its dialog manager BUSY before advancing to the state that waits for the result. With
/// instant completion the manager opened, saw FINISHED, closed and went idle inside the
/// frame that opened it, so the scene never saw it busy and waited on a black screen
/// forever.
///
/// # Why TWO FLIPS and not a stretch of time
/// Two flips = the rest of the frame that opened it plus the whole next one, which is the
/// least any frame-granular observer needs. It was 100 ms of guest time first, and that
/// MEASURABLY broke recorded input scripts (`reg24b`, then the one-knob arm `att24`): six frames
/// of delay at a boot dialog moved every later frame-pinned press, and a golf title's
/// front end walked into the wrong menu. A person would take far longer than either, so
/// neither is "the console's" length; the shortest one that is observable is the one that
/// disturbs least.
fn dialog_running_flips() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::knobs::var("VITASLOP_DIALOG_RUNNING_FRAMES")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(2)
    })
}

/// One bit per dialog family in [`VitaState::open_dialogs`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DialogFamily {
    Msg = 0,
    NetCheck = 1,
    SaveData = 2,
    NpMessage = 3,
    NpTrophySetup = 4,
    StoreCheckout = 5,
    NpSnsFacebook = 6,
    Ime = 7,
    /// The NP profile card - "show me this player" - which needs an account and a
    /// network. Both are absent, so it opens and closes without showing anything.
    NpProfile = 8,
    /// The photo picker. It browses the console's own photo library, which does not
    /// exist here, so it likewise completes with nothing chosen.
    PhotoImport = 9,
    /// The PSN friend picker - "choose someone to invite". It lists the account's friends,
    /// and there is no account and no friend list ([`np_basic_get_friend_list_entry_count`]
    /// reports zero for the same reason), so it opens and closes with nobody chosen. Same
    /// shape as [`DialogFamily::NpProfile`], which needs the same two absent things.
    NpFriendList = 10,
    /// The camera picker - "take a picture for your player". There is no camera here, so
    /// it opens and closes with nothing captured, the same shape as the photo picker.
    CameraImport = 11,
    /// An UNNAMED SceCommonDialog family - five exports no NID database or wiki names
    /// (`SceCommonDialog_33626E2C` and siblings, see `nid::services`). Its shape is read off
    /// the one title that calls it: an `Init(param)` whose 0x80-byte param opens with the
    /// common-dialog header and carries an NP communication id and a stored "accepted
    /// version" word, a `GetStatus()` polled for FINISHED, a `GetResult(result)` whose word
    /// at +4 the title reads as accepted / not accepted and whose word at +8 it saves as the
    /// newly accepted version, then `Term()`. It sits in the title's PSN sign-in chain
    /// beside its terms-of-service flags: a TERMS-ACCEPTANCE dialog. Its text lives on the
    /// server, there is no account and no network, and nobody is here to accept anything -
    /// so it opens, completes, and reports NOTHING ACCEPTED (see
    /// [`unnamed_terms_dialog_get_result`]), the answer a person declining gives.
    UnnamedTerms = 12,
    /// The Twitter share dialog - "post this to Twitter". It needs an account, a network
    /// and a person to confirm the post, none of which are here, so it opens and closes
    /// with nothing posted, the same shape as the Facebook dialog beside it. Its result
    /// struct is unpublished (no header declares it), so `GetResult` leaves the caller's
    /// struct as prepared - see [`dialog_ok`].
    TwDialog = 13,
    /// The game-custom-data dialog - "send this custom data to another player". It
    /// needs an account and a network, and there is no other player here, so it opens
    /// and closes with nothing posted, the same shape as the invitation dialog beside
    /// it. Its result struct is unpublished (no header declares it), so `GetResult`
    /// leaves the caller's struct as prepared - see [`dialog_ok`].
    GameCustomData = 14,
    /// The invitation dialog - "invite this player to your session". It lists the
    /// account's friends to invite, and there is no account and no friend list, so it
    /// opens and closes with nobody invited, the same shape as the friend picker.
    /// Its result struct is unpublished (no header declares it), so `GetResult`
    /// leaves the caller's struct as prepared - see [`dialog_ok`].
    Invitation = 15,
}

/// `int SceCommonDialog_D1858A78(result *)` - the [`DialogFamily::UnnamedTerms`] result read.
///
/// Writes the three words the calling title is seen to read - a leading word it never reads,
/// the outcome at +4 and the accepted version at +8 - all zero: "not accepted, no version",
/// which the title answers the way it answers a declined dialog (it keeps no new version and
/// stays off its online path). Nothing past +0xC is written; the title's buffer is no larger
/// than 0x2C, and no other field of it is established.
pub(super) fn unnamed_terms_dialog_get_result(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let result = ctx.arg(0);
    if result != 0 {
        ctx.write_bytes(result, &[0u8; 0xC]);
    }
    ctx.ret(0);
}

/// `SceImeDialogButton`: which button dismissed the text-entry dialog.
const SCE_IME_DIALOG_BUTTON_CLOSE: u32 = 1;
/// `SceImeDialogResult` field offsets: `{ +0x00 result, +0x04 button }`.
const IME_DIALOG_RESULT_RESULT: u32 = 0;
const IME_DIALOG_RESULT_BUTTON: u32 = 4;

/// SceInt32 sceImeDialogGetResult(SceImeDialogResult *result)
///
/// The IME is the on-screen keyboard: it exists to collect text a PERSON types. There
/// is no person here, and inventing text would be worse than admitting that - a title
/// that reads back a name it never received would carry it into a save or a profile.
///
/// So the dialog reports CLOSE (dismissed without entering anything), which is exactly
/// what a user pressing the close button produces and a path every title handles: it
/// keeps whatever value it already had. The `inputTextBuffer` the title supplied at
/// `Init` is deliberately left as the title prepared it, which is what a CLOSE means.
pub(super) fn ime_dialog_get_result(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let result = ctx.arg(0);
    if result != 0 {
        ctx.write_u32(result + IME_DIALOG_RESULT_RESULT, 0);
        ctx.write_u32(
            result + IME_DIALOG_RESULT_BUTTON,
            SCE_IME_DIALOG_BUTTON_CLOSE,
        );
    }
    ctx.ret(0);
}

/// `*DialogInit`: mark the family open; the dialog will report finished on the
/// next status poll. Every family's init succeeds offline.
pub(super) fn dialog_init(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    st.open_dialogs |= 1 << family as u32;
    st.dialog_opened_flip[family as usize] = st.flip_count();
    if family == DialogFamily::Msg {
        report_msg_dialog(ctx);
    }
    ctx.ret(0);
}

/// Say what a message dialog asked, since this engine answers it instantly with YES/OK and
/// that answer can decide which way a title's boot goes. `SceMsgDialogParam` (vitasdk,
/// 0x88 bytes): mode at +0x50, then the user / system / error-code parameter pointers.
fn report_msg_dialog(ctx: &mut GuestCtx) {
    let param = ctx.arg(0);
    if param == 0 {
        return;
    }
    let mode = ctx.read_u32(param + 0x50);
    let (user, sys, err) = (
        ctx.read_u32(param + 0x54),
        ctx.read_u32(param + 0x58),
        ctx.read_u32(param + 0x5c),
    );
    let what = match mode {
        1 if user != 0 => {
            let (buttons, msg) = (ctx.read_u32(user), ctx.read_u32(user + 4));
            let text = if msg != 0 {
                ctx.read_cstr(msg, 200)
            } else {
                String::new()
            };
            format!("USER message {text:?} (button type {buttons})")
        }
        2 if sys != 0 => format!(
            "SYSTEM message type {} value {}",
            ctx.read_u32(sys),
            ctx.read_u32(sys + 4)
        ),
        3 if err != 0 => format!("ERROR CODE {:#010x}", ctx.read_u32(err)),
        _ => format!("mode {mode}"),
    };
    tracing::info!(target: "vitaslop::status", "sceMsgDialogInit: {what} - answered at once with YES/OK");
}

/// `*DialogGetStatus`: NONE before `Init`, RUNNING for [`dialog_running_flips`] display
/// flips after it, FINISHED from then on. The return value IS the status (these calls
/// return `SceCommonDialogStatus`, not an errno).
pub(super) fn dialog_get_status(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    // The run-to-completion host keeps the instant completion: a title there that polls
    // the status in a loop inside one frame would never reach the flip that ends RUNNING.
    let status = if st.open_dialogs & (1 << family as u32) == 0 {
        DIALOG_STATUS_NONE
    } else if st.is_preemptive()
        && st
            .flip_count()
            .saturating_sub(st.dialog_opened_flip[family as usize])
            < dialog_running_flips()
    {
        DIALOG_STATUS_RUNNING
    } else {
        DIALOG_STATUS_FINISHED
    };
    ctx.ret(status as u32);
}

/// SceBool sceCommonDialogIsRunning(void): whether any dialog family would report RUNNING to
/// its own `GetStatus` now - see [`dialog_get_status`], whose rule this reads.
pub(super) fn common_dialog_is_running(ctx: &mut GuestCtx, st: &mut VitaState) {
    let running = st.is_preemptive()
        && (0..st.dialog_opened_flip.len()).any(|f| {
            st.open_dialogs & (1 << f) != 0
                && st.flip_count().saturating_sub(st.dialog_opened_flip[f]) < dialog_running_flips()
        });
    ctx.ret(u32::from(running));
}

/// `*DialogTerm`: close the family. Also the landing spot for the lifecycle
/// helpers that need nothing from us (`Continue`/`Finish`/`SubClose`/`Abort`
/// route to [`dialog_ok`]).
pub(super) fn dialog_term(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    st.open_dialogs &= !(1 << family as u32);
    ctx.ret(0);
}

/// `*DialogGetResult` and the other lifecycle calls that just succeed: return 0
/// and leave the caller's result struct as the caller prepared it (a zeroed
/// result reads as "OK / no selection" in every family).
pub(super) fn dialog_ok(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
}

/// `SceMsgDialogButtonId`: which button the user pressed. INVALID (0) reads as "no
/// choice made yet"; a title that instantly finishes its prompt and sees INVALID
/// re-opens the same dialog every frame forever. YES/OK (1) is the affirmative
/// default - a MsgDialog offline off-console has no user, so reporting the affirmative
/// press is the faithful auto-confirm that lets the title's dialog-completion path run
/// its "button pressed" action and proceed.
const SCE_MSG_DIALOG_BUTTON_ID_YESOK: u32 = 1;
/// `SceMsgDialogResult.buttonId` field offset (after `mode`:i32 and `result`:i32).
const MSG_DIALOG_RESULT_BUTTON_ID_OFFSET: u32 = 8;

/// int sceMsgDialogGetResult(SceMsgDialogResult *result)
/// Unlike the other dialog GetResult calls (a zeroed result reads fine), a MsgDialog
/// carries the user's button choice, and a zeroed `buttonId` (INVALID) makes a title
/// re-prompt indefinitely. Off-console we auto-confirm the affirmative button so the
/// "could not connect - play offline?" prompt behind a boot online-check resolves and
/// boot proceeds. `mode`/`result` stay 0 (SCE_COMMON_DIALOG_RESULT_OK), as the caller
/// zeroed them.
pub(super) fn msg_dialog_get_result(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let result = ctx.arg(0);
    if result != 0 {
        ctx.write_u32(
            result + MSG_DIALOG_RESULT_BUTTON_ID_OFFSET,
            SCE_MSG_DIALOG_BUTTON_ID_YESOK,
        );
    }
    ctx.ret(0);
}

/// Microseconds from the SceRtc epoch (0001-01-01) to the Unix epoch (1970-01-01):
/// 719162 days. RTC ticks count from the former; the world clock from the latter.
pub(crate) const RTC_UNIX_EPOCH_TICKS: u64 = 719_162 * 86_400 * 1_000_000;

/// int sceRtcGetCurrentTick(SceRtcTick *tick)
/// The current time as a 64-bit microsecond tick since 0001-01-01, from the world
/// wall clock. A title polls this every frame for wall-time deltas; an unwritten
/// out-param would leave its delta computation on stack garbage.
#[hostcall]
pub(super) fn rtc_get_current_tick(ctx: &mut GuestCtx, st: &mut VitaState, tick: Ptr) -> i32 {
    if !tick.is_null() {
        let t = RTC_UNIX_EPOCH_TICKS + st.guest_wall_us();
        ctx.write_u32(tick.addr(), t as u32);
        ctx.write_u32(tick.addr() + 4, (t >> 32) as u32);
    }
    0
}

/// SceUInt64 sceRtcGetAccumulativeTime(void)
///
/// The PSP-era form of [`rtc_get_current_tick`]: the same microsecond tick, but RETURNED as a
/// 64-bit value in r0:r1 instead of written through a pointer. A sports title's engine reads
/// it at boot as its time base; the `#[hostcall]` macro cannot express a 64-bit return, so it
/// is marshalled by hand like `sceIoLseek`. There is no argument to validate and no failure
/// path, so nothing but the two halves is written.
pub(super) fn rtc_get_accumulative_time(ctx: &mut GuestCtx, st: &mut VitaState) {
    let t = RTC_UNIX_EPOCH_TICKS + st.guest_wall_us();
    ctx.regs[0] = t as u32;
    ctx.regs[1] = (t >> 32) as u32;
}

/// Which of this module's NIDs the transpiler may emit INLINE.
///
/// # `sceRtcGetCurrentTick` is a timed wait's inner loop
/// It writes a 64-bit tick through a pointer and returns 0, which is exactly
/// [`InlineOp::StoreMirrorPair`] - the shape `sceKernelGetProcessTime` already uses. It earns
/// the form by COUNT: **1,094,210 calls over 800 frames of a fighting title's opening movie,
/// 1,368 a frame, all from ONE call site** that polls the tick until an event flag fires. That
/// is seven times the next item in that phase, and at ~20 us a crossing on the user's phone it
/// is most of the movie's 45.8 ms frame.
///
/// # The single-thread arm is REFUSED, and that is the mirror contract, not caution
/// A mirrored value must not change while guest code runs. Under the preemptive scheduler the
/// tick is a pure function of the virtual clock, which advances only between resumes. Under the
/// bring-up single-thread model [`VitaState::guest_wall_us`] returns the HOST's wall clock,
/// which advances continuously - so there is no word the block could hold that is the call's
/// answer, and the handler stays the definition.
pub(crate) fn inline_op(func_nid: u32, preemptive: bool) -> Option<vitaslop_transpiler::InlineOp> {
    use crate::nid::services as sv;
    use crate::vita::mirror::SLOT_RTC_LO;
    match func_nid {
        sv::RTC_GET_CURRENT_TICK if preemptive => {
            Some(vitaslop_transpiler::InlineOp::StoreMirrorPair { slot: SLOT_RTC_LO })
        }
        _ => None,
    }
}

/// unsigned int sceRtcGetTickResolution(void)
/// Ticks per second in the unit the whole SceRtc family speaks. A title divides a
/// tick delta by this to get seconds, so the ONLY defensible value is the one our own
/// [`rtc_get_current_tick`] counts in - microseconds. Hardware reports the same
/// 1,000,000; a mismatch would not fail loudly, it would silently scale every
/// wall-time delta the title computes.
#[hostcall]
pub(super) fn rtc_get_tick_resolution(_ctx: &mut GuestCtx, _st: &mut VitaState) -> u32 {
    1_000_000
}

/// int sceRtcGetCurrentNetworkTick(SceRtcTick *tick)
/// The network-synchronised clock, reported as the same tick [`rtc_get_current_tick`]
/// gives.
///
/// There is no time server off-console, but a console that has been through setup HAS a
/// synced clock, and its network tick then equals its RTC - so this is what the ordinary
/// case looks like. The alternative (reporting a failure) would push titles down an
/// error path they almost never exercise, to no benefit: the point of the call is to get a
/// trustworthy timestamp, and ours is already the one deterministic clock in the system.
#[hostcall]
pub(super) fn rtc_get_current_network_tick(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    tick: Ptr,
) -> i32 {
    if !tick.is_null() {
        let t = RTC_UNIX_EPOCH_TICKS + st.guest_wall_us();
        ctx.write_u32(tick.addr(), t as u32);
        ctx.write_u32(tick.addr() + 4, (t >> 32) as u32);
    }
    0
}

/// int sceRtcConvertUtcToLocalTime(const SceRtcTick *utc, SceRtcTick *local_time)
/// int sceRtcConvertLocalTimeToUtc(const SceRtcTick *local_time, SceRtcTick *utc)
/// Shift a tick by the system's time-zone offset. The engine's clock has no time zone,
/// and inventing one would make two clocks that disagree - the wall clock a title stamps
/// a save with and the local time it displays - so the offset is zero and the tick is
/// copied. That is exactly what a console configured to UTC reports.
///
/// A NULL destination is an error, not a silent success: the caller reads the destination
/// straight after, and a call that "succeeded" without writing hands it stack garbage.
#[hostcall]
pub(super) fn rtc_convert_time_zone(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    src: Ptr,
    dst: Ptr,
) -> i32 {
    if src.is_null() || dst.is_null() {
        SCE_RTC_ERROR_INVALID_POINTER
    } else {
        let lo = ctx.read_u32(src.addr());
        let hi = ctx.read_u32(src.addr() + 4);
        ctx.write_u32(dst.addr(), lo);
        ctx.write_u32(dst.addr() + 4, hi);
        0
    }
}

/// SceRtc error codes (psp2common/kernel/rtc.h). sceRtcGetTick validates each field
/// of the broken-down time and reports the first one out of range, so a title that
/// probes validity by feeding a bad component sees the same rejection the kernel gives.
const SCE_RTC_ERROR_INVALID_POINTER: i32 = 0x8025_1001u32 as i32;
const SCE_RTC_ERROR_INVALID_YEAR: i32 = 0x8025_1081u32 as i32;
const SCE_RTC_ERROR_INVALID_MONTH: i32 = 0x8025_1082u32 as i32;
const SCE_RTC_ERROR_INVALID_DAY: i32 = 0x8025_1083u32 as i32;
const SCE_RTC_ERROR_INVALID_HOUR: i32 = 0x8025_1084u32 as i32;
const SCE_RTC_ERROR_INVALID_MINUTE: i32 = 0x8025_1085u32 as i32;
const SCE_RTC_ERROR_INVALID_SECOND: i32 = 0x8025_1086u32 as i32;
const SCE_RTC_ERROR_INVALID_MICROSECOND: i32 = 0x8025_1087u32 as i32;

/// True for a proleptic-Gregorian leap year (the rule sceRtcIsLeapYear applies).
fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

/// Days in `month` (1..=12) of `year`, honoring February in a leap year.
fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Days from the civil date `y-m-d` (proleptic Gregorian) to 1970-01-01: the count of
/// days since the Unix epoch, negative for earlier dates. Howard Hinnant's algorithm,
/// exact across the whole SceRtcTime year range. Added to the RTC-to-Unix epoch offset
/// this yields the same 0001-01-01 timeline sceRtcGetCurrentTick reports.
pub(super) fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400; // [0, 399]
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146097 + doe - 719_468
}

/// int sceRtcGetTick(const SceRtcTime *pTime, SceRtcTick *pTick)
/// Convert a broken-down SceRtcTime {u16 year, month, day, hour, minute, second;
/// u32 microsecond} into a 64-bit microsecond tick since the RTC epoch 0001-01-01.
/// A title uses this to fold a date it built (a savedata timestamp, a scheduled event)
/// into one comparable scalar; a wrong or unwritten tick would corrupt every ordering
/// or delta it later derives. Each field is range-checked exactly as the kernel does so
/// an invalid time is rejected rather than silently producing a bogus tick, and the
/// epoch matches sceRtcGetCurrentTick so ticks from both share one timeline.
#[hostcall]
pub(super) fn rtc_get_tick(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr, tick: Ptr) -> i32 {
    // The #[hostcall]-generated body cannot early-return, so the work (which needs
    // early exits for each validation failure) lives in a plain helper.
    rtc_get_tick_impl(ctx, time, tick)
}

/// Decode and RANGE-CHECK a broken-down `SceRtcTime`/`SceDateTime` (they share a layout:
/// u16 year, month, day, hour, minute, second; u32 microsecond), returning UNIX seconds and
/// the microsecond field, or the kernel's error code for the first field out of range.
///
/// Shared by every conversion out of broken-down time so they cannot disagree about which
/// dates are valid - two copies of this validation would eventually accept a date in one
/// call and reject it in the other, and a title comparing the results would see time move
/// backwards.
fn rtc_decode_broken_down(ctx: &mut GuestCtx, time: Ptr) -> Result<(i64, i64), i32> {
    let raw = ctx.read_bytes(time.addr(), 16);
    let u16_at = |off: usize| u16::from_le_bytes([raw[off], raw[off + 1]]) as i64;
    let (year, month, day) = (u16_at(0), u16_at(2), u16_at(4));
    let (hour, minute, second) = (u16_at(6), u16_at(8), u16_at(10));
    let micro = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as i64;
    if !(1..=9999).contains(&year) {
        return Err(SCE_RTC_ERROR_INVALID_YEAR);
    }
    if !(1..=12).contains(&month) {
        return Err(SCE_RTC_ERROR_INVALID_MONTH);
    }
    if day < 1 || day > days_in_month(year, month) {
        return Err(SCE_RTC_ERROR_INVALID_DAY);
    }
    if hour > 23 {
        return Err(SCE_RTC_ERROR_INVALID_HOUR);
    }
    if minute > 59 {
        return Err(SCE_RTC_ERROR_INVALID_MINUTE);
    }
    if second > 59 {
        return Err(SCE_RTC_ERROR_INVALID_SECOND);
    }
    if micro > 999_999 {
        return Err(SCE_RTC_ERROR_INVALID_MICROSECOND);
    }
    // `days_from_civil` counts days from 1970-01-01, so this is UNIX seconds already.
    Ok((
        days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second,
        micro,
    ))
}

/// Civil date `(year, month, day)` from a day count since 1970-01-01 - the exact inverse
/// of [`days_from_civil`], by the same proleptic-Gregorian construction, so a tick
/// converted out and back is unchanged across the whole SceRtcTime year range.
pub(super) fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11], March-based
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// int sceRtcGetDayOfWeek(int year, int month, int day)
///
/// The weekday of a civil date, 0 = Sunday. Derived from [`days_from_civil`] rather than
/// from a table, so it agrees with every other date this file produces by construction:
/// 1970-01-01 was a Thursday, which is the +4 below, and the floored remainder keeps
/// dates before the Unix epoch (which the RTC's 0001-01-01 range allows) on the same
/// cycle instead of reflecting them about it.
#[hostcall]
pub(super) fn rtc_get_day_of_week(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    year: i32,
    month: i32,
    day: i32,
) -> i32 {
    // Written as one expression, not a chain of early returns: the `#[hostcall]` body
    // cannot `return` (the macro appends the return-value write after it).
    if !(1..=9999).contains(&year) {
        SCE_RTC_ERROR_INVALID_YEAR
    } else if !(1..=12).contains(&month) {
        SCE_RTC_ERROR_INVALID_MONTH
    } else if !(1..=31).contains(&day) {
        SCE_RTC_ERROR_INVALID_DAY
    } else {
        (days_from_civil(year as i64, month as i64, day as i64) + 4).rem_euclid(7) as i32
    }
}

/// int sceRtcGetDaysInMonth(int year, int month)
///
/// The length of a month, February by the same leap rule as everything else here. Year and
/// month are validated as [`rtc_get_day_of_week`] validates them.
#[hostcall]
pub(super) fn rtc_get_days_in_month(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    year: i32,
    month: i32,
) -> i32 {
    if !(1..=9999).contains(&year) {
        SCE_RTC_ERROR_INVALID_YEAR
    } else if !(1..=12).contains(&month) {
        SCE_RTC_ERROR_INVALID_MONTH
    } else {
        days_in_month(year as i64, month as i64) as i32
    }
}

/// int sceRtcIsLeapYear(int year)
///
/// 1 for a leap year, 0 otherwise; a year outside the RTC's range is refused as every other
/// member refuses it.
#[hostcall]
pub(super) fn rtc_is_leap_year(_ctx: &mut GuestCtx, _st: &mut VitaState, year: i32) -> i32 {
    if !(1..=9999).contains(&year) {
        SCE_RTC_ERROR_INVALID_YEAR
    } else {
        is_leap_year(year as i64) as i32
    }
}

/// int sceRtcCheckValid(const SceDateTime *time)
///
/// 0 for a valid broken-down time, or the code for its first field out of range - exactly
/// the validation every conversion out of broken-down time applies ([`rtc_decode_broken_down`]),
/// so a date this passes is one they all accept.
#[hostcall]
pub(super) fn rtc_check_valid(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr) -> i32 {
    if time.is_null() {
        SCE_RTC_ERROR_INVALID_POINTER
    } else {
        rtc_decode_broken_down(ctx, time).map_or_else(|e| e, |_| 0)
    }
}

/// int sceRtcCompareTick(const SceRtcTick *pTick1, const SceRtcTick *pTick2)
///
/// -1, 0 or 1 as the first tick is before, equal to or after the second. Ticks are
/// unsigned microsecond counts from 0001-01-01, compared as such.
#[hostcall]
pub(super) fn rtc_compare_tick(ctx: &mut GuestCtx, _st: &mut VitaState, a: Ptr, b: Ptr) -> i32 {
    if a.is_null() || b.is_null() {
        SCE_RTC_ERROR_INVALID_POINTER
    } else {
        let (x, y) = (
            read_tick(ctx, a.addr()) as u64,
            read_tick(ctx, b.addr()) as u64,
        );
        match x.cmp(&y) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }
}

/// Write UNIX seconds plus microseconds into a broken-down `SceDateTime` at `time`, through
/// the same [`civil_from_days`] expansion as `sceRtcSetTick`; a date outside the RTC's
/// years is refused and nothing is written.
fn write_date_time(ctx: &mut GuestCtx, time: u32, secs: i64, micro: i64) -> i32 {
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    if !(1..=9999).contains(&y) {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    let sod = secs.rem_euclid(86_400);
    let fields: [u16; 6] = [
        y as u16,
        m as u16,
        d as u16,
        (sod / 3600) as u16,
        (sod / 60 % 60) as u16,
        (sod % 60) as u16,
    ];
    let mut bytes = [0u8; 16];
    for (i, f) in fields.iter().enumerate() {
        bytes[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
    }
    bytes[12..16].copy_from_slice(&(micro as u32).to_le_bytes());
    ctx.write_bytes(time, &bytes);
    0
}

/// int sceRtcSetTime_t(SceDateTime *time, time_t iTime)
///
/// The inverse of [`rtc_get_time_t`]: a signed 32-bit UNIX second count (the Vita's
/// `time_t`) broken down, so a date before 1970 expands to the right day.
#[hostcall]
pub(super) fn rtc_set_time_t(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    seconds: i32,
) -> i32 {
    if time.is_null() {
        SCE_RTC_ERROR_INVALID_POINTER
    } else {
        write_date_time(ctx, time.addr(), seconds as i64, 0)
    }
}

/// int sceRtcSetWin32FileTime(SceDateTime *time, SceUInt64 ulWin32Time)
///
/// The inverse of [`rtc_get_win32_file_time`]: 100-nanosecond intervals since 1601-01-01
/// broken down, the sub-microsecond remainder dropped (the field has no room for it). The
/// 64-bit count arrives in the r2:r3 pair, as `sceRtcSetTime64_t`'s does.
#[hostcall]
pub(super) fn rtc_set_win32_file_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    _pad: u32,
    lo: u32,
    hi: u32,
) -> i32 {
    if time.is_null() {
        SCE_RTC_ERROR_INVALID_POINTER
    } else {
        const FILETIME_UNIX_OFFSET_S: i64 = 11_644_473_600;
        let us = ((((hi as u64) << 32) | lo as u64) / 10) as i64;
        write_date_time(
            ctx,
            time.addr(),
            us.div_euclid(1_000_000) - FILETIME_UNIX_OFFSET_S,
            us.rem_euclid(1_000_000),
        )
    }
}

/// int sceRtcGetDosTime(const SceDateTime *time, unsigned int *puiDosTime)
///
/// The MS-DOS packed form: `(year - 1980) << 25 | month << 21 | day << 16 | hour << 11 |
/// minute << 5 | second / 2`. A valid date the form cannot hold (before 1980 or after
/// 2107) is refused as a year out of range rather than wrapped.
#[hostcall]
pub(super) fn rtc_get_dos_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    out: Ptr,
) -> i32 {
    rtc_get_dos_time_impl(ctx, time, out)
}

fn rtc_get_dos_time_impl(ctx: &mut GuestCtx, time: Ptr, out: Ptr) -> i32 {
    if time.is_null() || out.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    if let Err(e) = rtc_decode_broken_down(ctx, time) {
        return e;
    }
    let raw = ctx.read_bytes(time.addr(), 12);
    let f = |i: usize| u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]) as u32;
    let year = f(0);
    if !(1980..=2107).contains(&year) {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    let dos = ((year - 1980) << 25)
        | (f(1) << 21)
        | (f(2) << 16)
        | (f(3) << 11)
        | (f(4) << 5)
        | (f(5) / 2);
    ctx.write_u32(out.addr(), dos);
    0
}

/// int sceRtcSetDosTime(SceDateTime *time, unsigned int uiDosTime)
///
/// The inverse of [`rtc_get_dos_time`]. The packed fields are range-checked as any other
/// broken-down time is (a DOS word can spell month 0 or second 60), and nothing is written
/// for one that fails.
#[hostcall]
pub(super) fn rtc_set_dos_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    dos: u32,
) -> i32 {
    rtc_set_dos_time_impl(ctx, time, dos)
}

fn rtc_set_dos_time_impl(ctx: &mut GuestCtx, time: Ptr, dos: u32) -> i32 {
    if time.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    let year = 1980 + (dos >> 25) as i64;
    let (month, day) = ((dos >> 21 & 0xf) as i64, (dos >> 16 & 0x1f) as i64);
    let (hour, minute, second) = (
        (dos >> 11 & 0x1f) as i64,
        (dos >> 5 & 0x3f) as i64,
        (dos & 0x1f) as i64 * 2,
    );
    if !(1..=12).contains(&month) {
        return SCE_RTC_ERROR_INVALID_MONTH;
    }
    if day < 1 || day > days_in_month(year, month) {
        return SCE_RTC_ERROR_INVALID_DAY;
    }
    if hour > 23 {
        return SCE_RTC_ERROR_INVALID_HOUR;
    }
    if minute > 59 {
        return SCE_RTC_ERROR_INVALID_MINUTE;
    }
    if second > 59 {
        return SCE_RTC_ERROR_INVALID_SECOND;
    }
    write_date_time(
        ctx,
        time.addr(),
        days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second,
        0,
    )
}

/// int sceRtcFormatRFC3339LocalTime(char *pszDateTime, const SceRtcTick *utc)
///
/// Format a tick as an RFC 3339 timestamp in LOCAL time. This engine's local time is UTC
/// ([`rtc_convert_time_zone`] explains why there is no offset to apply), so the offset
/// printed is `+00:00` - written out rather than abbreviated to `Z`, because the caller's
/// buffer is sized for the long form and a title that parses the field back expects the
/// numeric offset the console emits.
///
/// The tick is expanded through the same [`civil_from_days`] path as `sceRtcSetTick`, so
/// a title that formats a stamp and one that expands it cannot disagree about the date.
#[hostcall]
pub(super) fn rtc_format_rfc3339_local_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    out: Ptr,
    tick: Ptr,
) -> i32 {
    // The validation wants early exits, which a `#[hostcall]` body cannot have.
    rtc_format_rfc3339_local_time_impl(ctx, out, tick)
}

fn rtc_format_rfc3339_local_time_impl(ctx: &mut GuestCtx, out: Ptr, tick: Ptr) -> i32 {
    rtc_format_rfc3339_impl(ctx, out, tick, 0)
}

/// int sceRtcFormatRFC3339(char *pszDateTime, const SceRtcTick *utc, int iTimeZoneMinutes)
///
/// [`rtc_format_rfc3339_local_time`] at an offset the caller names: the wall-clock fields
/// are the UTC tick moved by `iTimeZoneMinutes`, and the offset printed is that same amount,
/// so [`rtc_parse_rfc3339`] reading the text back lands on the tick it was given.
#[hostcall]
pub(super) fn rtc_format_rfc3339(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    out: Ptr,
    tick: Ptr,
    tz_minutes: i32,
) -> i32 {
    rtc_format_rfc3339_impl(ctx, out, tick, tz_minutes)
}

fn rtc_format_rfc3339_impl(ctx: &mut GuestCtx, out: Ptr, tick: Ptr, tz_minutes: i32) -> i32 {
    if out.is_null() || tick.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    let t = read_tick(ctx, tick.addr());
    let us = t - RTC_UNIX_EPOCH_TICKS as i64 + tz_minutes as i64 * 60_000_000;
    let sign = if tz_minutes < 0 { '-' } else { '+' };
    let tz_abs = (tz_minutes as i64).abs();
    let secs = us.div_euclid(1_000_000);
    let micro = us.rem_euclid(1_000_000);
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    if !(1..=9999).contains(&y) {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    let sod = secs.rem_euclid(86_400);
    let text = format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{micro:06}{sign}{:02}:{:02}\0",
        sod / 3600,
        sod / 60 % 60,
        sod % 60,
        tz_abs / 60,
        tz_abs % 60
    );
    ctx.write_bytes(out.addr(), text.as_bytes());
    0
}

/// int sceRtcFormatRFC2822LocalTime(char *pszDateTime, const SceRtcTick *utc)
///
/// The same tick as [`rtc_format_rfc3339_local_time`], in the RFC 2822 section 3.3 (mail)
/// form: `Www, DD Mmm YYYY HH:MM:SS +HHMM`. Local time is the zero offset here for the reason
/// that formatter gives, and the zone is written numerically - the one zone form RFC 2822
/// requires a writer to produce. The date comes from the same [`civil_from_days`] expansion,
/// so the two formatters cannot disagree about which day a tick is.
#[hostcall]
pub(super) fn rtc_format_rfc2822_local_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    out: Ptr,
    tick: Ptr,
) -> i32 {
    // The validation wants early exits, which a `#[hostcall]` body cannot have.
    rtc_format_rfc2822_impl(ctx, out, tick, 0)
}

fn rtc_format_rfc2822_impl(ctx: &mut GuestCtx, out: Ptr, tick: Ptr, tz_minutes: i32) -> i32 {
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    if out.is_null() || tick.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    let t = read_tick(ctx, tick.addr());
    let us = t - RTC_UNIX_EPOCH_TICKS as i64 + tz_minutes as i64 * 60_000_000;
    let secs = us.div_euclid(1_000_000);
    let days = secs.div_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    if !(1..=9999).contains(&y) {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    // 1970-01-01, day 0, was a Thursday.
    let weekday = DAYS[(days + 4).rem_euclid(7) as usize];
    let sign = if tz_minutes < 0 { '-' } else { '+' };
    let tz_abs = (tz_minutes as i64).abs();
    let sod = secs.rem_euclid(86_400);
    let text = format!(
        "{weekday}, {d:02} {} {y:04} {:02}:{:02}:{:02} {sign}{:02}{:02}\0",
        MONTHS[(m - 1) as usize],
        sod / 3600,
        sod / 60 % 60,
        sod % 60,
        tz_abs / 60,
        tz_abs % 60
    );
    ctx.write_bytes(out.addr(), text.as_bytes());
    0
}

/// int sceRtcParseRFC3339(SceRtcTick *utc, const char *pszDateTime)
///
/// The exact inverse of [`rtc_format_rfc3339_local_time`]: read an RFC 3339 timestamp and
/// produce the UTC tick it names. A title parses stamps that arrive as TEXT - a save file's
/// header, a downloaded manifest, its own configuration - so the result feeds date
/// arithmetic and ordering, and a wrong tick is a wrong sort order rather than a visible
/// failure.
///
/// The grammar accepted is RFC 3339 section 5.6 as the console emits and consumes it:
/// `YYYY-MM-DDTHH:MM:SS`, an OPTIONAL fractional second of any length, and an offset that is
/// either `Z` (`z`) or `+HH:MM` / `-HH:MM`. The offset is SUBTRACTED, because the tick is UTC and the
/// text is local to whoever wrote it - dropping it would silently shift a stamp by hours.
/// The date/time separator is accepted in either case (`T` or `t`), which the grammar allows.
///
/// Fractional digits beyond microseconds are TRUNCATED, not rounded: the tick's resolution is
/// one microsecond, and rounding up could carry a stamp into the next second and reorder two
/// events that were written in order.
///
/// A field that is missing, non-numeric or out of range is reported with that field's own
/// error code - the same codes [`rtc_decode_broken_down`] uses, which are the only ones this
/// library publishes. There is no documented "malformed string" code to return instead, and
/// inventing one would put a value in front of a title that no console produces.
#[hostcall]
pub(super) fn rtc_parse_rfc3339(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    tick: Ptr,
    text: Ptr,
) -> i32 {
    rtc_parse_rfc3339_impl(ctx, tick, text)
}

fn rtc_parse_rfc3339_impl(ctx: &mut GuestCtx, tick: Ptr, text: Ptr) -> i32 {
    if tick.is_null() || text.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    // Long enough for the full form with a six-digit fraction and a numeric offset, plus
    // room for a longer fraction a conforming producer may write.
    let s = ctx.read_cstr(text.addr(), 64);
    let b = s.as_bytes();
    // `YYYY-MM-DDTHH:MM:SS` is 19 bytes with fixed-width fields and fixed separators, so
    // each field is read by position; anything shorter cannot carry a date at all.
    let num = |from: usize, len: usize| -> Option<i64> {
        let end = from + len;
        if end > b.len() || !b[from..end].iter().all(|c| c.is_ascii_digit()) {
            return None;
        }
        std::str::from_utf8(&b[from..end]).ok()?.parse::<i64>().ok()
    };
    let sep_ok = b.len() >= 19
        && b[4] == b'-'
        && b[7] == b'-'
        && (b[10] | 0x20) == b't'
        && b[13] == b':'
        && b[16] == b':';
    let (Some(year), Some(month), Some(day)) = (num(0, 4), num(5, 2), num(8, 2)) else {
        return SCE_RTC_ERROR_INVALID_YEAR;
    };
    let (Some(hour), Some(minute), Some(second)) = (num(11, 2), num(14, 2), num(17, 2)) else {
        return SCE_RTC_ERROR_INVALID_HOUR;
    };
    if !sep_ok {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    // The fraction, if present: digits after a '.', truncated to microseconds.
    let mut i = 19;
    let mut micro = 0i64;
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            if i - start < 6 {
                micro = micro * 10 + (b[i] - b'0') as i64;
            }
            i += 1;
        }
        if i == start {
            return SCE_RTC_ERROR_INVALID_MICROSECOND;
        }
        // A fraction shorter than six digits scales: ".5" is 500000 microseconds.
        for _ in (i - start).min(6)..6 {
            micro *= 10;
        }
    }
    // The offset. RFC 3339 requires one; `Z` and `+HH:MM` / `-HH:MM` are the two spellings.
    let offset_minutes = match b.get(i) {
        Some(&c) if (c | 0x20) == b'z' => 0,
        Some(&c) if c == b'+' || c == b'-' => {
            let (Some(oh), Some(om)) = (num(i + 1, 2), num(i + 4, 2)) else {
                return SCE_RTC_ERROR_INVALID_HOUR;
            };
            if b.get(i + 3) != Some(&b':') {
                return SCE_RTC_ERROR_INVALID_HOUR;
            }
            if oh > 23 {
                return SCE_RTC_ERROR_INVALID_HOUR;
            }
            if om > 59 {
                return SCE_RTC_ERROR_INVALID_MINUTE;
            }
            let magnitude = oh * 60 + om;
            if c == b'-' { -magnitude } else { magnitude }
        }
        _ => return SCE_RTC_ERROR_INVALID_HOUR,
    };
    // Range-check the calendar fields exactly as the broken-down path does, so a date this
    // accepts is one `sceRtcGetTick` would accept too.
    if !(1..=9999).contains(&year) {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    if !(1..=12).contains(&month) {
        return SCE_RTC_ERROR_INVALID_MONTH;
    }
    if day < 1 || day > days_in_month(year, month) {
        return SCE_RTC_ERROR_INVALID_DAY;
    }
    // 23:59:60 is a leap second, which RFC 3339 permits and the RTC has no room for; it is
    // out of range here exactly as it is for `sceRtcGetTick`.
    if hour > 23 {
        return SCE_RTC_ERROR_INVALID_HOUR;
    }
    if minute > 59 {
        return SCE_RTC_ERROR_INVALID_MINUTE;
    }
    if second > 59 {
        return SCE_RTC_ERROR_INVALID_SECOND;
    }
    let unix_secs =
        days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second
            - offset_minutes * 60;
    let t = unix_secs * 1_000_000 + micro + RTC_UNIX_EPOCH_TICKS as i64;
    write_tick(ctx, tick.addr(), t);
    0
}

/// int sceRtcSetTick(SceRtcTime *pTime, const SceRtcTick *pTick)
/// Expand a 64-bit microsecond tick back into broken-down time - the inverse of
/// [`rtc_get_tick`]. Titles round-trip through this pair to do date arithmetic (add a day
/// to a savedata stamp, then display it), so the two must agree exactly; they share one
/// calendar construction for that reason.
#[hostcall]
pub(super) fn rtc_set_tick(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr, tick: Ptr) -> i32 {
    rtc_set_tick_impl(ctx, time, tick)
}

fn rtc_set_tick_impl(ctx: &mut GuestCtx, time: Ptr, tick: Ptr) -> i32 {
    if time.is_null() || tick.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    let lo = ctx.read_u32(tick.addr()) as u64;
    let hi = ctx.read_u32(tick.addr() + 4) as u64;
    let t = ((hi << 32) | lo) as i64;
    // To microseconds since the Unix epoch, then to whole seconds plus a remainder.
    // FLOORED division on both, so a tick before 1970 (which the RTC epoch allows)
    // expands to the right second rather than being truncated toward zero.
    let us = t - RTC_UNIX_EPOCH_TICKS as i64;
    let secs = us.div_euclid(1_000_000);
    let micro = us.rem_euclid(1_000_000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    if !(1..=9999).contains(&y) {
        return SCE_RTC_ERROR_INVALID_YEAR;
    }
    let fields: [u16; 6] = [
        y as u16,
        m as u16,
        d as u16,
        (sod / 3600) as u16,
        (sod / 60 % 60) as u16,
        (sod % 60) as u16,
    ];
    let mut bytes = [0u8; 16];
    for (i, f) in fields.iter().enumerate() {
        bytes[i * 2..i * 2 + 2].copy_from_slice(&f.to_le_bytes());
    }
    bytes[12..16].copy_from_slice(&(micro as u32).to_le_bytes());
    ctx.write_bytes(time.addr(), &bytes);
    0
}

/// Read a 64-bit tick out of a `SceRtcTick*`.
fn read_tick(ctx: &mut GuestCtx, p: u32) -> i64 {
    let lo = ctx.read_u32(p) as u64;
    let hi = ctx.read_u32(p + 4) as u64;
    ((hi << 32) | lo) as i64
}

fn write_tick(ctx: &mut GuestCtx, p: u32, t: i64) {
    ctx.write_u32(p, t as u32);
    ctx.write_u32(p + 4, (t >> 32) as u32);
}

/// The `sceRtcTickAdd*` family that adds a FIXED-length unit: `int sceRtcTickAddX(
/// SceRtcTick *pTick0, const SceRtcTick *pTick1, <count>)`, where the count is scaled by
/// `us_per_unit` microseconds.
///
/// `wide` selects how the count is read, and it is not cosmetic: the SDK declares the
/// count as `SceLong64` for ticks/microseconds/seconds/minutes and as `int` for
/// hours/days/weeks, so under AAPCS the 64-bit forms occupy an even-aligned register PAIR
/// (r2:r3 after two pointer arguments) while the 32-bit forms are a single register. Read
/// the wrong one and the amount added is unrelated to what the caller asked for.
///
/// Written against the registers directly rather than through `#[hostcall]` for exactly
/// that reason: the 64-bit pair is the whole subtlety here and it should be visible.
pub(super) fn rtc_tick_add_fixed(ctx: &mut GuestCtx, us_per_unit: i64, wide: bool) {
    let (out, src) = (ctx.arg(0), ctx.arg(1));
    if out == 0 || src == 0 {
        ctx.ret(SCE_RTC_ERROR_INVALID_POINTER as u32);
        return;
    }
    let n = if wide {
        (((ctx.arg(3) as u64) << 32) | ctx.arg(2) as u64) as i64
    } else {
        ctx.arg(2) as i32 as i64
    };
    let base = read_tick(ctx, src);
    // Saturating: a title probing the representable range must not get a wrapped tick,
    // which would read as a date thousands of years off rather than as a clamp.
    let t = base.saturating_add(n.saturating_mul(us_per_unit));
    write_tick(ctx, out, t);
    ctx.ret(0);
}

/// The CALENDAR-length members of the same family: `sceRtcTickAddMonths` and
/// `sceRtcTickAddYears`. A month is not a fixed number of microseconds, so these convert
/// to broken-down time, add, clamp the day into the target month (31 January plus one
/// month is 28 or 29 February, not 31 February) and convert back.
pub(super) fn rtc_tick_add_calendar(ctx: &mut GuestCtx, months_per_unit: i64) {
    let (out, src) = (ctx.arg(0), ctx.arg(1));
    if out == 0 || src == 0 {
        ctx.ret(SCE_RTC_ERROR_INVALID_POINTER as u32);
        return;
    }
    let n = ctx.arg(2) as i32 as i64;
    let base = read_tick(ctx, src);
    let us = base - RTC_UNIX_EPOCH_TICKS as i64;
    let secs = us.div_euclid(1_000_000);
    let micro = us.rem_euclid(1_000_000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    // Months as an absolute count so a negative delta borrows across the year boundary.
    let total = (y * 12 + (m - 1)) + n * months_per_unit;
    let (ny, nm) = (total.div_euclid(12), total.rem_euclid(12) + 1);
    if !(1..=9999).contains(&ny) {
        ctx.ret(SCE_RTC_ERROR_INVALID_YEAR as u32);
        return;
    }
    let nd = d.min(days_in_month(ny, nm));
    let t = RTC_UNIX_EPOCH_TICKS as i64
        + (days_from_civil(ny, nm, nd) * 86_400 + sod) * 1_000_000
        + micro;
    write_tick(ctx, out, t);
    ctx.ret(0);
}

/// int sceRtcGetTime64_t(const SceDateTime *time, SceUInt64 *pullTime)
/// Convert broken-down time to a 64-bit UNIX timestamp (seconds since 1970-01-01), the
/// POSIX-compatible counterpart of [`rtc_get_tick`]'s RTC-epoch microsecond tick. Titles
/// use it to stamp and compare savedata; a wrong or unwritten value corrupts every
/// ordering derived from it, so the same exact range checks apply and an invalid date is
/// rejected rather than folded into a plausible number.
#[hostcall]
pub(super) fn rtc_get_time64_t(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    out: Ptr,
) -> i32 {
    rtc_get_time64_t_impl(ctx, time, out)
}

fn rtc_get_time64_t_impl(ctx: &mut GuestCtx, time: Ptr, out: Ptr) -> i32 {
    if time.is_null() || out.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    match rtc_decode_broken_down(ctx, time) {
        Err(e) => e,
        Ok((secs, _micro)) => {
            ctx.write_u32(out.addr(), secs as u32);
            ctx.write_u32(out.addr() + 4, (secs >> 32) as u32);
            0
        }
    }
}

/// int sceRtcGetWin32FileTime(const SceDateTime *time, SceUInt64 *ulWin32Time)
///
/// The same broken-down time as a Windows FILETIME: 100-nanosecond intervals since
/// 1601-01-01 00:00 UTC, which is 11,644,473,600 seconds before the UNIX epoch. Validated by
/// the one decoder every conversion shares, and written as a little-endian 64-bit value.
#[hostcall]
pub(super) fn rtc_get_win32_file_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    out: Ptr,
) -> i32 {
    rtc_get_win32_file_time_impl(ctx, time, out)
}

/// UNIX seconds plus microseconds as a Windows FILETIME (100 ns units since 1601-01-01).
fn win32_file_time(secs: i64, micro: i64) -> u64 {
    /// Seconds from 1601-01-01 to 1970-01-01.
    const FILETIME_UNIX_OFFSET_S: i64 = 11_644_473_600;
    ((secs + FILETIME_UNIX_OFFSET_S) * 10_000_000 + micro * 10) as u64
}

fn rtc_get_win32_file_time_impl(ctx: &mut GuestCtx, time: Ptr, out: Ptr) -> i32 {
    if time.is_null() || out.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    match rtc_decode_broken_down(ctx, time) {
        Err(e) => e,
        Ok((secs, micro)) => {
            let ft = win32_file_time(secs, micro);
            ctx.write_u32(out.addr(), ft as u32);
            ctx.write_u32(out.addr() + 4, (ft >> 32) as u32);
            0
        }
    }
}

/// int sceRtcGetTime_t(const SceDateTime *time, time_t *piTime)
///
/// The 32-bit sibling of [`rtc_get_time64_t`]: the same conversion, written as a single
/// word because the Vita's `time_t` is 32 bits.
///
/// # The 2038 case is reported, not truncated
/// A 32-bit `time_t` cannot represent a date past 2038-01-19, and this API has no error
/// for it. Truncating would hand back a date in 1901 that a title would then compare and
/// sort by - a wrong answer that looks like a right one, and exactly the kind of silent
/// corruption a savedata timestamp must not have. So an out-of-range conversion is refused
/// with `SCE_RTC_ERROR_INVALID_YEAR`, which is the closest thing the API has to "this year
/// does not fit", and the out-parameter is left alone.
#[hostcall]
pub(super) fn rtc_get_time_t(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr, out: Ptr) -> i32 {
    rtc_get_time_t_impl(ctx, time, out)
}

fn rtc_get_time_t_impl(ctx: &mut GuestCtx, time: Ptr, out: Ptr) -> i32 {
    if time.is_null() || out.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    match rtc_decode_broken_down(ctx, time) {
        Err(e) => e,
        Ok((secs, _micro)) => {
            if i32::try_from(secs).is_err() {
                return SCE_RTC_ERROR_INVALID_YEAR;
            }
            ctx.write_u32(out.addr(), secs as u32);
            0
        }
    }
}

fn rtc_get_tick_impl(ctx: &mut GuestCtx, time: Ptr, tick: Ptr) -> i32 {
    if time.is_null() || tick.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    match rtc_decode_broken_down(ctx, time) {
        Err(e) => e,
        Ok((secs, micro)) => {
            let t = RTC_UNIX_EPOCH_TICKS as i64 + secs * 1_000_000 + micro;
            ctx.write_u32(tick.addr(), t as u32);
            ctx.write_u32(tick.addr() + 4, (t >> 32) as u32);
            0
        }
    }
}

/// Size of SceMotionState (vitasdk asserts 0xF8).
const MOTION_STATE_SIZE: usize = 0xF8;

/// int sceMotionGetState(SceMotionState *motionState)
/// A device at rest, flat: zero acceleration/velocity, identity orientation
/// (quaternion and both matrices), timestamps from the virtual clock. The whole
/// struct is written so a title reading any field sees a defined, neutral pose
/// rather than stack garbage steering its camera.
#[hostcall]
pub(super) fn motion_get_state(ctx: &mut GuestCtx, st: &mut VitaState, state: Ptr) -> i32 {
    if !state.is_null() {
        let now = st.guest_mono_us();
        let mut buf = [0u8; MOTION_STATE_SIZE];
        buf[0..4].copy_from_slice(&(now as u32).to_le_bytes()); // timestamp
        let one = 1.0f32.to_le_bytes();
        buf[52..56].copy_from_slice(&one); // deviceQuat.w (x,y,z stay 0)
        for d in 0..4 {
            // rotationMatrix @56 and nedMatrix @120: identity diagonals.
            let i = 56 + d * 20;
            buf[i..i + 4].copy_from_slice(&one);
            let j = 120 + d * 20;
            buf[j..j + 4].copy_from_slice(&one);
        }
        buf[200..208].copy_from_slice(&now.to_le_bytes()); // hostTimestamp
        ctx.write_bytes(state.addr(), &buf);
    }
    0
}

/// Size of `SceMotionSensorState` (vitasdk asserts 0x40).
const MOTION_SENSOR_STATE_SIZE: usize = 0x40;

/// int sceMotionGetSensorState(SceMotionSensorState *sensorState, int numRecords)
///
/// The RAW sensors, as opposed to the fused pose [`motion_get_state`] reports. A title
/// asks for `numRecords` of history at once and walks the array, so every record is
/// written - a short fill would leave the tail as whatever the buffer held.
///
/// **The accelerometer reads 1 g, not zero.** A device at rest still measures the
/// reaction to gravity; zero is FREE FALL, which is not a resting state and which a title
/// that normalizes the vector divides by. The magnitude is therefore established. The AXIS
/// is taken from the one statement in `psp2/motion.h` that fixes the frame - `SceMotionDeviceLocation`
/// says +z is perpendicular through the screen "as if the device were laying on a flat
/// surface, oled/lcd side facing upwards" - so a device lying face-up reads +1 on z. The
/// gyro reads zero, which needs no convention: nothing is rotating.
#[hostcall]
pub(super) fn motion_get_sensor_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: Ptr,
    num_records: i32,
) -> i32 {
    if state.is_null() || num_records <= 0 {
        // Nothing asked for is nothing to write, and that is a success on hardware too.
        0
    } else {
        write_sensor_records(ctx, st, state.addr(), num_records as usize)
    }
}

/// The body of [`motion_get_sensor_state`], split out so it can use early returns.
fn write_sensor_records(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    state: u32,
    num_records: usize,
) -> i32 {
    let now = st.guest_mono_us();
    let mut buf = vec![0u8; MOTION_SENSOR_STATE_SIZE * num_records];
    for i in 0..num_records {
        let b = i * MOTION_SENSOR_STATE_SIZE;
        // accelerometer.z = 1.0 g (x, y and the whole gyro stay 0).
        buf[b + 8..b + 12].copy_from_slice(&1.0f32.to_le_bytes());
        buf[b + 36..b + 40].copy_from_slice(&(now as u32).to_le_bytes()); // timestamp
        buf[b + 40..b + 44].copy_from_slice(&(i as u32).to_le_bytes()); // counter
        buf[b + 48..b + 56].copy_from_slice(&now.to_le_bytes()); // hostTimestamp
    }
    ctx.write_bytes(state, &buf);
    0
}

/// What SceMotion keeps between calls - the guest's own settings, each held so its getter
/// answers with what the setter was given. Owned here; `VitaState` holds one.
pub(crate) struct MotionState {
    /// Whether `sceMotionMagnetometerOn` has been called and not turned off again. The
    /// guest's own state, read back by `sceMotionGetMagnetometerState`.
    magnetometer: bool,
    /// `sceMotionSetDeadband` / `sceMotionSetTiltCorrection`: the two tuning bits, held
    /// for the same reason the magnetometer bit is - each has a getter, and a title told
    /// its setting did not take has been told two different things. Both change nothing
    /// about what `sceMotionGetState` reports, since the modelled device is at rest.
    /// The device powers up with both enabled.
    deadband: bool,
    tilt_correction: bool,
    /// `sceMotionSetAngleThreshold`'s float, as bits; held for its getter.
    angle_threshold: u32,
}

impl Default for MotionState {
    fn default() -> Self {
        MotionState {
            magnetometer: false,
            deadband: true,
            tilt_correction: true,
            angle_threshold: 0,
        }
    }
}

/// What ScePower keeps between calls, owned here; `VitaState` holds one.
pub(crate) struct PowerState {
    /// ScePower's four clocks in MHz (ARM, bus, GPU, GPU crossbar), as the guest last
    /// set them; the device's defaults until it does. Held so a getter answers with
    /// what the setter was given.
    clocks: [u32; 4],
    /// `scePowerSetUsingWireless`, read back by `scePowerGetUsingWireless`.
    using_wireless: bool,
}

impl Default for PowerState {
    fn default() -> Self {
        PowerState {
            clocks: [333, 166, 111, 166],
            using_wireless: false,
        }
    }
}

/// int sceMotionMagnetometerOn(void) / int sceMotionMagnetometerOff(void)
///
/// Really flips the sampling bit, because [`motion_get_magnetometer_state`] reads it back
/// and a title that turns the magnetometer on and then finds it off has been told two
/// different things. `on` selects which way.
pub(super) fn motion_magnetometer_set(ctx: &mut GuestCtx, st: &mut VitaState, on: bool) {
    st.motion.magnetometer = on;
    ctx.ret(0);
}

/// int scePowerSet{Arm,Bus,Gpu,GpuXbar}ClockFrequency(int mhz)
/// Held in `PowerState::clocks[which]` so the matching getter reads it back. Nothing here
/// runs faster or slower for it: this engine's clock is the emulated device's, and the
/// guest's request is recorded, not obeyed.
pub(super) fn power_set_clock(ctx: &mut GuestCtx, st: &mut VitaState, which: usize) {
    st.power.clocks[which] = ctx.arg(0);
    ctx.ret(0);
}

/// int scePowerGet{Arm,Bus,Gpu,GpuXbar}ClockFrequency(void)
pub(super) fn power_get_clock(ctx: &mut GuestCtx, st: &mut VitaState, which: usize) {
    ctx.ret(st.power.clocks[which]);
}

/// The battery this engine presents: the console is on its AC adapter with a full battery -
/// so power is online, a battery exists, it is not charging (it is full), it is not low, it is
/// at 100%, and nothing asks the title to suspend. One state, so the calls cannot contradict
/// each other. `answer` is what the dispatch arm asks for.
pub(super) fn power_state(ctx: &mut GuestCtx, answer: u32) {
    ctx.ret(answer);
}

/// SceBool `scePowerIsPowerOnline` / `IsBatteryExist`: yes.
pub(super) const POWER_YES: u32 = 1;
/// SceBool `scePowerIsBatteryCharging` / `IsLowBattery` / `IsSuspendRequired`: no.
pub(super) const POWER_NO: u32 = 0;
/// int `scePowerGetBatteryLifePercent`: full.
pub(super) const POWER_FULL_PERCENT: u32 = 100;

/// int scePowerSetUsingWireless(SceBool enabled) / scePowerGetUsingWireless(void): the title's
/// own setting, held and read back.
pub(super) fn power_using_wireless(ctx: &mut GuestCtx, st: &mut VitaState, set: bool) {
    if set {
        st.power.using_wireless = ctx.arg(0) != 0;
        ctx.ret(0);
    } else {
        ctx.ret(u32::from(st.power.using_wireless));
    }
}

/// int sceMotionSetAngleThreshold(float angle) / float sceMotionGetAngleThreshold(void)
/// Held as bits; the modelled device never moves, so the threshold changes nothing
/// it reports, but the getter answers with what was set.
pub(super) fn motion_set_angle_threshold(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.motion.angle_threshold = ctx.arg(0);
    ctx.ret(0);
}
pub(super) fn motion_get_angle_threshold(ctx: &mut GuestCtx, st: &mut VitaState) {
    // A float return travels in r0 on this ABI (softfp), which `ret` writes.
    ctx.ret(st.motion.angle_threshold);
}

/// int sceAppMgrGetBudgetInfo(SceAppMgrBudgetInfo *info)
/// The memory budget of the running application. The figures are the device's for a
/// game: 256 MB of USER_RW with most of it free, no extra memory, 32 MB of physically
/// contiguous memory and 112 MB of CDRAM. A homebrew uses them to size its heaps.
#[hostcall]
pub(super) fn app_mgr_get_budget_info(ctx: &mut GuestCtx, st: &mut VitaState, info: Ptr) -> i32 {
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
        w[11] = super::sysmem::PHYCONT_BUDGET_BYTES; // total_phycont_mem
        w[12] = super::sysmem::PHYCONT_BUDGET_BYTES - st.phycont_used(); // free_phycont_mem
        w[23] = super::sysmem::CDRAM_BUDGET_BYTES; // total_cdram_mem
        w[24] = super::sysmem::CDRAM_BUDGET_BYTES - st.cdram_used(); // free_cdram_mem
        for (i, v) in w.iter().enumerate() {
            ctx.write_u32(a + 4 * i as u32, *v);
        }
        0
    }
}

/// SceSharedFb: a system-mode homebrew draws straight into the shell's framebuffer
/// instead of owning display buffers. Here that framebuffer is two 960x544 RGBA8
/// buffers this engine allocates on first open; `sceSharedFbEnd` presents the first,
/// exactly as `sceDisplaySetFrameBuf` would.
const SHARED_FB_BYTES: u32 = 960 * 544 * 4;

pub(super) fn shared_fb_open(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = match st.shared_fb {
        Some((uid, _, _)) => uid,
        None => {
            let base = st.galloc(SHARED_FB_BYTES * 2, 0x1000);
            let uid = st.new_uid();
            st.shared_fb = Some((uid, base, 0));
            st.set_display_geometry(960, 544);
            uid
        }
    };
    ctx.ret(uid as u32);
}

/// `cur` is the buffer the display is SHOWING (`curbuf`, +0x34); the guest draws the
/// other one, and `sceSharedFbEnd` presents that one and swaps `cur`.
fn shared_fb_write_info(ctx: &mut GuestCtx, base: u32, cur: u8, info: u32) {
    let w = |ctx: &mut GuestCtx, off: u32, v: u32| ctx.write_u32(info + off, v);
    for off in (0..0x58).step_by(4) {
        w(ctx, off, 0);
    }
    w(ctx, 0x00, base); // fb_base
    w(ctx, 0x04, SHARED_FB_BYTES); // fb_size
    w(ctx, 0x08, base + SHARED_FB_BYTES); // fb_base2
    w(ctx, 0x24, 960); // stride
    w(ctx, 0x28, 960); // width
    w(ctx, 0x2c, 544); // height
    w(ctx, 0x34, cur as u32); // curbuf: the buffer on screen; draw the other
    w(ctx, 0x48, 1); // vsync
}

/// int sceSharedFbBegin(SceUID fb, SceSharedFbInfo *info) / sceSharedFbGetInfo
pub(super) fn shared_fb_info(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    let info = ctx.arg(1);
    match st.shared_fb {
        Some((u, base, cur)) if u == uid && info != 0 => {
            shared_fb_write_info(ctx, base, cur, info);
            ctx.ret(0);
        }
        _ => ctx.ret(0x8002_0005), // SCE_KERNEL_ERROR_INVALID_UID
    }
}

/// int sceSharedFbEnd(SceUID fb): the frame is finished; show it.
pub(super) fn shared_fb_end(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    match st.shared_fb {
        Some((u, base, cur)) if u == uid => {
            // The guest drew the buffer that was NOT on screen; show it and swap.
            let drawn = if cur == 0 {
                base + SHARED_FB_BYTES
            } else {
                base
            };
            st.shared_fb = Some((u, base, cur ^ 1));
            st.resolve_at_flip(ctx);
            st.present(drawn);
            // The shared framebuffer's End is the title's flip: pace it to the scanout
            // exactly as `sceGxmDisplayQueueAddEntry` does (see `pace_flip`), which is
            // also what arranges the wake the scheduler's frame boundary expects.
            if st.is_preemptive() {
                st.pace_flip(1_000_000 / 60);
            }
            ctx.ret(0);
        }
        _ => ctx.ret(0x8002_0005),
    }
}

/// int sceSharedFbClose(SceUID fb)
pub(super) fn shared_fb_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    let uid = ctx.arg(0) as i32;
    ctx.ret(if matches!(st.shared_fb, Some((u, _, _)) if u == uid) {
        0
    } else {
        0x8002_0005
    });
}

/// int sceMotionGetMagnetometerState(void)
/// 1 if magnetometer sampling is enabled, 0 if not - read off the bit the two calls above
/// set. This is the guest's own state, so it is exact.
#[hostcall]
pub(super) fn motion_get_magnetometer_state(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    i32::from(st.motion.magnetometer)
}

/// int sceMotionSetDeadband(int setValue) / int sceMotionSetTiltCorrection(int setValue)
///
/// The two motion tuning bits. Neither changes what [`motion_get_state`] reports - the
/// modelled device is perfectly still and perfectly level, so there is no jitter to
/// filter and no tilt to correct - but each is HELD, because each has a getter below.
/// `tilt` selects which bit.
pub(super) fn motion_set_tuning(ctx: &mut GuestCtx, st: &mut VitaState, tilt: bool) {
    let on = ctx.arg(0) != 0;
    if tilt {
        st.motion.tilt_correction = on;
    } else {
        st.motion.deadband = on;
    }
    ctx.ret(0);
}

/// int sceMotionGetDeadband(void) / int sceMotionGetTiltCorrection(void)
/// 1 if the bit is enabled, 0 if not. Both power up enabled, which is what the device
/// documents, so a title that only ever reads them sees the device's own defaults.
pub(super) fn motion_get_tuning(ctx: &mut GuestCtx, st: &mut VitaState, tilt: bool) {
    let on = if tilt {
        st.motion.tilt_correction
    } else {
        st.motion.deadband
    };
    ctx.ret(u32::from(on));
}

/// int sceMotionRotateYaw(float radians)
///
/// Rotates the fused orientation's yaw reference. Ours is the identity at rest and the
/// device never moves, so the rotated frame is still a constant one - there is nothing
/// to accumulate into. Accepted (the API returns 0 unconditionally) rather than refused,
/// for the same reason [`motion_reset`] is.
#[hostcall]
pub(super) fn motion_rotate_yaw(_ctx: &mut GuestCtx, _st: &mut VitaState, _radians: f32) -> i32 {
    0
}

/// int sceMotionReset(void)
///
/// Re-references the fused orientation to the device's current pose. Ours is already the
/// identity at rest ([`motion_get_state`]), so re-referencing it to the current pose
/// leaves it the identity - this genuinely has nothing to do, rather than having work
/// skipped.
#[hostcall]
pub(super) fn motion_reset(_ctx: &mut GuestCtx, _st: &mut VitaState) -> i32 {
    0
}

/// SCE_APPUTIL_ERROR_DRM_NO_ENTITLEMENT: the queried additional content has no
/// license on this device.
const SCE_APPUTIL_ERROR_DRM_NO_ENTITLEMENT: i32 = 0x8010_0660u32 as i32;

/// int sceAppUtilDrmOpen(const SceAppUtilDrmAddcontId *dirName, SceAppUtilMountPoint *mountPoint)
///
/// Entitled exactly when the add-on `dirName` is installed (see `VitaState::add_addcont`),
/// whose files are then readable at `addcont0:<dirName>/...`; anything else fails with
/// NO_ENTITLEMENT. A blanket success is a trap: the title then reads the absent add-on's
/// data, fails, and retries the open every frame - wedging its boot flow on a probe loop.
#[hostcall]
pub(super) fn apputil_drm_open(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    dir: Ptr,
    _mount: Ptr,
) -> i32 {
    let name = if dir.is_null() {
        String::new()
    } else {
        let raw = ctx.read_bytes(dir.addr(), 16);
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8_lossy(&raw[..end]).into_owned()
    };
    let entitled = !name.is_empty() && st.has_addcont(&name);
    tracing::debug!(target: "vitaslop::cb", dir = %name, entitled, "sceAppUtilDrmOpen");
    if entitled {
        0
    } else {
        SCE_APPUTIL_ERROR_DRM_NO_ENTITLEMENT
    }
}

/// int sceAppUtilBgdlGetStatus(SceAppUtilBgdlStatus *stat)
/// The 0x2C-byte status (type, add-ons ready / not ready to install, license ready, reserved)
/// all zero: no background download exists, so none is pending or finished.
#[hostcall]
pub(super) fn apputil_bgdl_get_status(ctx: &mut GuestCtx, _st: &mut VitaState, stat: Ptr) -> i32 {
    if stat.is_null() {
        SCE_APPUTIL_ERROR_PARAMETER
    } else {
        ctx.write_bytes(stat.addr(), &[0u8; 0x2C]);
        0
    }
}

/// int sceAppUtilDrmClose(const SceAppUtilDrmAddcontId *dirName, SceAppUtilMountPoint *mountPoint)
#[hostcall]
pub(super) fn apputil_drm_close(_st: &mut VitaState, _dir: Ptr, _mount: Ptr) -> i32 {
    0
}

/// SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND: the queried save-data slot does not exist.
const SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND: i32 = 0x8010_0641u32 as i32;
/// SCE_APPUTIL_ERROR_SAVEDATA_SLOT_EXISTS: create was asked to make a slot that already exists.
const SCE_APPUTIL_ERROR_SAVEDATA_SLOT_EXISTS: i32 = 0x8010_0640u32 as i32;
/// Size of a guest SceAppUtilSaveDataSlotParam (vitasdk asserts 0x34C): the localized
/// title/subtitle/detail plus icon path, user param, size, modified time, reserved.
const SAVEDATA_SLOT_PARAM_SIZE: usize = 0x34C;

/// The savedata mount every title gets without asking for one. A save API call with no
/// mount point names THIS mount, which is also the path prefix the title's own
/// `sceIoOpen`/`sceIoGetstat` use to read the same files back.
const DEFAULT_SAVEDATA_MOUNT: &str = "savedata0:";

/// Read the mount-point name (SceAppUtilSaveDataMountPoint, 16 opaque bytes) from a guest
/// pointer as a NUL-trimmed string, used both as the savedata-store namespace (so a title
/// with more than one mount keeps its slots distinct) and as the PATH PREFIX a saved file
/// lands under.
///
/// A null or empty mount point is [`DEFAULT_SAVEDATA_MOUNT`], not the empty string, and
/// that distinction is not cosmetic. It used to map to `""`, on the reasoning that a title
/// which always passes the same handle stays self-consistent - **and that reasoning was
/// wrong, because a title does NOT only use this API to reach its own saves.** This
/// title's autosave writes `-AUTO-/DATA.BIN` through `sceAppUtilSaveDataDataSave` with a
/// null mount, so the file landed at `/-AUTO-/DATA.BIN`, and then reads it back with an
/// ordinary `sceIoGetstat("savedata0:/-AUTO-/DATA.BIN")`, which found nothing. It saved,
/// looked, failed and saved again - forever, on a "THIS GAME SAVES DATA AUTOMATICALLY"
/// screen it never left.
///
/// The title's own reads are the evidence for which mount the default is: it writes with
/// no mount and reads with `savedata0:`, so on hardware those two must name the same file.
fn read_mount_name(ctx: &GuestCtx, mount: Ptr) -> String {
    let name = if mount.is_null() {
        String::new()
    } else {
        let raw = ctx.read_bytes(mount.addr(), 16);
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8_lossy(&raw[..end]).into_owned()
    };
    if name.is_empty() {
        DEFAULT_SAVEDATA_MOUNT.to_string()
    } else {
        name
    }
}

/// int sceAppUtilSaveDataSlotGetParam(unsigned int slotId,
///     SceAppUtilSaveDataSlotParam *param, SceAppUtilSaveDataMountPoint *mountPoint)
/// Read back a slot the title created earlier this session (in-memory savedata store).
/// A slot that was never created truthfully reports SAVEDATA_SLOT_NOT_FOUND - the title
/// then follows its "no save present" path (new game / defaults). On success the stored
/// param is copied back verbatim so create-then-get round-trips faithfully; a blanket-
/// success stub would instead leave `param` as stack garbage the title reads as a real
/// save. The kernel leaves `param` untouched on error, so we do too.
#[hostcall]
pub(super) fn apputil_savedata_slot_get_param(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot_id: u32,
    param: Ptr,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    match st.savedata_slot_get(&mount_name, slot_id) {
        Some(bytes) => {
            if !param.is_null() {
                ctx.write_bytes(param.addr(), &bytes);
            }
            tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotGetParam -> OK");
            0
        }
        None => {
            tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotGetParam -> SLOT_NOT_FOUND");
            SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND
        }
    }
}

/// int sceAppUtilSaveDataSlotCreate(SceUInt32 slotId,
///     const SceAppUtilSaveDataSlotParam *param, const SceAppUtilSaveDataMountPoint *mountPoint)
/// The title reached the fresh-save path (SaveDataSlotGetParam returned SLOT_NOT_FOUND,
/// it built a default param) and now creates the slot. We record the param blob in the
/// in-memory savedata store keyed by (mount, slot), so a later GetParam reads it back -
/// faithful read-after-write. Creating a slot that already exists reports SLOT_EXISTS,
/// as the kernel does. A null `param` stores a zeroed blob (the slot exists but carries
/// no metadata). Nothing is persisted to a real disk - the store is per-run and offline.
#[hostcall]
pub(super) fn apputil_savedata_slot_create(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot_id: u32,
    param: Ptr,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    if st.savedata_slot_exists(&mount_name, slot_id) {
        tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotCreate -> SLOT_EXISTS");
        SCE_APPUTIL_ERROR_SAVEDATA_SLOT_EXISTS
    } else {
        let bytes = if param.is_null() {
            vec![0u8; SAVEDATA_SLOT_PARAM_SIZE]
        } else {
            ctx.read_bytes(param.addr(), SAVEDATA_SLOT_PARAM_SIZE)
        };
        st.savedata_slot_put(&mount_name, slot_id, bytes);
        tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotCreate -> OK");
        0
    }
}

/// int sceAppUtilSaveDataSlotSetParam(unsigned int slotId,
///     SceAppUtilSaveDataSlotParam *param, SceAppUtilSaveDataMountPoint *mountPoint)
/// Update the metadata of a slot that already exists - the title's "save my progress" path
/// once the slot has been created (a first-run setup writing back the profile it just built).
/// Distinct from `Create` in exactly one way that matters to the caller: a slot that was never
/// created reports SAVEDATA_SLOT_NOT_FOUND rather than being conjured into existence, so a
/// title that sets before creating learns it, as it would on hardware. On success the param
/// blob replaces the stored one verbatim, so a later `GetParam` reads back what was last set.
#[hostcall]
pub(super) fn apputil_savedata_slot_set_param(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot_id: u32,
    param: Ptr,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    if st.savedata_slot_exists(&mount_name, slot_id) {
        let bytes = if param.is_null() {
            vec![0u8; SAVEDATA_SLOT_PARAM_SIZE]
        } else {
            ctx.read_bytes(param.addr(), SAVEDATA_SLOT_PARAM_SIZE)
        };
        st.savedata_slot_put(&mount_name, slot_id, bytes);
        tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotSetParam -> OK");
        0
    } else {
        tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotSetParam -> SLOT_NOT_FOUND");
        SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND
    }
}

/// int sceAppUtilSaveDataSlotDelete(unsigned int slotId,
///     SceAppUtilSaveDataMountPoint *mountPoint)
///
/// Remove a slot - the title's "delete this save" path. A slot that was never created
/// reports SAVEDATA_SLOT_NOT_FOUND rather than succeeding, exactly as
/// [`apputil_savedata_slot_set_param`] does and for the same reason: a delete that always
/// succeeds tells a title its save is gone when there was never one there, and the two
/// cases lead to different screens.
///
/// After this a `GetParam` for the same slot reports SLOT_NOT_FOUND again, so
/// create/delete round-trips through the same in-memory store the rest of the family uses.
#[hostcall]
pub(super) fn apputil_savedata_slot_delete(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot_id: u32,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    if st.savedata_slot_remove(&mount_name, slot_id) {
        tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotDelete -> OK");
        0
    } else {
        tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataSlotDelete -> SLOT_NOT_FOUND");
        SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND
    }
}

/// `SceAppUtilSaveDataSlotSearchCond` layout (the reference implementation's
/// `app_util.h`): `type` @0, `from` @4, `range` @8,
/// `key` @12 (sort key, ignored - see below), `order` @16 (ignored), `reserved`
/// @20. 52 bytes.
const SLOT_SEARCH_COND_TYPE_OFF: u32 = 0;
const SLOT_SEARCH_COND_FROM_OFF: u32 = 4;
const SLOT_SEARCH_COND_RANGE_OFF: u32 = 8;
/// `SceAppUtilSlotSearchResult` layout (same source): `hitNum` @0, `slotList` @4,
/// `reserved` @8. 40 bytes.
const SLOT_SEARCH_RESULT_HIT_NUM_OFF: u32 = 0;
const SLOT_SEARCH_RESULT_SLOT_LIST_OFF: u32 = 4;
/// `SceAppUtilSaveDataSlot` layout (same source): `id` @0, `status` @4,
/// `userParam` @8, `emptyParam` @12. 16 bytes.
const SAVE_DATA_SLOT_SIZE: u32 = 16;
const SAVE_DATA_SLOT_ID_OFF: u32 = 0;
const SAVE_DATA_SLOT_STATUS_OFF: u32 = 4;
const SAVE_DATA_SLOT_USER_PARAM_OFF: u32 = 8;
const SAVE_DATA_SLOT_EMPTY_PARAM_OFF: u32 = 12;
/// `SceAppUtilWorkBuffer` layout (same source): `buf` @0, `bufSize` @4,
/// `reserved` @8. 40 bytes.
const SLOT_SEARCH_WORK_BUF_OFF: u32 = 0;
/// `SceAppUtilSaveDataSlotParam` offsets the search reads back (vitasdk
/// `psp2/apputil.h`, asserted 0x34C): `status` @0, `userParam` @772.
const SLOT_PARAM_STATUS_OFF: usize = 0;
const SLOT_PARAM_USER_PARAM_OFF: usize = 772;
/// `SCE_APPUTIL_SAVEDATA_SLOT_SEARCH_TYPE_EXIST_SLOT` / `_EMPTY_SLOT`
/// (the reference implementation's `app_util.h`): match slots that exist, or slots that do not.
const SLOT_SEARCH_TYPE_EXIST_SLOT: u32 = 0;
const SLOT_SEARCH_TYPE_EMPTY_SLOT: u32 = 1;

/// int sceAppUtilSaveDataSlotSearch(SceAppUtilWorkBuffer *workBuf,
///     const SceAppUtilSaveDataSlotSearchCond *cond, SceAppUtilSlotSearchResult *result,
///     const SceAppUtilMountPoint *mountPoint)
///
/// Find save slots in `[cond->from, cond->from + cond->range)`: existing ones, or
/// empty ones, depending on `cond->type`. The lookup is real - each slot's
/// existence is the in-memory savedata store's, and an existing slot's `status`
/// and `userParam` are read back off the param blob the title stored at create
/// time, so a search after a create finds what was just created. The shape is
/// the reference implementation's `sceAppUtilSaveDataSlotSearch`: a NULL
/// condition or result is a parameter error; a work buffer supplies the slot
/// list (and is written back into the result); every scanned slot is
/// pre-initialised to `id = -1` at its relative index, hits are compacted from
/// the front at `hitNum`, and the count is written back. Two deliberate
/// differences from that implementation: the mount point is honoured, not
/// ignored - the rest of this family namespaces slots by mount, so a search
/// must look in the mount it was asked about - and sorting is not attempted
/// (the reference logs the same gap): hits come back in slot-id order, which is the
/// order a title that never asked for a sort sees.
#[hostcall]
pub(super) fn apputil_savedata_slot_search(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    work_buf: Ptr,
    cond: Ptr,
    result: Ptr,
    mount: Ptr,
) -> i32 {
    if cond.is_null() || result.is_null() {
        SCE_APPUTIL_ERROR_PARAMETER
    } else {
        let mount_name = read_mount_name(ctx, mount);
        let search_type = ctx.read_u32(cond.addr() + SLOT_SEARCH_COND_TYPE_OFF);
        let from = ctx.read_u32(cond.addr() + SLOT_SEARCH_COND_FROM_OFF);
        let range = ctx.read_u32(cond.addr() + SLOT_SEARCH_COND_RANGE_OFF);
        let mut slot_list = ctx.read_u32(result.addr() + SLOT_SEARCH_RESULT_SLOT_LIST_OFF);
        if !work_buf.is_null() {
            slot_list = ctx.read_u32(work_buf.addr() + SLOT_SEARCH_WORK_BUF_OFF);
            ctx.write_u32(
                result.addr() + SLOT_SEARCH_RESULT_SLOT_LIST_OFF,
                slot_list,
            );
        }
        ctx.write_u32(result.addr() + SLOT_SEARCH_RESULT_HIT_NUM_OFF, 0);
        let mut hit_num: u32 = 0;
        let end = from as u64 + range as u64;
        let mut i = from as u64;
        while i < end {
            let slot_id = i as u32;
            // Pre-initialise this slot's entry at its RELATIVE index, before the
            // existence test: a slot that is neither a hit nor scanned yet reads as
            // "no slot here", never as a stale entry from an earlier search.
            if slot_list != 0 {
                let at = slot_list + ((i - from as u64) as u32) * SAVE_DATA_SLOT_SIZE;
                ctx.write_u32(at + SAVE_DATA_SLOT_ID_OFF, u32::MAX);
                ctx.write_u32(at + SAVE_DATA_SLOT_STATUS_OFF, 0);
                ctx.write_u32(at + SAVE_DATA_SLOT_USER_PARAM_OFF, 0);
                ctx.write_u32(at + SAVE_DATA_SLOT_EMPTY_PARAM_OFF, 0);
            }
            let exists = st.savedata_slot_exists(&mount_name, slot_id);
            let hit = match search_type {
                SLOT_SEARCH_TYPE_EXIST_SLOT => exists,
                SLOT_SEARCH_TYPE_EMPTY_SLOT => !exists,
                _ => false,
            };
            if hit {
                if slot_list != 0 {
                    let at = slot_list + hit_num * SAVE_DATA_SLOT_SIZE;
                    ctx.write_u32(at + SAVE_DATA_SLOT_ID_OFF, slot_id);
                    if exists {
                        let param = st.savedata_slot_get(&mount_name, slot_id);
                        let (status, user_param) = match param {
                            Some(bytes) => (
                                read_slot_param_word(&bytes, SLOT_PARAM_STATUS_OFF),
                                read_slot_param_word(&bytes, SLOT_PARAM_USER_PARAM_OFF),
                            ),
                            None => (0, 0),
                        };
                        ctx.write_u32(at + SAVE_DATA_SLOT_STATUS_OFF, status);
                        ctx.write_u32(at + SAVE_DATA_SLOT_USER_PARAM_OFF, user_param);
                    }
                }
                hit_num += 1;
            }
            i += 1;
        }
        ctx.write_u32(result.addr() + SLOT_SEARCH_RESULT_HIT_NUM_OFF, hit_num);
        0
    }
}

/// int sceAppUtilPspSaveDataLoad(...)
///
/// Import a PSP savedata into the title. The prototype is unpublished - it is in
/// neither the SDK headers nor the reference - and the one call observed carries a
/// single pointer in `r0` to a zeroed block, with the other registers holding no
/// readable argument. The block's layout is therefore not read or written through:
/// writing through a guessed layout could corrupt guest memory, for the same reason
/// the Facebook request calls write nothing through their unpublished shapes.
///
/// What the call can honestly answer is the lookup itself, and here it finds
/// nothing: this engine holds no PSP savedata - there is no PSP emulator and no
/// import path, so no PSP save can ever be present for any title. The family's
/// "that save isn't there" code is the answer, and on hardware it is the normal
/// outcome for a player with no PSP save of the title, which is the path a title
/// that imports one is written to take.
#[hostcall]
pub(super) fn apputil_psp_save_data_load(_st: &mut VitaState, _data: Ptr) -> i32 {
    SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND
}

/// One word out of a stored save-slot param blob, or 0 past its end. The store
/// only ever holds `SAVEDATA_SLOT_PARAM_SIZE` blobs, so the fallback is for a
/// blob a future writer stores short, not for a case that happens today.
fn read_slot_param_word(bytes: &[u8], off: usize) -> u32 {
    bytes
        .get(off..off + 4)
        .and_then(|w| w.try_into().ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0)
}

/// `SceAppUtilSaveDataFile` layout (psp2/apputil.h). `offset` is a 64-bit `SceOff`
/// 8-byte-aligned after the three leading words, so the struct is 64 bytes:
///   filePath*(0) buf*(4) bufSize(8) pad(12) offset:u64(16) mode(24) progDelta(28)
///   reserved[32](32).
const SAVEDATA_FILE_STRIDE: u32 = 64;
const SAVEDATA_FILE_PATH_OFF: u32 = 0;
const SAVEDATA_FILE_BUF_OFF: u32 = 4;
const SAVEDATA_FILE_BUFSIZE_OFF: u32 = 8;
const SAVEDATA_FILE_OFFSET_OFF: u32 = 16;
const SAVEDATA_FILE_MODE_OFF: u32 = 24;

/// int sceAppUtilSaveDataDataSave(SceAppUtilSaveDataFileSlot *slot,
///     SceAppUtilSaveDataFile *files, unsigned int fileNum,
///     SceAppUtilSaveDataMountPoint *mountPoint, SceSize *requiredSizeKiB)
/// Persist `fileNum` file writes into the title's savedata mount. Each entry names a
/// path relative to the mount, a source buffer, a size, and a byte offset. We apply
/// each write to the in-memory guest filesystem (the same store `sceIoOpen`/`Read`
/// serve), so a later read of the same path round-trips - a title that writes its
/// "online terms accepted" / progress record here and re-reads it next boot sees its
/// own data instead of a phantom. A directory-mode entry creates no file. Faithful
/// enough for bring-up: writes land in the guest FS; a future disk/OPFS backend can
/// persist them across sessions. `requiredSizeKiB` (an out estimate) is reported as 0.
///
/// >>> THE SLOT IS PART OF THE SAVE. `slot` is `{u32 id; SceAppUtilSaveDataSlotParam
/// *slotParam; u8 reserved[32]}`, and a save that carries a param creates or updates that slot
/// in the same call. Ignored, a title that saves this way and on its next boot checks the slot
/// before reading its file finds the file with no slot - which it reports as a save it cannot
/// read, offers a retry, and fails again forever.
/// The range check `sceAppUtil{Save,Load}SafeMemory` make: `size` bytes at `offset` must lie
/// inside [`crate::host::SAFE_MEMORY_SIZE`], over a buffer that is not NULL.
fn safe_memory_range(buf: u32, size: u32, offset: u64) -> Option<(usize, usize)> {
    let end = offset.checked_add(u64::from(size))?;
    (buf != 0 && (offset as i64) >= 0 && end <= crate::host::SAFE_MEMORY_SIZE as u64)
        .then_some((offset as usize, size as usize))
}

/// SceInt32 sceAppUtilSaveSafeMemory(const void *buf, SceSize size, SceOff offset) and
/// sceAppUtilLoadSafeMemory(void *buf, SceSize size, SceOff offset): the title's 64 KiB of
/// safe memory, a small store that persists with its saved data (`gamedata.rs`'s
/// `safememory.bin`). A save leaves the bytes outside its range alone; memory never written
/// reads as zeroes. Success answers the byte count. The 64-bit `offset` is the third
/// argument, so it arrives in r2:r3.
pub(super) fn apputil_safe_memory(ctx: &mut GuestCtx, st: &mut VitaState, save: bool) {
    let (buf, size) = (ctx.arg(0), ctx.arg(1));
    let offset = u64::from(ctx.arg(2)) | (u64::from(ctx.arg(3)) << 32);
    let r = match safe_memory_range(buf, size, offset) {
        None => SCE_APPUTIL_ERROR_PARAMETER,
        Some((at, n)) => {
            if save {
                let bytes = ctx.read_bytes(buf, n);
                st.safe_memory_write(at, &bytes);
            } else {
                let bytes = st.safe_memory_read(at, n);
                ctx.write_bytes(buf, &bytes);
            }
            size as i32
        }
    };
    ctx.ret(r as u32);
}

#[hostcall]
pub(super) fn apputil_savedata_data_save(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot: Ptr,
    files: Ptr,
    file_num: u32,
    mount: Ptr,
    required_kib: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    if !slot.is_null() {
        let (slot_id, param) = (ctx.read_u32(slot.addr()), ctx.read_u32(slot.addr() + 4));
        if param != 0 {
            let bytes = ctx.read_bytes(param, SAVEDATA_SLOT_PARAM_SIZE);
            st.savedata_slot_put(&mount_name, slot_id, bytes);
            tracing::debug!(target: "vitaslop::cb", slot = slot_id, "sceAppUtilSaveDataDataSave -> slot written");
        }
    }
    for i in 0..file_num {
        let entry = files.addr() + i * SAVEDATA_FILE_STRIDE;
        let path_ptr = ctx.read_u32(entry + SAVEDATA_FILE_PATH_OFF);
        let buf_ptr = ctx.read_u32(entry + SAVEDATA_FILE_BUF_OFF);
        let buf_size = ctx.read_u32(entry + SAVEDATA_FILE_BUFSIZE_OFF);
        let offset = ctx.read_u32(entry + SAVEDATA_FILE_OFFSET_OFF);
        let mode = ctx.read_u32(entry + SAVEDATA_FILE_MODE_OFF);
        let rel = if path_ptr != 0 {
            ctx.read_cstr(path_ptr, 512)
        } else {
            String::new()
        };
        // Resolve to a mount-qualified path (e.g. "savedata0:/foo"); vfs_key normalizes.
        let full = if rel.contains(':') {
            rel.clone()
        } else {
            format!(
                "{}/{}",
                mount_name.trim_end_matches('/'),
                rel.trim_start_matches('/')
            )
        };
        tracing::debug!(
            target: "vitaslop::io",
            path = %full, size = buf_size, offset, mode,
            "sceAppUtilSaveDataDataSave file",
        );
        // A directory-create entry carries no source buffer; every file mode (truncate
        // at 0, write-at-offset) has one. Skip the entries with nothing to write.
        if buf_ptr == 0 || buf_size == 0 {
            continue;
        }
        let data = ctx.read_bytes(buf_ptr, buf_size as usize);
        // Apply the write at `offset` over any existing content, growing as needed.
        let mut cur = st.read_file(&full).unwrap_or_default();
        let end = offset as usize + data.len();
        if cur.len() < end {
            cur.resize(end, 0);
        }
        cur[offset as usize..end].copy_from_slice(&data);
        st.add_file(&full, cur);
        // The egress ledger's commit point for THIS path. `io_close` cannot see it - nothing
        // was ever opened - so without this a title that autosaves through this API persists
        // state with the ledger reporting none, and `@assert egress SaveWrite` can never
        // fire for it. See `VitaState::record_save_write`.
        st.record_save_write(&full);
    }
    if !required_kib.is_null() {
        ctx.write_u32(required_kib.addr(), 0);
    }
    0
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
pub(super) fn app_mgr_get_app_state(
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

/// int sceFiosOverlayGetRecommendedScheduler02(int avail, const char *path, SceUInt64 *out)
///
/// Asks which I/O scheduler suits a path. Advisory by nature: there is one synchronous
/// file backend here and no overlays are mounted, so there is nothing to recommend and the
/// out-param is set to a DEFINED zero rather than left as stack garbage (which a caller
/// would read as a real scheduler id).
///
/// Note what is deliberately NOT implemented alongside it: the overlay MOUNT calls
/// (`sceFiosOverlayAddForProcess02` and friends). Accepting a mount and then ignoring it
/// would silently resolve paths against the wrong layer - a title overlaying its patch
/// directory over its app directory would read pre-patch files with no sign anything was
/// wrong. Those stay unimplemented so they hard-fail if a title actually uses them.
#[hostcall]
pub(super) fn fios_overlay_get_recommended_scheduler(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _avail: u32,
    _path: Ptr,
    out: Ptr,
) -> i32 {
    if !out.is_null() {
        ctx.write_u32(out.addr(), 0);
        ctx.write_u32(out.addr() + 4, 0);
    }
    0
}

/// int sceAppMgrIsGameProgram(void)
/// Whether the running program is a GAME rather than a system application. We boot a
/// retail game dump, so this is a fact about the emulator and the answer is yes. Titles
/// gate game-only behaviour on it (savedata paths, trophy setup, the pause menu), so
/// answering 0 would quietly put a game into system-app mode.
#[hostcall]
pub(super) fn app_mgr_is_game_program(_st: &mut VitaState) -> i32 {
    1
}

/// SceAppUtilAppParamId SCE_APPUTIL_APPPARAM_ID_SKU_FLAG: the sole documented launch
/// app-param, read to tell a trial SKU from a full one. (The vitasdk headers only
/// typedef the id as `unsigned int`; the id and its values are from the SCE SDK.)
const SCE_APPUTIL_APPPARAM_ID_SKU_FLAG: u32 = 0;
/// SCE_APPUTIL_APPPARAM_SKU_FLAG_FULL: a full (non-trial) game. We boot a full retail
/// dump, so this is the faithful value - a blanket 0 is an undefined SKU flag that can
/// drop a title into trial mode (limited levels, nag screens).
const SCE_APPUTIL_APPPARAM_SKU_FLAG_FULL: u32 = 3;
/// SCE_APPUTIL_ERROR_PARAMETER: returned for an app-param id we carry no value for,
/// rather than inventing one.
const SCE_APPUTIL_ERROR_PARAMETER: i32 = 0x8010_0600u32 as i32;

/// int sceAppUtilAppParamGetInt(SceAppUtilAppParamId paramId, int *value)
/// Read an integer launch parameter. The only one titles query at boot is the SKU flag,
/// which we report as FULL (this is a full retail launch). Any other id has no backing
/// value off-console, so it truthfully errors rather than returning a fabricated int the
/// title would trust. The kernel leaves `value` untouched on error, so we do too.
#[hostcall]
pub(super) fn apputil_app_param_get_int(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    param_id: u32,
    value: Ptr,
) -> i32 {
    if param_id == SCE_APPUTIL_APPPARAM_ID_SKU_FLAG {
        if !value.is_null() {
            ctx.write_u32(value.addr(), SCE_APPUTIL_APPPARAM_SKU_FLAG_FULL);
        }
        0
    } else {
        SCE_APPUTIL_ERROR_PARAMETER
    }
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
pub(super) fn live_area_get_status(_st: &mut VitaState) -> i32 {
    0
}

/// int sceNetCtlAdhocRegisterCallback(SceNetCtlCallback func, void *arg, int *cid)
/// Ad-hoc (device-to-device) networking has no peers off-console. Registration
/// succeeds and hands back a callback id through `cid`; the callback never fires
/// (there is no ad-hoc state change to deliver), so the title stays on its offline
/// path. An unwritten `cid` would leave the title's later unregister on stack garbage.
#[hostcall]
pub(super) fn netctl_adhoc_register_callback(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _func: Ptr,
    _arg: Ptr,
    cid: Ptr,
) -> i32 {
    if !cid.is_null() {
        ctx.write_u32(cid.addr(), 0);
    }
    0
}

// ---------------------------------------------------------------------------
// SceNpTrophy
//
// A title's trophy set is not online state: every count, grade, name, description and
// icon a game can ask for is shipped inside the title itself, at
// `sce_sys/trophy/<NPCOMMID>/TROPHY.TRP` (see [`crate::trophy`]). So these handlers report
// the title's OWN data, not an invented set. The only part a console adds is the
// per-account unlock ledger, which for a fresh offline profile is empty and grows during
// the run as the title unlocks trophies - so unlock counts start at zero and a title's
// unlock-then-read-back path is faithful.
//
// An earlier version of this file reported a defined but EMPTY set on the reasoning that
// trophies have no backing service off-console. That was wrong twice over: the data was
// there all along, and a zero-trophy set is not something every title accepts - one read
// it as a failed cache load and respawned its trophy thread about 74,000 times until the
// guest heap was exhausted.
// ---------------------------------------------------------------------------

/// `SCE_NP_TROPHY_ERROR_*` (psdevwiki error-code table).
const SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT: i32 = 0x8055_1604u32 as i32;
const SCE_NP_TROPHY_ERROR_INSUFFICIENT_BUFFER: i32 = 0x8055_1605u32 as i32;
const SCE_NP_TROPHY_ERROR_INVALID_CONTEXT: i32 = 0x8055_1609u32 as i32;
const SCE_NP_TROPHY_ERROR_INVALID_NPCOMMID: i32 = 0x8055_160Au32 as i32;
const SCE_NP_TROPHY_ERROR_INVALID_GROUP_ID: i32 = 0x8055_160Du32 as i32;
const SCE_NP_TROPHY_ERROR_INVALID_TROPHY_ID: i32 = 0x8055_160Eu32 as i32;
const SCE_NP_TROPHY_ERROR_TROPHY_ALREADY_UNLOCKED: i32 = 0x8055_160Fu32 as i32;
const SCE_NP_TROPHY_ERROR_PLATINUM_CANNOT_UNLOCK: i32 = 0x8055_1610u32 as i32;
const SCE_NP_TROPHY_ERROR_BROKEN_DATA: i32 = 0x8055_1614u32 as i32;
const SCE_NP_TROPHY_ERROR_ICON_FILE_NOT_FOUND: i32 = 0x8055_1618u32 as i32;
const SCE_NP_TROPHY_ERROR_TRP_FILE_NOT_FOUND: i32 = 0x8055_1619u32 as i32;
const SCE_NP_TROPHY_ERROR_INVALID_TRP_FILE_FORMAT: i32 = 0x8055_161Au32 as i32;
const SCE_NP_TROPHY_ERROR_UNSUPPORTED_TRP_FILE: i32 = 0x8055_161Bu32 as i32;
const SCE_NP_TROPHY_ERROR_INVALID_TROPHY_CONF_FORMAT: i32 = 0x8055_161Cu32 as i32;

/// `SCE_NP_TROPHY_INVALID_TROPHY_ID`: the "no such trophy" id an unlock reports through
/// `platinumId` when the unlock did not complete the set.
const SCE_NP_TROPHY_INVALID_TROPHY_ID: i32 = -1;

/// Struct sizes from the MIT `psp2/np/trophy.h` layouts, each also confirmed against the
/// `.size` version tag the caller writes before the call:
/// `SceNpTrophyGameDetails` {u32 size, numGroups, numTrophies, numPlatinum, numGold,
/// numSilver, numBronze; char title[128]; char description[1024]}.
const NP_TROPHY_GAME_DETAILS_SIZE: usize = 1180;
/// `SceNpTrophyGameData` {u32 size, unlockedTrophies, unlockedPlatinum, unlockedGold,
/// unlockedSilver, unlockedBronze, progressPercentage}.
const NP_TROPHY_GAME_DATA_SIZE: usize = 28;
/// `SceNpTrophyGroupDetails` {u32 size; i32 groupId; u32 numTrophies, numPlatinum,
/// numGold, numSilver, numBronze; char title[128]; char description[1024]}.
const NP_TROPHY_GROUP_DETAILS_SIZE: usize = 1180;
/// `SceNpTrophyGroupData` {u32 size; i32 groupId; u32 unlockedTrophies, unlockedPlatinum,
/// unlockedGold, unlockedSilver, unlockedBronze, progressPercentage}.
const NP_TROPHY_GROUP_DATA_SIZE: usize = 32;
/// `SceNpTrophyDetails` {u32 size; i32 trophyId, trophyGrade, groupId, hidden;
/// char name[128]; char description[1024]}.
const NP_TROPHY_DETAILS_SIZE: usize = 1172;
/// `SceNpTrophyData` {u32 size; i32 trophyId, unlocked, unk0; SceRtcTick timestamp}. The
/// 8-byte tick is 8-aligned, which the preceding `unk0` pads out to.
const NP_TROPHY_DATA_SIZE: usize = 24;
/// `SceNpTrophyFlagArray` {u32 flag_bits[SCE_NP_TROPHY_FLAG_SETSIZE >> 5]} - a fixed
/// 128-bit unlock bitmap, one bit per trophy id.
const NP_TROPHY_FLAG_ARRAY_SIZE: usize = 16;
/// `SCE_NP_TROPHY_NAME_MAX_SIZE` / `SCE_NP_TROPHY_GAME_TITLE_MAX_SIZE`.
const NP_TROPHY_TITLE_MAX: usize = 128;
/// `SCE_NP_TROPHY_DESCR_MAX_SIZE` / `SCE_NP_TROPHY_GAME_DESCR_MAX_SIZE`.
const NP_TROPHY_DESCR_MAX: usize = 1024;

/// Build one fixed-layout OUT struct. Fields are appended in declaration order and the
/// total is checked against the declared size at [`Self::finish`], so a layout that does
/// not add up is a build-time-visible failure rather than a struct the guest reads past.
struct OutStruct {
    buf: Vec<u8>,
}

impl OutStruct {
    /// Start a struct whose leading `SceSize size` field is the declared size.
    fn new(size: usize) -> OutStruct {
        let mut s = OutStruct {
            buf: Vec::with_capacity(size),
        };
        s.u32(size as u32);
        s
    }
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    /// A fixed-width NUL-padded char array. An over-long string is truncated on a
    /// character boundary with room kept for the terminator, so the guest always reads a
    /// valid C string.
    fn text(&mut self, s: &str, width: usize) {
        // Keep whole characters only, and always leave the last byte for the terminator.
        let mut cut = 0;
        for (i, c) in s.char_indices() {
            let next = i + c.len_utf8();
            if next > width - 1 {
                break;
            }
            cut = next;
        }
        let mut field = vec![0u8; width];
        field[..cut].copy_from_slice(&s.as_bytes()[..cut]);
        self.buf.extend_from_slice(&field);
    }
    fn finish(self, size: usize) -> Vec<u8> {
        debug_assert_eq!(
            self.buf.len(),
            size,
            "trophy OUT struct layout does not add up"
        );
        self.buf
    }
}

/// Check the caller-written `.size` version tag at offset 0 and write the struct when it
/// matches. These APIs take `.size` as an input version tag; a size the system does not
/// implement is `SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT` on hardware, and refusing here also
/// means we never write a layout the caller did not allocate for.
///
/// A null pointer is not an error: a caller can request only one of the two OUT structs.
fn write_out_struct(
    ctx: &mut GuestCtx,
    p: Ptr,
    expect: usize,
    build: impl FnOnce() -> Vec<u8>,
) -> i32 {
    if p.is_null() {
        return 0;
    }
    let declared = ctx.read_u32(p.addr()) as usize;
    if declared != expect {
        tracing::warn!(
            target: "vitaslop::err",
            declared,
            expect,
            "SceNpTrophy OUT struct size tag is not one this engine implements"
        );
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;
    }
    ctx.write_bytes(p.addr(), &build());
    0
}

/// Serve an icon through the API's shared `(void *buffer, SceSize *size)` protocol:
/// `*size` is the buffer's capacity going in and the icon's real size coming out, and a
/// null `buffer` is a size query. A too-small buffer still learns the size it needs.
fn write_icon(ctx: &mut GuestCtx, buffer: Ptr, size: Ptr, icon: Option<&[u8]>) -> i32 {
    let Some(icon) = icon else {
        return SCE_NP_TROPHY_ERROR_ICON_FILE_NOT_FOUND;
    };
    if size.is_null() {
        return SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT;
    }
    let capacity = ctx.read_u32(size.addr()) as usize;
    ctx.write_u32(size.addr(), icon.len() as u32);
    if buffer.is_null() {
        return 0;
    }
    if capacity < icon.len() {
        return SCE_NP_TROPHY_ERROR_INSUFFICIENT_BUFFER;
    }
    ctx.write_bytes(buffer.addr(), icon);
    0
}

/// The percentage of a set a player has completed, as the trophy APIs report it in
/// `progressPercentage`: unlocked over total, with the platinum excluded from both. The
/// platinum is awarded FOR completing the set, so counting it would make 100% unreachable
/// until it lands and then jump past every other trophy's contribution.
fn progress_percentage(
    unlocked: &crate::trophy::GradeCounts,
    total: &crate::trophy::GradeCounts,
) -> u32 {
    let denom = total.total - total.platinum;
    if denom == 0 {
        return 0;
    }
    ((unlocked.total - unlocked.platinum) * 100) / denom
}

/// The directory a trophy set lives in, from a `SceNpCommunicationId`
/// {char data[9]; char term; uint8_t num; char dummy}: the 9-character id, an
/// underscore, and the two-digit sub-id, e.g. `NPWR12345_00`. `None` if the id is not
/// the printable ASCII the format requires.
fn read_comm_id(ctx: &GuestCtx, p: Ptr) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let raw = ctx.read_bytes(p.addr(), 12);
    let end = raw[..9].iter().position(|&b| b == 0).unwrap_or(9);
    if end == 0
        || !raw[..end]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        return None;
    }
    let id = std::str::from_utf8(&raw[..end]).ok()?;
    Some(format!("{id}_{:02}", raw[10]))
}

/// The NP communication id of the trophy set the RUNNING TITLE ships, recovered from the
/// one directory under `app0:/sce_sys/trophy/` (its name IS the id, e.g. `NPWR12345_00`).
/// This is what a console answers a NULL `commId` with. `None` when the title ships no
/// trophy set, or more than one and so nothing to pick unambiguously - both of which are
/// reported so a mis-resolution never looks like a missing file later.
fn title_comm_id(st: &mut VitaState) -> Option<String> {
    let dirs: Vec<String> = st
        .list_dir("app0:/sce_sys/trophy")
        .into_iter()
        .filter(|e| e.is_dir)
        .map(|e| e.name)
        .collect();
    match dirs.len() {
        1 => Some(dirs.into_iter().next().unwrap()),
        n => {
            tracing::warn!(
                target: "vitaslop::err",
                candidates = n,
                "sceNpTrophyCreateContext(commId=NULL): cannot resolve the title's own trophy set"
            );
            None
        }
    }
}

/// Read and parse the trophy set a context is being created for, out of the title's own
/// data. Returns the SCE error a real system reports for the same broken file when the
/// set cannot be read - the errors are distinct on purpose, so "the title ships no trophy
/// set" and "this engine cannot read the one it ships" never look alike in a log.
fn load_trophy_set(st: &mut VitaState, comm_id: &str) -> Result<(), i32> {
    if st.trophies.has_set(comm_id) {
        return Ok(());
    }
    let path = format!("app0:/sce_sys/trophy/{comm_id}/TROPHY.TRP");
    let Some(bytes) = st.read_file(&path) else {
        tracing::warn!(target: "vitaslop::err", %path, "no trophy set shipped at this path");
        return Err(SCE_NP_TROPHY_ERROR_TRP_FILE_NOT_FOUND);
    };
    match crate::trophy::TrophySet::parse(bytes, SCE_SYSTEM_PARAM_LANG_ENGLISH_US) {
        Ok(set) => {
            let counts = set.counts(|_| true);
            tracing::info!(
                target: "vitaslop::cb",
                comm_id,
                trophies = counts.total,
                platinum = counts.platinum,
                gold = counts.gold,
                silver = counts.silver,
                bronze = counts.bronze,
                groups = set.groups.len(),
                "read the title's own trophy set"
            );
            st.trophies.insert_set(set);
            Ok(())
        }
        Err(e) => {
            tracing::error!(target: "vitaslop::err", %path, error = %e, "cannot read the title's trophy set");
            Err(match e {
                crate::trophy::TrophyError::NotTrp => SCE_NP_TROPHY_ERROR_INVALID_TRP_FILE_FORMAT,
                crate::trophy::TrophyError::UnsupportedVersion(_) => {
                    SCE_NP_TROPHY_ERROR_UNSUPPORTED_TRP_FILE
                }
                crate::trophy::TrophyError::Truncated(_) => SCE_NP_TROPHY_ERROR_BROKEN_DATA,
                crate::trophy::TrophyError::MissingConf
                | crate::trophy::TrophyError::BadConf(_) => {
                    SCE_NP_TROPHY_ERROR_INVALID_TROPHY_CONF_FORMAT
                }
            })
        }
    }
}

/// int sceNpTrophyCreateContext(SceNpTrophyContext *context, const SceNpCommunicationId
///     *commId, const SceNpCommunicationSignature *commSig, SceUInt64 options)
/// Open a context on the trophy set the title ships for `commId`, reading and parsing it
/// on first use. A context is what every later query is scoped to, so this is where the
/// set is bound; a title whose TRP is missing or unreadable learns so here, at the call
/// that a real system would also fail, rather than through empty counts later.
///
/// `commSig` is the set's signature, which a console verifies against Sony's key. There is
/// no key here and nothing to verify against, so the set is read on its own terms - the
/// same position the engine takes on every other signature it cannot check.
// `options` (SceUInt64) is the trailing argument and is not needed, so it is left
// unread rather than declared (the macro has no u64 value-arg class).
// Each of these delegates to a plain function: a `#[hostcall]` body is spliced into a
// wrapper and cannot use an early `return`, and the SceNpTrophy handlers are all
// guard-clause shaped.
#[hostcall]
pub(super) fn np_trophy_create_context(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: Ptr,
    comm_id: Ptr,
    _comm_sig: Ptr,
) -> i32 {
    create_context(ctx, st, context, comm_id)
}

fn create_context(ctx: &mut GuestCtx, st: &mut VitaState, context: Ptr, comm_id: Ptr) -> i32 {
    // A NULL `commId` means "the running title's own trophy set" - the console already
    // knows the id from the installed package, so a title that only ever touches its own
    // trophies does not repeat it. Rejecting NULL is not a harmless strictness: a title
    // whose trophy worker fails here TERMINATES that worker at boot, and every later
    // trophy request then never completes, which reads as a hang on a screen thousands of
    // frames away with no trophy call anywhere near it.
    let comm_id = match read_comm_id(ctx, comm_id) {
        Some(id) => id,
        None if comm_id.is_null() => match title_comm_id(st) {
            Some(id) => id,
            None => return SCE_NP_TROPHY_ERROR_INVALID_NPCOMMID,
        },
        None => return SCE_NP_TROPHY_ERROR_INVALID_NPCOMMID,
    };
    if let Err(e) = load_trophy_set(st, &comm_id) {
        return e;
    }
    let id = st.new_handle();
    st.trophies.open_context(id, &comm_id);
    if !context.is_null() {
        ctx.write_u32(context.addr(), id);
    }
    0
}

/// int sceNpTrophyDestroyContext(SceNpTrophyContext context)
/// Close a context. The set and this run's unlock ledger outlive it, exactly as they do on
/// hardware: a title that destroys and recreates a context sees the same unlocks.
#[hostcall]
pub(super) fn np_trophy_destroy_context(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
) -> i32 {
    if st.trophies.close_context(context) {
        0
    } else {
        SCE_NP_TROPHY_ERROR_INVALID_CONTEXT
    }
}

/// int sceNpTrophyCreateHandle(SceNpTrophyHandle *handle)
/// Hand back a fresh non-zero trophy handle (used to scope async trophy operations).
#[hostcall]
pub(super) fn np_trophy_create_handle(ctx: &mut GuestCtx, st: &mut VitaState, handle: Ptr) -> i32 {
    if !handle.is_null() {
        ctx.write_u32(handle.addr(), st.new_handle());
    }
    0
}

/// int sceNpTrophyGetGameInfo(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     SceNpTrophyGameDetails *details, SceNpTrophyGameData *data)
/// Report the title's own trophy set: the group and grade counts, and the localized title
/// and description, exactly as its `TROPCONF.SFM`/`TROP.SFM` declare them. `data` reports
/// this run's unlock ledger, which starts empty on a fresh offline profile.
///
/// Either OUT pointer may be null (a caller can request only one of the two structs), so
/// each is filled independently.
#[hostcall]
pub(super) fn np_trophy_get_game_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    details: Ptr,
    data: Ptr,
) -> i32 {
    game_info(ctx, st, context, details, data)
}

fn game_info(ctx: &mut GuestCtx, st: &mut VitaState, context: u32, details: Ptr, data: Ptr) -> i32 {
    let Some(set) = st.trophies.set_for(context) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    let total = set.counts(|_| true);
    let rc = write_out_struct(ctx, details, NP_TROPHY_GAME_DETAILS_SIZE, || {
        let mut s = OutStruct::new(NP_TROPHY_GAME_DETAILS_SIZE);
        s.u32(set.groups.len() as u32);
        s.u32(total.total);
        s.u32(total.platinum);
        s.u32(total.gold);
        s.u32(total.silver);
        s.u32(total.bronze);
        s.text(&set.title, NP_TROPHY_TITLE_MAX);
        s.text(&set.detail, NP_TROPHY_DESCR_MAX);
        s.finish(NP_TROPHY_GAME_DETAILS_SIZE)
    });
    if rc != 0 {
        return rc;
    }
    let unlocked = st.trophies.unlocked_counts(set, |_| true);
    write_out_struct(ctx, data, NP_TROPHY_GAME_DATA_SIZE, || {
        let mut s = OutStruct::new(NP_TROPHY_GAME_DATA_SIZE);
        s.u32(unlocked.total);
        s.u32(unlocked.platinum);
        s.u32(unlocked.gold);
        s.u32(unlocked.silver);
        s.u32(unlocked.bronze);
        s.u32(progress_percentage(&unlocked, &total));
        s.finish(NP_TROPHY_GAME_DATA_SIZE)
    })
}

/// int sceNpTrophyGetGroupInfo(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     SceInt32 groupId, SceNpTrophyGroupDetails *details, SceNpTrophyGroupData *data)
/// The same report, narrowed to one group. A group id the set does not declare is
/// `INVALID_GROUP_ID` rather than an empty group, so a title enumerating groups learns
/// where the list ends.
#[hostcall]
pub(super) fn np_trophy_get_group_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    group_id: i32,
    details: Ptr,
    data: Ptr,
) -> i32 {
    group_info(ctx, st, context, group_id, details, data)
}

fn group_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    group_id: i32,
    details: Ptr,
    data: Ptr,
) -> i32 {
    let Some(set) = st.trophies.set_for(context) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    let Some(group) = set.groups.iter().find(|g| g.id == group_id) else {
        return SCE_NP_TROPHY_ERROR_INVALID_GROUP_ID;
    };
    let total = set.counts(|t| t.group_id == group_id);
    let rc = write_out_struct(ctx, details, NP_TROPHY_GROUP_DETAILS_SIZE, || {
        let mut s = OutStruct::new(NP_TROPHY_GROUP_DETAILS_SIZE);
        s.i32(group.id);
        s.u32(total.total);
        s.u32(total.platinum);
        s.u32(total.gold);
        s.u32(total.silver);
        s.u32(total.bronze);
        s.text(&group.name, NP_TROPHY_TITLE_MAX);
        s.text(&group.detail, NP_TROPHY_DESCR_MAX);
        s.finish(NP_TROPHY_GROUP_DETAILS_SIZE)
    });
    if rc != 0 {
        return rc;
    }
    let unlocked = st.trophies.unlocked_counts(set, |t| t.group_id == group_id);
    write_out_struct(ctx, data, NP_TROPHY_GROUP_DATA_SIZE, || {
        let mut s = OutStruct::new(NP_TROPHY_GROUP_DATA_SIZE);
        s.i32(group_id);
        s.u32(unlocked.total);
        s.u32(unlocked.platinum);
        s.u32(unlocked.gold);
        s.u32(unlocked.silver);
        s.u32(unlocked.bronze);
        s.u32(progress_percentage(&unlocked, &total));
        s.finish(NP_TROPHY_GROUP_DATA_SIZE)
    })
}

/// int sceNpTrophyGetTrophyInfo(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     SceNpTrophyId trophyId, SceNpTrophyDetails *details, SceNpTrophyData *data)
/// One trophy's declared grade, group, hidden flag, name and description, plus whether
/// this run has unlocked it.
///
/// The name and description of a HIDDEN trophy are reported as the set declares them. The
/// hiding is the caller's job - the `hidden` flag is exactly how a title is told to draw a
/// locked secret trophy as `???` - and a system that blanked the text would break the
/// trophy list the moment one was earned.
///
/// `timestamp` is the `SceRtcTick` the trophy was earned at. Nothing here has been earned
/// at a real wall-clock time, so an unlocked trophy reports the same fixed epoch the rest
/// of the engine's clock reports, and a locked one reports 0.
#[hostcall]
pub(super) fn np_trophy_get_trophy_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    trophy_id: u32,
    details: Ptr,
    data: Ptr,
) -> i32 {
    trophy_info(ctx, st, context, trophy_id, details, data)
}

fn trophy_info(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    trophy_id: u32,
    details: Ptr,
    data: Ptr,
) -> i32 {
    let Some(set) = st.trophies.set_for(context) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    let Some(trophy) = set.trophy(trophy_id) else {
        return SCE_NP_TROPHY_ERROR_INVALID_TROPHY_ID;
    };
    let rc = write_out_struct(ctx, details, NP_TROPHY_DETAILS_SIZE, || {
        let mut s = OutStruct::new(NP_TROPHY_DETAILS_SIZE);
        s.u32(trophy.id);
        s.i32(trophy.grade as i32);
        s.i32(trophy.group_id);
        s.i32(trophy.hidden as i32);
        s.text(&trophy.name, NP_TROPHY_TITLE_MAX);
        s.text(&trophy.detail, NP_TROPHY_DESCR_MAX);
        s.finish(NP_TROPHY_DETAILS_SIZE)
    });
    if rc != 0 {
        return rc;
    }
    let earned_at = st.trophies.unlocked_at(&set.comm_id, trophy_id);
    write_out_struct(ctx, data, NP_TROPHY_DATA_SIZE, || {
        let mut s = OutStruct::new(NP_TROPHY_DATA_SIZE);
        s.u32(trophy_id);
        s.i32(earned_at.is_some() as i32);
        s.i32(0); // padding ahead of the 8-aligned tick
        s.u64(earned_at.unwrap_or(0));
        s.finish(NP_TROPHY_DATA_SIZE)
    })
}

/// int sceNpTrophyGetGameIcon(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     void *buffer, SceSize *size)
/// The set's own icon (`ICON0.PNG` inside the title's TRP).
///
/// An earlier version returned SUCCESS with `*size = 0` on the reasoning that an empty set
/// has no icon. That is a lie a caller cannot act on: one title's trophy thread read the
/// zero as a transient read failure, tore itself down and respawned ~74,000 times until
/// the guest heap was exhausted, and the crash surfaced as an out-of-bounds access with a
/// nonsense stack pointer nowhere near the cause. If an icon is genuinely absent the
/// answer is a definite `ICON_FILE_NOT_FOUND`, never a hollow success.
#[hostcall]
pub(super) fn np_trophy_get_game_icon(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    buffer: Ptr,
    size: Ptr,
) -> i32 {
    match st.trophies.set_for(context) {
        Some(set) => write_icon(ctx, buffer, size, set.game_icon()),
        None => SCE_NP_TROPHY_ERROR_INVALID_CONTEXT,
    }
}

/// int sceNpTrophyGetGroupIcon(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     SceInt32 groupId, void *buffer, SceSize *size)
/// One group's icon (`GR<nnn>.PNG`).
#[hostcall]
pub(super) fn np_trophy_get_group_icon(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    group_id: i32,
    buffer: Ptr,
    size: Ptr,
) -> i32 {
    group_icon(ctx, st, context, group_id, buffer, size)
}

fn group_icon(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    group_id: i32,
    buffer: Ptr,
    size: Ptr,
) -> i32 {
    let Some(set) = st.trophies.set_for(context) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    if !set.groups.iter().any(|g| g.id == group_id) {
        return SCE_NP_TROPHY_ERROR_INVALID_GROUP_ID;
    }
    write_icon(ctx, buffer, size, set.group_icon(group_id))
}

/// int sceNpTrophyGetTrophyIcon(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     SceNpTrophyId trophyId, void *buffer, SceSize *size)
/// One trophy's icon (`TROP<nnn>.PNG`).
#[hostcall]
pub(super) fn np_trophy_get_trophy_icon(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    trophy_id: u32,
    buffer: Ptr,
    size: Ptr,
) -> i32 {
    trophy_icon(ctx, st, context, trophy_id, buffer, size)
}

fn trophy_icon(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    trophy_id: u32,
    buffer: Ptr,
    size: Ptr,
) -> i32 {
    let Some(set) = st.trophies.set_for(context) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    if set.trophy(trophy_id).is_none() {
        return SCE_NP_TROPHY_ERROR_INVALID_TROPHY_ID;
    }
    write_icon(ctx, buffer, size, set.trophy_icon(trophy_id))
}

/// int sceNpTrophyGetTrophyUnlockState(SceNpTrophyContext context, SceNpTrophyHandle
///     handle, SceNpTrophyFlagArray *flags, SceUInt32 *count)
/// The unlock bitmap (one bit per trophy id, LSB-first within each word) and the number of
/// trophies in the SET - `count` is the set's size, not the number unlocked, which is what
/// lets a caller know how many bits of the fixed 128-bit array are meaningful.
#[hostcall]
pub(super) fn np_trophy_get_trophy_unlock_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    flags: Ptr,
    count: Ptr,
) -> i32 {
    unlock_state(ctx, st, context, flags, count)
}

fn unlock_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    flags: Ptr,
    count: Ptr,
) -> i32 {
    let Some(set) = st.trophies.set_for(context) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    if !flags.is_null() {
        let mut bits = [0u8; NP_TROPHY_FLAG_ARRAY_SIZE];
        for t in &set.trophies {
            let bit = t.id as usize;
            if bit < NP_TROPHY_FLAG_ARRAY_SIZE * 8 && st.trophies.is_unlocked(&set.comm_id, t.id) {
                bits[bit / 8] |= 1 << (bit % 8);
            }
        }
        ctx.write_bytes(flags.addr(), &bits);
    }
    if !count.is_null() {
        ctx.write_u32(count.addr(), set.trophies.len() as u32);
    }
    0
}

/// int sceNpTrophyUnlockTrophy(SceNpTrophyContext context, SceNpTrophyHandle handle,
///     SceNpTrophyId trophyId, SceNpTrophyId *platinumId)
/// Record an unlock in this run's ledger, so the title reads back what it just earned.
///
/// `platinumId` reports the platinum trophy's id when THIS unlock completed the set (the
/// platinum is awarded by the system, never unlocked directly), and
/// `SCE_NP_TROPHY_INVALID_TROPHY_ID` otherwise.
#[hostcall]
pub(super) fn np_trophy_unlock_trophy(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    _handle: u32,
    trophy_id: u32,
    platinum_id: Ptr,
) -> i32 {
    unlock_trophy(ctx, st, context, trophy_id, platinum_id)
}

fn unlock_trophy(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    context: u32,
    trophy_id: u32,
    platinum_id: Ptr,
) -> i32 {
    let Some(comm_id) = st.trophies.comm_id_of(context).map(str::to_string) else {
        return SCE_NP_TROPHY_ERROR_INVALID_CONTEXT;
    };
    let set = st
        .trophies
        .set_for(context)
        .expect("a bound context always has its set");
    let Some(trophy) = set.trophy(trophy_id) else {
        return SCE_NP_TROPHY_ERROR_INVALID_TROPHY_ID;
    };
    if trophy.grade == crate::trophy::Grade::Platinum {
        return SCE_NP_TROPHY_ERROR_PLATINUM_CANNOT_UNLOCK;
    }
    if st.trophies.is_unlocked(&comm_id, trophy_id) {
        return SCE_NP_TROPHY_ERROR_TROPHY_ALREADY_UNLOCKED;
    }
    // Which trophies must be unlocked for the platinum to be awarded, decided before the
    // ledger write so the set borrow ends here.
    let platinum = set
        .trophies
        .iter()
        .find(|t| t.grade == crate::trophy::Grade::Platinum)
        .map(|p| p.id);
    let rest: Vec<u32> = set
        .trophies
        .iter()
        .map(|t| t.id)
        .filter(|id| Some(*id) != platinum)
        .collect();

    let tick = RTC_UNIX_EPOCH_TICKS + st.guest_wall_us();
    st.trophies.unlock(&comm_id, trophy_id, tick);

    let awarded = match platinum {
        Some(p) if rest.iter().all(|id| st.trophies.is_unlocked(&comm_id, *id)) => {
            st.trophies.unlock(&comm_id, p, tick);
            p as i32
        }
        _ => SCE_NP_TROPHY_INVALID_TROPHY_ID,
    };
    tracing::info!(target: "vitaslop::cb", trophy = trophy_id, platinum = awarded, "sceNpTrophyUnlockTrophy");
    if !platinum_id.is_null() {
        ctx.write_u32(platinum_id.addr(), awarded as u32);
    }
    0
}

/// Break the world wall clock, shifted by `tz_minutes`, down into the `SceDateTime` at `time`.
///
/// It is the SAME clock `sceRtcGetCurrentTick` reports ([`VitaState::guest_wall_us`]), so the
/// date a title displays and the tick it stamps or diffs agree. A fixed date here made the
/// two disagree: the tick advanced while the clock read 2016-01-01 00:00 for ever, and a
/// title that schedules by the hour or the day off the broken-down clock never saw it move.
fn write_wall_date_time(ctx: &mut GuestCtx, st: &mut VitaState, time: Ptr, tz_minutes: i32) -> i32 {
    if time.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    let us = st.guest_wall_us() as i64 + i64::from(tz_minutes) * 60_000_000;
    write_date_time(ctx, time.addr(), us.div_euclid(1_000_000), us.rem_euclid(1_000_000))
}

/// int sceRtcGetCurrentClock(SceDateTime *time, int tzMinutes)
/// The UTC wall clock adjusted by a caller-supplied timezone offset in minutes.
#[hostcall]
pub(super) fn rtc_get_current_clock(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    time: Ptr,
    tz: i32,
) -> i32 {
    write_wall_date_time(ctx, st, time, tz)
}

/// int sceRtcGetCurrentClockLocalTime(SceDateTime *time)
/// The wall clock in the system's time zone, which is UTC here - see
/// [`rtc_convert_time_zone`] for why there is no offset to apply.
#[hostcall]
pub(super) fn rtc_get_current_clock_local_time(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    time: Ptr,
) -> i32 {
    write_wall_date_time(ctx, st, time, 0)
}

/// int sceRtcSetTime64_t(SceDateTime *time, time_t iTime)
///
/// The inverse of `sceRtcGetTime64_t`: break a UNIX second count down into the
/// `SceDateTime` fields, over the same proleptic-Gregorian conversion the rest of this
/// module's RTC surface uses, so a Set/Get round-trips exactly.
/// The 64-bit `time_t` arrives in the r2:r3 register pair (AAPCS aligns a 64-bit
/// argument to an even register), which the two `u32` halves below name directly.
#[hostcall]
pub(super) fn rtc_set_time64_t(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    time: Ptr,
    _pad: u32,
    seconds_lo: u32,
    seconds_hi: u32,
) -> i32 {
    if time.is_null() {
        SCE_RTC_ERROR_INVALID_POINTER
    } else {
        let seconds = ((seconds_hi as u64) << 32) | seconds_lo as u64;
        let days = (seconds / 86_400) as i64;
        let sod = (seconds % 86_400) as i64;
        let (y, m, d) = civil_from_days(days);
        let mut buf = [0u8; 16];
        buf[0..2].copy_from_slice(&(y as u16).to_le_bytes());
        buf[2..4].copy_from_slice(&(m as u16).to_le_bytes());
        buf[4..6].copy_from_slice(&(d as u16).to_le_bytes());
        buf[6..8].copy_from_slice(&((sod / 3600) as u16).to_le_bytes());
        buf[8..10].copy_from_slice(&(((sod / 60) % 60) as u16).to_le_bytes());
        buf[10..12].copy_from_slice(&((sod % 60) as u16).to_le_bytes());
        // Microseconds stay zero: a whole-second input carries none.
        ctx.write_bytes(time.addr(), &buf);
        0
    }
}

/// Byte size of `SceAppUtilAppEventParam` (`{ SceUInt32 type; uint8_t dat[1024]; }`).
const APP_EVENT_PARAM_SIZE: usize = 0x404;

/// int sceAppUtilReceiveAppEvent(SceAppUtilAppEventParam *eventParam)
///
/// The LiveArea / system event queue: an invite accepted from a message, a gift from
/// Near, a "resume this save" tile. None of those exist off-console, so the queue is
/// permanently empty - but the WHOLE param is zeroed rather than left alone, because
/// the type field is what the title switches on and a caller's uninitialised stack
/// would otherwise read as an event that never happened.
#[hostcall]
pub(super) fn apputil_receive_app_event(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    event: Ptr,
) -> i32 {
    if event.is_null() {
        SCE_APPUTIL_ERROR_PARAMETER
    } else {
        ctx.write_bytes(event.addr(), &vec![0u8; APP_EVENT_PARAM_SIZE]);
        0
    }
}

/// int sceAppUtilAppEventParse{NearGift,NpInviteMessage,NpBasicJoinablePresence}(
///     const SceAppUtilAppEventParam *eventParam, ...)
///
/// Decode a received app event of one specific type. `sceAppUtilReceiveAppEvent` never
/// delivers one here (there is no LiveArea and no message inbox off-console), so there
/// is never an event of the right type to parse, and the honest answer is the parameter
/// error the kernel gives for a mismatched event - NOT a zero-filled success, which
/// would hand the title a phantom invite or gift that it would then act on.
#[hostcall]
pub(super) fn apputil_app_event_parse(_st: &mut VitaState) -> i32 {
    SCE_APPUTIL_ERROR_PARAMETER
}

/// `SceAppUtilSaveDataRemoveItem` (vitasdk `apputil.h`, 0x2C bytes):
/// `{ +0x00 const char *dataPath, +0x04 int mode, +0x08 reserved[36] }`.
const SAVEDATA_REMOVE_STRIDE: u32 = 0x2C;

/// int sceAppUtilSaveDataDataRemove(SceAppUtilSaveDataFileSlot *slot,
///     SceAppUtilSaveDataRemoveItem *files, unsigned int fileNum,
///     SceAppUtilSaveDataMountPoint *mountPoint)
///
/// The counterpart of `sceAppUtilSaveDataDataSave`, and it really deletes: the paths go
/// out of the same guest filesystem the save wrote them into, so a title that deletes a
/// slot and re-reads it sees the deletion. Removing a path that is not there is not an
/// error - the file is absent either way, which is what the caller asked for.
#[hostcall]
pub(super) fn apputil_savedata_data_remove(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _slot: Ptr,
    files: Ptr,
    file_num: u32,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    for i in 0..file_num {
        let entry = files.addr() + i * SAVEDATA_REMOVE_STRIDE;
        let path_ptr = ctx.read_u32(entry);
        if path_ptr == 0 {
            continue;
        }
        let rel = ctx.read_cstr(path_ptr, 512);
        let full = if rel.contains(':') {
            rel.clone()
        } else {
            format!(
                "{}/{}",
                mount_name.trim_end_matches('/'),
                rel.trim_start_matches('/')
            )
        };
        let removed = st.remove_file(&full);
        tracing::debug!(target: "vitaslop::io", path = %full, removed, "sceAppUtilSaveDataDataRemove");
    }
    0
}

/// Modelled savedata quota, in KiB. A title compares its save against this before
/// writing; the console's per-title allocation is on the order of a few MiB, and the
/// figure here is deliberately generous so a legitimate save is never refused.
const SAVEDATA_QUOTA_KIB: u32 = 8 * 1024;

/// int sceAppUtilSaveDataGetQuota(SceSize *quotaSizeKiB, SceSize *usedSizeKiB,
///     SceAppUtilSaveDataMountPoint *mountPoint)
///
/// UNPUBLISHED PROTOTYPE - vitasdk carries the NID but no signature. The argument order
/// above is the one every reference to this call uses, and the `used` figure is REAL:
/// the summed size of everything the guest filesystem holds under the mount, so a title
/// that writes and re-queries sees its own save accounted for.
///
/// The inference is reported once, because swapping the two out-pointers would make a
/// title believe the card is full - which looks like a save bug, not a wrong prototype.
#[hostcall]
pub(super) fn apputil_savedata_get_quota(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    quota: Ptr,
    used: Ptr,
    mount: Ptr,
) -> i32 {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            target: "vitaslop::io",
            "sceAppUtilSaveDataGetQuota has no published prototype; assuming \
             (quotaKiB*, usedKiB*, mountPoint*)"
        );
    }
    let mount_name = read_mount_name(ctx, mount);
    let prefix = if mount_name.is_empty() {
        "savedata0:".to_string()
    } else {
        mount_name
    };
    let used_kib = st.mount_used_bytes(&prefix).div_ceil(1024) as u32;
    if !quota.is_null() {
        ctx.write_u32(quota.addr(), SAVEDATA_QUOTA_KIB);
    }
    if !used.is_null() {
        ctx.write_u32(used.addr(), used_kib);
    }
    0
}

/// int sceNetCtlInetGetResult(int eventType, int *errorCode) /
/// int sceNetCtlAdhocGetResult(int eventType, int *errorCode)
///
/// The error code of the last asynchronous NetCtl operation of `eventType`. Nothing
/// here ever starts one - the network is modelled offline and every NetCtl call
/// completes synchronously - so there is no failure to report and the code is 0.
#[hostcall]
pub(super) fn net_ctl_get_result(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _event_type: i32,
    error_code: Ptr,
) -> i32 {
    if !error_code.is_null() {
        ctx.write_u32(error_code.addr(), 0);
    }
    0
}

/// int sceAppMgrReceiveSystemEvent(SceAppMgrSystemEvent *event)
///
/// The system-event queue: the app being suspended, resumed, or asked to quit. The
/// emulator never suspends the title, so the queue is empty - and the struct is zeroed
/// for the same reason `sceAppUtilReceiveAppEvent` zeroes its own.
#[hostcall]
pub(super) fn appmgr_receive_system_event(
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

/// int sceAppMgrLoadExec(const char *appPath, char *const argv[],
///     const SceAppMgrExecOptParam *optParam)
///
/// Replace the running process with another application. There is no second
/// application here, and there is no honest way to continue: the title has decided it
/// is done, and everything after this call in its own code is unreachable. So the run
/// ENDS, named, rather than returning a success the guest then runs on past its own
/// point of no return - or a failure it never expects and does not handle.
pub(super) fn appmgr_load_exec(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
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

/// int sceShutterSoundPlay(int type)
///
/// Plays the console's built-in camera shutter sound - a SYSTEM sound, mandated so a
/// photo cannot be taken silently, and not part of the title's own audio. There is no
/// camera here and no system sound bank, so nothing plays and the call succeeds, which
/// is what it does on a console too. Said once, so the silence is accounted for.
#[hostcall]
pub(super) fn shutter_sound_play(_st: &mut VitaState, _kind: i32) -> i32 {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(target: "vitaslop::cb", "sceShutterSoundPlay: no system sound bank offline");
    }
    0
}

/// SCE_APPUTIL_ERROR_NOT_MOUNTED: the device was asked to unmount while not mounted.
const SCE_APPUTIL_ERROR_NOT_MOUNTED: i32 = 0x8010_0604u32 as i32;

/// int sceAppUtilPhotoMount(void)
///
/// Mount the photo library as `photo0:`, so the title can browse the photos in it.
/// The library here is the host file store itself (see [`photo_export_store`], which
/// writes `photo0:/...` paths into it), so the device is always present and the
/// mount always succeeds; mounting twice is a no-op rather than an error, the flag
/// is simply set again.
#[hostcall]
pub(super) fn apputil_photo_mount(st: &mut VitaState) -> i32 {
    st.photo_mounted = true;
    0
}

/// int sceAppUtilPhotoUmount(void)
///
/// Unmount the photo library. A title that unmounts twice is told the second time:
/// with nothing mounted there is nothing to unmount, and the family's own code for
/// it is the answer.
#[hostcall]
pub(super) fn apputil_photo_umount(st: &mut VitaState) -> i32 {
    if std::mem::replace(&mut st.photo_mounted, false) {
        0
    } else {
        SCE_APPUTIL_ERROR_NOT_MOUNTED
    }
}

/// Store exported image bytes in the console's photo library and hand the path
/// back through `out_path`. Shared by [`photo_export_from_data`] and
/// [`photo_export_from_file`]: both land in `photo0:/exportNNNN.jpg`, numbered per
/// export so a second one does not silently replace the first.
fn photo_export_store(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    bytes: Vec<u8>,
    out_path: Ptr,
    out_path_size: u32,
) -> i32 {
    let path = format!("photo0:/export{:04}.jpg", st.next_photo_export_index());
    st.add_file(&path, bytes);
    if !out_path.is_null() && out_path_size > 1 {
        let mut buf = path.into_bytes();
        buf.truncate(out_path_size as usize - 1);
        buf.push(0);
        ctx.write_bytes(out_path.addr(), &buf);
    }
    0
}

/// int scePhotoExportFromData(const void *photodata, SceSize photodataSize,
///     const ScePhotoExportParam *param, void *workMemory, void *cancelCb,
///     void *userdata, char *outPath, SceSize outPathSize)
///
/// Export an image into the console's photo library. There is no photo library, but
/// there IS a filesystem, so the bytes are written to a `photo0:` path and that path is
/// handed back: the title's own "saved to your photos" flow works, and what it exported
/// is inspectable afterwards rather than discarded.
#[hostcall]
#[allow(clippy::too_many_arguments)]
pub(super) fn photo_export_from_data(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    photodata: Ptr,
    photodata_size: u32,
    _param: Ptr,
    _work_memory: Ptr,
    _cancel_cb: Ptr,
    _userdata: Ptr,
    out_path: Ptr,
    out_path_size: u32,
) -> i32 {
    if photodata.is_null() || photodata_size == 0 {
        SCE_APPUTIL_ERROR_PARAMETER
    } else {
        let bytes = ctx.read_bytes(photodata.addr(), photodata_size as usize);
        photo_export_store(ctx, st, bytes, out_path, out_path_size)
    }
}

/// int scePhotoExportFromFile(const char *path,
///     const ScePhotoExportParam *param, void *workMemory, void *cancelCb,
///     void *userdata, char *outPath, SceSize outPathSize)
///
/// The file spelling of [`photo_export_from_data`]: export the image at a guest
/// path into the photo library. The source is read, not moved - an export copies
/// into the library, it does not take the file away from the title. A path that
/// names nothing reports the family's parameter error: no photo-export-specific
/// "not found" code is established anywhere, and the title reads a failed export
/// the same way either way.
#[hostcall]
#[allow(clippy::too_many_arguments)]
pub(super) fn photo_export_from_file(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    path: Ptr,
    _param: Ptr,
    _work_memory: Ptr,
    _cancel_cb: Ptr,
    _userdata: Ptr,
    out_path: Ptr,
    out_path_size: u32,
) -> i32 {
    if path.is_null() {
        SCE_APPUTIL_ERROR_PARAMETER
    } else {
        let name = ctx.read_cstr(path.addr(), 256);
        match st.read_file(&name) {
            Some(bytes) => photo_export_store(ctx, st, bytes, out_path, out_path_size),
            None => SCE_APPUTIL_ERROR_PARAMETER,
        }
    }
}

/// Whether bytes start with a JPEG or PNG magic: the two image formats the
/// photo library accepts. Anything else is not an exportable photo, whatever
/// its extension claims.
fn is_exportable_image(bytes: &[u8]) -> bool {
    const JPEG_SOI: &[u8] = &[0xFF, 0xD8, 0xFF];
    const PNG_SIG: &[u8] = &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    bytes.starts_with(JPEG_SOI) || bytes.starts_with(PNG_SIG)
}

/// int scePhotoExportIsAvailableFromData(const void *photodata, SceSize photodataSize)
/// int scePhotoExportIsAvailableFromFile(const char *path)
///
/// Whether a photo CAN be exported - the gate a title checks before offering its
/// share action.
///
/// >>> THE RETURN CONVENTION IS UNVERIFIED. No published header declares these
/// two (vitasdk's `photoexport.h` has only the `From*` pair), and no reference
/// implements them - both are bare stubs elsewhere. The "Is" in the name is the
/// only evidence, and it points at a boolean predicate (1 = available, 0 = not),
/// so that is what they return: 1 when the source exists and starts with a JPEG
/// or PNG magic, 0 otherwise. If the real convention were an error code, the
/// values would read backwards - but either way the game keeps running, and the
/// availability test itself is real either way.
#[hostcall]
pub(super) fn photo_export_is_available_from_data(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    photodata: Ptr,
    photodata_size: u32,
) -> i32 {
    if photodata.is_null() || photodata_size == 0 {
        0
    } else {
        let head = ctx.read_bytes(photodata.addr(), (photodata_size as usize).min(8));
        i32::from(is_exportable_image(&head))
    }
}

/// See [`photo_export_is_available_from_data`] for the return convention.
#[hostcall]
pub(super) fn photo_export_is_available_from_file(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    path: Ptr,
) -> i32 {
    if path.is_null() {
        0
    } else {
        let name = ctx.read_cstr(path.addr(), 256);
        match st.read_file(&name) {
            Some(bytes) => i32::from(is_exportable_image(&bytes)),
            None => 0,
        }
    }
}

// --- SceCoredump: the crash-handler registration a title makes at boot --------
//
// The signatures and error codes are `psp2/coredump.h` /
// `psp2/coredump_nounlink.h` (vitasdk). The registration itself is real state:
// the handler, its stack size and its argument are kept on [`VitaState`], so a
// second register reports "already registered" and an unregister with nothing
// registered reports "none registered", exactly as the header documents. The
// handler is never INVOKED here - no coredump is ever taken, so no capture is
// ever active and `sceCoredumpWriteUserData` always reports that (see below),
// rather than pretending bytes were appended to a dump that does not exist.

/// `SCE_COREDUMP_ERROR_INVALID` (`psp2/coredump.h`): invalid handler, stack size
/// or handler argument, or failure to allocate the handler stack.
const SCE_COREDUMP_ERROR_INVALID: i32 = 0x800A_0000u32 as i32;
/// `SCE_COREDUMP_ERROR_NO_HANDLER` (`psp2/coredump.h`): no handler is registered.
const SCE_COREDUMP_ERROR_NO_HANDLER: i32 = 0x800A_0001u32 as i32;
/// `SCE_COREDUMP_ERROR_ALREADY_REGISTERED` (`psp2/coredump.h`): a handler is
/// already registered for this process.
const SCE_COREDUMP_ERROR_ALREADY_REGISTERED: i32 = 0x800A_0002u32 as i32;
/// `SCE_COREDUMP_ERROR_NO_USER_DATA` (`psp2/coredump_nounlink.h`): no user-data
/// capture is active.
const SCE_COREDUMP_ERROR_NO_USER_DATA: i32 = 0x800A_0003u32 as i32;

/// Smallest stack the handler thread may be given (`psp2/coredump.h`).
const COREDUMP_HANDLER_MIN_STACK: u32 = 0x1000;

/// int sceCoredumpRegisterCoredumpHandler(SceCoredumpHandler handler,
///     SceSize stack_size, void *handler_arg)
///
/// Register the callback that appends application data to a coredump. The
/// handler runs on a dedicated user thread with the requested stack; FW 3.60
/// waits up to three seconds for it, the target is suspended while it runs, and
/// the callback must not issue ordinary system calls.
///
/// The handler is recorded, not run: a coredump is a crash path, and this engine
/// takes none. What the title can observe - the registration itself, the
/// double-register refusal, the unregister - is all modelled. A non-NULL
/// `handler_arg` is probed for exactly 4 readable bytes at registration time, as
/// the header documents; an unreadable one refuses the registration.
#[hostcall]
pub(super) fn register_coredump_handler(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    handler: Ptr,
    stack_size: u32,
    handler_arg: Ptr,
) -> i32 {
    if handler.is_null()
        || stack_size < COREDUMP_HANDLER_MIN_STACK
        || (!handler_arg.is_null() && ctx.read_bytes(handler_arg.addr(), 4).len() != 4)
    {
        SCE_COREDUMP_ERROR_INVALID
    } else if st.coredump_handler.is_some() {
        SCE_COREDUMP_ERROR_ALREADY_REGISTERED
    } else {
        st.coredump_handler = Some((handler.addr(), stack_size, handler_arg.addr()));
        0
    }
}

/// int sceCoredumpUnregisterCoredumpHandler(void)
///
/// Drop the registered handler. With nothing registered the call reports so
/// rather than succeeding: a title that unregisters twice is told the second
/// time, as on hardware.
#[hostcall]
pub(super) fn unregister_coredump_handler(st: &mut VitaState) -> i32 {
    if st.coredump_handler.take().is_some() {
        0
    } else {
        SCE_COREDUMP_ERROR_NO_HANDLER
    }
}

/// int sceCoredumpWriteUserData(const void *data, SceSize size)
///
/// Append bytes to the current coredump's user-data section, from inside a
/// `SceCoredumpHandler`. All calls by one handler share a 0x4000-byte buffer, and
/// a call that does not fit appends only what fits.
///
/// No coredump path ever runs here, so no user-data capture is ever active, and
/// this always reports that - the header's own error for the case. Returning a
/// byte count would claim bytes were appended to a dump that was never taken.
/// The arguments are not even read: with no capture there is nothing to append
/// to, whatever they point at.
#[hostcall]
pub(super) fn write_user_data(_st: &mut VitaState) -> i32 {
    SCE_COREDUMP_ERROR_NO_USER_DATA
}

// --- SceNp: the offline account surface ---------------------------------------
//
// There is no PSN account and no network here, and the ONE thing every call below has
// in common is that pretending otherwise is worse than refusing: a title handed a
// fabricated ticket, friend list or entitlement acts on it - it unlocks content, or it
// waits for a session that will never arrive. Every call therefore reports the same
// truth the console reports to a signed-out user, which is a path titles do handle.

/// int sceNpGetServiceState(SceNpServiceState *state)
///
/// The account sign-in state, as an out-parameter rather than through the callback
/// `sceNpCheckCallback` pumps. Same answer as that callback carries: SIGNED_OUT.
#[hostcall]
pub(super) fn np_get_service_state(ctx: &mut GuestCtx, _st: &mut VitaState, state: Ptr) -> i32 {
    if !state.is_null() {
        ctx.write_u32(state.addr(), SCE_NP_SERVICE_STATE_SIGNED_OUT);
    }
    0
}

/// int sceNpBasicGetFriendListEntries(SceUInt32 startIndex, SceNpId *npIds,
///     SceUInt32 numEntries, SceUInt32 *retrieved)
///
/// Retrieve friends from the local NpBasic cache. Signed out there is no cache and no
/// friends, so ZERO entries are retrieved - and `retrieved` is written, because it is
/// the loop bound the caller then walks `npIds` with.
#[hostcall]
pub(super) fn np_basic_get_friend_list_entries(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _start: u32,
    _np_ids: Ptr,
    _num: u32,
    retrieved: Ptr,
) -> i32 {
    if !retrieved.is_null() {
        ctx.write_u32(retrieved.addr(), 0);
    }
    0
}

/// int sceNpBasicGetGameJoinablePresence(const SceNpCommunicationId *commId,
///     SceNpBasicJoinablePresence *presence)
///
/// Whether this title's session is joinable by a friend. There is no session, so the
/// presence struct is zeroed (not joinable) rather than left as the caller's stack.
#[hostcall]
pub(super) fn np_basic_get_game_joining_presence(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _comm_id: Ptr,
    presence: Ptr,
) -> i32 {
    if !presence.is_null() {
        // `SceNpBasicJoinablePresence` is a status word plus a 0x80-byte session blob.
        ctx.write_bytes(presence.addr(), &[0u8; 0x84]);
    }
    0
}

/// int sceNpBasicSetInGamePresence(const SceNpBasicInGamePresence *presence)
/// int sceNpBasicUnregisterHandler(void)
///
/// Publishing "what I am doing right now" to friends, and tearing the handler down.
/// Signed out, presence goes nowhere - and it is not an error to set it: the console
/// accepts it and simply has no one to show it to.
#[hostcall]
pub(super) fn np_basic_presence_ok(_st: &mut VitaState) -> i32 {
    0
}

/// int sceNpAuthDestroyRequest(int reqId)
/// Destroying a request that was never created is harmless and succeeds.
#[hostcall]
pub(super) fn np_auth_destroy_request(_st: &mut VitaState) -> i32 {
    0
}

/// The SceNpAuth surface: `CreateStartRequest`, `DestroyRequest`, `GetTicket`,
/// `GetTicketParam`, `GetEntitlementById`, `GetEntitlementIdList`.
///
/// A ticket is a SIGNED assertion from Sony's authentication service that a particular
/// account owns a particular entitlement, and a title hands it to its own server. There
/// is no account, no service and no signing key here - a fabricated ticket would be
/// both a forgery and useless - so every call reports signed-out. The auth block has no
/// sign-in code of its own, so that is the manager's "not signed up": the account a ticket
/// would be issued for is the one missing.
///
/// `DestroyRequest` is the exception: tearing down a request that was never created is
/// harmless, and refusing it would leave a title looping on cleanup.
#[hostcall]
pub(super) fn np_auth_signed_out(_st: &mut VitaState) -> i32 {
    NP_MANAGER_ERROR_SIGNOUT
}

/// int sceNpActivityPostStatus(...)
///
/// Post an entry to the account's activity feed. Posting requires an account, and there
/// is none, so this reports signed-out - nothing leaves the machine, and nothing is invented
/// on the way back. The activity library has no error block of its own; the missing account
/// is the manager's, so is the code.
#[hostcall]
pub(super) fn np_activity_post_status(_st: &mut VitaState) -> i32 {
    NP_MANAGER_ERROR_SIGNOUT
}

// --- SceNpSnsFacebook: the programmatic share requests ------------------------
//
// The Facebook share API is the request half of the sharing the dialog half
// already covers (`DialogFamily::NpSnsFacebook`): a title that linked an account
// through the dialog creates a request, fetches a token for it, and posts. The
// request/response SHAPES are unpublished - no header declares them, no reference
// implements them, and the one public inventory that lists them says outright that
// no credible prototypes were found - so no out-parameter is ever written here:
// writing through a guessed layout could corrupt guest memory. What is modelled
// is the lifecycle a title can observe without one: request ids are allocated and
// tracked, dropping one forgets it, and the token fetch reports signed-out,
// because there is no linked account to fetch a token for. The Facebook library
// has no error block of its own; the missing account is the manager's, so is the
// code - the same reasoning as [`np_activity_post_status`].

/// int sceNpSnsFacebookCreateRequest(...)
///
/// Allocate a share request and hand back its id. Local handle setup, in the
/// same shape as the commerce context creation: it succeeds, because nothing
/// about creating the handle needs an account or a network.
#[hostcall]
pub(super) fn np_sns_facebook_create_request(st: &mut VitaState) -> i32 {
    st.np.facebook_create_request() as i32
}

/// int sceNpSnsFacebookDeleteRequest(SceNpSnsFacebookRequestId requestId)
///
/// Drop a request. The id is forgotten; dropping one that was never issued, or
/// already dropped, is not an error - there is no established code for it, and
/// the request is gone either way.
#[hostcall]
pub(super) fn np_sns_facebook_delete_request(st: &mut VitaState, request_id: u32) -> i32 {
    st.np.facebook_drop_request(request_id);
    0
}

/// int sceNpSnsFacebookAbortRequest(SceNpSnsFacebookRequestId requestId)
///
/// Cancel a request that is still in flight. With no network there is nothing in
/// flight - a request here is only an id in the set - so cancelling it is the same
/// observable act as deleting it: the id is forgotten. An id that was never issued,
/// or already dropped, is not an error, for the same reason as the delete above.
#[hostcall]
pub(super) fn np_sns_facebook_abort_request(st: &mut VitaState, request_id: u32) -> i32 {
    st.np.facebook_drop_request(request_id);
    0
}

/// int sceNpSnsFacebookGetLongAccessToken(...)
///
/// The long-lived access token for a linked Facebook account. No account is
/// linked - the dialog half of this library completes with nothing chosen - so
/// there is no token to fetch, and the call reports signed-out. The
/// out-parameters are left exactly as the caller prepared them: their layout is
/// unpublished, so nothing can be written safely, and a zeroed caller buffer
/// reads as "no token", which is the truth here.
#[hostcall]
pub(super) fn np_sns_facebook_get_long_access_token(_st: &mut VitaState) -> i32 {
    NP_MANAGER_ERROR_SIGNOUT
}

/// int sceNetCtlGetNatInfo(SceNetCtlNatInfo *natinfo)
///
/// The NAT type the console discovered by talking STUN to a server. There is no link to
/// carry that conversation, so there is nothing discovered and this reports NOT_CONNECTED -
/// the same answer [`netctl_inet_get_info`] gives, which it must, since a title that asks
/// both about one interface cannot be told it is down and then handed a NAT type.
///
/// The struct is left UNTOUCHED for the reason that one gives: a written `nat_type` of 0
/// beside an error reads as a real answer to a caller that ignores the return code, and NAT
/// type 1 (open) is the value a title would act on most eagerly.
#[hostcall]
pub(super) fn netctl_get_nat_info(_ctx: &mut GuestCtx, _st: &mut VitaState, _natinfo: Ptr) -> i32 {
    SCE_NET_CTL_ERROR_NOT_CONNECTED
}

/// `SCE_APPUTIL_ERROR_NO_PERMISSION` (`psp2/apputil.h`).
const SCE_APPUTIL_ERROR_NO_PERMISSION: i32 = 0x8010_0605u32 as i32;

/// int sceAppUtilStoreBrowse(const SceAppUtilStoreBrowseParam *param)
///
/// Ask the SHELL to leave the game and open the PS Store at a product - the "buy the full
/// version" button. It is not a request the title itself can carry out: the shell suspends
/// the game, runs the Store app, and resumes it afterwards.
///
/// There is no shell here and no Store, so the switch cannot happen, and this reports
/// NO_PERMISSION - the published AppUtil code for a request the system will not perform for
/// this application. Reporting success would be the damaging answer: the title would believe
/// it had been suspended and is being resumed, and a title that shows a "thanks for your
/// purchase" path on return would take it having sold nothing.
///
/// Said once at `info`, because a button that silently does nothing is worth accounting for
/// when someone asks why the store link is dead.
#[hostcall]
pub(super) fn apputil_store_browse(_st: &mut VitaState, _param: u32) -> i32 {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(
            target: "vitaslop::status",
            "sceAppUtilStoreBrowse: there is no shell to switch to and no PS Store off-console, \
             so the request is refused (SCE_APPUTIL_ERROR_NO_PERMISSION) rather than reported as \
             a store visit that happened"
        );
    }
    SCE_APPUTIL_ERROR_NO_PERMISSION
}

/// `SCE_COMMON_DIALOG_ERROR_NOT_FINISHED`: the dialog has no result to hand over
/// (`psp2/common_dialog.h`).
const SCE_COMMON_DIALOG_ERROR_NOT_FINISHED: i32 = 0x8002_0410u32 as i32;

/// int sceNetCheckDialogGetPS3ConnectInfo(SceNetCheckDialogPS3ConnectInfo *info)
///
/// The net-check dialog can pair the console with a PS3 over ad-hoc; this reads back the
/// details of that pairing. The dialog here completes without connecting to anything (there
/// is no radio and no PS3), so there is no pairing to describe and it reports NOT_FINISHED,
/// which is the dialog library's own code for "there is no result here".
///
/// The info struct is left as the caller prepared it, for the same reason
/// [`netctl_inet_get_info`] leaves its output alone: a zeroed PS3 address is an address.
#[hostcall]
pub(super) fn net_check_dialog_get_ps3_connect_info(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _info: Ptr,
) -> i32 {
    SCE_COMMON_DIALOG_ERROR_NOT_FINISHED
}

// --- SceLibJson: the C++ JSON library (`sce::Json`) ----------------------------
//
// Guest layouts, from the public header (`psp2/json.h`): the member lists there
// are the layout. Sizes are ARM 32-bit (pointers 4, `double`/`int64` 8-aligned).
//
// Value (24 bytes): parent `Value*` @0, null-access callback `cb` @4, payload
// union @8 (bool / int64 / uint64 / double / `String*` / `Array*` / `Object*`),
// `unused[4]` @16, `ValueType` @20 (0 null, 1 bool, 2 int, 3 uint, 4 real,
// 5 string, 6 array, 7 object). The header has no member for the callback's
// userData, so it is kept in `unused` @16: the only spare word, and a field the
// header itself calls unused.
// String (4 bytes): `implData` @0, pointing at a guest block holding the length
// @0, the capacity @4, and the NUL-terminated bytes @8 (`c_str` is impl+8).
// Array (4 bytes): `implData` @0, pointing at count @0, capacity @4, and the
// address of the `Value` elements @8 (24 bytes each).
// Object (4 bytes): `implData` @0, pointing at count @0, capacity @4, and the
// address of the `Pair` elements @8. Pair (32 bytes): key `String` @0,
// `unused[4]` @4, value `Value` @8.
// Array::iterator / Object::iterator (4 bytes): `implData` @0, pointing at the
// container address @0 and the element index @4.
// InitParameter (12 bytes): allocator @0, userData @4, bufSize @8.
// MemAllocator: only a vtable pointer @0; the constructor writes 0 there and
// the derived class overwrites it, as a base constructor leaves it for the
// derived one to set. Initializer has no members.
//
// ABI (ARM AAPCS, Itanium C++): `this` is r0. A method returning a reference
// returns its address in r0. `begin`/`end` return an iterator by value, and a
// class with a user-declared destructor is returned in memory under Itanium, so
// they take the hidden sret pointer in r0 with `this` in r1 and return sret in
// r0. A by-value iterator parameter (`operator!=`) is likewise passed as a
// pointer to a copy, in r1. A 64-bit argument after `this` starts on an even
// register, so `Value(int64_t)` reads its value from r2:r3. `getInteger` and
// `getUInteger` return references, so they return an address in r0, never an
// r0+r1 pair.
//
// Storage: every implementation block lives in guest memory from
// `VitaState::galloc` (the engine bump allocator, no free: destructors are
// no-ops). The `Value`/`String`/`Array`/`Object` shells themselves live where
// the title put them and are read and written through `GuestCtx`. A copied
// value deep-copies its container, so no two guest objects share one block.
// A null source reads as the default of its kind (an empty string, array or
// object, a null value). A null `this` on an int-returning call answers
// `JSON_ERROR_MEM_ALLOC`: this library's error enum has no invalid-argument
// code. The six typed getters can call back into the title (the null-access
// callback), so their dispatch arms are on `FAST_EXCLUDED`: the fast trap
// cannot suspend for a guest call.
//
// Two spellings differ from the header: `clear` and `serialize` are const in
// the export table (and in the NID db) though the header declares them
// non-const, and `Object::operator[]` is non-const as the header says. The
// NIDs decide the dispatch either way; the handlers take `this` in r0 in
// both cases.

/// `SCE_JSON_ERROR_UNLOADED`: the library has not been initialised.
const JSON_ERROR_UNLOADED: i32 = 0x8092_0110u32 as i32;
/// `SCE_JSON_ERROR_LOADED`: the library has already been initialised.
const JSON_ERROR_LOADED: i32 = 0x8092_0111u32 as i32;
/// `SCE_JSON_ERROR_MEM_ALLOC`: internal memory allocation failure.
const JSON_ERROR_MEM_ALLOC: i32 = 0x8092_0102u32 as i32;
/// `SCE_JSON_PARSER_ERROR_EMPTY_BUF`: `InitParameter.bufSize` is 0.
const JSON_ERROR_EMPTY_BUF: i32 = 0x8092_0105u32 as i32;
/// `SCE_JSON_PARSER_ERROR_INVALID_TOKEN`: invalid character in the parsed data.
const JSON_ERROR_INVALID_TOKEN: i32 = 0x8092_0101u32 as i32;

/// `ValueType::NullValue`.
const JSON_TYPE_NULL: u32 = 0;
/// `ValueType::BoolValue`.
const JSON_TYPE_BOOL: u32 = 1;
/// `ValueType::IntValue`.
const JSON_TYPE_INT: u32 = 2;
/// `ValueType::UIntValue`.
const JSON_TYPE_UINT: u32 = 3;
/// `ValueType::RealValue`.
const JSON_TYPE_REAL: u32 = 4;
/// `ValueType::StringValue`.
const JSON_TYPE_STRING: u32 = 5;
/// `ValueType::ArrayValue`.
const JSON_TYPE_ARRAY: u32 = 6;
/// `ValueType::ObjectValue`.
const JSON_TYPE_OBJECT: u32 = 7;

/// Value: parent offset.
const JSON_VALUE_PARENT: u32 = 0;
/// Value: null-access callback offset.
const JSON_VALUE_CB: u32 = 4;
/// Value: payload union offset.
const JSON_VALUE_UNION: u32 = 8;
/// Value: `unused`, holding the null-access callback's userData.
const JSON_VALUE_USER_DATA: u32 = 16;
/// Value: type offset.
const JSON_VALUE_TYPE: u32 = 20;
/// Value: size in bytes.
const JSON_VALUE_SIZE: u32 = 24;
/// Implementation block: length / count offset.
const JSON_IMPL_LEN: u32 = 0;
/// Implementation block: capacity offset.
const JSON_IMPL_CAP: u32 = 4;
/// Implementation block: elements / bytes offset.
const JSON_IMPL_DATA: u32 = 8;
/// Pair: key offset.
const JSON_PAIR_KEY: u32 = 0;
/// Pair: value offset.
const JSON_PAIR_VALUE: u32 = 8;
/// Pair: size in bytes.
const JSON_PAIR_SIZE: u32 = 32;
/// Iterator block: container offset.
const JSON_ITER_CONTAINER: u32 = 0;
/// Iterator block: index offset.
const JSON_ITER_INDEX: u32 = 4;
/// InitParameter: allocator offset.
const JSON_PARAM_ALLOCATOR: u32 = 0;
/// InitParameter: userData offset.
const JSON_PARAM_USER_DATA: u32 = 4;
/// InitParameter: bufSize offset.
const JSON_PARAM_BUF_SIZE: u32 = 8;
/// Longest C string read from the guest (a key or a `const char*` argument).
const JSON_MAX_CSTR: usize = 1 << 20;
/// Deepest nesting the parser and the guest-tree walks follow; deeper input is
/// refused rather than recursed without bound.
const JSON_MAX_DEPTH: usize = 256;
/// Longest guest string `json_string_bytes` ever copies: a guest-controlled
/// length past this is truncated, so one crafted string cannot make the host
/// allocate the whole guest memory per call.
const JSON_MAX_STRING_BYTES: usize = 1 << 20;

/// `base + off` as a guest address, or None when it wraps past the end of
/// the guest address space.
fn json_addr(base: u32, off: u32) -> Option<u32> {
    base.checked_add(off)
}

/// Guest-element address `base + i * size`, or None when it wraps.
fn json_elem_addr(base: u32, i: u32, size: u32) -> Option<u32> {
    u32::try_from(base as u64 + i as u64 * size as u64).ok()
}

/// Whether `[base, base + count * size)` lies inside the provisioned guest
/// region. An empty range is always fine.
fn json_elems_in_guest(ctx: &GuestCtx, base: u32, count: u32, size: u32) -> bool {
    if count == 0 {
        return true;
    }
    let start = base as u64;
    let Some(end) = start.checked_add(count as u64 * size as u64) else {
        return false;
    };
    start >= ctx.base as u64 && end <= ctx.base as u64 + ctx.mem.len() as u64
}

/// A validated array span: (count, cap, elems). None when the block is
/// corrupt: count past capacity, or the element range outside guest memory.
/// A block the library itself built always validates; only a hand-crafted
/// block can fail it.
fn json_array_span(ctx: &GuestCtx, imp: u32) -> Option<(u32, u32, u32)> {
    let count = ctx.read_u32(json_addr(imp, JSON_IMPL_LEN)?);
    let cap = ctx.read_u32(json_addr(imp, JSON_IMPL_CAP)?);
    let elems = ctx.read_u32(json_addr(imp, JSON_IMPL_DATA)?);
    if count > cap || !json_elems_in_guest(ctx, elems, count, JSON_VALUE_SIZE) {
        return None;
    }
    Some((count, cap, elems))
}

/// A validated object span: (count, cap, pairs), as `json_array_span`.
fn json_object_span(ctx: &GuestCtx, imp: u32) -> Option<(u32, u32, u32)> {
    let count = ctx.read_u32(json_addr(imp, JSON_IMPL_LEN)?);
    let cap = ctx.read_u32(json_addr(imp, JSON_IMPL_CAP)?);
    let pairs = ctx.read_u32(json_addr(imp, JSON_IMPL_DATA)?);
    if count > cap || !json_elems_in_guest(ctx, pairs, count, JSON_PAIR_SIZE) {
        return None;
    }
    Some((count, cap, pairs))
}

/// SceLibJson's library state: what `Initializer::initialize` was given.
#[derive(Default)]
pub struct JsonState {
    initialized: bool,
    allocator: u32,
    user_data: u32,
    buf_size: u32,
    /// The shared empty cells the wrong-type getters and the miss paths hand
    /// back, allocated once on first use and kept for the run. The bump
    /// allocator never reclaims guest heap, so a fresh cell per call would
    /// leak one small block per call forever; one cell per kind bounds that
    /// to six blocks per process. A guest that writes through the const
    /// reference poisons later reads, as writing through any const reference
    /// would; nothing in the engine writes through them.
    shared_zero_cell: u32,
    shared_empty_value: u32,
    shared_empty_string: u32,
    shared_empty_array: u32,
    shared_empty_object: u32,
    shared_empty_pair: u32,
}

/// A JSON value, host-side: the shape `Parser::parse` builds and
/// `Value::serialize` renders. No guest addresses in it, so the parser and
/// the serializer are testable without a guest.
#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Real(f64),
    Str(String),
    Arr(Vec<JsonValue>),
    Obj(Vec<(String, JsonValue)>),
}

/// Render a value as compact JSON text.
fn json_serialize(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Int(n) => out.push_str(&n.to_string()),
        JsonValue::UInt(n) => out.push_str(&n.to_string()),
        JsonValue::Real(x) => json_push_real(*x, out),
        JsonValue::Str(s) => json_push_string(s, out),
        JsonValue::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_serialize(item, out);
            }
            out.push(']');
        }
        JsonValue::Obj(pairs) => {
            out.push('{');
            for (i, (k, item)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_push_string(k, out);
                out.push(':');
                json_serialize(item, out);
            }
            out.push('}');
        }
    }
}

/// The string representation `Value::toString` writes: a string value as
/// itself, anything else as its JSON text.
fn json_to_string(v: &JsonValue, out: &mut String) {
    match v {
        JsonValue::Str(s) => out.push_str(s),
        _ => json_serialize(v, out),
    }
}

/// A real number as JSON text: shortest round-trip form, always with a point
/// or exponent so it re-parses as a real rather than an integer. A non-finite
/// value has no JSON form and renders as null.
fn json_push_real(x: f64, out: &mut String) {
    if !x.is_finite() {
        out.push_str("null");
        return;
    }
    let s = format!("{x}");
    out.push_str(&s);
    if !s.contains(['.', 'e', 'E']) {
        out.push_str(".0");
    }
}

/// A string as JSON text, quoted and escaped; non-ASCII bytes pass through.
fn json_push_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// The JSON reader: objects, arrays, strings with escapes and `\u` pairs,
/// numbers (integral when they fit, real otherwise), `true`/`false`/`null`.
/// Duplicate object keys keep the last value. Anything malformed, or nested
/// past `JSON_MAX_DEPTH`, is an error, never a partial value.
struct JsonParser<'a> {
    text: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(text: &str) -> Result<JsonValue, ()> {
        let mut p = JsonParser {
            text: text.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let v = p.value(0)?;
        p.skip_ws();
        if p.pos != p.text.len() {
            return Err(());
        }
        Ok(v)
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek();
        if b.is_some() {
            self.pos += 1;
        }
        b
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, b: u8) -> Result<(), ()> {
        if self.bump() == Some(b) {
            Ok(())
        } else {
            Err(())
        }
    }

    fn lit(&mut self, s: &str) -> Result<(), ()> {
        if self.text[self.pos..].starts_with(s.as_bytes()) {
            self.pos += s.len();
            Ok(())
        } else {
            Err(())
        }
    }

    fn value(&mut self, depth: usize) -> Result<JsonValue, ()> {
        if depth > JSON_MAX_DEPTH {
            return Err(());
        }
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(JsonValue::Str(self.string()?)),
            Some(b't') => {
                self.lit("true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.lit("false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.lit("null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            _ => Err(()),
        }
    }

    fn object(&mut self, depth: usize) -> Result<JsonValue, ()> {
        self.expect(b'{')?;
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(());
            }
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let v = self.value(depth + 1)?;
            match pairs.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = v,
                None => pairs.push((key, v)),
            }
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(()),
            }
        }
        Ok(JsonValue::Obj(pairs))
    }

    fn array(&mut self, depth: usize) -> Result<JsonValue, ()> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Arr(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(()),
            }
        }
        Ok(JsonValue::Arr(items))
    }

    fn string(&mut self) -> Result<String, ()> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let b = self.bump().ok_or(())?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = self.bump().ok_or(())?;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let cp = self.hex4()?;
                            if (0xD800..0xDC00).contains(&cp) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(());
                                }
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(());
                                }
                                let c = 0x1_0000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                out.push(char::from_u32(c).ok_or(())?);
                            } else if (0xDC00..0xE000).contains(&cp) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(cp).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                }
                0x00..=0x1F => return Err(()),
                _ => {
                    // Raw UTF-8: the whole input was validated up front, so
                    // copy the sequence this leading byte starts.
                    let n = json_utf8_len(b);
                    let start = self.pos - 1;
                    let end = start + n;
                    if end > self.text.len() {
                        return Err(());
                    }
                    let s = std::str::from_utf8(&self.text[start..end]).map_err(|_| ())?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, ()> {
        let mut v = 0u32;
        for _ in 0..4 {
            let b = self.bump().ok_or(())?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(()),
            };
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn number(&mut self) -> Result<JsonValue, ()> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(()),
        }
        let mut is_real = false;
        if self.peek() == Some(b'.') {
            is_real = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_real = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let tok = std::str::from_utf8(&self.text[start..self.pos]).map_err(|_| ())?;
        if is_real {
            let x: f64 = tok.parse().map_err(|_| ())?;
            if !x.is_finite() {
                return Err(());
            }
            Ok(JsonValue::Real(x))
        } else if let Ok(n) = tok.parse::<i64>() {
            Ok(JsonValue::Int(n))
        } else if let Ok(n) = tok.parse::<u64>() {
            Ok(JsonValue::UInt(n))
        } else {
            let x: f64 = tok.parse().map_err(|_| ())?;
            if !x.is_finite() {
                return Err(());
            }
            Ok(JsonValue::Real(x))
        }
    }
}

/// Length of the UTF-8 sequence a leading byte starts.
fn json_utf8_len(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b < 0xE0 {
        2
    } else if b < 0xF0 {
        3
    } else {
        4
    }
}

/// The payload union of the value at `at` (0 for a null address).
fn json_value_union_u64(ctx: &GuestCtx, at: u32) -> u64 {
    if at == 0 {
        return 0;
    }
    let Some(lo_at) = json_addr(at, JSON_VALUE_UNION) else {
        return 0;
    };
    let Some(hi_at) = json_addr(at, JSON_VALUE_UNION + 4) else {
        return 0;
    };
    let lo = ctx.read_u32(lo_at) as u64;
    let hi = ctx.read_u32(hi_at) as u64;
    lo | (hi << 32)
}

/// The type of the value at `at` (null for a null address or a bad type).
fn json_value_type(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        return JSON_TYPE_NULL;
    }
    let Some(ty_at) = json_addr(at, JSON_VALUE_TYPE) else {
        return JSON_TYPE_NULL;
    };
    match ctx.read_u32(ty_at) {
        t @ 0..=7 => t,
        _ => JSON_TYPE_NULL,
    }
}

/// Zero the 24 bytes of a value: a null value with no parent and no callback.
fn json_init_value(ctx: &mut GuestCtx, at: u32) {
    if at.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    ctx.write_bytes(at, &[0u8; JSON_VALUE_SIZE as usize]);
}

/// The bytes of the string at `at` (empty for a null address or no impl).
fn json_string_bytes(ctx: &GuestCtx, at: u32) -> Vec<u8> {
    if at == 0 {
        return Vec::new();
    }
    let imp = ctx.read_u32(at);
    if imp == 0 {
        return Vec::new();
    }
    let Some(len_at) = json_addr(imp, JSON_IMPL_LEN) else {
        return Vec::new();
    };
    let Some(data_at) = json_addr(imp, JSON_IMPL_DATA) else {
        return Vec::new();
    };
    let len = (ctx.read_u32(len_at) as usize).min(JSON_MAX_STRING_BYTES);
    ctx.read_bytes(data_at, len)
}

/// The text of the string at `at`.
fn json_string_text(ctx: &GuestCtx, at: u32) -> String {
    String::from_utf8_lossy(&json_string_bytes(ctx, at)).into_owned()
}

/// The length of the string at `at`.
fn json_string_len(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        return 0;
    }
    let imp = ctx.read_u32(at);
    if imp == 0 {
        0
    } else {
        match json_addr(imp, JSON_IMPL_LEN) {
            Some(len_at) => ctx.read_u32(len_at),
            None => 0,
        }
    }
}

/// A fresh string implementation holding `bytes`, or 0 when the guest heap
/// is exhausted (the string then reads as empty).
fn json_alloc_string(ctx: &mut GuestCtx, st: &mut VitaState, bytes: &[u8]) -> u32 {
    let Ok(total) = u32::try_from(bytes.len() as u64 + JSON_IMPL_DATA as u64 + 1) else {
        return 0;
    };
    let imp = st.galloc(total, 4);
    if imp == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, bytes.len() as u32);
    ctx.write_u32(imp + JSON_IMPL_CAP, bytes.len() as u32 + 1);
    ctx.write_bytes(imp + JSON_IMPL_DATA, bytes);
    ctx.write_bytes(imp + JSON_IMPL_DATA + bytes.len() as u32, &[0]);
    imp
}

/// Set the string at `at` to `bytes`. False when the guest heap is
/// exhausted (the string then reads as empty): a caller writing a key must
/// fail on false rather than keep a keyless pair.
fn json_set_string(ctx: &mut GuestCtx, st: &mut VitaState, at: u32, bytes: &[u8]) -> bool {
    let imp = json_alloc_string(ctx, st, bytes);
    ctx.write_u32(at, imp);
    imp != 0
}

/// The array implementation behind the array at `at` (0 for none).
fn json_array_impl(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        0
    } else {
        ctx.read_u32(at)
    }
}

/// The element count of the array at `at`.
fn json_array_count(ctx: &GuestCtx, at: u32) -> u32 {
    let imp = json_array_impl(ctx, at);
    if imp == 0 {
        0
    } else {
        match json_addr(imp, JSON_IMPL_LEN) {
            Some(len_at) => ctx.read_u32(len_at),
            None => 0,
        }
    }
}

/// A fresh array implementation with room for `cap` values, or 0.
fn json_alloc_array(ctx: &mut GuestCtx, st: &mut VitaState, cap: u32) -> u32 {
    let imp = st.galloc(12, 4);
    if imp == 0 {
        return 0;
    }
    let elems = if cap == 0 {
        0
    } else {
        match cap.checked_mul(JSON_VALUE_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return 0,
        }
    };
    if cap != 0 && elems == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, 0);
    ctx.write_u32(imp + JSON_IMPL_CAP, cap);
    ctx.write_u32(imp + JSON_IMPL_DATA, elems);
    imp
}

/// The object implementation behind the object at `at` (0 for none).
fn json_object_impl(ctx: &GuestCtx, at: u32) -> u32 {
    if at == 0 {
        0
    } else {
        ctx.read_u32(at)
    }
}

/// The pair count of the object at `at`.
fn json_object_count(ctx: &GuestCtx, at: u32) -> u32 {
    let imp = json_object_impl(ctx, at);
    if imp == 0 {
        0
    } else {
        match json_addr(imp, JSON_IMPL_LEN) {
            Some(len_at) => ctx.read_u32(len_at),
            None => 0,
        }
    }
}

/// A fresh object implementation with room for `cap` pairs, or 0.
fn json_alloc_object(ctx: &mut GuestCtx, st: &mut VitaState, cap: u32) -> u32 {
    let imp = st.galloc(12, 4);
    if imp == 0 {
        return 0;
    }
    let pairs = if cap == 0 {
        0
    } else {
        match cap.checked_mul(JSON_PAIR_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return 0,
        }
    };
    if cap != 0 && pairs == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, 0);
    ctx.write_u32(imp + JSON_IMPL_CAP, cap);
    ctx.write_u32(imp + JSON_IMPL_DATA, pairs);
    imp
}

/// The (container, index) an iterator at `at` names (nowhere for none).
fn json_iter_pos(ctx: &GuestCtx, at: u32) -> (u32, u32) {
    if at == 0 {
        return (0, 0);
    }
    let imp = ctx.read_u32(at);
    if imp == 0 {
        return (0, 0);
    }
    let Some(container_at) = json_addr(imp, JSON_ITER_CONTAINER) else {
        return (0, 0);
    };
    let Some(index_at) = json_addr(imp, JSON_ITER_INDEX) else {
        return (0, 0);
    };
    (
        ctx.read_u32(container_at),
        ctx.read_u32(index_at),
    )
}

/// A fresh iterator block naming (`container`, `index`), or 0.
fn json_alloc_iter(ctx: &mut GuestCtx, st: &mut VitaState, container: u32, index: u32) -> u32 {
    let imp = st.galloc(8, 4);
    if imp == 0 {
        return 0;
    }
    ctx.write_u32(imp + JSON_ITER_CONTAINER, container);
    ctx.write_u32(imp + JSON_ITER_INDEX, index);
    imp
}

/// A fresh empty value object, or 0: what a lookup that finds nothing hands
/// back, so the caller gets a null value rather than a null pointer.
fn json_empty_value(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let v = st.galloc(JSON_VALUE_SIZE, 8);
    if v != 0 {
        json_init_value(ctx, v);
    }
    v
}

/// A fresh empty pair object, or 0.
fn json_empty_pair(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let p = st.galloc(JSON_PAIR_SIZE, 8);
    if p != 0 && !json_init_pair(ctx, st, p, b"") {
        return 0;
    }
    p
}

/// Set a pair slot: `key`, an empty value. False when the slot is
/// unaddressable or the key cannot be allocated.
fn json_init_pair(ctx: &mut GuestCtx, st: &mut VitaState, slot: u32, key: &[u8]) -> bool {
    if slot.checked_add(JSON_PAIR_SIZE).is_none() {
        return false;
    }
    if !json_set_string(ctx, st, slot + JSON_PAIR_KEY, key) {
        return false;
    }
    ctx.write_u32(slot + 4, 0);
    json_init_value(ctx, slot + JSON_PAIR_VALUE);
    true
}

/// Copy one pair: the key is deep-copied, the value is copied whole. False
/// when a slot is unaddressable or the key cannot be allocated.
fn json_copy_pair(ctx: &mut GuestCtx, st: &mut VitaState, dst: u32, src: u32, depth: usize) -> bool {
    if dst.checked_add(JSON_PAIR_SIZE).is_none()
        || src.checked_add(JSON_PAIR_SIZE).is_none()
    {
        return false;
    }
    let key = json_string_bytes(ctx, src + JSON_PAIR_KEY);
    if !json_set_string(ctx, st, dst + JSON_PAIR_KEY, &key) {
        return false;
    }
    ctx.write_u32(dst + 4, ctx.read_u32(src + 4));
    json_copy_value(ctx, st, dst + JSON_PAIR_VALUE, src + JSON_PAIR_VALUE, depth, false);
    true
}

/// Deep-copy the string at `src` (empty for a null address), as a fresh
/// string object (a 4-byte object over a fresh impl).
fn json_copy_string_obj(ctx: &mut GuestCtx, st: &mut VitaState, src: u32) -> u32 {
    let bytes = json_string_bytes(ctx, src);
    let imp = json_alloc_string(ctx, st, &bytes);
    if imp == 0 {
        return 0;
    }
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    ctx.write_u32(obj, imp);
    obj
}

/// Deep-copy the array at `src` (empty for a null address), as a fresh impl.
fn json_copy_array_impl(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    if depth > JSON_MAX_DEPTH {
        return json_alloc_array(ctx, st, 0);
    }
    let Some((count, _cap, src_elems)) =
        json_array_span(ctx, json_array_impl(ctx, src))
    else {
        return 0;
    };
    let imp = json_alloc_array(ctx, st, count);
    if imp == 0 {
        return 0;
    }
    let dst_elems = ctx.read_u32(imp + JSON_IMPL_DATA);
    for i in 0..count {
        let Some(dst_at) = json_elem_addr(dst_elems, i, JSON_VALUE_SIZE) else {
            return 0;
        };
        let Some(src_at) = json_elem_addr(src_elems, i, JSON_VALUE_SIZE) else {
            return 0;
        };
        json_copy_value(
            ctx,
            st,
            dst_at,
            src_at,
            depth + 1,
            false,
        );
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, count);
    imp
}

/// Deep-copy the array at `src`, as a fresh array object (a 4-byte object
/// over a fresh impl).
fn json_copy_array_obj(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    let imp = json_copy_array_impl(ctx, st, src, depth);
    if imp == 0 {
        return 0;
    }
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    ctx.write_u32(obj, imp);
    obj
}

/// Deep-copy the object at `src` (empty for a null address), as a fresh impl.
fn json_copy_object_impl(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    if depth > JSON_MAX_DEPTH {
        return json_alloc_object(ctx, st, 0);
    }
    let Some((count, _cap, src_pairs)) =
        json_object_span(ctx, json_object_impl(ctx, src))
    else {
        return 0;
    };
    let imp = json_alloc_object(ctx, st, count);
    if imp == 0 {
        return 0;
    }
    let dst_pairs = ctx.read_u32(imp + JSON_IMPL_DATA);
    for i in 0..count {
        let Some(dst_at) = json_elem_addr(dst_pairs, i, JSON_PAIR_SIZE) else {
            return 0;
        };
        let Some(src_at) = json_elem_addr(src_pairs, i, JSON_PAIR_SIZE) else {
            return 0;
        };
        if !json_copy_pair(ctx, st, dst_at, src_at, depth + 1) {
            return 0;
        }
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, count);
    imp
}

/// Deep-copy the object at `src`, as a fresh object object (a 4-byte object
/// over a fresh impl).
fn json_copy_object_obj(ctx: &mut GuestCtx, st: &mut VitaState, src: u32, depth: usize) -> u32 {
    let imp = json_copy_object_impl(ctx, st, src, depth);
    if imp == 0 {
        return 0;
    }
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    ctx.write_u32(obj, imp);
    obj
}

/// Point every element of the array at `array` at `parent`.
fn json_set_array_parents(ctx: &mut GuestCtx, array: u32, parent: u32) {
    let Some((count, _cap, elems)) =
        json_array_span(ctx, json_array_impl(ctx, array))
    else {
        return;
    };
    for i in 0..count {
        let Some(at) = json_elem_addr(elems, i, JSON_VALUE_SIZE)
            .and_then(|a| json_addr(a, JSON_VALUE_PARENT))
        else {
            return;
        };
        ctx.write_u32(at, parent);
    }
}

/// Point every pair value of the object at `object` at `parent`.
fn json_set_object_parents(ctx: &mut GuestCtx, object: u32, parent: u32) {
    let Some((count, _cap, pairs)) =
        json_object_span(ctx, json_object_impl(ctx, object))
    else {
        return;
    };
    for i in 0..count {
        let Some(at) = json_elem_addr(pairs, i, JSON_PAIR_SIZE)
            .and_then(|a| json_addr(a, JSON_PAIR_VALUE + JSON_VALUE_PARENT))
        else {
            return;
        };
        ctx.write_u32(at, parent);
    }
}

/// Copy the value at `src` into `dst`, deep-copying a container. With
/// `keep_identity` the destination keeps its own parent, callback and
/// userData (assignment); without it those come from the source (copy
/// construction). A container adopted here points its children at `dst`.
fn json_copy_value(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    dst: u32,
    src: u32,
    depth: usize,
    keep_identity: bool,
) {
    if dst == 0 || dst == src {
        return;
    }
    if dst.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    if src == 0 || depth > JSON_MAX_DEPTH {
        json_init_value(ctx, dst);
        return;
    }
    if src.checked_add(JSON_VALUE_SIZE).is_none() {
        json_init_value(ctx, dst);
        return;
    }
    let ty = json_value_type(ctx, src);
    let union = json_value_union_u64(ctx, src);
    match ty {
        JSON_TYPE_STRING => {
            let obj = json_copy_string_obj(ctx, st, union as u32);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(dst + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
        JSON_TYPE_ARRAY => {
            let obj = json_copy_array_obj(ctx, st, union as u32, depth + 1);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(dst + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
            json_set_array_parents(ctx, obj, dst);
        }
        JSON_TYPE_OBJECT => {
            let obj = json_copy_object_obj(ctx, st, union as u32, depth + 1);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(dst + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
            json_set_object_parents(ctx, obj, dst);
        }
        _ => {
            ctx.write_bytes(dst + JSON_VALUE_UNION, &union.to_le_bytes());
            ctx.write_u32(dst + JSON_VALUE_TYPE, ty);
        }
    }
    if !keep_identity {
        ctx.write_u32(dst + JSON_VALUE_PARENT, ctx.read_u32(src + JSON_VALUE_PARENT));
        ctx.write_u32(dst + JSON_VALUE_CB, ctx.read_u32(src + JSON_VALUE_CB));
        ctx.write_u32(
            dst + JSON_VALUE_USER_DATA,
            ctx.read_u32(src + JSON_VALUE_USER_DATA),
        );
    }
}

/// Read the guest value at `at` into the host model.
fn json_read_value(ctx: &GuestCtx, at: u32, depth: usize) -> JsonValue {
    if at == 0 || depth > JSON_MAX_DEPTH {
        return JsonValue::Null;
    }
    match json_value_type(ctx, at) {
        JSON_TYPE_BOOL => JsonValue::Bool(ctx.read_u32(at + JSON_VALUE_UNION) != 0),
        JSON_TYPE_INT => JsonValue::Int(json_value_union_u64(ctx, at) as i64),
        JSON_TYPE_UINT => JsonValue::UInt(json_value_union_u64(ctx, at)),
        JSON_TYPE_REAL => JsonValue::Real(f64::from_bits(json_value_union_u64(ctx, at))),
        JSON_TYPE_STRING => {
            JsonValue::Str(json_string_text(ctx, json_value_union_u64(ctx, at) as u32))
        }
        JSON_TYPE_ARRAY => {
            let arr = json_value_union_u64(ctx, at) as u32;
            let Some((count, _cap, elems)) =
                json_array_span(ctx, json_array_impl(ctx, arr))
            else {
                return JsonValue::Null;
            };
            let mut items = Vec::new();
            for i in 0..count {
                let Some(ea) = json_elem_addr(elems, i, JSON_VALUE_SIZE) else {
                    return JsonValue::Null;
                };
                items.push(json_read_value(ctx, ea, depth + 1));
            }
            JsonValue::Arr(items)
        }
        JSON_TYPE_OBJECT => {
            let obj = json_value_union_u64(ctx, at) as u32;
            let Some((count, _cap, pairs)) =
                json_object_span(ctx, json_object_impl(ctx, obj))
            else {
                return JsonValue::Null;
            };
            let mut out = Vec::new();
            for i in 0..count {
                let Some(pair) = json_elem_addr(pairs, i, JSON_PAIR_SIZE) else {
                    return JsonValue::Null;
                };
                let key = json_string_text(ctx, pair + JSON_PAIR_KEY);
                let Some(val_at) = json_addr(pair, JSON_PAIR_VALUE) else {
                    return JsonValue::Null;
                };
                let value = json_read_value(ctx, val_at, depth + 1);
                out.push((key, value));
            }
            JsonValue::Obj(out)
        }
        _ => JsonValue::Null,
    }
}

/// Write the host model into the guest value at `at`, with `parent` as its
/// parent and no callback. False when the guest heap is exhausted (the value
/// is then left partly written).
fn json_write_value(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    at: u32,
    v: &JsonValue,
    parent: u32,
    depth: usize,
) -> bool {
    if at == 0 {
        return false;
    }
    if at.checked_add(JSON_VALUE_SIZE).is_none() {
        return false;
    }
    if depth > JSON_MAX_DEPTH {
        json_init_value(ctx, at);
        return true;
    }
    match v {
        JsonValue::Null => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &0u64.to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_NULL);
        }
        JsonValue::Bool(b) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &(*b as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_BOOL);
        }
        JsonValue::Int(n) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &(*n as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_INT);
        }
        JsonValue::UInt(n) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &n.to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_UINT);
        }
        JsonValue::Real(x) => {
            ctx.write_bytes(at + JSON_VALUE_UNION, &x.to_bits().to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_REAL);
        }
        JsonValue::Str(s) => {
            let imp = json_alloc_string(ctx, st, s.as_bytes());
            if imp == 0 {
                return false;
            }
            let obj = st.galloc(4, 4);
            if obj == 0 {
                return false;
            }
            ctx.write_u32(obj, imp);
            ctx.write_bytes(at + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
        JsonValue::Arr(items) => {
            let imp = json_alloc_array(ctx, st, items.len() as u32);
            if imp == 0 {
                return false;
            }
            let obj = st.galloc(4, 4);
            if obj == 0 {
                return false;
            }
            ctx.write_u32(obj, imp);
            let elems = ctx.read_u32(imp + JSON_IMPL_DATA);
            for (i, item) in items.iter().enumerate() {
                let Some(ea) = json_elem_addr(elems, i as u32, JSON_VALUE_SIZE) else {
                    return false;
                };
                if !json_write_value(ctx, st, ea, item, at, depth + 1) {
                    return false;
                }
            }
            ctx.write_u32(imp + JSON_IMPL_LEN, items.len() as u32);
            ctx.write_bytes(at + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
        }
        JsonValue::Obj(pairs) => {
            let imp = json_alloc_object(ctx, st, pairs.len() as u32);
            if imp == 0 {
                return false;
            }
            let obj = st.galloc(4, 4);
            if obj == 0 {
                return false;
            }
            ctx.write_u32(obj, imp);
            let dst_pairs = ctx.read_u32(imp + JSON_IMPL_DATA);
            for (i, (k, item)) in pairs.iter().enumerate() {
                let Some(slot) = json_elem_addr(dst_pairs, i as u32, JSON_PAIR_SIZE) else {
                    return false;
                };
                if !json_set_string(ctx, st, slot + JSON_PAIR_KEY, k.as_bytes()) {
                    return false;
                }
                ctx.write_u32(slot + 4, 0);
                let Some(val_at) = json_addr(slot, JSON_PAIR_VALUE) else {
                    return false;
                };
                if !json_write_value(ctx, st, val_at, item, at, depth + 1) {
                    return false;
                }
            }
            ctx.write_u32(imp + JSON_IMPL_LEN, pairs.len() as u32);
            ctx.write_bytes(at + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(at + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
        }
    }
    ctx.write_u32(at + JSON_VALUE_PARENT, parent);
    ctx.write_u32(at + JSON_VALUE_CB, 0);
    ctx.write_u32(at + JSON_VALUE_USER_DATA, 0);
    true
}

/// The address of the pair value with `key` in the object at `obj`, if any.
fn json_object_find(ctx: &GuestCtx, obj: u32, key: &[u8]) -> Option<u32> {
    let (count, _cap, pairs) = json_object_span(ctx, json_object_impl(ctx, obj))?;
    for i in 0..count {
        let pair = json_elem_addr(pairs, i, JSON_PAIR_SIZE)?;
        if json_string_bytes(ctx, pair + JSON_PAIR_KEY) == key {
            return json_addr(pair, JSON_PAIR_VALUE);
        }
    }
    None
}

/// Insert a null pair with `key` into the object at `obj`, growing it, and
/// return the new pair value's address (0 when the guest heap is exhausted
/// or the object is corrupt).
fn json_object_insert(ctx: &mut GuestCtx, st: &mut VitaState, obj: u32, key: &[u8]) -> u32 {
    let mut imp = json_object_impl(ctx, obj);
    if imp == 0 {
        imp = json_alloc_object(ctx, st, 0);
        if imp == 0 {
            return 0;
        }
        ctx.write_u32(obj, imp);
    }
    let Some((count, cap, pairs)) = json_object_span(ctx, imp) else {
        return 0;
    };
    let mut pairs = pairs;
    if count >= cap {
        let ncap = if cap == 0 {
            4
        } else {
            let Some(n) = cap.checked_mul(2) else {
                return 0;
            };
            n
        };
        let npairs = match ncap.checked_mul(JSON_PAIR_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return 0,
        };
        if npairs == 0 {
            return 0;
        }
        for i in 0..count {
            let Some(dst_at) = json_elem_addr(npairs, i, JSON_PAIR_SIZE) else {
                return 0;
            };
            let Some(src_at) = json_elem_addr(pairs, i, JSON_PAIR_SIZE) else {
                return 0;
            };
            if !json_copy_pair(ctx, st, dst_at, src_at, 0) {
                return 0;
            }
        }
        ctx.write_u32(imp + JSON_IMPL_CAP, ncap);
        ctx.write_u32(imp + JSON_IMPL_DATA, npairs);
        pairs = npairs;
    }
    let Some(slot) = json_elem_addr(pairs, count, JSON_PAIR_SIZE) else {
        return 0;
    };
    if !json_init_pair(ctx, st, slot, key) {
        return 0;
    }
    ctx.write_u32(imp + JSON_IMPL_LEN, count + 1);
    json_addr(slot, JSON_PAIR_VALUE).unwrap_or_default()
}

/// Run the null-access callback of the value at `at` for a `wanted` type:
/// the callback returns the replacement value's address, or 0 when there is
/// no callback or the call is still running (check `guest_call_pending`).
/// The read comes first and the call after, so a replay repeats nothing.
fn json_null_access(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    at: u32,
    wanted: u32,
) -> u32 {
    let Some(cb_at) = json_addr(at, JSON_VALUE_CB) else {
        return 0;
    };
    let cb = ctx.read_u32(cb_at);
    if cb == 0 {
        return 0;
    }
    let parent = json_addr(at, JSON_VALUE_PARENT).map_or(0, |p| ctx.read_u32(p));
    let user_data = json_addr(at, JSON_VALUE_USER_DATA).map_or(0, |p| ctx.read_u32(p));
    let call = GuestCall {
        entry: cb,
        args: vec![wanted, parent, user_data],
    };
    match st.call_guest(call, None) {
        Some(r) => r.r0,
        None => 0,
    }
}

/// A guest cell holding zero: what a typed getter on a wrong-typed value
/// refers to (0 when the guest heap is exhausted).
fn json_zero_cell(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let cell = st.galloc(8, 8);
    if cell != 0 {
        ctx.write_bytes(cell, &0u64.to_le_bytes());
    }
    cell
}

/// The one zero cell the wrong-type numeric getters hand back, allocated
/// once (see the `JsonState` fields).
fn json_shared_zero_cell(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_zero_cell == 0 {
        st.json.shared_zero_cell = json_zero_cell(ctx, st);
    }
    st.json.shared_zero_cell
}

/// The one empty value the miss paths hand back, allocated once (see the
/// `JsonState` fields).
fn json_shared_empty_value(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_value == 0 {
        st.json.shared_empty_value = json_empty_value(ctx, st);
    }
    st.json.shared_empty_value
}

/// The one empty string object the wrong-type string getter hands back,
/// allocated once (see the `JsonState` fields).
fn json_shared_empty_string_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_string == 0 {
        st.json.shared_empty_string = json_empty_string_obj(ctx, st);
    }
    st.json.shared_empty_string
}

/// The one empty array object the wrong-type array getter hands back,
/// allocated once (see the `JsonState` fields).
fn json_shared_empty_array_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_array == 0 {
        st.json.shared_empty_array = json_empty_array_obj(ctx, st);
    }
    st.json.shared_empty_array
}

/// The one empty object object the wrong-type object getter hands back,
/// allocated once (see the `JsonState` fields).
fn json_shared_empty_object_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_object == 0 {
        st.json.shared_empty_object = json_empty_object_obj(ctx, st);
    }
    st.json.shared_empty_object
}

/// The one empty pair the object-iterator miss path hands back, allocated
/// once (see the `JsonState` fields).
fn json_shared_empty_pair(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    if st.json.shared_empty_pair == 0 {
        st.json.shared_empty_pair = json_empty_pair(ctx, st);
    }
    st.json.shared_empty_pair
}

/// A fresh empty string object, or 0.
fn json_empty_string_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    let _ = json_set_string(ctx, st, obj, b"");
    obj
}

/// A fresh empty array object, or 0.
fn json_empty_array_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    let imp = json_alloc_array(ctx, st, 0);
    ctx.write_u32(obj, imp);
    obj
}

/// A fresh empty object object, or 0.
fn json_empty_object_obj(ctx: &mut GuestCtx, st: &mut VitaState) -> u32 {
    let obj = st.galloc(4, 4);
    if obj == 0 {
        return 0;
    }
    let imp = json_alloc_object(ctx, st, 0);
    ctx.write_u32(obj, imp);
    obj
}

/// `MemAllocator::MemAllocator()`: the base constructor only clears the
/// vtable slot; the derived class overwrites it.
#[hostcall]
pub(super) fn json_mem_allocator_ctor(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        ctx.write_u32(this.addr(), 0);
    }
    this
}

/// `MemAllocator::~MemAllocator()`: the base owns nothing here.
#[hostcall]
pub(super) fn json_mem_allocator_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `MemAllocator::notifyError(int, SceSize, void*)`: the base definition
/// prints the error; here it is logged and nothing else happens.
#[hostcall]
pub(super) fn json_mem_allocator_notify_error(
    _ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _this: Ptr,
    code: i32,
    size: u32,
    _user_data: Ptr,
) {
    tracing::warn!(
        target: "vitaslop::json",
        code,
        size,
        "MemAllocator::notifyError"
    );
}

/// `Initializer::Initializer()`: no members to set up.
#[hostcall]
pub(super) fn json_initializer_ctor(_ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    this
}

/// `Initializer::~Initializer()`: no members to tear down.
#[hostcall]
pub(super) fn json_initializer_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Initializer::initialize(const InitParameter*)`: records the allocator
/// the library allocates through and marks the library usable.
#[hostcall]
pub(super) fn json_initializer_initialize(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _this: Ptr,
    params: Ptr,
) -> i32 {
    json_initializer_initialize_in(ctx, st, _this, params)
}

fn json_initializer_initialize_in(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _this: Ptr,
    params: Ptr,
) -> i32 {
    if params.is_null() {
        return JSON_ERROR_MEM_ALLOC;
    }
    let p = params.addr();
    let allocator = ctx.read_u32(p + JSON_PARAM_ALLOCATOR);
    let user_data = ctx.read_u32(p + JSON_PARAM_USER_DATA);
    let buf_size = ctx.read_u32(p + JSON_PARAM_BUF_SIZE);
    if allocator == 0 {
        return JSON_ERROR_MEM_ALLOC;
    }
    if buf_size == 0 {
        return JSON_ERROR_EMPTY_BUF;
    }
    if st.json.initialized {
        return JSON_ERROR_LOADED;
    }
    st.json.initialized = true;
    st.json.allocator = allocator;
    st.json.user_data = user_data;
    st.json.buf_size = buf_size;
    0
}

/// `Initializer::terminate()`: marks the library unusable again.
#[hostcall]
pub(super) fn json_initializer_terminate(_ctx: &mut GuestCtx, st: &mut VitaState, _this: Ptr) -> i32 {
    json_initializer_terminate_in(_ctx, st, _this)
}

fn json_initializer_terminate_in(_ctx: &mut GuestCtx, st: &mut VitaState, _this: Ptr) -> i32 {
    if !st.json.initialized {
        return JSON_ERROR_UNLOADED;
    }
    st.json.initialized = false;
    st.json.allocator = 0;
    st.json.user_data = 0;
    st.json.buf_size = 0;
    0
}

/// `String::String()`: an empty string.
#[hostcall]
pub(super) fn json_string_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let _ = json_set_string(ctx, st, this.addr(), b"");
    }
    this
}

/// `String::String(const char*)`: a copy of the C string (empty for null).
#[hostcall]
pub(super) fn json_string_ctor_cstr(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, s: Ptr) -> Ptr {
    if !this.is_null() {
        let bytes = if s.is_null() {
            Vec::new()
        } else {
            let raw = ctx.read_bytes(s.addr(), JSON_MAX_CSTR);
            let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            raw[..n].to_vec()
        };
        let _ = json_set_string(ctx, st, this.addr(), &bytes);
    }
    this
}

/// `String::~String()`: the implementation block is bump-allocated.
#[hostcall]
pub(super) fn json_string_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `String::operator=(const String&)`: a deep copy.
#[hostcall]
pub(super) fn json_string_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        let bytes = if src.is_null() {
            Vec::new()
        } else {
            json_string_bytes(ctx, src.addr())
        };
        let _ = json_set_string(ctx, st, this.addr(), &bytes);
    }
    this
}

/// `String::c_str() const`: the bytes of the string, NUL-terminated.
#[hostcall]
pub(super) fn json_string_c_str(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_string_c_str_in(ctx, st, this)
}

fn json_string_c_str_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if ctx.read_u32(a) == 0 {
        let _ = json_set_string(ctx, st, a, b"");
    }
    let imp = ctx.read_u32(a);
    Ptr(if imp == 0 {
        0
    } else {
        json_addr(imp, JSON_IMPL_DATA).unwrap_or(0)
    })
}

/// `String::length() const`: the length in bytes.
#[hostcall]
pub(super) fn json_string_length(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_string_len(ctx, this.addr())
}

/// `String::size() const`: the length in bytes.
#[hostcall]
pub(super) fn json_string_size(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_string_len(ctx, this.addr())
}

/// `String::compare(const char*) const`: true when the bytes match.
#[hostcall]
pub(super) fn json_string_compare(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, s: Ptr) -> bool {
    json_string_compare_in(ctx, _st, this, s)
}

fn json_string_compare_in(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, s: Ptr) -> bool {
    if this.is_null() || s.is_null() {
        return false;
    }
    let raw = ctx.read_bytes(s.addr(), JSON_MAX_CSTR);
    let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    json_string_bytes(ctx, this.addr()) == raw[..n]
}

/// `Value::Value()`: a null value.
#[hostcall]
pub(super) fn json_value_ctor(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        json_init_value(ctx, this.addr());
    }
    this
}

/// `Value::Value(int64_t)`: a plain function, not `#[hostcall]`, because the
/// 64-bit argument sits in r2:r3 past the skipped odd register, and the
/// macro reads arguments strictly in order.
pub(super) fn json_value_ctor_i64(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let this = ctx.regs[0];
    if this == 0 {
        return;
    }
    if this.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    let lo = ctx.regs[2] as u64;
    let hi = ctx.regs[3] as u64;
    json_init_value(ctx, this);
    ctx.write_bytes(this + JSON_VALUE_UNION, &(lo | (hi << 32)).to_le_bytes());
    ctx.write_u32(this + JSON_VALUE_TYPE, JSON_TYPE_INT);
    ctx.ret(this);
}

/// `Value::Value(const String&)`: a string value, deep-copied.
#[hostcall]
pub(super) fn json_value_ctor_string(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr().checked_add(JSON_VALUE_SIZE).is_some() {
        json_init_value(ctx, this.addr());
        let obj = json_copy_string_obj(ctx, st, src.addr());
        if obj != 0 {
            ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
    }
    this
}

/// `Value::Value(const Array&)`: an array value, deep-copied.
#[hostcall]
pub(super) fn json_value_ctor_array(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr().checked_add(JSON_VALUE_SIZE).is_some() {
        json_init_value(ctx, this.addr());
        let obj = json_copy_array_obj(ctx, st, src.addr(), 0);
        if obj != 0 {
            ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
            json_set_array_parents(ctx, obj, this.addr());
        }
    }
    this
}

/// `Value::Value(const Object&)`: an object value, deep-copied.
#[hostcall]
pub(super) fn json_value_ctor_object(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr().checked_add(JSON_VALUE_SIZE).is_some() {
        json_init_value(ctx, this.addr());
        let obj = json_copy_object_obj(ctx, st, src.addr(), 0);
        if obj != 0 {
            ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
            json_set_object_parents(ctx, obj, this.addr());
        }
    }
    this
}

/// `Value::~Value()`: the implementation blocks are bump-allocated.
#[hostcall]
pub(super) fn json_value_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Value::operator=(const Value&)`: a deep copy, keeping this value's
/// parent, callback and userData.
#[hostcall]
pub(super) fn json_value_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        json_copy_value(ctx, st, this.addr(), src.addr(), 0, true);
    }
    this
}

/// `Value::clear()`: back to null, keeping the parent and callback.
#[hostcall]
pub(super) fn json_value_clear(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) {
    if this.is_null() {
        return;
    }
    if this.addr().checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    ctx.write_bytes(this.addr() + JSON_VALUE_UNION, &0u64.to_le_bytes());
    ctx.write_u32(this.addr() + JSON_VALUE_TYPE, JSON_TYPE_NULL);
}

/// `Value::set(ValueType)`: reset to the type, empty for a container type.
#[hostcall]
pub(super) fn json_value_set_type(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, ty: u32) {
    if this.is_null() {
        return;
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    match ty {
        JSON_TYPE_STRING => {
            let obj = json_empty_string_obj(ctx, st);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_STRING);
        }
        JSON_TYPE_ARRAY => {
            let obj = json_empty_array_obj(ctx, st);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_ARRAY);
        }
        JSON_TYPE_OBJECT => {
            let obj = json_empty_object_obj(ctx, st);
            if obj == 0 {
                return;
            }
            ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
        }
        JSON_TYPE_NULL | JSON_TYPE_BOOL | JSON_TYPE_INT | JSON_TYPE_UINT | JSON_TYPE_REAL => {
            ctx.write_bytes(a + JSON_VALUE_UNION, &0u64.to_le_bytes());
            ctx.write_u32(a + JSON_VALUE_TYPE, ty);
        }
        _ => {}
    }
}

/// `Value::set(const Object&)`: an object value, deep-copied, keeping this
/// value's parent, callback and userData.
#[hostcall]
pub(super) fn json_value_set_object(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) {
    if this.is_null() {
        return;
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return;
    }
    let obj = json_copy_object_obj(ctx, st, src.addr(), 0);
    if obj == 0 {
        return;
    }
    ctx.write_bytes(a + JSON_VALUE_UNION, &(obj as u64).to_le_bytes());
    ctx.write_u32(a + JSON_VALUE_TYPE, JSON_TYPE_OBJECT);
    json_set_object_parents(ctx, obj, a);
}

/// `Value::setNullAccessCallback(NullAccessCallback, void*)`: stored on the
/// value (the callback in `cb`, its data in `unused`); invoked by the typed
/// getters only when a null value is actually accessed.
#[hostcall]
pub(super) fn json_value_set_null_access_callback(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    this: Ptr,
    cb: Ptr,
    user_data: Ptr,
) -> i32 {
    json_value_set_null_access_callback_in(ctx, _st, this, cb, user_data)
}

fn json_value_set_null_access_callback_in(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    this: Ptr,
    cb: Ptr,
    user_data: Ptr,
) -> i32 {
    if this.is_null() {
        return JSON_ERROR_MEM_ALLOC;
    }
    if this.addr().checked_add(JSON_VALUE_SIZE).is_none() {
        return JSON_ERROR_MEM_ALLOC;
    }
    ctx.write_u32(this.addr() + JSON_VALUE_CB, cb.addr());
    ctx.write_u32(this.addr() + JSON_VALUE_USER_DATA, user_data.addr());
    0
}

/// `Value::getType() const`: the value's type.
#[hostcall]
pub(super) fn json_value_get_type(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_value_type(ctx, this.addr())
}

/// `Value::count() const`: the number of children, for an array or object.
#[hostcall]
pub(super) fn json_value_count(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_value_count_in(ctx, _st, this)
}

fn json_value_count_in(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    if this.is_null() {
        return 0;
    }
    match json_value_type(ctx, this.addr()) {
        JSON_TYPE_ARRAY => json_array_count(ctx, json_value_union_u64(ctx, this.addr()) as u32),
        JSON_TYPE_OBJECT => json_object_count(ctx, json_value_union_u64(ctx, this.addr()) as u32),
        _ => 0,
    }
}

/// `Value::getBoolean() const`: the address of the boolean. A null value
/// with a callback asks the callback for a boolean value first; a wrong
/// type refers to a false.
#[hostcall]
pub(super) fn json_value_get_boolean(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_boolean_in(ctx, st, this)
}

fn json_value_get_boolean_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_BOOL => return Ptr(json_addr(a, JSON_VALUE_UNION).unwrap_or(0)),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_BOOL);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_BOOL {
                    return Ptr(json_addr(repl, JSON_VALUE_UNION).unwrap_or(0));
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_zero_cell(ctx, st))
}

/// `Value::getInteger() const`: the address of the integer; an unsigned
/// value answers with the same eight bytes.
#[hostcall]
pub(super) fn json_value_get_integer(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_integer_in(ctx, st, this)
}

fn json_value_get_integer_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_INT | JSON_TYPE_UINT => return Ptr(json_addr(a, JSON_VALUE_UNION).unwrap_or(0)),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_INT);
            if repl != 0 {
                if matches!(
                    json_value_type(ctx, repl),
                    JSON_TYPE_INT | JSON_TYPE_UINT
                ) {
                    return Ptr(json_addr(repl, JSON_VALUE_UNION).unwrap_or(0));
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_zero_cell(ctx, st))
}

/// `Value::getUInteger() const`: the address of the unsigned integer; a
/// signed value answers with the same eight bytes.
#[hostcall]
pub(super) fn json_value_get_uinteger(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_uinteger_in(ctx, st, this)
}

fn json_value_get_uinteger_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_UINT | JSON_TYPE_INT => return Ptr(json_addr(a, JSON_VALUE_UNION).unwrap_or(0)),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_UINT);
            if repl != 0 {
                if matches!(
                    json_value_type(ctx, repl),
                    JSON_TYPE_UINT | JSON_TYPE_INT
                ) {
                    return Ptr(json_addr(repl, JSON_VALUE_UNION).unwrap_or(0));
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_zero_cell(ctx, st))
}

/// `Value::getString() const`: the string object. A null value with a
/// callback asks the callback for a string value first; a wrong type gets a
/// fresh empty string rather than the garbage the header warns of.
#[hostcall]
pub(super) fn json_value_get_string(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_string_in(ctx, st, this)
}

fn json_value_get_string_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_STRING => return Ptr(json_value_union_u64(ctx, a) as u32),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_STRING);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_STRING {
                    return Ptr(json_value_union_u64(ctx, repl) as u32);
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_string_obj(ctx, st))
}

/// `Value::getArray() const`: the array object. A null value with a
/// callback asks the callback for an array value first; a wrong type gets a
/// fresh empty array.
#[hostcall]
pub(super) fn json_value_get_array(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_array_in(ctx, st, this)
}

fn json_value_get_array_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_ARRAY => return Ptr(json_value_union_u64(ctx, a) as u32),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_ARRAY);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_ARRAY {
                    return Ptr(json_value_union_u64(ctx, repl) as u32);
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_array_obj(ctx, st))
}

/// `Value::getObject() const`: the object object. A null value with a
/// callback asks the callback for an object value first; a wrong type gets
/// a fresh empty object.
#[hostcall]
pub(super) fn json_value_get_object(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_value_get_object_in(ctx, st, this)
}

fn json_value_get_object_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if a.checked_add(JSON_VALUE_SIZE).is_none() {
        return Ptr(0);
    }
    match json_value_type(ctx, a) {
        JSON_TYPE_OBJECT => return Ptr(json_value_union_u64(ctx, a) as u32),
        JSON_TYPE_NULL => {
            let repl = json_null_access(ctx, st, a, JSON_TYPE_OBJECT);
            if repl != 0 {
                if json_value_type(ctx, repl) == JSON_TYPE_OBJECT {
                    return Ptr(json_value_union_u64(ctx, repl) as u32);
                }
            } else if st.guest_call_pending() {
                return Ptr(0);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_object_obj(ctx, st))
}

/// `Value::toString(String&) const`: the string representation, written
/// into the string.
#[hostcall]
pub(super) fn json_value_to_string(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, out: Ptr) {
    if this.is_null() || out.is_null() {
        return;
    }
    let v = json_read_value(ctx, this.addr(), 0);
    let mut s = String::new();
    json_to_string(&v, &mut s);
    let _ = json_set_string(ctx, st, out.addr(), s.as_bytes());
}

/// `Value::serialize(String&) const`: the JSON text, written into the
/// string.
#[hostcall]
pub(super) fn json_value_serialize(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, out: Ptr) -> i32 {
    json_value_serialize_in(ctx, st, this, out)
}

fn json_value_serialize_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, out: Ptr) -> i32 {
    if this.is_null() || out.is_null() {
        return JSON_ERROR_MEM_ALLOC;
    }
    let v = json_read_value(ctx, this.addr(), 0);
    let mut s = String::new();
    json_serialize(&v, &mut s);
    let _ = json_set_string(ctx, st, out.addr(), s.as_bytes());
    0
}

/// `Value::operator[](unsigned int) const`: the element's address, or an
/// empty value past the end (an object answers with its pair at that
/// position).
#[hostcall]
pub(super) fn json_value_index_uint(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, pos: u32) -> Ptr {
    json_value_index_uint_in(ctx, st, this, pos)
}

fn json_value_index_uint_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, pos: u32) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    match json_value_type(ctx, a) {
        JSON_TYPE_ARRAY => {
            let arr = json_value_union_u64(ctx, a) as u32;
            if let Some((count, _cap, elems)) =
                json_array_span(ctx, json_array_impl(ctx, arr))
                && pos < count
                && let Some(at) = json_elem_addr(elems, pos, JSON_VALUE_SIZE)
            {
                return Ptr(at);
            }
        }
        JSON_TYPE_OBJECT => {
            let obj = json_value_union_u64(ctx, a) as u32;
            if let Some((count, _cap, pairs)) =
                json_object_span(ctx, json_object_impl(ctx, obj))
                && pos < count
                && let Some(pair) = json_elem_addr(pairs, pos, JSON_PAIR_SIZE)
                && let Some(at) = json_addr(pair, JSON_PAIR_VALUE)
            {
                return Ptr(at);
            }
        }
        _ => {}
    }
    Ptr(json_shared_empty_value(ctx, st))
}

/// `Value::operator[](const char*) const`: the member's address, or an
/// empty value when the key is absent.
#[hostcall]
pub(super) fn json_value_index_cstr(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    json_value_index_cstr_in(ctx, st, this, key)
}

fn json_value_index_cstr_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    if json_value_type(ctx, a) == JSON_TYPE_OBJECT && !key.is_null() {
        let raw = ctx.read_bytes(key.addr(), JSON_MAX_CSTR);
        let n = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        if let Some(v) =
            json_object_find(ctx, json_value_union_u64(ctx, a) as u32, &raw[..n])
        {
            return Ptr(v);
        }
    }
    Ptr(json_shared_empty_value(ctx, st))
}

/// `Array::Array()`: an empty array.
#[hostcall]
pub(super) fn json_array_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_alloc_array(ctx, st, 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Array::~Array()`: the implementation blocks are bump-allocated.
#[hostcall]
pub(super) fn json_array_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Array::begin() const`: an iterator at the first element, written to the
/// hidden return slot.
#[hostcall]
pub(super) fn json_array_begin(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let it = json_alloc_iter(ctx, st, this.addr(), 0);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Array::end() const`: an iterator past the last element.
#[hostcall]
pub(super) fn json_array_end(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let count = json_array_count(ctx, this.addr());
        let it = json_alloc_iter(ctx, st, this.addr(), count);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Array::size() const`: the element count.
#[hostcall]
pub(super) fn json_array_size(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> u32 {
    json_array_count(ctx, this.addr())
}

/// `Array::push_back(const Value&)`: a deep copy appended at the end; the
/// elements move to a larger block when the capacity runs out.
#[hostcall]
pub(super) fn json_array_push_back(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, val: Ptr) {
    if this.is_null() {
        return;
    }
    let a = this.addr();
    let mut imp = ctx.read_u32(a);
    if imp == 0 {
        imp = json_alloc_array(ctx, st, 0);
        if imp == 0 {
            return;
        }
        ctx.write_u32(a, imp);
    }
    let Some((count, cap, elems)) = json_array_span(ctx, imp) else {
        return;
    };
    let mut elems = elems;
    if count >= cap {
        let ncap = if cap == 0 {
            4
        } else {
            let Some(n) = cap.checked_mul(2) else {
                return;
            };
            n
        };
        let nelems = match ncap.checked_mul(JSON_VALUE_SIZE) {
            Some(n) => st.galloc(n, 8),
            None => return,
        };
        if nelems == 0 {
            return;
        }
        for i in 0..count {
            let Some(dst_at) = json_elem_addr(nelems, i, JSON_VALUE_SIZE) else {
                return;
            };
            let Some(src_at) = json_elem_addr(elems, i, JSON_VALUE_SIZE) else {
                return;
            };
            json_copy_value(
                ctx,
                st,
                dst_at,
                src_at,
                0,
                false,
            );
        }
        ctx.write_u32(imp + JSON_IMPL_CAP, ncap);
        ctx.write_u32(imp + JSON_IMPL_DATA, nelems);
        elems = nelems;
    }
    let Some(slot) = json_elem_addr(elems, count, JSON_VALUE_SIZE) else {
        return;
    };
    json_copy_value(ctx, st, slot, val.addr(), 0, false);
    ctx.write_u32(imp + JSON_IMPL_LEN, count + 1);
}

/// `Array::iterator::~iterator()`: the iterator block is bump-allocated.
#[hostcall]
pub(super) fn json_array_iter_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Array::iterator::operator++()`: one element on, stopping at the end.
#[hostcall]
pub(super) fn json_array_iter_inc(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) {
    if this.is_null() {
        return;
    }
    let imp = ctx.read_u32(this.addr());
    if imp == 0 {
        return;
    }
    if imp.checked_add(JSON_ITER_INDEX + 4).is_none() {
        return;
    }
    let container = ctx.read_u32(imp + JSON_ITER_CONTAINER);
    let index = ctx.read_u32(imp + JSON_ITER_INDEX);
    if index < json_array_count(ctx, container) {
        ctx.write_u32(imp + JSON_ITER_INDEX, index + 1);
    }
}

/// `Array::iterator::operator!=(iterator) const`: the other iterator
/// arrives as a pointer to its copy.
#[hostcall]
pub(super) fn json_array_iter_ne(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, other: Ptr) -> bool {
    let (c1, i1) = json_iter_pos(ctx, this.addr());
    let (c2, i2) = json_iter_pos(ctx, other.addr());
    c1 != c2 || i1 != i2
}

/// `Array::iterator::operator*() const`: the element's address, or an
/// empty value past the end.
#[hostcall]
pub(super) fn json_array_iter_deref(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_array_iter_deref_in(ctx, st, this)
}

fn json_array_iter_deref_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let (container, index) = json_iter_pos(ctx, this.addr());
    if let Some((count, _cap, elems)) =
        json_array_span(ctx, json_array_impl(ctx, container))
        && index < count
        && let Some(at) = json_elem_addr(elems, index, JSON_VALUE_SIZE)
    {
        return Ptr(at);
    }
    Ptr(json_shared_empty_value(ctx, st))
}

/// `Array::iterator::operator->() const`: the same element `operator*`
/// names.
#[hostcall]
pub(super) fn json_array_iter_arrow(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_array_iter_deref_in(ctx, st, this)
}

/// `Object::Object()`: an empty object.
#[hostcall]
pub(super) fn json_object_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_alloc_object(ctx, st, 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::Object(const Object&)`: a deep copy.
#[hostcall]
pub(super) fn json_object_ctor_copy(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_copy_object_impl(ctx, st, src.addr(), 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::~Object()`: the implementation blocks are bump-allocated.
#[hostcall]
pub(super) fn json_object_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Object::operator=(const Object&)`: a deep copy.
#[hostcall]
pub(super) fn json_object_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        let imp = json_copy_object_impl(ctx, st, src.addr(), 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::begin() const`: an iterator at the first pair, written to the
/// hidden return slot.
#[hostcall]
pub(super) fn json_object_begin(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let it = json_alloc_iter(ctx, st, this.addr(), 0);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Object::end() const`: an iterator past the last pair.
#[hostcall]
pub(super) fn json_object_end(ctx: &mut GuestCtx, st: &mut VitaState, sret: Ptr, this: Ptr) -> Ptr {
    if !sret.is_null() {
        let count = json_object_count(ctx, this.addr());
        let it = json_alloc_iter(ctx, st, this.addr(), count);
        ctx.write_u32(sret.addr(), it);
    }
    sret
}

/// `Object::operator[](const String&)`: the member value's address,
/// inserting a null member when the key is absent.
#[hostcall]
pub(super) fn json_object_index(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    json_object_index_in(ctx, st, this, key)
}

fn json_object_index_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, key: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let a = this.addr();
    let key_bytes = if key.is_null() {
        Vec::new()
    } else {
        json_string_bytes(ctx, key.addr())
    };
    if let Some(v) = json_object_find(ctx, a, &key_bytes) {
        return Ptr(v);
    }
    Ptr(json_object_insert(ctx, st, a, &key_bytes))
}

/// `Object::iterator::iterator()`: an iterator pointing nowhere.
#[hostcall]
pub(super) fn json_object_iter_ctor(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = json_alloc_iter(ctx, st, 0, 0);
        ctx.write_u32(this.addr(), imp);
    }
    this
}

/// `Object::iterator::~iterator()`: the iterator block is bump-allocated.
#[hostcall]
pub(super) fn json_object_iter_dtor(_ctx: &mut GuestCtx, _st: &mut VitaState, _this: Ptr) {}

/// `Object::iterator::operator=(const iterator&)`: the same container and
/// index.
#[hostcall]
pub(super) fn json_object_iter_assign(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr, src: Ptr) -> Ptr {
    if !this.is_null() && this.addr() != src.addr() {
        let (c, i) = json_iter_pos(ctx, src.addr());
        let imp = ctx.read_u32(this.addr());
        if imp == 0 {
            let fresh = json_alloc_iter(ctx, st, c, i);
            ctx.write_u32(this.addr(), fresh);
        } else if imp.checked_add(JSON_ITER_INDEX + 4).is_some() {
            ctx.write_u32(imp + JSON_ITER_CONTAINER, c);
            ctx.write_u32(imp + JSON_ITER_INDEX, i);
        }
    }
    this
}

/// `Object::iterator::operator++()`: one pair on, stopping at the end.
#[hostcall]
pub(super) fn json_object_iter_inc(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr) -> Ptr {
    if !this.is_null() {
        let imp = ctx.read_u32(this.addr());
        if imp != 0 && imp.checked_add(JSON_ITER_INDEX + 4).is_some() {
            let container = ctx.read_u32(imp + JSON_ITER_CONTAINER);
            let index = ctx.read_u32(imp + JSON_ITER_INDEX);
            if index < json_object_count(ctx, container) {
                ctx.write_u32(imp + JSON_ITER_INDEX, index + 1);
            }
        }
    }
    this
}

/// `Object::iterator::operator!=(iterator) const`: the other iterator
/// arrives as a pointer to its copy.
#[hostcall]
pub(super) fn json_object_iter_ne(ctx: &mut GuestCtx, _st: &mut VitaState, this: Ptr, other: Ptr) -> bool {
    let (c1, i1) = json_iter_pos(ctx, this.addr());
    let (c2, i2) = json_iter_pos(ctx, other.addr());
    c1 != c2 || i1 != i2
}

/// `Object::iterator::operator->() const`: the pair's address, or an empty
/// pair past the end.
#[hostcall]
pub(super) fn json_object_iter_arrow(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    json_object_iter_arrow_in(ctx, st, this)
}

fn json_object_iter_arrow_in(ctx: &mut GuestCtx, st: &mut VitaState, this: Ptr) -> Ptr {
    if this.is_null() {
        return Ptr(0);
    }
    let (container, index) = json_iter_pos(ctx, this.addr());
    if let Some((count, _cap, pairs)) =
        json_object_span(ctx, json_object_impl(ctx, container))
        && index < count
        && let Some(at) = json_elem_addr(pairs, index, JSON_PAIR_SIZE)
    {
        return Ptr(at);
    }
    Ptr(json_shared_empty_pair(ctx, st))
}

/// `Parser::parse(Value&, const char*, SceSize)`: parse the buffer into the
/// value. The document is built host-side first, so a malformed document
/// leaves the value untouched; only a finished document is written in.
#[hostcall]
pub(super) fn json_parser_parse(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    val: Ptr,
    buf: Ptr,
    size: u32,
) -> i32 {
    json_parser_parse_in(ctx, st, val, buf, size)
}

fn json_parser_parse_in(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    val: Ptr,
    buf: Ptr,
    size: u32,
) -> i32 {
    if !st.json.initialized {
        return JSON_ERROR_UNLOADED;
    }
    if val.is_null() || buf.is_null() {
        return JSON_ERROR_INVALID_TOKEN;
    }
    let bytes = ctx.read_bytes(buf.addr(), size as usize);
    if bytes.len() != size as usize {
        return JSON_ERROR_INVALID_TOKEN;
    }
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t,
        Err(_) => return JSON_ERROR_INVALID_TOKEN,
    };
    let doc = match JsonParser::parse(text) {
        Ok(d) => d,
        Err(()) => return JSON_ERROR_INVALID_TOKEN,
    };
    let a = val.addr();
    let parent = json_addr(a, JSON_VALUE_PARENT).map_or(0, |p| ctx.read_u32(p));
    let cb = json_addr(a, JSON_VALUE_CB).map_or(0, |p| ctx.read_u32(p));
    let user = json_addr(a, JSON_VALUE_USER_DATA).map_or(0, |p| ctx.read_u32(p));
    if !json_write_value(ctx, st, a, &doc, parent, 0) {
        return JSON_ERROR_MEM_ALLOC;
    }
    ctx.write_u32(a + JSON_VALUE_CB, cb);
    ctx.write_u32(a + JSON_VALUE_USER_DATA, user);
    0
}

#[cfg(test)]
mod calendar_tests {
    //! The proleptic-Gregorian conversions the RTC calls share. Content-free: no game
    //! data, just the arithmetic. These exist because `sceRtcGetTick`/`sceRtcSetTick` are
    //! an INVERSE PAIR that titles round-trip through to do date arithmetic - and a
    //! calendar bug does not crash, it silently shifts a date by a day near a leap year.
    use super::{civil_from_days, days_from_civil, win32_file_time};

    #[test]
    fn a_win32_file_time_counts_100ns_from_1601() {
        // The UNIX epoch is the well-known FILETIME 116444736000000000.
        assert_eq!(win32_file_time(0, 0), 116_444_736_000_000_000);
        // One second and one microsecond later.
        assert_eq!(win32_file_time(1, 1), 116_444_736_010_000_010);
        // 1601-01-01 itself is zero.
        assert_eq!(win32_file_time(-11_644_473_600, 0), 0);
    }

    #[test]
    fn civil_and_days_are_exact_inverses_over_the_whole_rtc_range() {
        // The range is about 3.65 million days. Walk it with a PRIME stride, so the sample
        // is not aligned to the week, the 4/100/400-year leap rules or the 146097-day
        // Gregorian cycle - an aligned stride can miss the very cases the calendar gets
        // wrong. 997 gives a few thousand dates, which runs instantly.
        let (mut checked, mut leap_days) = (0u32, 0u32);
        let mut d = days_from_civil(1, 1, 1);
        let end = days_from_civil(9999, 12, 31);
        while d <= end {
            let (y, m, day) = civil_from_days(d);
            assert_eq!(
                days_from_civil(y, m, day),
                d,
                "round trip at day {d} -> {y}-{m}-{day}"
            );
            assert!((1..=12).contains(&m), "month out of range at day {d}: {m}");
            assert!(
                (1..=31).contains(&day),
                "day out of range at day {d}: {day}"
            );
            if m == 2 && day == 29 {
                leap_days += 1;
            }
            checked += 1;
            d += 997;
        }
        assert!(
            checked > 3_000,
            "the stride should sample thousands of dates, got {checked}"
        );
        assert!(
            leap_days > 0,
            "the sample should include at least one 29 February"
        );
    }

    /// The month arithmetic `sceRtcTickAddMonths` does, over the calendar rather than over
    /// microseconds. Exercised here directly (rather than through the guest-facing call,
    /// which needs a GuestCtx) because the clamping rule is the whole subtlety.
    #[test]
    fn adding_months_clamps_the_day_into_the_target_month() {
        // The same absolute-month arithmetic `rtc_tick_add_calendar` performs.
        let add_months = |y: i64, m: i64, d: i64, n: i64| -> (i64, i64, i64) {
            let total = (y * 12 + (m - 1)) + n;
            let (ny, nm) = (total.div_euclid(12), total.rem_euclid(12) + 1);
            (ny, nm, d.min(super::days_in_month(ny, nm)))
        };
        // 31 January plus a month is the end of February, not "31 February".
        assert_eq!(add_months(2025, 1, 31, 1), (2025, 2, 28));
        assert_eq!(
            add_months(2024, 1, 31, 1),
            (2024, 2, 29),
            "2024 is a leap year"
        );
        // A day that fits is untouched.
        assert_eq!(add_months(2025, 1, 15, 1), (2025, 2, 15));
        // Crossing a year boundary, forwards and backwards.
        assert_eq!(add_months(2025, 11, 10, 3), (2026, 2, 10));
        assert_eq!(add_months(2025, 2, 10, -3), (2024, 11, 10));
        // A whole year as twelve months, which is how AddYears is dispatched.
        assert_eq!(
            add_months(2024, 2, 29, 12),
            (2025, 2, 28),
            "29 Feb + 1 year clamps"
        );
    }

    #[test]
    fn the_century_leap_rules_are_honoured() {
        // 2000 is a leap year (divisible by 400), 1900 and 2100 are not (divisible by 100).
        assert_eq!(civil_from_days(days_from_civil(2000, 2, 29)), (2000, 2, 29));
        // 1900-02-29 does not exist, so the day BEFORE 1900-03-01 must be 1900-02-28.
        assert_eq!(
            civil_from_days(days_from_civil(1900, 3, 1) - 1),
            (1900, 2, 28)
        );
        assert_eq!(
            civil_from_days(days_from_civil(2100, 3, 1) - 1),
            (2100, 2, 28)
        );
        assert_eq!(
            civil_from_days(days_from_civil(2004, 3, 1) - 1),
            (2004, 2, 29)
        );
        // The Unix epoch is day zero, which pins the offset rather than just the deltas.
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
    }
}

#[cfg(test)]
mod savedata_slot_tests {
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    const SLOT: u32 = 0x100; // SceAppUtilSaveDataFileSlot
    const PARAM: u32 = 0x200; // its SceAppUtilSaveDataSlotParam
    const FILES: u32 = 0x600; // one SceAppUtilSaveDataFile
    const PATH: u32 = 0x700;
    const BUF: u32 = 0x800;
    const OUT: u32 = 0xA00;

    fn call(
        bytes: &mut [u8],
        st: &mut VitaState,
        args: &[u32],
        f: fn(&mut GuestCtx, &mut VitaState),
    ) -> i32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..args.len()].copy_from_slice(args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx, st);
        ctx.regs[0] as i32
    }

    /// A DataSave that carries a slot param creates that slot, so the title's next boot finds
    /// the slot beside the file it wrote. One without a param leaves the slots alone.
    #[test]
    fn a_data_save_with_a_slot_param_creates_the_slot() {
        let mut bytes = vec![0u8; 0x1000];
        let mut st = VitaState::new(
            0,
            4096,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let param: Vec<u8> = (0..SAVEDATA_SLOT_PARAM_SIZE)
            .map(|i| (i * 7) as u8)
            .collect();
        bytes[PARAM as usize..PARAM as usize + param.len()].copy_from_slice(&param);
        bytes[PATH as usize..PATH as usize + 9].copy_from_slice(b"SAVE.TXT\0");
        bytes[BUF as usize..BUF as usize + 3].copy_from_slice(b"abc");
        for (off, v) in [(0, PATH), (4, BUF), (8, 3)] {
            bytes[(FILES + off) as usize..(FILES + off) as usize + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        // No param first: the file lands, the slot does not.
        bytes[SLOT as usize..SLOT as usize + 4].copy_from_slice(&245u32.to_le_bytes());
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                &[SLOT, FILES, 1, 0],
                apputil_savedata_data_save
            ),
            0
        );
        assert_eq!(
            st.read_file("savedata0:/SAVE.TXT").as_deref(),
            Some(&b"abc"[..])
        );
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                &[245, OUT, 0],
                apputil_savedata_slot_get_param
            ),
            SCE_APPUTIL_ERROR_SAVEDATA_SLOT_NOT_FOUND
        );
        // With a param: the slot exists and reads back the title's own bytes.
        bytes[SLOT as usize + 4..SLOT as usize + 8].copy_from_slice(&PARAM.to_le_bytes());
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                &[SLOT, FILES, 1, 0],
                apputil_savedata_data_save
            ),
            0
        );
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                &[245, OUT, 0],
                apputil_savedata_slot_get_param
            ),
            0
        );
        assert_eq!(&bytes[OUT as usize..OUT as usize + param.len()], &param[..]);
    }
}

#[cfg(test)]
mod rtc_call_tests {
    //! The calendar calls through their guest-facing entry points: arguments in registers,
    //! structs in guest memory. Each new member is checked against an INVERSE it must agree
    //! with (a formatter against the parser, a setter against its getter), since a calendar
    //! bug shifts a date silently rather than failing.
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    const TIME: u32 = 0x100; // a SceDateTime
    const TICK_A: u32 = 0x200;
    const TICK_B: u32 = 0x208;
    const OUT: u32 = 0x300;
    const TEXT: u32 = 0x400;

    /// Guest memory and host state that outlive any one call. Each call gets a FRESH
    /// `GuestCtx`, as every engine dispatch does: `#[hostcall]` reads arguments through the
    /// context's cursor, so a reused one would hand the second call the first call's tail.
    struct Rig {
        bytes: Vec<u8>,
        st: VitaState,
    }

    impl Rig {
        fn new() -> Self {
            Rig {
                bytes: vec![0u8; 4096],
                st: VitaState::new(
                    0,
                    4096,
                    Box::new(crate::world::DeterministicWorld::default()),
                ),
            }
        }

        fn with<R>(
            &mut self,
            args: &[u32],
            f: impl FnOnce(&mut GuestCtx, &mut VitaState) -> R,
        ) -> R {
            let mut regs = [0u32; REG_COUNT];
            regs[..args.len()].copy_from_slice(args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut self.bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            f(&mut ctx, &mut self.st)
        }

        fn call(&mut self, args: &[u32], f: fn(&mut GuestCtx, &mut VitaState)) -> i32 {
            self.with(args, |ctx, st| {
                f(ctx, st);
                ctx.regs[0] as i32
            })
        }

        fn date(&mut self) -> [u16; 6] {
            let b = self.with(&[], |ctx, _| ctx.read_bytes(TIME, 12));
            std::array::from_fn(|i| u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]))
        }

        fn u32_at(&mut self, a: u32) -> u32 {
            self.with(&[], |ctx, _| ctx.read_u32(a))
        }
    }

    /// The broken-down clocks are the tick's clock: the date `sceRtcGetCurrentClockLocalTime`
    /// writes is the tick `sceRtcGetCurrentTick` writes, expanded, and `sceRtcGetCurrentClock`
    /// shifts it by exactly its minutes argument.
    #[test]
    fn the_broken_down_clocks_read_the_same_clock_as_the_tick() {
        let mut r = Rig::new();
        assert_eq!(r.call(&[TICK_A], rtc_get_current_tick), 0);
        let tick = u64::from(r.u32_at(TICK_A)) | u64::from(r.u32_at(TICK_A + 4)) << 32;
        let unix_us = (tick - RTC_UNIX_EPOCH_TICKS) as i64;
        let expect = |shift_s: i64| {
            let secs = unix_us.div_euclid(1_000_000) + shift_s;
            let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
            let sod = secs.rem_euclid(86_400);
            [
                y as u16,
                m as u16,
                d as u16,
                (sod / 3600) as u16,
                (sod / 60 % 60) as u16,
                (sod % 60) as u16,
            ]
        };
        assert_eq!(r.call(&[TIME], rtc_get_current_clock_local_time), 0);
        assert_eq!(r.date(), expect(0));
        assert_eq!(r.call(&[TIME, 90], rtc_get_current_clock), 0);
        assert_eq!(r.date(), expect(90 * 60));
        assert_eq!(r.call(&[TIME, (-330i32) as u32], rtc_get_current_clock), 0);
        assert_eq!(r.date(), expect(-330 * 60));
        assert_eq!(
            r.call(&[0], rtc_get_current_clock_local_time),
            SCE_RTC_ERROR_INVALID_POINTER
        );
    }

    #[test]
    fn days_in_month_and_leap_years_follow_the_gregorian_rules() {
        let mut r = Rig::new();
        {
            assert_eq!(r.call(&[2024, 2], rtc_get_days_in_month), 29);
            assert_eq!(r.call(&[1900, 2], rtc_get_days_in_month), 28);
            assert_eq!(r.call(&[2025, 4], rtc_get_days_in_month), 30);
            assert_eq!(
                r.call(&[2025, 13], rtc_get_days_in_month),
                SCE_RTC_ERROR_INVALID_MONTH
            );
            assert_eq!(
                r.call(&[0, 1], rtc_get_days_in_month),
                SCE_RTC_ERROR_INVALID_YEAR
            );
            assert_eq!(r.call(&[2000], rtc_is_leap_year), 1);
            assert_eq!(r.call(&[2100], rtc_is_leap_year), 0);
            assert_eq!(r.call(&[2024], rtc_is_leap_year), 1);
        }
    }

    #[test]
    fn a_dos_time_round_trips_and_an_impossible_one_is_refused() {
        let mut r = Rig::new();
        {
            // 2026-10-19 16:42:58.
            let dos =
                ((2026 - 1980) << 25) | (10 << 21) | (19 << 16) | (16 << 11) | (42 << 5) | (58 / 2);
            assert_eq!(r.call(&[TIME, dos], rtc_set_dos_time), 0);
            assert_eq!(r.date(), [2026, 10, 19, 16, 42, 58]);
            assert_eq!(r.call(&[TIME], rtc_check_valid), 0);
            assert_eq!(r.call(&[TIME, OUT], rtc_get_dos_time), 0);
            assert_eq!(r.u32_at(OUT), dos);
            // Second field 30 is 60 seconds; month 0 does not exist.
            assert_eq!(
                r.call(&[TIME, dos | 30], rtc_set_dos_time),
                SCE_RTC_ERROR_INVALID_SECOND
            );
            assert_eq!(
                r.call(&[TIME, dos & !(0xf << 21)], rtc_set_dos_time),
                SCE_RTC_ERROR_INVALID_MONTH
            );
        }
    }

    #[test]
    fn set_time_t_breaks_a_pre_1970_second_down_to_the_right_day() {
        let mut r = Rig::new();
        {
            assert_eq!(r.call(&[TIME, -1i32 as u32], rtc_set_time_t), 0);
            assert_eq!(r.date(), [1969, 12, 31, 23, 59, 59]);
            assert_eq!(r.call(&[TIME, OUT], rtc_get_time_t), 0);
            assert_eq!(r.u32_at(OUT) as i32, -1);
        }
    }

    #[test]
    fn a_win32_file_time_round_trips_through_the_broken_down_form() {
        let mut r = Rig::new();
        {
            let ft = win32_file_time(1_760_000_000, 123_456);
            assert_eq!(
                r.call(
                    &[TIME, 0, ft as u32, (ft >> 32) as u32],
                    rtc_set_win32_file_time
                ),
                0
            );
            assert_eq!(r.call(&[TIME, OUT], rtc_get_win32_file_time), 0);
            assert_eq!(r.u32_at(OUT) as u64 | (r.u32_at(OUT + 4) as u64) << 32, ft);
        }
    }

    #[test]
    fn rfc3339_at_an_offset_parses_back_to_the_same_tick() {
        let mut r = Rig::new();
        {
            let t = RTC_UNIX_EPOCH_TICKS as i64 + 1_760_000_000 * 1_000_000 + 250_000;
            r.with(&[], |ctx, _| write_tick(ctx, TICK_A, t));
            for tz in [0i32, -300, 330, 60 * 13] {
                assert_eq!(r.call(&[TEXT, TICK_A, tz as u32], rtc_format_rfc3339), 0);
                let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
                assert_eq!(r.call(&[TICK_B, TEXT], rtc_parse_rfc3339), 0, "{text}");
                assert_eq!(
                    r.with(&[], |ctx, _| read_tick(ctx, TICK_B)),
                    t,
                    "tz {tz}: {text}"
                );
            }
            // The wall clock moves with the offset, and the offset is printed as such.
            r.call(&[TEXT, TICK_A, -300i32 as u32], rtc_format_rfc3339);
            let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
            assert!(text.ends_with("-05:00"), "{text}");
        }
    }

    /// The mail-date form of a known instant, its weekday from the same day count, and the
    /// fixed `+0000` zone of local time here; the RFC 3339 text of the same tick names the
    /// same date and time.
    #[test]
    fn rfc2822_local_time_names_the_same_instant_as_rfc3339() {
        let mut r = Rig::new();
        {
            let t = RTC_UNIX_EPOCH_TICKS as i64 + 1_760_000_000 * 1_000_000 + 250_000;
            r.with(&[], |ctx, _| write_tick(ctx, TICK_A, t));
            assert_eq!(r.call(&[TEXT, TICK_A], rtc_format_rfc2822_local_time), 0);
            let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
            assert_eq!(text, "Thu, 09 Oct 2025 08:53:20 +0000");
            assert_eq!(r.call(&[TEXT, TICK_A], rtc_format_rfc3339_local_time), 0);
            let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
            assert!(text.starts_with("2025-10-09T08:53:20"), "{text}");
            // The epoch itself: a Thursday, and the first day of its month.
            r.with(&[], |ctx, _| write_tick(ctx, TICK_A, RTC_UNIX_EPOCH_TICKS as i64));
            r.call(&[TEXT, TICK_A], rtc_format_rfc2822_local_time);
            let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
            assert_eq!(text, "Thu, 01 Jan 1970 00:00:00 +0000");
            assert_eq!(
                r.call(&[0, TICK_A], rtc_format_rfc2822_local_time),
                SCE_RTC_ERROR_INVALID_POINTER
            );
        }
    }

    #[test]
    fn compare_tick_orders_ticks() {
        let mut r = Rig::new();
        {
            r.with(&[], |ctx, _| write_tick(ctx, TICK_A, 5));
            r.with(&[], |ctx, _| write_tick(ctx, TICK_B, 7));
            assert_eq!(r.call(&[TICK_A, TICK_B], rtc_compare_tick), -1);
            assert_eq!(r.call(&[TICK_B, TICK_A], rtc_compare_tick), 1);
            assert_eq!(r.call(&[TICK_A, TICK_A], rtc_compare_tick), 0);
            assert_eq!(
                r.call(&[0, TICK_A], rtc_compare_tick),
                SCE_RTC_ERROR_INVALID_POINTER
            );
        }
    }
}

/// The Wi-Fi MAC this console reports. A Vita has one whether or not it is connected, so an
/// offline answer is still an address - and, like `libkernel::OPEN_PS_ID`, what matters is that
/// it is STABLE across boots and runs (a title may key a local profile or an ad-hoc identity on
/// it) and plausible: a LOCALLY ADMINISTERED unicast address (first octet 0x02), so it can never
/// collide with a vendor-assigned one. The last five octets spell "vitas".
const NET_MAC_ADDRESS: [u8; 6] = [0x02, 0x76, 0x69, 0x74, 0x61, 0x73];

/// `SCE_NET_EINVAL` - a null address to write into.
const SCE_NET_ERROR_EINVAL: u32 = 0x8041_0116;

/// int sceNetGetMacAddress(SceNetEtherAddr *addr, int flags)
///
/// First called by a 2011 fighting title at its title screen. `flags` selects nothing a title
/// can observe here (there is one interface), so it is read and ignored.
#[hostcall]
pub(super) fn net_get_mac_address(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    addr: Ptr,
    _flags: i32,
) -> i32 {
    if addr.is_null() {
        SCE_NET_ERROR_EINVAL as i32
    } else {
        ctx.write_bytes(addr.addr(), &NET_MAC_ADDRESS);
        0
    }
}

#[cfg(test)]
mod unnamed_terms_dialog_tests {
    //! The unnamed terms-acceptance family through the real dispatch: it opens, finishes, an
    //! abort leaves it to finish, the result is "nothing accepted", and term closes it.
    use crate::host::{GuestCtx, VitaState};
    use crate::nid::services as sv;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    fn call(st: &mut VitaState, bytes: &mut [u8], nid: u32, a0: u32) -> u32 {
        let mut regs = [0u32; REG_COUNT];
        regs[0] = a0;
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        crate::vita::dispatch(0xE537_816C, nid, &mut ctx, st);
        regs[0]
    }

    #[test]
    fn opens_finishes_and_accepts_nothing() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xAAu8; 0x400];
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_INIT, 0x100), 0);
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_ABORT, 0), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS, 0),
            2,
            "an abort leaves it to finish"
        );
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT, 0x200), 0);
        assert_eq!(&b[0x200..0x20C], &[0u8; 0xC], "nothing accepted, no version");
        assert_eq!(b[0x20C], 0xAA, "nothing past the established words");
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_TERM, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS, 0), 0);
    }
}

#[cfg(test)]
mod coredump_tests {
    //! The coredump registration through the real dispatch: argument validation,
    //! the double-register refusal, the unregister round-trip, and the user-data
    //! append reporting that no capture is ever active.
    use crate::host::{GuestCtx, VitaState};
    use crate::nid::coredump as cd;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    fn call(st: &mut VitaState, bytes: &mut [u8], lib: u32, nid: u32, args: &[u32]) -> i32 {
        let mut regs = [0u32; REG_COUNT];
        regs[..args.len()].copy_from_slice(args);
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        crate::vita::dispatch(lib, nid, &mut ctx, st);
        regs[0] as i32
    }

    #[test]
    fn register_unregister_round_trip() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let lib = 0xA143_A77F;
        assert_eq!(
            call(&mut st, &mut b, lib, cd::REGISTER_COREDUMP_HANDLER, &[0, 0x1000, 0]),
            super::SCE_COREDUMP_ERROR_INVALID,
            "null handler"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x800, 0]
            ),
            super::SCE_COREDUMP_ERROR_INVALID,
            "stack below the minimum"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x1000, 0x400]
            ),
            super::SCE_COREDUMP_ERROR_INVALID,
            "handler_arg past the end of memory"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x1000, 0]
            ),
            0
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                lib,
                cd::REGISTER_COREDUMP_HANDLER,
                &[0x8100_1001, 0x1000, 0]
            ),
            super::SCE_COREDUMP_ERROR_ALREADY_REGISTERED
        );
        assert_eq!(
            call(&mut st, &mut b, 0x2646_E9D8, cd::WRITE_USER_DATA, &[0x100, 4]),
            super::SCE_COREDUMP_ERROR_NO_USER_DATA,
            "no capture is ever active"
        );
        assert_eq!(
            call(&mut st, &mut b, lib, cd::UNREGISTER_COREDUMP_HANDLER, &[]),
            0
        );
        assert_eq!(
            call(&mut st, &mut b, lib, cd::UNREGISTER_COREDUMP_HANDLER, &[]),
            super::SCE_COREDUMP_ERROR_NO_HANDLER
        );
    }
}

#[cfg(test)]
mod json_tests {
    use super::*;
    use crate::host::{SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use vitaslop_transpiler::abi::REG_COUNT;

    type Entry = fn(&mut GuestCtx, &mut VitaState);

    const STACK: u32 = 0x700;
    const MEM_BYTES: usize = 0x800000;

    struct Run {
        regs: [u32; REG_COUNT],
        vfp: [u32; VFP_ARG_COUNT],
        bytes: Vec<u8>,
        st: VitaState,
    }

    impl Run {
        fn new() -> Self {
            Run {
                regs: [0; REG_COUNT],
                vfp: [0; VFP_ARG_COUNT],
                bytes: vec![0u8; MEM_BYTES],
                st: VitaState::new(0, MEM_BYTES as u32, Box::new(DeterministicWorld::default())),
            }
        }

        fn call(&mut self, f: Entry, args: &[u32]) -> i32 {
            self.regs = [0; REG_COUNT];
            for (i, a) in args.iter().enumerate() {
                if i < 4 {
                    self.regs[i] = *a;
                } else {
                    let at = (STACK + 4 * (i as u32 - 4)) as usize;
                    self.bytes[at..at + 4].copy_from_slice(&a.to_le_bytes());
                }
            }
            self.regs[13] = STACK;
            {
                let mut mem = SliceMemory(&mut self.bytes);
                let mut ctx = GuestCtx::new(&mut self.regs, &mut self.vfp, &mut mem, 0);
                f(&mut ctx, &mut self.st);
            }
            self.regs[0] as i32
        }

        fn word(&self, at: u32) -> u32 {
            u32::from_le_bytes(self.bytes[at as usize..at as usize + 4].try_into().unwrap())
        }

        fn word64(&self, at: u32) -> u64 {
            u64::from_le_bytes(self.bytes[at as usize..at as usize + 8].try_into().unwrap())
        }

        fn cstr(&self, at: u32) -> String {
            let mut out = Vec::new();
            let mut i = at as usize;
            while i < self.bytes.len() && self.bytes[i] != 0 {
                out.push(self.bytes[i]);
                i += 1;
            }
            String::from_utf8(out).unwrap()
        }

        fn put(&mut self, at: u32, data: &[u8]) {
            self.bytes[at as usize..at as usize + data.len()].copy_from_slice(data);
        }

        fn init_lib(&mut self) {
            self.put(0x100, &1u32.to_le_bytes());
            self.put(0x104, &0u32.to_le_bytes());
            self.put(0x108, &4096u32.to_le_bytes());
            assert_eq!(self.call(json_initializer_initialize, &[0x90, 0x100]), 0);
        }
    }

    #[test]
    fn parse_all_types() {
        let doc = JsonParser::parse(
            r#"{"b":true,"i":-7,"u":18446744073709551615,"r":1.5,"s":"hi","a":[1,2],"o":{"x":null}}"#,
        )
        .unwrap();
        let mut out = String::new();
        json_serialize(&doc, &mut out);
        assert_eq!(
            out,
            r#"{"b":true,"i":-7,"u":18446744073709551615,"r":1.5,"s":"hi","a":[1,2],"o":{"x":null}}"#
        );
    }

    #[test]
    fn parse_escapes_and_numbers() {
        let doc = JsonParser::parse(r#""a\nbé𝄞""#).unwrap();
        assert_eq!(doc, JsonValue::Str("a\nbé\u{1d11e}".to_string()));
        assert_eq!(JsonParser::parse("0").unwrap(), JsonValue::Int(0));
        assert_eq!(
            JsonParser::parse("9223372036854775807").unwrap(),
            JsonValue::Int(i64::MAX)
        );
        assert_eq!(
            JsonParser::parse("9223372036854775808").unwrap(),
            JsonValue::UInt(9223372036854775808)
        );
        assert_eq!(
            JsonParser::parse("1e3").unwrap(),
            JsonValue::Real(1000.0)
        );
        let mut out = String::new();
        json_serialize(&JsonParser::parse("1e3").unwrap(), &mut out);
        assert_eq!(out, "1000.0");
    }

    #[test]
    fn parse_rejects_malformed() {
        for bad in [
            "",
            " ",
            "{",
            "[1,]",
            "{\"a\":}",
            "01",
            "1.",
            ".5",
            "+1",
            "tru",
            "'x'",
            "{\"a\" 1}",
            "\"abc",
            "\"\\ud800\"",
            "\"a\x01b\"",
            "{\"a\":1} extra",
        ] {
            assert!(JsonParser::parse(bad).is_err(), "accepted: {bad:?}");
        }
        let deep = "[".repeat(300) + &"]".repeat(300);
        assert!(JsonParser::parse(&deep).is_err());
    }

    #[test]
    fn serialize_round_trip() {
        let text = r#"{"name":"RE2","scores":[10,20.5,true,null],"meta":{"ok":false}}"#;
        let first = JsonParser::parse(text).unwrap();
        let mut s1 = String::new();
        json_serialize(&first, &mut s1);
        let second = JsonParser::parse(&s1).unwrap();
        let mut s2 = String::new();
        json_serialize(&second, &mut s2);
        assert_eq!(s1, s2);
        assert_eq!(s1, text);
    }

    #[test]
    fn to_string_rules() {
        let mut s = String::new();
        json_to_string(&JsonValue::Str("raw".to_string()), &mut s);
        assert_eq!(s, "raw");
        s.clear();
        json_to_string(&JsonValue::Int(-42), &mut s);
        assert_eq!(s, "-42");
        s.clear();
        json_to_string(&JsonValue::Bool(true), &mut s);
        assert_eq!(s, "true");
        s.clear();
        json_to_string(&JsonValue::Null, &mut s);
        assert_eq!(s, "null");
        s.clear();
        json_to_string(&JsonValue::Real(2.5), &mut s);
        assert_eq!(s, "2.5");
        s.clear();
        json_to_string(&JsonValue::Arr(vec![JsonValue::Int(1)]), &mut s);
        assert_eq!(s, "[1]");
    }

    #[test]
    fn initializer_lifecycle() {
        let mut run = Run::new();
        assert_eq!(run.call(json_initializer_initialize, &[0x90, 0]), JSON_ERROR_MEM_ALLOC);
        run.put(0x100, &0u32.to_le_bytes());
        run.put(0x108, &4096u32.to_le_bytes());
        assert_eq!(
            run.call(json_initializer_initialize, &[0x90, 0x100]),
            JSON_ERROR_MEM_ALLOC
        );
        run.put(0x100, &1u32.to_le_bytes());
        run.put(0x108, &0u32.to_le_bytes());
        assert_eq!(
            run.call(json_initializer_initialize, &[0x90, 0x100]),
            JSON_ERROR_EMPTY_BUF
        );
        run.put(0x108, &4096u32.to_le_bytes());
        assert_eq!(run.call(json_initializer_initialize, &[0x90, 0x100]), 0);
        assert_eq!(
            run.call(json_initializer_initialize, &[0x90, 0x100]),
            JSON_ERROR_LOADED
        );
        assert_eq!(run.call(json_initializer_terminate, &[0x90]), 0);
        assert_eq!(
            run.call(json_initializer_terminate, &[0x90]),
            JSON_ERROR_UNLOADED
        );
    }

    #[test]
    fn parse_before_initialize_is_unloaded() {
        let mut run = Run::new();
        run.put(0x200, b"{}");
        assert_eq!(
            run.call(json_parser_parse, &[0x300, 0x200, 2]),
            JSON_ERROR_UNLOADED
        );
    }

    #[test]
    fn string_round_trip() {
        let mut run = Run::new();
        assert_eq!(run.call(json_string_ctor, &[0x100]), 0x100);
        assert_eq!(run.call(json_string_length, &[0x100]), 0);
        run.put(0x200, b"hello\0");
        assert_eq!(run.call(json_string_ctor_cstr, &[0x120, 0x200]), 0x120);
        assert_eq!(run.call(json_string_length, &[0x120]), 5);
        assert_eq!(run.call(json_string_size, &[0x120]), 5);
        let cstr = run.call(json_string_c_str, &[0x120]) as u32;
        assert_eq!(run.cstr(cstr), "hello");
        assert_eq!(run.call(json_string_compare, &[0x120, 0x200]), 1);
        run.put(0x210, b"world\0");
        assert_eq!(run.call(json_string_compare, &[0x120, 0x210]), 0);
        assert_eq!(run.call(json_string_assign, &[0x100, 0x120]), 0x100);
        assert_eq!(run.call(json_string_length, &[0x100]), 5);
        let cstr = run.call(json_string_c_str, &[0x100]) as u32;
        assert_eq!(run.cstr(cstr), "hello");
    }

    #[test]
    fn value_int_ctor_and_getters() {
        let mut run = Run::new();
        let v: i64 = -1_234_567_890_123_456_789;
        let lo = v as u64 as u32;
        let hi = (v as u64 >> 32) as u32;
        assert_eq!(run.call(json_value_ctor_i64, &[0x100, 0, lo, hi]), 0x100);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_INT as i32);
        let cell = run.call(json_value_get_integer, &[0x100]) as u32;
        assert_eq!(run.word64(cell), v as u64);
        let ucell = run.call(json_value_get_uinteger, &[0x100]) as u32;
        assert_eq!(run.word64(ucell), v as u64);
        assert_eq!(run.call(json_value_count, &[0x100]), 0);
        run.call(json_value_clear, &[0x100]);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_NULL as i32);
        let cell = run.call(json_value_get_boolean, &[0x100]) as u32;
        assert_eq!(run.word64(cell), 0);
    }

    #[test]
    fn null_access_callback_is_stored_not_called() {
        let mut run = Run::new();
        run.call(json_value_ctor, &[0x100]);
        assert_eq!(
            run.call(json_value_set_null_access_callback, &[0x100, 0x1234, 0x5678]),
            0
        );
        assert_eq!(run.word(0x100 + JSON_VALUE_CB), 0x1234);
        assert_eq!(run.word(0x100 + JSON_VALUE_USER_DATA), 0x5678);
    }

    #[test]
    fn array_push_back_and_iterator_walk() {
        let mut run = Run::new();
        assert_eq!(run.call(json_array_ctor, &[0x100]), 0x100);
        for (i, n) in [10i64, 20, 30].iter().enumerate() {
            let at = 0x200 + (i as u32) * 0x40;
            let lo = *n as u64 as u32;
            let hi = (*n as u64 >> 32) as u32;
            run.call(json_value_ctor_i64, &[at, 0, lo, hi]);
            run.call(json_array_push_back, &[0x100, at]);
        }
        assert_eq!(run.call(json_array_size, &[0x100]), 3);
        assert_eq!(run.call(json_array_begin, &[0x600, 0x100]), 0x600);
        assert_eq!(run.call(json_array_end, &[0x604, 0x100]), 0x604);
        let it = 0x600;
        let end = 0x604;
        let mut seen = Vec::new();
        while run.call(json_array_iter_ne, &[it, end]) == 1 {
            let elem = run.call(json_array_iter_deref, &[it]) as u32;
            seen.push(run.word64(elem + JSON_VALUE_UNION) as i64);
            run.call(json_array_iter_inc, &[it]);
        }
        assert_eq!(seen, vec![10, 20, 30]);
        assert_eq!(run.call(json_array_iter_ne, &[it, end]), 0);
    }

    #[test]
    fn object_insert_lookup_and_iterator_walk() {
        let mut run = Run::new();
        assert_eq!(run.call(json_object_ctor, &[0x100]), 0x100);
        run.put(0x200, b"name\0");
        run.call(json_string_ctor_cstr, &[0x220, 0x200]);
        let member = run.call(json_object_index, &[0x100, 0x220]) as u32;
        assert_ne!(member, 0);
        run.put(0x240, b"ada\0");
        run.call(json_string_ctor_cstr, &[0x260, 0x240]);
        run.call(json_value_ctor_string, &[0x280, 0x260]);
        run.call(json_value_assign, &[member, 0x280]);
        let again = run.call(json_object_index, &[0x100, 0x220]) as u32;
        assert_eq!(again, member);
        assert_eq!(run.call(json_value_get_type, &[member]), JSON_TYPE_STRING as i32);
        assert_eq!(run.call(json_object_begin, &[0x600, 0x100]), 0x600);
        assert_eq!(run.call(json_object_end, &[0x604, 0x100]), 0x604);
        let it = 0x600;
        let end = 0x604;
        assert_eq!(run.call(json_object_iter_ne, &[it, end]), 1);
        let pair = run.call(json_object_iter_arrow, &[it]) as u32;
        let key_obj = pair + JSON_PAIR_KEY;
        let cstr = run.call(json_string_c_str, &[key_obj]) as u32;
        assert_eq!(run.cstr(cstr), "name");
        let val = pair + JSON_PAIR_VALUE;
        assert_eq!(run.call(json_value_get_type, &[val]), JSON_TYPE_STRING as i32);
        assert_eq!(run.call(json_object_iter_inc, &[it]), it as i32);
        assert_eq!(run.call(json_object_iter_ne, &[it, end]), 0);
    }

    #[test]
    fn parse_walk_serialize_round_trip() {
        let mut run = Run::new();
        run.init_lib();
        let text = br#"{"a":1,"b":[true,"x"],"c":{"d":2.5}}"#;
        run.put(0x200, text);
        run.call(json_value_ctor, &[0x300]);
        assert_eq!(
            run.call(json_parser_parse, &[0x300, 0x200, text.len() as u32]),
            0
        );
        assert_eq!(run.call(json_value_get_type, &[0x300]), JSON_TYPE_OBJECT as i32);
        assert_eq!(run.call(json_value_count, &[0x300]), 3);
        run.put(0x400, b"a\0");
        let a = run.call(json_value_index_cstr, &[0x300, 0x400]) as u32;
        assert_eq!(run.call(json_value_get_type, &[a]), JSON_TYPE_INT as i32);
        let cell = run.call(json_value_get_integer, &[a]) as u32;
        assert_eq!(run.word64(cell), 1);
        run.call(json_value_to_string, &[a, 0x500]);
        let cstr = run.call(json_string_c_str, &[0x500]) as u32;
        assert_eq!(run.cstr(cstr), "1");
        run.call(json_value_serialize, &[0x300, 0x520]);
        let cstr = run.call(json_string_c_str, &[0x520]) as u32;
        assert_eq!(run.cstr(cstr), String::from_utf8(text.to_vec()).unwrap());
        run.put(0x600, b"{bad");
        assert_eq!(
            run.call(json_parser_parse, &[0x300, 0x600, 4]),
            JSON_ERROR_INVALID_TOKEN
        );
        assert_eq!(run.call(json_value_count, &[0x300]), 3);
    }

    #[test]
    fn value_set_type_and_wrong_type_getters() {
        let mut run = Run::new();
        run.call(json_value_ctor, &[0x100]);
        run.call(json_value_set_type, &[0x100, JSON_TYPE_ARRAY]);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_ARRAY as i32);
        let arr = run.call(json_value_get_array, &[0x100]) as u32;
        assert_ne!(arr, 0);
        assert_eq!(run.call(json_array_size, &[arr]), 0);
        let s = run.call(json_value_get_string, &[0x100]) as u32;
        assert_ne!(s, 0);
        assert_eq!(run.call(json_string_length, &[s]), 0);
        run.call(json_value_set_type, &[0x100, 99]);
        assert_eq!(run.call(json_value_get_type, &[0x100]), JSON_TYPE_ARRAY as i32);
    }

    #[test]
    fn crafted_count_above_cap_copies_nothing() {
        let mut run = Run::new();
        assert_eq!(run.call(json_array_ctor, &[0x100]), 0x100);
        run.call(json_value_ctor_i64, &[0x200, 0, 7, 0]);
        run.call(json_array_push_back, &[0x100, 0x200]);
        assert_eq!(run.call(json_array_size, &[0x100]), 1);
        let imp = run.word(0x100);
        assert_ne!(imp, 0);
        // A guest-controlled count above the capacity is refused, not looped over.
        run.put(imp, &0xFFFF_FFFFu32.to_le_bytes());
        run.put(0x300 + JSON_VALUE_UNION, &(imp as u64).to_le_bytes());
        run.put(0x300 + JSON_VALUE_TYPE, &JSON_TYPE_ARRAY.to_le_bytes());
        assert_eq!(run.call(json_value_assign, &[0x400, 0x300]), 0x400);
        assert_eq!(
            run.call(json_value_get_type, &[0x400]),
            JSON_TYPE_NULL as i32
        );
    }

    #[test]
    fn crafted_huge_cap_grow_is_refused() {
        let mut run = Run::new();
        assert_eq!(run.call(json_array_ctor, &[0x100]), 0x100);
        run.call(json_value_ctor_i64, &[0x200, 0, 7, 0]);
        run.call(json_array_push_back, &[0x100, 0x200]);
        let imp = run.word(0x100);
        assert_ne!(imp, 0);
        run.put(imp, &0x8000_0000u32.to_le_bytes());
        run.put(imp + JSON_IMPL_CAP, &0x8000_0000u32.to_le_bytes());
        run.call(json_array_push_back, &[0x100, 0x200]);
        assert_eq!(run.call(json_array_size, &[0x100]) as u32, 0x8000_0000);
        // Same shape on the object side: the insert is refused.
        assert_eq!(run.call(json_object_ctor, &[0x300]), 0x300);
        let oimp = run.word(0x300);
        assert_ne!(oimp, 0);
        run.put(oimp, &0x8000_0000u32.to_le_bytes());
        run.put(oimp + JSON_IMPL_CAP, &0x8000_0000u32.to_le_bytes());
        run.put(0x400, b"zz\0");
        run.call(json_string_ctor_cstr, &[0x420, 0x400]);
        assert_eq!(run.call(json_object_index, &[0x300, 0x420]), 0);
        assert_eq!(run.word(oimp), 0x8000_0000);
    }

    #[test]
    fn wrong_type_getters_share_one_empty_cell() {
        let mut run = Run::new();
        run.call(json_value_ctor_i64, &[0x100, 0, 42, 0]);
        let b1 = run.call(json_value_get_boolean, &[0x100]) as u32;
        let b2 = run.call(json_value_get_boolean, &[0x100]) as u32;
        assert_ne!(b1, 0);
        assert_eq!(b1, b2);
        let s1 = run.call(json_value_get_string, &[0x100]) as u32;
        let s2 = run.call(json_value_get_string, &[0x100]) as u32;
        assert_ne!(s1, 0);
        assert_eq!(s1, s2);
        assert_ne!(s1, b1);
        run.put(0x400, b"hi\0");
        run.call(json_string_ctor_cstr, &[0x420, 0x400]);
        run.call(json_value_ctor_string, &[0x440, 0x420]);
        assert_eq!(run.call(json_value_get_uinteger, &[0x440]) as u32, b1);
        // An index past the end returns the same shared empty value twice.
        assert_eq!(run.call(json_array_ctor, &[0x200]), 0x200);
        run.call(json_array_push_back, &[0x200, 0x100]);
        run.call(json_value_ctor_array, &[0x300, 0x200]);
        let m1 = run.call(json_value_index_uint, &[0x300, 99]) as u32;
        let m2 = run.call(json_value_index_uint, &[0x300, 100]) as u32;
        assert_ne!(m1, 0);
        assert_eq!(m1, m2);
        assert_ne!(m1, b1);
    }

    #[test]
    fn ctor_copy_leaves_a_null_value_when_the_heap_is_exhausted() {
        let mut run = Run::new();
        // Small sources, built before the heap is burned: a string, an array
        // with one element, and an empty object.
        run.put(0x400, b"hi\0");
        run.call(json_string_ctor_cstr, &[0x420, 0x400]);
        assert_eq!(run.call(json_array_ctor, &[0x200]), 0x200);
        run.call(json_value_ctor_i64, &[0x240, 0, 7, 0]);
        run.call(json_array_push_back, &[0x200, 0x240]);
        assert_eq!(run.call(json_object_ctor, &[0x300]), 0x300);
        // Burn the guest heap: 256KB strings first, then 1KB ones for the
        // tail a big string no longer fits into. Each round allocates about
        // twice its string, and the heap holds about two megabytes; the
        // probe set_type fails once fewer than a few bytes remain.
        run.put(0x1000, &vec![b'x'; 0x40000]);
        run.put(0x1000 + 0x40000, &[0]);
        for _ in 0..32 {
            run.call(json_string_ctor_cstr, &[0x420, 0x1000]);
            run.call(json_value_ctor_string, &[0x440, 0x420]);
            if run.word(0x420) == 0 {
                break;
            }
        }
        assert_eq!(run.word(0x420), 0, "the big strings never filled the heap");
        run.put(0x1000, &vec![b'y'; 0x400]);
        run.put(0x1000 + 0x400, &[0]);
        let mut exhausted = false;
        for i in 0..512 {
            run.call(json_string_ctor_cstr, &[0x420, 0x1000]);
            run.call(json_value_ctor_string, &[0x440, 0x420]);
            let probe = 0x8000 + i * 0x20;
            run.call(json_value_set_type, &[probe, JSON_TYPE_STRING]);
            if run.call(json_value_get_type, &[probe]) == JSON_TYPE_NULL as i32 {
                exhausted = true;
                break;
            }
        }
        assert!(exhausted, "the heap was never exhausted");
        // A copy constructor that cannot allocate leaves a null value, not
        // a typed value with a null implementation behind it.
        run.call(json_value_ctor_string, &[0x460, 0x420]);
        assert_eq!(run.call(json_value_get_type, &[0x460]), JSON_TYPE_NULL as i32);
        assert_eq!(run.word64(0x460 + JSON_VALUE_UNION), 0);
        run.call(json_value_ctor_array, &[0x470, 0x200]);
        assert_eq!(run.call(json_value_get_type, &[0x470]), JSON_TYPE_NULL as i32);
        assert_eq!(run.word64(0x470 + JSON_VALUE_UNION), 0);
        run.call(json_value_ctor_object, &[0x480, 0x300]);
        assert_eq!(run.call(json_value_get_type, &[0x480]), JSON_TYPE_NULL as i32);
        assert_eq!(run.word64(0x480 + JSON_VALUE_UNION), 0);
    }
}
