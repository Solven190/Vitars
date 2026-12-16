//! SceCommonDialog families: message, IME, net-check and unnamed-terms dialogs.

use super::*;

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
///
/// The same span on the virtual clock is the fallback ONLY for a dialog opened before
/// the first flip by a boot path that waits for FINISHED before it ever flips: flips
/// alone would be a circular wait there. The scheduler advances that clock while guest
/// code runs, so polling alone reaches the deadline. Once any flip has happened the
/// clock cannot finish a dialog - the flip span alone decides, however long the guest
/// then goes without flipping - or the two-flip guarantee above would be a time span
/// in disguise for every dialog opened after boot.
fn dialog_running_flips() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::knobs::var("VITASLOP_DIALOG_RUNNING_FRAMES")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(2)
    })
}

/// Whether the dialog family at `index` has finished its RUNNING span: immediately on
/// the run-to-completion host (and when the span is configured to zero), otherwise once
/// the flip span has elapsed - or, for a dialog opened before the first flip and still
/// unflipped, once the equivalent virtual-clock span has (see [`dialog_running_flips`]).
fn dialog_finished(st: &VitaState, index: usize) -> bool {
    let flips = dialog_running_flips();
    st.aborted_dialogs & (1 << index) != 0
        || !st.is_preemptive()
        || st.flip_count().saturating_sub(st.dialog_opened_flip[index]) >= flips
        || (st.dialog_opened_flip[index] == 0
            && st.flip_count() == 0
            && st.now_us().saturating_sub(st.dialog_opened_us[index])
                >= flips.saturating_mul(1_000_000) / 60)
}

/// One bit per dialog family in [`VitaState::open_dialogs`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::vita) enum DialogFamily {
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
    /// The photo review dialog - "look at this photo". There is no person here
    /// to review it, so it opens and closes the way the photo picker beside it
    /// does; its published result struct carries the same leading result word
    /// as the picker's (see [`dialog_get_result`]).
    PhotoReview = 16,
}

/// `int SceCommonDialog_D1858A78(result *)` - the [`DialogFamily::UnnamedTerms`] result read.
///
/// Writes the three words the calling title is seen to read - a leading word it never reads,
/// the outcome at +4 and the accepted version at +8 - all zero: "not accepted, no version",
/// which the title answers the way it answers a declined dialog (it keeps no new version and
/// stays off its online path). Nothing past +0xC is written; the title's buffer is no larger
/// than 0x2C, and no other field of it is established.
pub(in crate::vita) fn unnamed_terms_dialog_get_result(ctx: &mut GuestCtx, st: &mut VitaState) {
    let result = ctx.arg(0);
    if result == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if !dialog_is_open(st, DialogFamily::UnnamedTerms) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if !dialog_finished(st, DialogFamily::UnnamedTerms as usize) {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    ctx.write_bytes(result, &[0u8; 0xC]);
    ctx.ret(0);
}

/// The unnamed terms family's abort: the caller keeps polling for FINISHED
/// after aborting, so an open dialog is left to finish rather than closed.
pub(in crate::vita) fn unnamed_terms_dialog_abort(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::UnnamedTerms) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    ctx.ret(0);
}

/// `SceImeDialogButton`: which button dismissed the text-entry dialog.
const SCE_IME_DIALOG_BUTTON_NONE: u32 = 0;

const SCE_IME_DIALOG_BUTTON_CLOSE: u32 = 1;

const SCE_IME_DIALOG_BUTTON_ENTER: u32 = 2;

/// `SceImeDialogErrorCode` values (psp2/ime_dialog.h).
const IME_DIALOG_ERROR_PARAM: u32 = 0x8010_2001;

const IME_DIALOG_ERROR_INVALID_DIALOG_MODE: u32 = 0x8010_2003;

const IME_DIALOG_ERROR_INVALID_TEXT_BOX_MODE: u32 = 0x8010_2004;

/// `SCE_COMMON_DIALOG_ERROR_IME_IN_USE`: the `sceIme` keyboard is already open.
const DIALOG_ERROR_IME_IN_USE: u32 = 0x8002_0430;

/// `SCE_IME_DIALOG_MAX_TEXT_LENGTH`.
const IME_DIALOG_MAX_TEXT_LENGTH: u32 = 2048;

/// The open IME dialog, captured at Init: where the submitted text goes and
/// how the person answered. Unlike the other families it does not finish on
/// a span of flips or clock - it holds RUNNING, from before the first frame
/// on, until the front end submits or cancels (see
/// [`crate::world::World::poll_ime_dialog`]); a world with nobody to ask
/// answers canceled on the first poll, which is the old instant CLOSE.
#[derive(Clone, Default)]
pub struct ImeDialogState {
    input_buf: u32,
    max_len: usize,
    result: i32,
    button: u32,
    /// The person answered (or the title aborted): FINISHED until Term.
    finished: bool,
    /// Dialogs opened so far, kept across Term so a front end can tell a
    /// reopened dialog from the one it already dismissed even within one
    /// run chunk.
    sessions: u64,
}

impl ImeDialogState {
    /// Whether the dialog is on screen waiting for the person, which is what
    /// a front end shows its text entry for.
    pub fn awaiting_answer(&self) -> bool {
        self.input_buf != 0 && !self.finished
    }

    /// Whether a dialog is open at all, answered or not, until Term.
    pub(crate) fn is_open(&self) -> bool {
        self.input_buf != 0
    }

    /// Dialogs opened so far (see `sessions`).
    pub fn session_count(&self) -> u64 {
        self.sessions
    }
}

/// int sceImeDialogInit(const SceImeDialogParam *param)
/// `SceImeDialogParam` (psp2/ime_dialog.h, 0xA8 bytes): type +0x14, option
/// +0x18, dialogMode +0x20, textBoxMode +0x24, title +0x28, maxTextLength
/// +0x2C, initialText +0x30, inputTextBuffer +0x34, commonParam +0x38,
/// enterLabel +0x84.
pub(in crate::vita) fn ime_dialog_init(ctx: &mut GuestCtx, st: &mut VitaState) {
    let param = ctx.arg(0);
    if param == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if dialog_is_open(st, DialogFamily::Ime) {
        ctx.ret(DIALOG_ERROR_BUSY);
        return;
    }
    if st.ime.is_open() {
        ctx.ret(DIALOG_ERROR_IME_IN_USE);
        return;
    }
    // The whole SceImeDialogParam must lie in guest memory.
    if ctx.read_bytes(param, 0xA8).len() != 0xA8 {
        ctx.ret(IME_DIALOG_ERROR_PARAM);
        return;
    }
    let word = |off: u32| ctx.read_u32(param + off);
    if word(0x20) > 1 {
        ctx.ret(IME_DIALOG_ERROR_INVALID_DIALOG_MODE);
        return;
    }
    if word(0x24) > 2 {
        ctx.ret(IME_DIALOG_ERROR_INVALID_TEXT_BOX_MODE);
        return;
    }
    let max_len = word(0x2C);
    let input_buf = word(0x34);
    // The SceIme fields the dialog shares with sceImeOpen: type 0..=5, the
    // three option bits, enterLabel 0..=3.
    if max_len == 0
        || max_len > IME_DIALOG_MAX_TEXT_LENGTH
        || input_buf == 0
        || word(0x14) > 5
        || word(0x18) & !0x7 != 0
        || ctx.read_bytes(param + 0x84, 1)[0] > 3
    {
        ctx.ret(IME_DIALOG_ERROR_PARAM);
        return;
    }
    let title = word(0x28);
    if title != 0 {
        let units: Vec<u16> = (0..128)
            .map(|i| ctx.read_u16(title + 2 * i))
            .take_while(|&u| u != 0)
            .collect();
        tracing::info!(
            target: "vitaslop::status",
            "sceImeDialogInit: title {:?} max {}",
            String::from_utf16_lossy(&units),
            max_len,
        );
    }
    // An answer queued for a dialog that has since closed was not typed
    // into this one.
    let _ = st.world.poll_ime_dialog();
    st.ime_dialog = ImeDialogState {
        input_buf,
        max_len: max_len as usize,
        result: DIALOG_RESULT_OK,
        button: SCE_IME_DIALOG_BUTTON_NONE,
        finished: false,
        sessions: st.ime_dialog.sessions + 1,
    };
    dialog_open(st, DialogFamily::Ime);
    ctx.ret(0);
}

/// Take the front end's answer if it has arrived: a submission is written
/// into `inputTextBuffer` as UTF-16, truncated to `maxTextLength` units and
/// NUL-terminated, and reports ENTER; a cancel leaves the buffer as the
/// title prepared it and reports CLOSE, the path every title handles by
/// keeping whatever value it already had.
fn ime_dialog_poll(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !st.ime_dialog.awaiting_answer() {
        return;
    }
    let Some(answer) = st.world.poll_ime_dialog() else {
        return;
    };
    match answer {
        crate::world::ImeDialogAnswer::Submitted(text) => {
            let mut units: Vec<u16> = text.encode_utf16().take(st.ime_dialog.max_len).collect();
            // Truncation must not leave half a surrogate pair behind.
            if units.last().is_some_and(|u| (0xD800..0xDC00).contains(u)) {
                units.pop();
            }
            let mut bytes: Vec<u8> = units.iter().flat_map(|u| u.to_le_bytes()).collect();
            bytes.extend_from_slice(&[0, 0]);
            ctx.write_bytes(st.ime_dialog.input_buf, &bytes);
            st.ime_dialog.result = DIALOG_RESULT_OK;
            st.ime_dialog.button = SCE_IME_DIALOG_BUTTON_ENTER;
        }
        crate::world::ImeDialogAnswer::Canceled => {
            st.ime_dialog.result = DIALOG_RESULT_USER_CANCELED;
            st.ime_dialog.button = SCE_IME_DIALOG_BUTTON_CLOSE;
        }
    }
    st.ime_dialog.finished = true;
}

fn ime_dialog_status(ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    if !dialog_is_open(st, DialogFamily::Ime) {
        return DIALOG_STATUS_NONE;
    }
    ime_dialog_poll(ctx, st);
    if st.ime_dialog.finished {
        DIALOG_STATUS_FINISHED
    } else {
        DIALOG_STATUS_RUNNING
    }
}

pub(in crate::vita) fn ime_dialog_get_status(ctx: &mut GuestCtx, st: &mut VitaState) {
    let status = ime_dialog_status(ctx, st);
    ctx.ret(status as u32);
}

/// SceInt32 sceImeDialogGetResult(SceImeDialogResult *result): write
/// `result` and `button` (+0x00/+0x04), leaving the reserved tail as
/// prepared. Before the person answers there is no result to read.
pub(in crate::vita) fn ime_dialog_get_result(ctx: &mut GuestCtx, st: &mut VitaState) {
    let result = ctx.arg(0);
    if result == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if !dialog_is_open(st, DialogFamily::Ime) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    ime_dialog_poll(ctx, st);
    if !st.ime_dialog.finished {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    ctx.write_u32(result, st.ime_dialog.result as u32);
    ctx.write_u32(result + 4, st.ime_dialog.button);
    ctx.ret(0);
}

/// int sceImeDialogAbort(void): finish now, reporting ABORTED and no
/// button; the dialog stays open (FINISHED) until Term, and any answer
/// already queued for it is dropped.
pub(in crate::vita) fn ime_dialog_abort(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::Ime) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    let _ = st.world.poll_ime_dialog();
    st.ime_dialog.result = DIALOG_RESULT_ABORTED;
    st.ime_dialog.button = SCE_IME_DIALOG_BUTTON_NONE;
    st.ime_dialog.finished = true;
    ctx.ret(0);
}

/// int sceImeDialogTerm(void): close a finished dialog.
pub(in crate::vita) fn ime_dialog_term(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::Ime) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    ime_dialog_poll(ctx, st);
    if !st.ime_dialog.finished {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    st.open_dialogs &= !(1 << DialogFamily::Ime as u32);
    st.ime_dialog = ImeDialogState {
        sessions: st.ime_dialog.sessions,
        ..ImeDialogState::default()
    };
    ctx.ret(0);
}

/// `*DialogInit`: mark the family open and stamp the flip and virtual-clock spans its
/// RUNNING status is measured against. A null parameter and a second init of an
/// already-open family are errors, as in the message, IME and save-data families.
pub(in crate::vita) fn dialog_init(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    if ctx.arg(0) == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if dialog_is_open(st, family) {
        ctx.ret(DIALOG_ERROR_BUSY);
        return;
    }
    dialog_open(st, family);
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
    tracing::info!(target: "vitaslop::status", "sceMsgDialogInit: {what} - auto-answered, see msg_dialog_button");
}

/// `*DialogGetStatus`: NONE before `Init`, RUNNING for the [`dialog_running_flips`]
/// span after it, FINISHED from then on. The return value IS the status (these calls
/// return `SceCommonDialogStatus`, not an errno).
pub(in crate::vita) fn dialog_get_status(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    family: DialogFamily,
) {
    let status = if st.open_dialogs & (1 << family as u32) == 0 {
        DIALOG_STATUS_NONE
    } else if dialog_finished(st, family as usize) {
        DIALOG_STATUS_FINISHED
    } else {
        DIALOG_STATUS_RUNNING
    };
    ctx.ret(status as u32);
}

/// SceBool sceCommonDialogIsRunning(void): whether any dialog family would report RUNNING to
/// its own `GetStatus` now - see [`dialog_get_status`], whose rule this reads.
pub(in crate::vita) fn common_dialog_is_running(ctx: &mut GuestCtx, st: &mut VitaState) {
    let running = (0..st.dialog_opened_flip.len()).any(|f| {
        st.open_dialogs & (1 << f) != 0
            && match f {
                f if f == DialogFamily::Msg as usize => {
                    msg_dialog_status(st) == DIALOG_STATUS_RUNNING
                }
                f if f == DialogFamily::SaveData as usize => {
                    savedata_dialog_status(st) == DIALOG_STATUS_RUNNING
                }
                f if f == DialogFamily::Ime as usize => {
                    ime_dialog_status(ctx, st) == DIALOG_STATUS_RUNNING
                }
                _ => !dialog_finished(st, f),
            }
    });
    ctx.ret(u32::from(running));
}

/// `*DialogTerm`: close a finished family. Terminating a family that was
/// never opened, or one still RUNNING, is an error rather than a silent
/// close, matching the message, IME and save-data families.
pub(in crate::vita) fn dialog_term(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    if !dialog_is_open(st, family) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if !dialog_finished(st, family as usize) {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    st.open_dialogs &= !(1 << family as u32);
    st.aborted_dialogs &= !(1 << family as u32);
    ctx.ret(0);
}

/// `*DialogAbort`: finish an open family now, leaving it open for GetResult
/// and Term. Aborting a family that was never opened is an error.
pub(in crate::vita) fn dialog_abort(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    if !dialog_is_open(st, family) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    st.aborted_dialogs |= 1 << family as u32;
    ctx.ret(0);
}

/// `*DialogGetResult` for the generic families: there is no result to read
/// before the family finishes, and saying so beats handing back the caller's
/// uninitialised struct as a fabricated completion. On success the struct is
/// left as the caller prepared it, except where its layout is published: the
/// net-check result (`result`, `psnModeSucceeded`) and the photo-import and
/// photo-review results (`result`) are written as the completed outcome
/// these offline dialogs report, so an unprepared buffer cannot leak garbage
/// into either field.
pub(in crate::vita) fn dialog_get_result(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    family: DialogFamily,
) {
    let result = ctx.arg(0);
    if result == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if !dialog_is_open(st, family) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if !dialog_finished(st, family as usize) {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    let outcome = if st.aborted_dialogs & (1 << family as u32) != 0 {
        DIALOG_RESULT_ABORTED
    } else {
        DIALOG_RESULT_OK
    };
    match family {
        DialogFamily::NetCheck => {
            ctx.write_u32(result, outcome as u32);
            ctx.write_u32(result + 4, 0);
        }
        DialogFamily::PhotoImport | DialogFamily::PhotoReview => {
            ctx.write_u32(result, outcome as u32);
        }
        _ => {}
    }
    ctx.ret(0);
}

/// Lifecycle calls that just succeed: return 0 and change nothing a title
/// can read back.
pub(in crate::vita) fn dialog_ok(ctx: &mut GuestCtx, _st: &mut VitaState) {
    ctx.ret(0);
}

/// `SceCommonDialogResult` values written into a result struct's `result` field.
const DIALOG_RESULT_OK: i32 = 0;

const DIALOG_RESULT_USER_CANCELED: i32 = 1;

const DIALOG_RESULT_ABORTED: i32 = 2;

/// `SceCommonDialogErrorCode` values these families return (psp2/common_dialog.h).
const DIALOG_ERROR_BUSY: u32 = 0x8002_0401;

const DIALOG_ERROR_NULL: u32 = 0x8002_0402;

const DIALOG_ERROR_NOT_RUNNING: u32 = 0x8002_0404;

const DIALOG_ERROR_NOT_FINISHED: u32 = 0x8002_0410;

const DIALOG_ERROR_NOT_IN_USE: u32 = 0x8002_0411;

/// `SCE_MSG_DIALOG_ERROR_PARAM` (psp2/message_dialog.h): a mode or sub-parameter
/// pointer the dialog cannot be opened with.
const MSG_DIALOG_ERROR_PARAM: u32 = 0x8010_0A01;

/// The save-data family's parameter error, for a mode or sub-parameter pointer the
/// dialog cannot be opened with.
const SAVEDATA_DIALOG_ERROR_PARAM: u32 = 0x8010_0B01;

fn dialog_is_open(st: &VitaState, family: DialogFamily) -> bool {
    st.open_dialogs & (1 << family as u32) != 0
}

/// Mark a family open and stamp the span its RUNNING status is measured against.
fn dialog_open(st: &mut VitaState, family: DialogFamily) {
    st.open_dialogs |= 1 << family as u32;
    st.aborted_dialogs &= !(1 << family as u32);
    st.dialog_opened_flip[family as usize] = st.flip_count();
    st.dialog_opened_us[family as usize] = st.now_us();
}

/// The open message dialog, captured at Init so GetResult can write the whole
/// `SceMsgDialogResult` (`mode`, `result`, `buttonId`) instead of leaving the
/// caller's zeroed mode/result under an affirmative button.
#[derive(Clone, Default)]
pub(crate) struct MsgDialogState {
    mode: i32,
    result: i32,
    button: i32,
    /// Abort/Close finished it now, ahead of its RUNNING span.
    forced_finished: bool,
}

/// Which button a message dialog with no person in front of it completes with.
/// `kind` is the user-message button type, or the system-message type for the
/// system/progress modes (the caller extracts whichever the mode carries).
///
/// A dialog offering an affirmative button (OK, YES/NO, OK/Cancel, three buttons,
/// an error code, the acknowledge-only system messages) completes with button 1:
/// the auto-confirm that lets a boot prompt's completion path run, as before.
/// A dialog offering NO affirmative choice - button type NONE or CANCEL-only, a
/// "please wait" system message, a progress bar - completes with INVALID (0),
/// because no button was pressed; reporting YES/OK there invents a press the
/// dialog never offered. The one cancel button that carries an id, WAIT_CANCEL's,
/// completes with NO (2), the only press that dialog can report.
fn msg_dialog_button(mode: i32, kind: i32) -> i32 {
    match mode {
        // USER_MSG: OK=0, YESNO=1, NONE=2, OK_CANCEL=3, CANCEL=4, 3BUTTONS=5.
        1 => match kind {
            0 | 1 | 3 | 5 => 1,
            _ => 0,
        },
        // SYSTEM_MSG: WAIT_CANCEL=6 reports NO; NOSPACE_CONTINUABLE=9 and the
        // microphone TRC=100 offer OK; the rest offer nothing to press.
        2 => match kind {
            6 => 2,
            9 | 100 => 1,
            _ => 0,
        },
        // ERROR_CODE offers OK; PROGRESS_BAR offers at most WAIT_CANCEL's cancel.
        3 => 1,
        4 if kind == 6 => 2,
        4 => 0,
        _ => 0,
    }
}

/// int sceMsgDialogInit(const SceMsgDialogParam *param)
/// `SceMsgDialogParam`: mode at +0x50, user/sys/error/progress parameter pointers
/// at +0x54/+0x58/+0x5C/+0x60. The user parameter's button type is its first word;
/// the system parameter's type likewise; the progress parameter carries a system
/// parameter at +4 whose type is the word there.
pub(in crate::vita) fn msg_dialog_init(ctx: &mut GuestCtx, st: &mut VitaState) {
    let param = ctx.arg(0);
    if param == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if dialog_is_open(st, DialogFamily::Msg) {
        ctx.ret(DIALOG_ERROR_BUSY);
        return;
    }
    let mode = ctx.read_u32(param + 0x50) as i32;
    let sub = match mode {
        1 => ctx.read_u32(param + 0x54),
        2 => ctx.read_u32(param + 0x58),
        3 => ctx.read_u32(param + 0x5C),
        4 => ctx.read_u32(param + 0x60),
        _ => 0,
    };
    if sub == 0 {
        ctx.ret(MSG_DIALOG_ERROR_PARAM);
        return;
    }
    let kind = match mode {
        1 | 2 => ctx.read_u32(sub) as i32,
        4 => ctx.read_u32(sub + 4) as i32,
        _ => 0,
    };
    report_msg_dialog(ctx);
    st.msg_dialog = MsgDialogState {
        mode,
        result: DIALOG_RESULT_OK,
        button: msg_dialog_button(mode, kind),
        forced_finished: false,
    };
    dialog_open(st, DialogFamily::Msg);
    ctx.ret(0);
}

fn msg_dialog_status(st: &VitaState) -> i32 {
    if !dialog_is_open(st, DialogFamily::Msg) {
        DIALOG_STATUS_NONE
    } else if st.msg_dialog.forced_finished || dialog_finished(st, DialogFamily::Msg as usize) {
        DIALOG_STATUS_FINISHED
    } else {
        DIALOG_STATUS_RUNNING
    }
}

pub(in crate::vita) fn msg_dialog_get_status(ctx: &mut GuestCtx, st: &mut VitaState) {
    ctx.ret(msg_dialog_status(st) as u32);
}

/// int sceMsgDialogAbort(void): finish now, reporting ABORTED and no button, so a
/// title that aborts and then reads the result sees the cancellation it asked for
/// instead of a completion. The dialog stays open (FINISHED) until Term.
pub(in crate::vita) fn msg_dialog_abort(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::Msg) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    st.msg_dialog.result = DIALOG_RESULT_ABORTED;
    st.msg_dialog.button = 0;
    st.msg_dialog.forced_finished = true;
    ctx.ret(0);
}

/// int sceMsgDialogClose(void): the title dismisses its own dialog (the wait /
/// progress shape), finishing it now with result OK and no button pressed. This
/// is also how a dialog opened before the first frame completes on the title's
/// say-so, without waiting out its RUNNING span.
pub(in crate::vita) fn msg_dialog_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    if msg_dialog_status(st) != DIALOG_STATUS_RUNNING {
        ctx.ret(DIALOG_ERROR_NOT_RUNNING);
        return;
    }
    st.msg_dialog.result = DIALOG_RESULT_OK;
    st.msg_dialog.button = 0;
    st.msg_dialog.forced_finished = true;
    ctx.ret(0);
}

/// int sceMsgDialogGetResult(SceMsgDialogResult *result): write `mode`, `result`
/// and `buttonId` (+0x00/+0x04/+0x08), leaving the reserved tail as prepared.
/// Before FINISHED there is no result to read, and saying so beats handing back
/// a fabricated completion.
pub(in crate::vita) fn msg_dialog_get_result(ctx: &mut GuestCtx, st: &mut VitaState) {
    let result = ctx.arg(0);
    if result == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if !dialog_is_open(st, DialogFamily::Msg) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if msg_dialog_status(st) != DIALOG_STATUS_FINISHED {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    ctx.write_u32(result, st.msg_dialog.mode as u32);
    ctx.write_u32(result + 4, st.msg_dialog.result as u32);
    ctx.write_u32(result + 8, st.msg_dialog.button as u32);
    ctx.ret(0);
}

/// int sceMsgDialogTerm(void): close a finished dialog.
pub(in crate::vita) fn msg_dialog_term(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::Msg) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if msg_dialog_status(st) != DIALOG_STATUS_FINISHED {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    st.open_dialogs &= !(1 << DialogFamily::Msg as u32);
    ctx.ret(0);
}

/// Save-data page kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveDataDialogPageKind {
    List,
    Confirm,
}

/// One slot offered by a save-data list page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveDataSlotChoice {
    pub id: i32,
    pub exists: bool,
    pub title: String,
    pub subtitle: String,
}

/// The open save-data dialog. Its flow is two-phase: the SUB-status finishes when
/// the current page (slot choice, message, progress) is done, the title then does
/// the actual data movement itself, and Continue opens the next page or Finish
/// closes the dialog overall. Collapsing that into one instant completion told
/// the title the save was done before it had moved any data.
#[derive(Clone)]
pub struct SaveDataDialogState {
    mode: i32,
    disp_type: i32,
    result: i32,
    button: i32,
    /// The slot the parameter named, or -1 when none was chosen.
    slot_id: i32,
    userdata: u32,
    /// Savedata mount the slot lives in, from the slot-config parameter.
    mount: String,
    /// Finish was called: overall status finishes when the span elapses.
    finishing: bool,
    /// Abort/SubClose forced the current phase finished ahead of its span.
    forced_finished: bool,
    page_kind: SaveDataDialogPageKind,
    /// A page is waiting for the person to answer.
    awaiting_answer: bool,
    choices: Vec<SaveDataSlotChoice>,
    list_title: String,
    sessions: u64,
}

impl SaveDataDialogState {
    pub fn awaiting_answer(&self) -> bool {
        self.awaiting_answer
    }

    pub fn session_count(&self) -> u64 {
        self.sessions
    }

    pub fn disp_type(&self) -> i32 {
        self.disp_type
    }

    pub fn list_title(&self) -> &str {
        &self.list_title
    }

    pub fn choices(&self) -> &[SaveDataSlotChoice] {
        &self.choices
    }

    pub fn page_kind(&self) -> SaveDataDialogPageKind {
        self.page_kind
    }
}

impl Default for SaveDataDialogState {
    fn default() -> Self {
        Self {
            mode: 0,
            disp_type: 0,
            result: DIALOG_RESULT_OK,
            button: 0,
            slot_id: -1,
            userdata: 0,
            mount: "savedata0:".to_string(),
            finishing: false,
            forced_finished: false,
            page_kind: SaveDataDialogPageKind::List,
            awaiting_answer: false,
            choices: Vec::new(),
            list_title: String::new(),
            sessions: 0,
        }
    }
}

fn read_guest_utf16(ctx: &GuestCtx, ptr: u32, max_units: u32) -> String {
    if ptr == 0 {
        return String::new();
    }
    let units: Vec<u16> = (0..max_units)
        .map(|i| ctx.read_u16(ptr.wrapping_add(2 * i)))
        .take_while(|&unit| unit != 0)
        .collect();
    String::from_utf16_lossy(&units)
}

fn read_slot_param_text(bytes: &[u8], offset: usize, max_units: usize) -> String {
    let units: Vec<u16> = bytes
        .get(offset..offset + max_units * 2)
        .unwrap_or_default()
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .take_while(|&unit| unit != 0)
        .collect();
    String::from_utf16_lossy(&units)
}

// Confirm page setup.
fn savedata_confirm_page(state: &mut SaveDataDialogState, st: &VitaState) {
    if state.slot_id < 0 {
        tracing::info!(
            target: "vitaslop::status",
            "sceSaveDataDialog confirm page has no target slot; reporting USER_CANCELED"
        );
        state.button = 2;
        state.result = DIALOG_RESULT_USER_CANCELED;
        return;
    }
    let stored = st.savedata_slot_get(&state.mount, state.slot_id as u32);
    let (title, subtitle) = match &stored {
        Some(bytes) => (
            read_slot_param_text(bytes, 4, 32),
            read_slot_param_text(bytes, 68, 64),
        ),
        None => (String::new(), String::new()),
    };
    state.page_kind = SaveDataDialogPageKind::Confirm;
    state.choices = vec![SaveDataSlotChoice {
        id: state.slot_id,
        exists: stored.is_some(),
        title,
        subtitle,
    }];
    state.awaiting_answer = true;
    state.sessions = state.sessions.wrapping_add(1);
}

/// Read a `SceSaveDataDialogParam` into dialog state, or the parameter error for a
/// mode/sub-parameter the dialog cannot open with. Layout: mode +0x50, dispType
/// +0x54, fixed/list/user/sys/error/progress/slot-config pointers
/// +0x58..+0x70, userdata +0x78. Every sub-parameter that names a slot carries a
/// `SceAppUtilSaveDataSlot` whose id is its first word, at a mode-specific offset.
///
/// A parameter that itself specifies the slot (FIXED, and the
/// message/progress pages naming their target slot) is honoured as the
/// choice. LIST and YES/NO pages wait for the front end's person to
/// answer; a world with nobody to ask cancels them.
fn savedata_dialog_parse(
    ctx: &GuestCtx,
    st: &VitaState,
    param: u32,
    prev: &SaveDataDialogState,
) -> Result<SaveDataDialogState, u32> {
    let mode = ctx.read_u32(param + 0x50) as i32;
    let disp_type = ctx.read_u32(param + 0x54) as i32;
    let mut state = SaveDataDialogState {
        mode,
        disp_type: if disp_type == 0 {
            prev.disp_type
        } else {
            disp_type
        },
        userdata: ctx.read_u32(param + 0x78),
        mount: prev.mount.clone(),
        sessions: prev.sessions,
        ..SaveDataDialogState::default()
    };
    // Slot-config: mountPoint pointer at +0, naming a 16-byte mount string.
    let slot_conf = ctx.read_u32(param + 0x70);
    if slot_conf != 0 {
        let mount_ptr = ctx.read_u32(slot_conf);
        if mount_ptr != 0 {
            let raw = ctx.read_bytes(mount_ptr, 16);
            let name: String = raw
                .iter()
                .take_while(|&&b| b != 0)
                .map(|&b| b as char)
                .collect();
            if !name.is_empty() {
                state.mount = name;
            }
        }
    }
    let sub = |off: u32| ctx.read_u32(param + off);
    match mode {
        // FIXED: fixedParam.targetSlot.id. The parameter is the choice.
        1 => {
            let fixed = sub(0x58);
            if fixed == 0 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            state.slot_id = ctx.read_u32(fixed) as i32;
        }
        // LIST: slotList +0, slotListSize +4, focusPos +8, focusId +12,
        // listTitle +16. Each SceAppUtilSaveDataSlot is 16 bytes: id,
        // status, userParam, emptyParam.
        2 => {
            let list = sub(0x5C);
            if list == 0 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            let slot_list = ctx.read_u32(list);
            let slot_count = ctx.read_u32(list + 4);
            if slot_list == 0 || slot_count == 0 || slot_count > 256 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            let focus_pos = ctx.read_u32(list + 8);
            if focus_pos > 8 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            let focus_id = ctx.read_u32(list + 12) as i32;
            let title_ptr = ctx.read_u32(list + 16);
            if title_ptr != 0 {
                state.list_title = read_guest_utf16(ctx, title_ptr, 64);
            }
            for index in 0..slot_count {
                let at = slot_list.wrapping_add(index * 16);
                if ctx.read_bytes(at, 16).len() != 16 {
                    return Err(SAVEDATA_DIALOG_ERROR_PARAM);
                }
                let id = ctx.read_u32(at) as i32;
                if id < 0 {
                    return Err(SAVEDATA_DIALOG_ERROR_PARAM);
                }
                let stored = st.savedata_slot_get(&state.mount, id as u32);
                let (title, subtitle) = match &stored {
                    Some(bytes) => (
                        read_slot_param_text(bytes, 4, 32),
                        read_slot_param_text(bytes, 68, 64),
                    ),
                    None => {
                        let empty = ctx.read_u32(at + 12);
                        let title = if empty == 0 {
                            String::new()
                        } else {
                            let title_ptr = ctx.read_u32(empty);
                            read_guest_utf16(ctx, title_ptr, 64)
                        };
                        (title, String::new())
                    }
                };
                state.choices.push(SaveDataSlotChoice {
                    id,
                    exists: stored.is_some(),
                    title,
                    subtitle,
                });
            }
            if state.choices.iter().any(|choice| choice.id == focus_id) {
                state.slot_id = focus_id;
            }
            state.awaiting_answer = true;
            state.sessions = state.sessions.wrapping_add(1);
        }
        // USER_MSG: buttonType +0, targetSlot at +8.
        3 => {
            let user = sub(0x60);
            if user == 0 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            state.slot_id = ctx.read_u32(user + 8) as i32;
            match ctx.read_u32(user) as i32 {
                0 => state.button = 1,
                1 => savedata_confirm_page(&mut state, st),
                2 => {}
                _ => return Err(SAVEDATA_DIALOG_ERROR_PARAM),
            }
        }
        // SYSTEM_MSG: sysMsgType +0, targetSlot at +8. CONFIRM/OVERWRITE/
        // CONFIRM_CANCEL ask a person; PROGRESS offers no button; the rest are
        // acknowledge-only.
        4 => {
            let sys = sub(0x64);
            if sys == 0 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            state.slot_id = ctx.read_u32(sys + 8) as i32;
            match ctx.read_u32(sys) as i32 {
                2 | 3 | 7 => savedata_confirm_page(&mut state, st),
                5 => {}
                1 | 4 | 6 | 8 | 9 | 12 => state.button = 1,
                _ => return Err(SAVEDATA_DIALOG_ERROR_PARAM),
            }
        }
        // ERROR_CODE: targetSlot at +4, acknowledge with OK.
        5 => {
            let err = sub(0x68);
            if err == 0 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            state.slot_id = ctx.read_u32(err + 4) as i32;
            state.button = 1;
        }
        // PROGRESS_BAR: targetSlot at +0x30, no button; the title finishes it.
        6 => {
            let prog = sub(0x6C);
            if prog == 0 {
                return Err(SAVEDATA_DIALOG_ERROR_PARAM);
            }
            state.slot_id = ctx.read_u32(prog + 0x30) as i32;
        }
        _ => return Err(SAVEDATA_DIALOG_ERROR_PARAM),
    }
    Ok(state)
}

/// int sceSaveDataDialogInit(const SceSaveDataDialogParam *param)
pub(in crate::vita) fn savedata_dialog_init(ctx: &mut GuestCtx, st: &mut VitaState) {
    let param = ctx.arg(0);
    if param == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if dialog_is_open(st, DialogFamily::SaveData) {
        ctx.ret(DIALOG_ERROR_BUSY);
        return;
    }
    let _ = st.world.poll_savedata_dialog();
    match savedata_dialog_parse(ctx, st, param, &st.savedata_dialog.clone()) {
        Ok(state) => {
            tracing::info!(
                target: "vitaslop::status",
                "sceSaveDataDialogInit: mode {} type {} slot {} result {}",
                state.mode, state.disp_type, state.slot_id, state.result,
            );
            st.savedata_dialog = state;
            dialog_open(st, DialogFamily::SaveData);
            ctx.ret(0);
        }
        Err(e) => ctx.ret(e),
    }
}

/// Overall status: RUNNING while pages are being worked through, FINISHED once a
/// canceled page's span elapses or Finish's closing span does.
fn savedata_dialog_poll(st: &mut VitaState) {
    if !st.savedata_dialog.awaiting_answer {
        return;
    }
    let Some(answer) = st.world.poll_savedata_dialog() else {
        return;
    };
    match answer {
        crate::world::SaveDataDialogAnswer::Selected(slot_id)
            if st
                .savedata_dialog
                .choices
                .iter()
                .any(|choice| choice.id == slot_id) =>
        {
            st.savedata_dialog.slot_id = slot_id;
            st.savedata_dialog.result = DIALOG_RESULT_OK;
            st.savedata_dialog.button = 1;
        }
        _ if st.savedata_dialog.page_kind == SaveDataDialogPageKind::Confirm => {
            st.savedata_dialog.result = DIALOG_RESULT_USER_CANCELED;
            st.savedata_dialog.button = 2;
        }
        _ => {
            st.savedata_dialog.slot_id = -1;
            st.savedata_dialog.result = DIALOG_RESULT_USER_CANCELED;
            st.savedata_dialog.button = 0;
        }
    }
    st.savedata_dialog.awaiting_answer = false;
    st.savedata_dialog.forced_finished = true;
}

fn savedata_dialog_status(st: &mut VitaState) -> i32 {
    if !dialog_is_open(st, DialogFamily::SaveData) {
        return DIALOG_STATUS_NONE;
    }
    savedata_dialog_poll(st);
    let span_done = !st.savedata_dialog.awaiting_answer
        && (st.savedata_dialog.forced_finished
            || dialog_finished(st, DialogFamily::SaveData as usize));
    if span_done && (st.savedata_dialog.finishing || st.savedata_dialog.result != DIALOG_RESULT_OK)
    {
        DIALOG_STATUS_FINISHED
    } else {
        DIALOG_STATUS_RUNNING
    }
}

/// Sub-status: the current page's completion, NONE once the dialog overall is
/// finished or closed.
fn savedata_dialog_sub_status(st: &mut VitaState) -> i32 {
    if savedata_dialog_status(st) != DIALOG_STATUS_RUNNING {
        return DIALOG_STATUS_NONE;
    }
    if !st.savedata_dialog.awaiting_answer
        && (st.savedata_dialog.forced_finished
            || dialog_finished(st, DialogFamily::SaveData as usize))
    {
        DIALOG_STATUS_FINISHED
    } else {
        DIALOG_STATUS_RUNNING
    }
}

pub(in crate::vita) fn savedata_dialog_get_status(ctx: &mut GuestCtx, st: &mut VitaState) {
    ctx.ret(savedata_dialog_status(st) as u32);
}

pub(in crate::vita) fn savedata_dialog_get_sub_status(ctx: &mut GuestCtx, st: &mut VitaState) {
    ctx.ret(savedata_dialog_sub_status(st) as u32);
}

/// int sceSaveDataDialogGetResult(SceSaveDataDialogResult *result): write `mode`,
/// `result`, `buttonId`, `slotId` and `userdata` (+0x00..+0x14), and fill the
/// caller's `slotInfo` (+0x10) with whether the chosen slot exists in the savedata
/// store - copying the stored slot parameter into the caller's `slotParam` buffer
/// when it does, so the metadata the title saved is the metadata it reads back.
pub(in crate::vita) fn savedata_dialog_get_result(ctx: &mut GuestCtx, st: &mut VitaState) {
    let result = ctx.arg(0);
    if result == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if !dialog_is_open(st, DialogFamily::SaveData) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if savedata_dialog_sub_status(st) != DIALOG_STATUS_FINISHED
        && savedata_dialog_status(st) != DIALOG_STATUS_FINISHED
    {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    let state = st.savedata_dialog.clone();
    ctx.write_u32(result, state.mode as u32);
    ctx.write_u32(result + 4, state.result as u32);
    ctx.write_u32(result + 8, state.button as u32);
    ctx.write_u32(result + 12, state.slot_id as u32);
    ctx.write_u32(result + 20, state.userdata);
    let slot_info = ctx.read_u32(result + 16);
    if slot_info != 0 {
        let stored = (state.slot_id >= 0)
            .then(|| st.savedata_slot_get(&state.mount, state.slot_id as u32))
            .flatten();
        ctx.write_u32(slot_info, u32::from(stored.is_some()));
        if let Some(bytes) = stored {
            let slot_param = ctx.read_u32(slot_info + 4);
            if slot_param != 0 {
                ctx.write_bytes(slot_param, &bytes);
            }
        }
    }
    ctx.ret(0);
}

/// int sceSaveDataDialogContinue(const SceSaveDataDialogParam *param): open the
/// next page (a message, a progress bar, another slot page) after the current
/// page finished and the title moved its data.
pub(in crate::vita) fn savedata_dialog_continue(ctx: &mut GuestCtx, st: &mut VitaState) {
    let param = ctx.arg(0);
    if param == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if savedata_dialog_status(st) != DIALOG_STATUS_RUNNING {
        ctx.ret(DIALOG_ERROR_NOT_RUNNING);
        return;
    }
    if savedata_dialog_sub_status(st) != DIALOG_STATUS_FINISHED {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    let _ = st.world.poll_savedata_dialog();
    match savedata_dialog_parse(ctx, st, param, &st.savedata_dialog.clone()) {
        Ok(state) => {
            st.savedata_dialog = state;
            dialog_open(st, DialogFamily::SaveData);
            ctx.ret(0);
        }
        Err(e) => ctx.ret(e),
    }
}

/// int sceSaveDataDialogFinish(const SceSaveDataDialogFinishParam *param): close
/// the dialog overall once the current page finished; the overall status reports
/// FINISHED when the closing span elapses (the virtual-clock span before the
/// first flip, so a pre-frame save dialog still completes).
pub(in crate::vita) fn savedata_dialog_finish(ctx: &mut GuestCtx, st: &mut VitaState) {
    if ctx.arg(0) == 0 {
        ctx.ret(DIALOG_ERROR_NULL);
        return;
    }
    if savedata_dialog_status(st) != DIALOG_STATUS_RUNNING {
        ctx.ret(DIALOG_ERROR_NOT_RUNNING);
        return;
    }
    if savedata_dialog_sub_status(st) != DIALOG_STATUS_FINISHED {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    st.savedata_dialog.finishing = true;
    st.savedata_dialog.forced_finished = false;
    dialog_open(st, DialogFamily::SaveData);
    ctx.ret(0);
}

/// int sceSaveDataDialogSubClose(void): the title ends the current page itself
/// (the progress shape), finishing the sub-status now with no button pressed.
pub(in crate::vita) fn savedata_dialog_sub_close(ctx: &mut GuestCtx, st: &mut VitaState) {
    if savedata_dialog_sub_status(st) != DIALOG_STATUS_RUNNING {
        ctx.ret(DIALOG_ERROR_NOT_RUNNING);
        return;
    }
    let _ = st.world.poll_savedata_dialog();
    if st.savedata_dialog.awaiting_answer {
        st.savedata_dialog.slot_id = -1;
    }
    st.savedata_dialog.awaiting_answer = false;
    st.savedata_dialog.result = DIALOG_RESULT_OK;
    st.savedata_dialog.button = 0;
    st.savedata_dialog.forced_finished = true;
    ctx.ret(0);
}

/// int sceSaveDataDialogAbort(void): finish overall now, reporting ABORTED and no
/// button; the dialog stays open (FINISHED) until Term.
pub(in crate::vita) fn savedata_dialog_abort(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::SaveData) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    let _ = st.world.poll_savedata_dialog();
    if st.savedata_dialog.awaiting_answer {
        st.savedata_dialog.slot_id = -1;
    }
    st.savedata_dialog.awaiting_answer = false;
    st.savedata_dialog.result = DIALOG_RESULT_ABORTED;
    st.savedata_dialog.button = 0;
    st.savedata_dialog.finishing = true;
    st.savedata_dialog.forced_finished = true;
    ctx.ret(0);
}

/// int sceSaveDataDialogTerm(void): close a finished dialog.
pub(in crate::vita) fn savedata_dialog_term(ctx: &mut GuestCtx, st: &mut VitaState) {
    if !dialog_is_open(st, DialogFamily::SaveData) {
        ctx.ret(DIALOG_ERROR_NOT_IN_USE);
        return;
    }
    if savedata_dialog_status(st) != DIALOG_STATUS_FINISHED {
        ctx.ret(DIALOG_ERROR_NOT_FINISHED);
        return;
    }
    st.open_dialogs &= !(1 << DialogFamily::SaveData as u32);
    let sessions = st.savedata_dialog.sessions;
    st.savedata_dialog = SaveDataDialogState {
        sessions,
        ..SaveDataDialogState::default()
    };
    ctx.ret(0);
}

#[cfg(test)]
mod unnamed_terms_dialog_tests {
    //! The unnamed terms-acceptance family through the real dispatch: it opens, finishes, an
    //! abort leaves it to finish, the result is "nothing accepted", and term closes it.
    use super::SaveDataDialogPageKind;
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::nid::services as sv;
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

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
        assert_eq!(
            call(
                &mut st,
                &mut b,
                sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS,
                0
            ),
            0
        );
        assert_eq!(
            call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_INIT, 0x100),
            0
        );
        assert_eq!(
            call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_ABORT, 0),
            0
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS,
                0
            ),
            2,
            "an abort leaves it to finish"
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                sv::COMMON_DIALOG_UNNAMED_TERMS_GET_RESULT,
                0x200
            ),
            0
        );
        assert_eq!(
            &b[0x200..0x20C],
            &[0u8; 0xC],
            "nothing accepted, no version"
        );
        assert_eq!(b[0x20C], 0xAA, "nothing past the established words");
        assert_eq!(
            call(&mut st, &mut b, sv::COMMON_DIALOG_UNNAMED_TERMS_TERM, 0),
            0
        );
        assert_eq!(
            call(
                &mut st,
                &mut b,
                sv::COMMON_DIALOG_UNNAMED_TERMS_GET_STATUS,
                0
            ),
            0
        );
    }

    #[test]
    fn finishes_on_the_clock_when_no_flip_comes() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        write_msg_param(&mut b, 1, 0);
        assert_eq!(st.flip_count(), 0);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            1,
            "RUNNING at flip 0"
        );
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 1);
        let deadline = 2 * 1_000_000 / 60;
        st.advance_time_to(deadline - 1);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            1,
            "RUNNING just before the clock deadline"
        );
        st.advance_time_to(deadline);
        assert_eq!(st.flip_count(), 0, "the clock advanced without a flip");
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            2,
            "FINISHED"
        );
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 0);
    }

    #[test]
    fn clock_cannot_finish_a_dialog_opened_after_a_flip() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        write_msg_param(&mut b, 1, 0);
        st.advance_time_frame(1_000_000 / 60);
        assert_eq!(st.flip_count(), 1);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            1,
            "RUNNING"
        );
        st.advance_time_to(st.now_us() + 10_000_000);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            1,
            "RUNNING however far the clock runs: only flips finish it now"
        );
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 1);
        st.advance_time_frame(1_000_000 / 60);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            1,
            "one flip in"
        );
        st.advance_time_frame(1_000_000 / 60);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            2,
            "FINISHED"
        );
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 0);
    }

    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn get32(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    /// A SceMsgDialogParam at 0x100 with its sub-parameter at 0x200 carrying
    /// `kind` (button type or system type) as its first word.
    fn write_msg_param(b: &mut [u8], mode: u32, kind: u32) {
        put32(b, 0x150, mode);
        let sub_off = match mode {
            1 => 0x154,
            2 => 0x158,
            3 => 0x15C,
            _ => 0x160,
        };
        put32(b, sub_off, 0x200);
        put32(b, 0x200, kind);
        if mode == 4 {
            put32(b, 0x204, kind);
        }
    }

    #[test]
    fn msg_result_carries_mode_result_and_the_offered_button() {
        // YESNO completes with YES; NONE offers no button and reports INVALID.
        for (mode, kind, button) in [
            (1, 1, 1),
            (1, 2, 0),
            (1, 4, 0),
            (2, 1, 0),
            (2, 6, 2),
            (3, 0, 1),
        ] {
            let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
            let mut b = vec![0xAAu8; 0x400];
            write_msg_param(&mut b, mode, kind);
            assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0x100), 0);
            assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_RESULT, 0x300), 0);
            assert_eq!(get32(&b, 0x300), mode, "mode echoed");
            assert_eq!(get32(&b, 0x304), 0, "result OK");
            assert_eq!(get32(&b, 0x308), button, "mode {mode} kind {kind}");
            assert_eq!(b[0x30C], 0xAA, "reserved tail untouched");
            assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_TERM, 0), 0);
        }
    }

    #[test]
    fn msg_abort_and_close_finish_with_their_own_results() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        write_msg_param(&mut b, 1, 1);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0),
            0x8002_0402,
            "null param"
        );
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0x100),
            0x8002_0401,
            "busy"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_RESULT, 0x300),
            0x8002_0410,
            "no result before FINISHED, even before the first frame"
        );
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_TERM, 0), 0x8002_0410);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_ABORT, 0), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            2,
            "abort finishes now"
        );
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_RESULT, 0x300), 0);
        assert_eq!(
            (get32(&b, 0x304), get32(&b, 0x308)),
            (2, 0),
            "ABORTED, no button"
        );
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_TERM, 0), 0);
        // Close: the title dismisses its own wait dialog before any flip.
        write_msg_param(&mut b, 2, 1);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0x100), 0);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_CLOSE, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0), 2);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_RESULT, 0x300), 0);
        assert_eq!(
            (get32(&b, 0x300), get32(&b, 0x304), get32(&b, 0x308)),
            (2, 0, 0)
        );
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_TERM, 0), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_RESULT, 0x300),
            0x8002_0411
        );
    }

    #[test]
    fn generic_dialog_lifecycle_errors_match_the_other_families() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        // Nothing open: result, term and abort are NOT_IN_USE, and a null
        // init parameter is NULL.
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_RESULT, 0x300),
            0x8002_0411
        );
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_TERM, 0),
            0x8002_0411
        );
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_ABORT, 0),
            0x8002_0411
        );
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_INIT, 0),
            0x8002_0402
        );
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_INIT, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_INIT, 0x100),
            0x8002_0401,
            "busy"
        );
        // Still RUNNING: no result and no term yet.
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_RESULT, 0x300),
            0x8002_0410
        );
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_TERM, 0),
            0x8002_0410
        );
        assert_eq!(b[0x300], 0xAA, "no fabricated result written");
        // Abort finishes it now; result and term still follow.
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_ABORT, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_STATUS, 0), 2);
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_RESULT, 0x300),
            0
        );
        assert_eq!((get32(&b, 0x300), get32(&b, 0x304)), (2, 0));
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_TERM, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_STATUS, 0), 0);
        // Reopen and let it finish: the published result fields are written
        // over an unprepared buffer, the reserved tail is left alone.
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_INIT, 0x100), 0);
        st.advance_time_to(st.now_us() + 2 * 1_000_000 / 60);
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_STATUS, 0), 2);
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_RESULT, 0),
            0x8002_0402,
            "null result"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_RESULT, 0x300),
            0
        );
        assert_eq!(
            (get32(&b, 0x300), get32(&b, 0x304)),
            (0, 0),
            "result OK, PSN mode not succeeded"
        );
        assert_eq!(b[0x308], 0xAA, "reserved tail untouched");
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_TERM, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::NET_CHECK_DIALOG_GET_STATUS, 0), 0);
    }

    #[test]
    fn photo_and_camera_import_abort_finish_the_dialog() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        for (init, status, abort, result, term) in [
            (
                sv::PHOTO_IMPORT_DIALOG_INIT,
                sv::PHOTO_IMPORT_DIALOG_GET_STATUS,
                sv::PHOTO_IMPORT_DIALOG_ABORT,
                sv::PHOTO_IMPORT_DIALOG_GET_RESULT,
                sv::PHOTO_IMPORT_DIALOG_TERM,
            ),
            (
                sv::CAMERA_IMPORT_DIALOG_INIT,
                sv::CAMERA_IMPORT_DIALOG_GET_STATUS,
                sv::CAMERA_IMPORT_DIALOG_ABORT,
                sv::CAMERA_IMPORT_DIALOG_GET_RESULT,
                sv::CAMERA_IMPORT_DIALOG_TERM,
            ),
        ] {
            assert_eq!(call(&mut st, &mut b, abort, 0), 0x8002_0411);
            assert_eq!(call(&mut st, &mut b, init, 0x100), 0);
            assert_eq!(call(&mut st, &mut b, status, 0), 1, "running");
            assert_eq!(call(&mut st, &mut b, abort, 0), 0);
            assert_eq!(call(&mut st, &mut b, status, 0), 2, "finished now");
            assert_eq!(call(&mut st, &mut b, result, 0x300), 0);
            if init == sv::PHOTO_IMPORT_DIALOG_INIT {
                assert_eq!(get32(&b, 0x300), 2, "ABORTED");
            }
            assert_eq!(call(&mut st, &mut b, term, 0), 0);
            assert_eq!(call(&mut st, &mut b, status, 0), 0);
        }
    }

    #[test]
    fn photo_review_dialog_lifecycle_dispatches_and_reports_result() {
        // Raw NIDs from db/360 SceCommonDialog.yml.
        const INIT: u32 = 0xCD99_0375;
        const GET_STATUS: u32 = 0xF4F6_00CA;
        const GET_RESULT: u32 = 0xFFA3_5858;
        const ABORT: u32 = 0x74FF_2A8B;
        const TERM: u32 = 0xC700_B2DF;
        assert_eq!(crate::nid::name(INIT), "scePhotoReviewDialogInit");
        assert_eq!(
            crate::nid::name(GET_STATUS),
            "scePhotoReviewDialogGetStatus"
        );
        assert_eq!(
            crate::nid::name(GET_RESULT),
            "scePhotoReviewDialogGetResult"
        );
        assert_eq!(crate::nid::name(ABORT), "scePhotoReviewDialogAbort");
        assert_eq!(crate::nid::name(TERM), "scePhotoReviewDialogTerm");
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0xAAu8; 0x400];
        // Nothing open yet.
        assert_eq!(call(&mut st, &mut b, GET_STATUS, 0), 0, "NONE");
        assert_eq!(call(&mut st, &mut b, ABORT, 0), 0x8002_0411);
        assert_eq!(call(&mut st, &mut b, TERM, 0), 0x8002_0411);
        assert_eq!(call(&mut st, &mut b, GET_RESULT, 0x300), 0x8002_0411);
        assert_eq!(call(&mut st, &mut b, INIT, 0), 0x8002_0402, "null param");
        // Open, then refuse a second open and an early result or term.
        assert_eq!(call(&mut st, &mut b, INIT, 0x100), 0);
        assert_eq!(call(&mut st, &mut b, INIT, 0x100), 0x8002_0401, "busy");
        assert_eq!(call(&mut st, &mut b, GET_STATUS, 0), 1, "RUNNING");
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 1);
        assert_eq!(call(&mut st, &mut b, GET_RESULT, 0x300), 0x8002_0410);
        assert_eq!(call(&mut st, &mut b, TERM, 0), 0x8002_0410);
        assert!(
            b[0x300..0x324].iter().all(|&x| x == 0xAA),
            "no early result"
        );
        // Abort finishes it now; the result word reports ABORTED and the
        // rest of the published 0x24-byte struct is left as prepared.
        assert_eq!(call(&mut st, &mut b, ABORT, 0), 0);
        assert_eq!(call(&mut st, &mut b, GET_STATUS, 0), 2, "FINISHED");
        assert_eq!(call(&mut st, &mut b, GET_RESULT, 0), 0x8002_0402);
        assert_eq!(call(&mut st, &mut b, GET_RESULT, 0x300), 0);
        assert_eq!(get32(&b, 0x300), 2, "ABORTED");
        assert!(b[0x304..0x324].iter().all(|&x| x == 0xAA), "tail untouched");
        assert_eq!(call(&mut st, &mut b, TERM, 0), 0);
        assert_eq!(call(&mut st, &mut b, GET_STATUS, 0), 0, "NONE again");
        assert_eq!(call(&mut st, &mut b, TERM, 0), 0x8002_0411);
        // Reopen and let it finish on its own: the result word reports OK.
        b[0x300..0x324].fill(0xAA);
        assert_eq!(call(&mut st, &mut b, INIT, 0x100), 0);
        st.advance_time_to(st.now_us() + 2 * 1_000_000 / 60);
        assert_eq!(call(&mut st, &mut b, GET_STATUS, 0), 2, "FINISHED");
        assert_eq!(call(&mut st, &mut b, GET_RESULT, 0x300), 0);
        assert_eq!(get32(&b, 0x300), 0, "OK");
        assert!(b[0x304..0x324].iter().all(|&x| x == 0xAA), "tail untouched");
        assert_eq!(call(&mut st, &mut b, TERM, 0), 0);
        assert!(
            b[0x100..0x200].iter().all(|&x| x == 0xAA),
            "param untouched"
        );
    }

    /// A SceSaveDataDialogParam at 0x100, sub-parameter at 0x200, naming slot 7
    /// wherever the mode carries its target slot.
    fn write_savedata_param(b: &mut [u8], mode: u32, kind: u32) {
        put32(b, 0x150, mode);
        put32(b, 0x154, 1);
        put32(b, 0x178, 0xBEEF);
        let sub_off = match mode {
            1 => 0x158,
            2 => 0x15C,
            3 => 0x160,
            4 => 0x164,
            5 => 0x168,
            _ => 0x16C,
        };
        put32(b, sub_off, 0x200);
        match mode {
            1 => put32(b, 0x200, 7),
            2 => {
                put32(b, 0x200, 0x280);
                put32(b, 0x204, 2);
                put32(b, 0x208, 8);
                put32(b, 0x20C, 7);
                put32(b, 0x280, 3);
                put32(b, 0x290, 7);
            }
            3 | 4 => {
                put32(b, 0x200, kind);
                put32(b, 0x208, 7);
            }
            5 => put32(b, 0x204, 7),
            6 => put32(b, 0x230, 7),
            _ => {}
        }
    }

    #[test]
    fn savedata_fixed_slot_two_phase_flow_moves_real_slot_data() {
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut blob = vec![0u8; 0x34C];
        blob[0..4].copy_from_slice(&42u32.to_le_bytes());
        st.savedata_slot_put("savedata0:", 7, blob);
        let mut b = vec![0u8; 0x800];
        write_savedata_param(&mut b, 1, 0);
        // Result at 0x300, slotInfo at 0x340, slotParam buffer at 0x400.
        put32(&mut b, 0x310, 0x340);
        put32(&mut b, 0x344, 0x400);
        assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0),
            1,
            "overall RUNNING"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_SUB_STATUS, 0),
            2,
            "page done"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
            0
        );
        assert_eq!(
            (
                get32(&b, 0x300),
                get32(&b, 0x304),
                get32(&b, 0x308),
                get32(&b, 0x30C),
                get32(&b, 0x314)
            ),
            (1, 0, 0, 7, 0xBEEF),
            "mode/result/button/slot/userdata"
        );
        assert_eq!(get32(&b, 0x340), 1, "slot exists");
        assert_eq!(
            get32(&b, 0x400),
            42,
            "stored slot param copied to the caller"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_TERM, 0),
            0x8002_0410,
            "not finished overall"
        );
        // Continue through progress and finished pages, then Finish and Term.
        write_savedata_param(&mut b, 6, 0);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_CONTINUE, 0x100),
            0
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_SUB_STATUS, 0),
            2
        );
        write_savedata_param(&mut b, 4, 6);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_CONTINUE, 0x100),
            0
        );
        assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_FINISH, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0),
            2,
            "FINISHED"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_SUB_STATUS, 0),
            0,
            "sub NONE"
        );
        assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_TERM, 0), 0);
    }

    #[test]
    fn savedata_list_and_yesno_cancel_without_a_user() {
        for (mode, kind) in [(2, 0), (3, 1), (4, 2), (4, 3), (4, 7)] {
            let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
            let mut b = vec![0u8; 0x800];
            write_savedata_param(&mut b, mode, kind);
            assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100), 0);
            assert_eq!(
                call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0),
                2,
                "canceled page finishes"
            );
            assert_eq!(
                call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
                0
            );
            assert_eq!(get32(&b, 0x304), 1, "USER_CANCELED, mode {mode}");
            if mode == 2 {
                assert_eq!(get32(&b, 0x30C), u32::MAX, "no slot chosen");
                assert_eq!(get32(&b, 0x308), 0, "no button");
            } else {
                assert_eq!(get32(&b, 0x308), 2, "NO");
                assert_eq!(get32(&b, 0x30C), 7, "named slot still reported");
            }
            assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_TERM, 0), 0);
        }
        // Invalid mode and null param are errors, and open nothing.
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        write_savedata_param(&mut b, 9, 0);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0),
            0x8002_0402
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100),
            0x8010_0B01
        );
        assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0), 0);
    }

    #[test]
    fn savedata_list_waits_for_the_person_and_reports_the_choice() {
        let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut st = VitaState::new(
            0,
            0x800,
            Box::new(Answering(Default::default(), answer.clone())),
        );
        let mut b = vec![0u8; 0x800];
        write_savedata_param(&mut b, 2, 0);
        let mut stored = vec![0u8; 880];
        for (i, unit) in "Chapter One".encode_utf16().enumerate() {
            stored[4 + i * 2..6 + i * 2].copy_from_slice(&unit.to_le_bytes());
        }
        for (i, unit) in "Hard mode".encode_utf16().enumerate() {
            stored[68 + i * 2..70 + i * 2].copy_from_slice(&unit.to_le_bytes());
        }
        st.savedata_slot_put("savedata0:", 3, stored);
        put32(&mut b, 0x29C, 0x2C0);
        put32(&mut b, 0x2C0, 0x2D0);
        for (i, unit) in "New Game".encode_utf16().enumerate() {
            b[0x2D0 + i * 2..0x2D2 + i * 2].copy_from_slice(&unit.to_le_bytes());
        }
        assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100), 0);
        assert!(st.savedata_dialog.awaiting_answer());
        assert_eq!(st.savedata_dialog.choices().len(), 2);
        assert_eq!(st.savedata_dialog.choices()[0].title, "Chapter One");
        assert_eq!(st.savedata_dialog.choices()[0].subtitle, "Hard mode");
        assert!(st.savedata_dialog.choices()[0].exists);
        assert_eq!(st.savedata_dialog.choices()[1].title, "New Game");
        assert!(!st.savedata_dialog.choices()[1].exists);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0),
            1,
            "overall RUNNING while choosing"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_SUB_STATUS, 0),
            1,
            "page RUNNING while choosing"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
            0x8002_0410,
            "no result before the choice"
        );
        *answer.lock().unwrap() = Some(crate::world::SaveDataDialogAnswer::Selected(3));
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_SUB_STATUS, 0),
            2,
            "page finishes on the choice"
        );
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
            0
        );
        assert_eq!(
            (get32(&b, 0x304), get32(&b, 0x308), get32(&b, 0x30C)),
            (0, 1, 3),
            "OK, OK button, chosen slot"
        );
    }

    #[test]
    fn savedata_confirm_waits_and_reports_yes_or_no() {
        for (mode, kind) in [(3, 1), (4, 2), (4, 3), (4, 7)] {
            for yes in [true, false] {
                let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
                let mut st = VitaState::new(
                    0,
                    0x800,
                    Box::new(Answering(Default::default(), answer.clone())),
                );
                let mut stored = vec![0u8; 880];
                for (i, unit) in "Chapter One".encode_utf16().enumerate() {
                    stored[4 + i * 2..6 + i * 2].copy_from_slice(&unit.to_le_bytes());
                }
                for (i, unit) in "Hard mode".encode_utf16().enumerate() {
                    stored[68 + i * 2..70 + i * 2].copy_from_slice(&unit.to_le_bytes());
                }
                st.savedata_slot_put("savedata0:", 7, stored);
                let mut b = vec![0u8; 0x800];
                write_savedata_param(&mut b, mode, kind);
                assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100), 0);
                assert!(st.savedata_dialog.awaiting_answer());
                assert_eq!(
                    st.savedata_dialog.page_kind(),
                    SaveDataDialogPageKind::Confirm
                );
                assert_eq!(st.savedata_dialog.session_count(), 1);
                assert_eq!(st.savedata_dialog.choices().len(), 1);
                assert_eq!(st.savedata_dialog.choices()[0].id, 7);
                assert!(st.savedata_dialog.choices()[0].exists);
                assert_eq!(st.savedata_dialog.choices()[0].title, "Chapter One");
                assert_eq!(st.savedata_dialog.choices()[0].subtitle, "Hard mode");
                assert_eq!(
                    call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0),
                    1,
                    "overall RUNNING while confirming"
                );
                *answer.lock().unwrap() = Some(if yes {
                    crate::world::SaveDataDialogAnswer::Selected(7)
                } else {
                    crate::world::SaveDataDialogAnswer::Canceled
                });
                assert_eq!(
                    call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
                    0
                );
                assert_eq!(
                    (get32(&b, 0x304), get32(&b, 0x308), get32(&b, 0x30C)),
                    if yes { (0, 1, 7) } else { (1, 2, 7) },
                    "mode {mode} kind {kind} yes {yes}"
                );
            }
        }
    }

    #[test]
    fn savedata_confirm_without_a_target_slot_cancels() {
        for (mode, kind) in [(3, 1), (4, 2)] {
            let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
            let mut st = VitaState::new(
                0,
                0x800,
                Box::new(Answering(Default::default(), answer.clone())),
            );
            let mut b = vec![0u8; 0x800];
            write_savedata_param(&mut b, mode, kind);
            put32(&mut b, 0x208, u32::MAX);
            assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100), 0);
            assert!(!st.savedata_dialog.awaiting_answer());
            assert_eq!(st.savedata_dialog.session_count(), 0);
            assert_eq!(
                call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_STATUS, 0),
                2,
                "canceled page finishes"
            );
            assert_eq!(
                call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
                0
            );
            assert_eq!(
                (get32(&b, 0x304), get32(&b, 0x308), get32(&b, 0x30C)),
                (1, 2, u32::MAX),
                "mode {mode}"
            );
        }
    }

    #[test]
    fn savedata_list_then_confirm_get_distinct_sessions() {
        let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut st = VitaState::new(
            0,
            0x800,
            Box::new(Answering(Default::default(), answer.clone())),
        );
        let mut b = vec![0u8; 0x800];
        write_savedata_param(&mut b, 2, 0);
        assert_eq!(call(&mut st, &mut b, sv::SAVEDATA_DIALOG_INIT, 0x100), 0);
        assert_eq!(st.savedata_dialog.page_kind(), SaveDataDialogPageKind::List);
        let list_session = st.savedata_dialog.session_count();
        *answer.lock().unwrap() = Some(crate::world::SaveDataDialogAnswer::Selected(3));
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_SUB_STATUS, 0),
            2
        );
        write_savedata_param(&mut b, 3, 1);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_CONTINUE, 0x100),
            0
        );
        assert!(st.savedata_dialog.awaiting_answer());
        assert_eq!(
            st.savedata_dialog.page_kind(),
            SaveDataDialogPageKind::Confirm
        );
        assert_eq!(st.savedata_dialog.session_count(), list_session + 1);
        assert_eq!(st.savedata_dialog.choices().len(), 1);
        assert_eq!(st.savedata_dialog.choices()[0].id, 7);
        assert!(!st.savedata_dialog.choices()[0].exists);
        *answer.lock().unwrap() = Some(crate::world::SaveDataDialogAnswer::Canceled);
        assert_eq!(
            call(&mut st, &mut b, sv::SAVEDATA_DIALOG_GET_RESULT, 0x300),
            0
        );
        assert_eq!(
            (get32(&b, 0x304), get32(&b, 0x308), get32(&b, 0x30C)),
            (1, 2, 7)
        );
    }

    /// A world whose person answers only when the test says so.
    struct Answering(
        std::sync::Arc<std::sync::Mutex<Option<crate::world::ImeDialogAnswer>>>,
        std::sync::Arc<std::sync::Mutex<Option<crate::world::SaveDataDialogAnswer>>>,
    );
    impl crate::world::World for Answering {
        fn monotonic_us(&mut self) -> u64 {
            0
        }
        fn wall_us(&mut self) -> u64 {
            0
        }
        fn poll_ctrl(&mut self, _port: u32) -> crate::world::CtrlFrame {
            crate::world::CtrlFrame::default()
        }
        fn fill_random(&mut self, _buf: &mut [u8]) {}
        fn poll_ime_dialog(&mut self) -> Option<crate::world::ImeDialogAnswer> {
            self.0.lock().unwrap().take()
        }
        fn poll_savedata_dialog(&mut self) -> Option<crate::world::SaveDataDialogAnswer> {
            self.1.lock().unwrap().take()
        }
    }

    /// A SceImeDialogParam at 0x100 naming the input buffer at 0x300.
    fn write_ime_dialog_param(b: &mut [u8], max_len: u32) {
        b[0x100..0x1A8].fill(0);
        put32(b, 0x12C, max_len);
        put32(b, 0x134, 0x300);
    }

    #[test]
    fn ime_dialog_holds_running_until_the_person_answers() {
        let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut st = VitaState::new(
            0,
            0x800,
            Box::new(Answering(answer.clone(), Default::default())),
        );
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x800];
        write_ime_dialog_param(&mut b, 4);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0), 0x8002_0402);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100),
            0x8002_0401,
            "busy"
        );
        assert!(st.ime_dialog.awaiting_answer());
        // No flip, clock or span finishes it: only the answer does.
        st.advance_time_to(10_000_000);
        for _ in 0..4 {
            st.advance_time_frame(1_000_000 / 60);
        }
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 1);
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 1);
        assert_eq!(
            call(&mut st, &mut b, sv::IME_DIALOG_GET_RESULT, 0x400),
            0x8002_0410
        );
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_TERM, 0), 0x8002_0410);
        // Submit longer than maxTextLength: truncated, NUL-terminated, ENTER.
        *answer.lock().unwrap() = Some(crate::world::ImeDialogAnswer::Submitted(
            "Ali\u{1F600}x".to_string(),
        ));
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 2);
        assert!(!st.ime_dialog.awaiting_answer());
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_RESULT, 0x400), 0);
        assert_eq!((get32(&b, 0x400), get32(&b, 0x404)), (0, 2), "OK, ENTER");
        let units: Vec<u16> = (0..4)
            .map(|i| u16::from_le_bytes([b[0x300 + 2 * i], b[0x301 + 2 * i]]))
            .collect();
        assert_eq!(
            String::from_utf16(&units).unwrap(),
            "Ali\u{1F600}".chars().take(3).collect::<String>() + "\u{0}",
            "four units: Ali plus the NUL, the split pair dropped"
        );
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_TERM, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 0);
    }

    #[test]
    fn ime_dialog_cancel_and_abort_report_their_own_results() {
        let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
        let mut st = VitaState::new(
            0,
            0x800,
            Box::new(Answering(answer.clone(), Default::default())),
        );
        let mut b = vec![0xAAu8; 0x800];
        write_ime_dialog_param(&mut b, 8);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100), 0);
        *answer.lock().unwrap() = Some(crate::world::ImeDialogAnswer::Canceled);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 2);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_RESULT, 0x400), 0);
        assert_eq!(
            (get32(&b, 0x400), get32(&b, 0x404)),
            (1, 1),
            "USER_CANCELED, CLOSE"
        );
        assert_eq!(b[0x300], 0xAA, "buffer left as prepared on cancel");
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_TERM, 0), 0);
        // Abort finishes now with ABORTED and no button.
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100), 0);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_ABORT, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 2);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_RESULT, 0x400), 0);
        assert_eq!((get32(&b, 0x400), get32(&b, 0x404)), (2, 0));
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_TERM, 0), 0);
        assert_eq!(
            call(&mut st, &mut b, sv::IME_DIALOG_GET_RESULT, 0x400),
            0x8002_0411
        );
        // Invalid mode and length open nothing.
        put32(&mut b, 0x120, 2);
        assert_eq!(
            call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100),
            0x8010_2003
        );
        put32(&mut b, 0x120, 0);
        write_ime_dialog_param(&mut b, 0);
        assert_eq!(
            call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100),
            0x8010_2001
        );
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 0);
    }

    #[test]
    fn ime_dialog_with_nobody_to_ask_closes_as_canceled() {
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        write_ime_dialog_param(&mut b, 8);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_INIT, 0x100), 0);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 2);
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_RESULT, 0x400), 0);
        assert_eq!((get32(&b, 0x400), get32(&b, 0x404)), (1, 1));
        assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_TERM, 0), 0);
    }

    #[test]
    fn ime_dialog_param_past_guest_memory_is_a_param_error() {
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        // Valid fields, but enterLabel at +0x84 falls past the end.
        put32(&mut b, 0x7AC, 8);
        put32(&mut b, 0x7B4, 0x300);
        for param in [0x780, 0x800, 0xFFFF_FF00] {
            assert_eq!(
                call(&mut st, &mut b, sv::IME_DIALOG_INIT, param),
                0x8010_2001,
                "param {param:#x}"
            );
            assert_eq!(call(&mut st, &mut b, sv::IME_DIALOG_GET_STATUS, 0), 0);
        }
    }
}
