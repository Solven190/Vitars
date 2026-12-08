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
    !st.is_preemptive()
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
}

/// `int SceCommonDialog_D1858A78(result *)` - the [`DialogFamily::UnnamedTerms`] result read.
///
/// Writes the three words the calling title is seen to read - a leading word it never reads,
/// the outcome at +4 and the accepted version at +8 - all zero: "not accepted, no version",
/// which the title answers the way it answers a declined dialog (it keeps no new version and
/// stays off its online path). Nothing past +0xC is written; the title's buffer is no larger
/// than 0x2C, and no other field of it is established.
pub(in crate::vita) fn unnamed_terms_dialog_get_result(ctx: &mut GuestCtx, _st: &mut VitaState) {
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
pub(in crate::vita) fn ime_dialog_get_result(ctx: &mut GuestCtx, _st: &mut VitaState) {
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

/// `*DialogInit`: mark the family open and stamp the flip and virtual-clock spans its
/// RUNNING status is measured against. Every family's init succeeds offline.
pub(in crate::vita) fn dialog_init(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    st.open_dialogs |= 1 << family as u32;
    st.dialog_opened_flip[family as usize] = st.flip_count();
    st.dialog_opened_us[family as usize] = st.now_us();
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

/// `*DialogGetStatus`: NONE before `Init`, RUNNING for the [`dialog_running_flips`]
/// span after it, FINISHED from then on. The return value IS the status (these calls
/// return `SceCommonDialogStatus`, not an errno).
pub(in crate::vita) fn dialog_get_status(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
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
    let running = (0..st.dialog_opened_flip.len())
        .any(|f| st.open_dialogs & (1 << f) != 0 && !dialog_finished(st, f));
    ctx.ret(u32::from(running));
}

/// `*DialogTerm`: close the family. Also the landing spot for the lifecycle
/// helpers that need nothing from us (`Continue`/`Finish`/`SubClose`/`Abort`
/// route to [`dialog_ok`]).
pub(in crate::vita) fn dialog_term(ctx: &mut GuestCtx, st: &mut VitaState, family: DialogFamily) {
    st.open_dialogs &= !(1 << family as u32);
    ctx.ret(0);
}

/// `*DialogGetResult` and the other lifecycle calls that just succeed: return 0
/// and leave the caller's result struct as the caller prepared it (a zeroed
/// result reads as "OK / no selection" in every family).
pub(in crate::vita) fn dialog_ok(ctx: &mut GuestCtx, _st: &mut VitaState) {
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
pub(in crate::vita) fn msg_dialog_get_result(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let result = ctx.arg(0);
    if result != 0 {
        ctx.write_u32(
            result + MSG_DIALOG_RESULT_BUTTON_ID_OFFSET,
            SCE_MSG_DIALOG_BUTTON_ID_YESOK,
        );
    }
    ctx.ret(0);
}

#[cfg(test)]
mod unnamed_terms_dialog_tests {
    //! The unnamed terms-acceptance family through the real dispatch: it opens, finishes, an
    //! abort leaves it to finish, the result is "nothing accepted", and term closes it.
    use crate::host_calls::{GuestCtx, VitaState};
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

    #[test]
    fn finishes_on_the_clock_when_no_flip_comes() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        assert_eq!(st.flip_count(), 0);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0), 1, "RUNNING at flip 0");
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
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0), 2, "FINISHED");
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 0);
    }

    #[test]
    fn clock_cannot_finish_a_dialog_opened_after_a_flip() {
        let mut st = VitaState::new(0, 0x400, Box::new(DeterministicWorld::default()));
        st.set_preemptive(true);
        let mut b = vec![0u8; 0x400];
        st.advance_time_frame(1_000_000 / 60);
        assert_eq!(st.flip_count(), 1);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_INIT, 0), 0);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0), 1, "RUNNING");
        st.advance_time_to(st.now_us() + 10_000_000);
        assert_eq!(
            call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0),
            1,
            "RUNNING however far the clock runs: only flips finish it now"
        );
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 1);
        st.advance_time_frame(1_000_000 / 60);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0), 1, "one flip in");
        st.advance_time_frame(1_000_000 / 60);
        assert_eq!(call(&mut st, &mut b, sv::MSG_DIALOG_GET_STATUS, 0), 2, "FINISHED");
        assert_eq!(call(&mut st, &mut b, sv::COMMON_DIALOG_IS_RUNNING, 0), 0);
    }
}
