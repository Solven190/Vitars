//! SceLiveAreaUtil: what a title can read back about its own LiveArea gate.
//!
//! # There is no published interface for this library
//! vitasdk ships no header for it, and neither wiki has a page - only the NIDs and the
//! fact that its errors live in the `0x801040XX` facility. Both entry points here were
//! REVERSE-ENGINEERED from the calling title, from the instruction stream around the
//! call, in the way [[vitars-re-undocumented-nid-from-callsite]] describes. The
//! evidence for each claim is recorded at the call it came from, below.
//!
//! # Where the answer comes from, and why it is not invented
//! A LiveArea gate is declared by the title's OWN package, in
//! `sce_sys/livearea/contents/template.xml`: each `<frame id="..." rev="N">` is one
//! panel of the gate. So "does frame1 exist, and what revision is it" is a question the
//! bytes we were handed already answer, and this module answers it by reading that file
//! rather than by fabricating a gate. A frame the template does not declare does not
//! exist, and the call reports so.
//!
//! The other half of a frame is its USER DATA - a blob the title asks the shell to
//! store alongside the panel, so the gate can show a last score or a save slot. Nothing
//! in this emulator runs a shell, and no title running here has ever completed a
//! LiveArea update, so there is no user data for any frame. That is the state of a
//! freshly installed title on a real console, and it is what `GetFrameUserData`
//! reports - it does NOT write a zero-filled buffer and call it a stored blob.

use crate::host_calls::VitaState;
use crate::hostcall;

/// The title's own gate declaration, inside its package.
const TEMPLATE_PATH: &str = "sce_sys/livearea/contents/template.xml";

/// Longest frame id worth reading from the guest. Ids in a template are short names
/// like `frame3`; this is generous.
const FRAME_NAME_MAX: usize = 64;

/// A `SceLiveAreaUtil` error meaning "this title's gate has no such frame".
///
/// **The low byte is NOT established.** The only public fact about this library's error
/// space is the facility - `0x801040XX`, from the wikis' error-code table - and no
/// source names the individual codes. So the FACILITY here is evidence and the code
/// within it is ours. It is used only where the honest answer is a failure and the
/// alternative would be a fabricated success, and [`report_unestablished`] says so on
/// stderr the first time either call takes this path, so it can never be mistaken for
/// a verified constant by a later reader of a trace.
const SCE_LIVEAREA_UTIL_ERROR_NOT_FOUND: i32 = 0x8010_4001u32 as i32;

/// Say once, out loud, that the error code above is our choice and not a documented
/// one. Unconditional (not behind a knob) for the reason in
/// [[vitars-fallback-must-report]]: a report nobody enabled is a report nobody reads.
fn report_unestablished(what: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "SceLiveAreaUtil: {what} - reporting failure with {SCE_LIVEAREA_UTIL_ERROR_NOT_FOUND:#010x}. \
             The 0x801040XX FACILITY is documented; the code within it is NOT, and this one is ours"
        );
    });
}

/// Error codes `sceLiveAreaGetRevision` and `sceLiveAreaReplaceAllSync` report,
/// from `psp2/livearea.h` (vitasdk) - used only by those two new entry points.
/// The frame entry points above keep the module's own code above; aligning them
/// is a separate change, not part of this batch.
const SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT: i32 = 0x8010_4002u32 as i32;
const SCE_LIVEAREA_UTIL_ERROR_UNRESOLVED: i32 = 0x8010_4003u32 as i32;
const SCE_LIVEAREA_UTIL_ERROR_UNAVAILABLE: i32 = 0x8010_400Au32 as i32;
const SCE_LIVEAREA_UTIL_ERROR_NOT_PERMITTED: i32 = 0x8010_400Bu32 as i32;

/// Every `<frame id="..." rev="N">` the title's template declares, as `(id, rev)`.
///
/// A deliberately minimal scan rather than an XML parser: the only thing wanted is the
/// two attributes on the `frame` element, this file is authored by the title's own
/// packaging tool in a fixed shape, and pulling a real XML dependency into the runtime
/// (which compiles to wasm) to read seven short attributes would cost far more than it
/// buys. `rev` defaults to 0 when absent - the template's own default for a frame that
/// has never been revised.
fn declared_frames(st: &mut VitaState) -> Vec<(String, u64)> {
    match st.read_file(TEMPLATE_PATH) {
        Some(bytes) => parse_frames(&bytes),
        None => Vec::new(),
    }
}

/// [`declared_frames`] over the template BYTES - the whole of the parsing, split out so
/// it is testable without a filesystem.
fn parse_frames(bytes: &[u8]) -> Vec<(String, u64)> {
    let text = String::from_utf8_lossy(bytes);
    let mut out = Vec::new();
    for tag in text.split('<').filter(|t| t.starts_with("frame ")) {
        let Some(id) = attr(tag, "id") else { continue };
        let rev = attr(tag, "rev")
            .and_then(|r| r.parse::<u64>().ok())
            .unwrap_or(0);
        out.push((id, rev));
    }
    out
}

/// The value of `name="..."` inside one element's text, or `None`.
fn attr(tag: &str, name: &str) -> Option<String> {
    let at = tag.find(&format!("{name}=\""))? + name.len() + 2;
    let rest = &tag[at..];
    Some(rest[..rest.find('"')?].to_string())
}

/// The gate's overall content revision, from the `<livearea>` element's own
/// `content-rev` attribute - `None` when the title ships no template at all (no
/// gate is loaded), `Some(0)` when it ships one with no revision declared.
fn template_content_rev(st: &mut VitaState) -> Option<u64> {
    let bytes = st.read_file(TEMPLATE_PATH)?;
    let text = String::from_utf8_lossy(&bytes);
    let tag = text.split('<').find(|t| t.starts_with("livearea "))?;
    Some(attr(tag, "content-rev").and_then(|r| r.parse::<u64>().ok()).unwrap_or(0))
}

/// int sceLiveAreaGetRevision(SceUInt64 *revision)
///
/// The overall LiveArea content revision for the calling title
/// (`psp2/livearea.h`): the `content-rev` of the title's own template. FW 3.60
/// queries the LiveArea object SceShell loaded; here the template bytes are that
/// object, so a title with no template has no loaded object and reports
/// NOT_FOUND, exactly as the header documents.
#[hostcall]
pub(super) fn get_revision(ctx: &mut GuestCtx, st: &mut VitaState, revision: Ptr) -> i32 {
    if revision.is_null() {
        SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT
    } else {
        match template_content_rev(st) {
            Some(rev) => {
                ctx.write_u32(revision.addr(), rev as u32);
                ctx.write_u32(revision.addr() + 4, (rev >> 32) as u32);
                0
            }
            None => SCE_LIVEAREA_UTIL_ERROR_UNAVAILABLE,
        }
    }
}

/// The longest source path `sceLiveAreaReplaceAllSync` accepts (`psp2/livearea.h`).
const REPLACE_PATH_MAX: usize = 255;

/// The two `app0:` directories the implicit-title policy allows a source under
/// (`psp2/livearea.h`): the title's own gate, and its retail override.
const REPLACE_ALLOWED_APP0_DIRS: [&str; 2] = [
    "sce_sys/livearea/contents",
    "sce_sys/retail/livearea/contents",
];

/// The error [`replace_all_sync`] reports for a source path, or `None` when the
/// path passes the implicit-title policy (`psp2/livearea.h`): at most 255
/// characters, starting with `app0:` or `savedata0:`, and an `app0:` path under
/// `/sce_` limited to the title's own gate directories. Pure, so it is testable
/// without a filesystem.
fn replace_path_error(path: &str) -> Option<i32> {
    if path.is_empty() || path.len() > REPLACE_PATH_MAX {
        return Some(SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT);
    }
    let Some(rest) = path
        .strip_prefix("app0:")
        .or_else(|| path.strip_prefix("savedata0:"))
    else {
        return Some(SCE_LIVEAREA_UTIL_ERROR_NOT_PERMITTED);
    };
    if path.starts_with("app0:") {
        let rest = rest.strip_prefix('/').unwrap_or(rest);
        if rest.starts_with("sce_")
            && !REPLACE_ALLOWED_APP0_DIRS.iter().any(|d| {
                rest == *d || rest.strip_prefix(d).is_some_and(|t| t.starts_with('/'))
            })
        {
            return Some(SCE_LIVEAREA_UTIL_ERROR_NOT_PERMITTED);
        }
    }
    None
}

/// int sceLiveAreaReplaceAllSync(const char *contents_path)
///
/// Replace all LiveArea data for the calling title, synchronously
/// (`psp2/livearea.h`). The source must resolve through the caller's FIOS
/// overlays: here that means the replacement directory holds a gate declaration
/// of its own (`template.xml`), read the same way the frame functions read the
/// title's. A path that passes the policy but holds no gate reports UNRESOLVED,
/// as the shell would for a path it cannot resolve.
///
/// On success the call is an accepted no-op, in the same shape as the
/// `UpdateFrame` arms: there is no home screen here to show the replaced gate
/// on, and no LiveArea state changes that a title can read back.
#[hostcall]
pub(super) fn replace_all_sync(ctx: &mut GuestCtx, st: &mut VitaState, contents_path: Ptr) -> i32 {
    if contents_path.is_null() {
        SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT
    } else {
        let path = ctx.read_cstr(contents_path.addr(), REPLACE_PATH_MAX + 1);
        match replace_path_error(&path) {
            Some(err) => err,
            None => {
                let template = format!("{}/template.xml", path.trim_end_matches('/'));
                if st.read_guest_file(&template).is_none() {
                    SCE_LIVEAREA_UTIL_ERROR_UNRESOLVED
                } else {
                    0
                }
            }
        }
    }
}

/// int sceLiveAreaReplaceAllForTitleSync(const char *contents_path,
///     const char *title_id, const SceRtcTick *last_modified)
///
/// Replace all LiveArea data for a title, synchronously
/// (`psp2/livearea.h`). Selecting this export bypasses the
/// implicit-title `app0:`/`savedata0:` source allowlist, so an
/// externally staged source such as `ux0:data` is permitted. A NULL
/// or over-255-character `contents_path` is the published
/// invalid-argument refusal, and a source holding no gate
/// declaration reports UNRESOLVED, as [`replace_all_sync`] does for
/// a path it cannot resolve. A NULL or empty `title_id` selects the
/// calling title and a non-empty one the named title; neither
/// changes the answer here, and `last_modified` (NULL for a zero
/// tick) is not stored, because on success the call is the same
/// accepted no-op as [`replace_all_sync`]: there is no home screen
/// here to show the replaced gate on, and no LiveArea state changes
/// that a title can read back.
#[hostcall]
pub(super) fn replace_all_for_title_sync(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    contents_path: Ptr,
    _title_id: Ptr,
    _last_modified: Ptr,
) -> i32 {
    if contents_path.is_null() {
        SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT
    } else {
        let path = ctx.read_cstr(contents_path.addr(), REPLACE_PATH_MAX + 1);
        if path.len() > REPLACE_PATH_MAX {
            SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT
        } else {
            let template = format!("{}/template.xml", path.trim_end_matches('/'));
            if st.read_guest_file(&template).is_none() {
                SCE_LIVEAREA_UTIL_ERROR_UNRESOLVED
            } else {
                0
            }
        }
    }
}

/// int sceLiveAreaGetFrameRevision(const char *frameName, SceUInt64 *revision)
///
/// # How the shape was established (title at `0x8138a20a`)
/// The caller loops seven times over frame names it builds itself with
/// `sprintf(buf, "frame%d", i)`, and calls this with `r0 = buf`, `r1 = <record>`. Only
/// `r0` and `r1` are set before the branch - `r2` still holds the value the sprintf
/// left - so it takes TWO arguments. The record it passes advances by 1032 bytes per
/// iteration and the NEXT call ([`get_frame_user_data`]) is handed `record + 8` with a
/// size of 1024, so the revision this writes is the 8 bytes at `record + 0`: a 64-bit
/// value, which is also what a monotonically-increasing revision would be.
///
/// The caller ignores the return code (the instruction after the branch sets up the
/// next call, it does not test `r0`), so the CORRECTNESS of this call is entirely in
/// what it writes - which is exactly why an unwritten out-param would be the bug here.
#[hostcall]
pub(super) fn get_frame_revision(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    name: Ptr,
    revision: Ptr,
) -> i32 {
    // A NULL or empty frame id, or a NULL revision pointer, is the
    // published invalid-argument refusal (`psp2/livearea.h`), and a
    // refused call writes nothing.
    let name = if name.is_null() {
        String::new()
    } else {
        ctx.read_cstr(name.addr(), FRAME_NAME_MAX)
    };
    if name.is_empty() || revision.is_null() {
        SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT
    } else {
        let rev = declared_frames(st)
            .into_iter()
            .find(|(id, _)| *id == name)
            .map(|(_, rev)| rev);
        // Write the out-param on BOTH paths. The caller does not check the return, so a
        // revision left unwritten is read as whatever the buffer held - and the failing
        // case must read as "no revision", which is 0, not as a stale one.
        let v = rev.unwrap_or(0);
        ctx.write_u32(revision.addr(), v as u32);
        ctx.write_u32(revision.addr() + 4, (v >> 32) as u32);
        match rev {
            Some(_) => 0,
            None => {
                report_unestablished("a frame the title's own template.xml does not declare");
                SCE_LIVEAREA_UTIL_ERROR_NOT_FOUND
            }
        }
    }
}

/// int sceLiveAreaGetFrameUserData(const char *frameName, void *data, SceSize size)
///
/// # How the shape was established (title at `0x8138a218`)
/// Same loop, the very next call: `r0 = buf` (the same frame name), `r1 = record + 8`,
/// `r2 = 1024`. Three arguments, the third a BUFFER SIZE - it is a constant that
/// matches the gap between one 1032-byte record and the 8-byte revision at its head.
///
/// # Why this reports failure rather than writing zeros
/// User data is written by the shell when a title completes a LiveArea update. No
/// shell runs here and no update has ever completed, so no frame has user data. A
/// zero-filled buffer would be a title's stored blob that happens to be all zeros -
/// a different, and false, statement. The caller's buffer is left exactly as it found
/// it. A NULL frame id, a NULL buffer or a zero buffer size is refused first with
/// the published invalid-argument code (`psp2/livearea.h`).
#[hostcall]
pub(super) fn get_frame_user_data(
    _st: &mut VitaState,
    frame_id: Ptr,
    buffer: Ptr,
    buffer_size: u32,
) -> i32 {
    if frame_id.is_null() || buffer.is_null() || buffer_size == 0 {
        SCE_LIVEAREA_UTIL_ERROR_INVALID_ARGUMENT
    } else {
        report_unestablished("a frame user data that no title has ever stored");
        SCE_LIVEAREA_UTIL_ERROR_NOT_FOUND
    }
}

/// SceLiveAreaUtil process state: the background-application flag
/// [`enable_bg_app_mode`] sets. There is no function to clear it, so it
/// lives for the rest of the process.
#[derive(Default)]
pub struct LiveAreaState {
    /// Whether foreground-title selection is on for this process.
    pub(crate) bg_app_mode: bool,
}

/// int sceLiveAreaEnableBgAppMode(void)
///
/// Enable foreground-title selection for a background companion
/// application (`psp2/livearea.h`): the published answer is 0 on
/// FW 3.60, and the call sets a process-wide flag to 1 with no
/// corresponding disable. The flag is recorded here; the operations
/// whose target it would retarget still resolve the calling title,
/// because no `_fg_title_id` relationship or LSDB exists here for the
/// foreground lookup to read.
#[hostcall]
pub(super) fn enable_bg_app_mode(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    st.livearea.bg_app_mode = true;
    0
}

#[cfg(test)]
mod tests {
    use super::{attr, parse_frames, replace_path_error, template_content_rev};
    use crate::host_calls::VitaState;
    use crate::world::DeterministicWorld;

    /// The scan reads the two attributes it needs off a real template's shape, and
    /// ignores the `<livearea>` element's own `content-rev` (which is not a frame).
    #[test]
    fn frames_come_from_the_template() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<livearea style="a3" format-ver="01.00" content-rev="1">
  <gate><startup-image>startup.png</startup-image></gate>
  <frame id="frame3" multi="o" autoflip="0" rev="1">
    <liveitem><image>a.png</image></liveitem>
  </frame>
  <frame id="frame5" multi="o" autoflip="0" rev="2"/>
  <frame id="frame7"/>
</livearea>"#;
        assert_eq!(
            parse_frames(xml.as_bytes()),
            vec![
                ("frame3".into(), 1),
                ("frame5".into(), 2),
                ("frame7".into(), 0)
            ]
        );
    }

    #[test]
    fn attr_reads_one_value() {
        assert_eq!(
            attr(r#"frame id="frame3" rev="4""#, "rev"),
            Some("4".into())
        );
        assert_eq!(attr(r#"frame id="frame3""#, "rev"), None);
    }

    const TEMPLATE: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<livearea style="a3" format-ver="01.00" content-rev="7">
  <gate><startup-image>startup.png</startup-image></gate>
  <frame id="frame3" multi="o" autoflip="0" rev="1">
    <liveitem><image>a.png</image></liveitem>
  </frame>
</livearea>"#;

    /// The overall revision comes off the `<livearea>` element itself, and a title
    /// with no template has no loaded gate to read one from.
    #[test]
    fn content_revision_comes_from_the_livearea_element() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        assert_eq!(template_content_rev(&mut st), None);
        st.add_file(
            "sce_sys/livearea/contents/template.xml",
            TEMPLATE.as_bytes().to_vec(),
        );
        assert_eq!(template_content_rev(&mut st), Some(7));
    }

    /// The replace-all source policy: the title's own gate directories pass, other
    /// `app0:/sce_` paths and non-`app0:`/`savedata0:` sources do not, and the
    /// length limit is enforced.
    #[test]
    fn replace_path_policy() {
        assert_eq!(replace_path_error("app0:sce_sys/livearea/contents"), None);
        assert_eq!(
            replace_path_error("app0:sce_sys/retail/livearea/contents"),
            None
        );
        assert_eq!(
            replace_path_error("app0:sce_sys/livearea/contents/"),
            None,
            "a trailing slash is the same directory"
        );
        assert_eq!(
            replace_path_error("savedata0:livearea/contents"),
            None,
            "a savedata source has no gate-directory restriction"
        );
        assert_eq!(
            replace_path_error("app0:sce_sys/other"),
            Some(0x8010_400Bu32 as i32)
        );
        assert_eq!(
            replace_path_error("ux0:data/livearea"),
            Some(0x8010_400Bu32 as i32)
        );
        assert_eq!(
            replace_path_error(&"x".repeat(256)),
            Some(0x8010_4002u32 as i32)
        );
    }

    /// `sceLiveAreaGetFrameUserData`, dispatched by its raw NID: a NULL
    /// frame id, a NULL buffer or a zero buffer size is the published
    /// invalid-argument refusal, while a well-formed call keeps the
    /// existing no-user-data answer.
    #[test]
    fn user_data_refuses_null_or_empty_arguments() {
        use crate::host_calls::GuestCtx;
        use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
        use crate::REG_COUNT;

        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        b[0x100..0x107].copy_from_slice(b"frame3\0");
        let run = |st: &mut VitaState, b: &mut [u8], args: [u32; 3]| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, 0xD6FD_367F, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        let invalid = 0x8010_4002u32 as i32;
        assert_eq!(
            run(&mut st, &mut b, [0, 0x200, 1024]),
            invalid,
            "null frame id"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0, 1024]),
            invalid,
            "null buffer"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0x200, 0]),
            invalid,
            "zero size"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0x200, 1024]),
            0x8010_4001u32 as i32,
            "well-formed call keeps the existing answer"
        );
    }

    /// `sceLiveAreaGetFrameRevision`, dispatched by its raw NID: a NULL
    /// or empty frame id, or a NULL revision pointer, is the published
    /// invalid-argument refusal and writes nothing, while a well-formed
    /// call for an undeclared frame keeps the existing answer.
    #[test]
    fn frame_revision_refuses_null_or_empty_arguments() {
        use crate::host_calls::GuestCtx;
        use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
        use crate::REG_COUNT;

        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x400];
        b[0x100..0x107].copy_from_slice(b"frame3\0");
        b[0x110] = 0;
        let run = |st: &mut VitaState, b: &mut [u8], args: [u32; 2]| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, 0xD6EE_2214, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        let invalid = 0x8010_4002u32 as i32;
        assert_eq!(run(&mut st, &mut b, [0, 0x200]), invalid, "null frame id");
        assert_eq!(
            run(&mut st, &mut b, [0x110, 0x200]),
            invalid,
            "empty frame id"
        );
        assert_eq!(run(&mut st, &mut b, [0x100, 0]), invalid, "null revision");
        assert!(
            b[0x200..0x208].iter().all(|&x| x == 0xA5),
            "a refused call writes nothing"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0x200]),
            0x8010_4001u32 as i32,
            "well-formed call keeps the existing answer"
        );
    }

    /// `sceLiveAreaEnableBgAppMode`, dispatched by its raw NID: the
    /// published answer is 0 on FW 3.60, on the first call and on a
    /// repeat, and guest memory is left byte-identical.
    #[test]
    fn enable_bg_app_mode_answers_zero_and_records_the_flag() {
        use crate::host_calls::GuestCtx;
        use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
        use crate::REG_COUNT;

        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x400];
        let before = b.clone();
        let run = |st: &mut VitaState, b: &mut [u8]| -> i32 {
            let mut regs = [0xDEAD_BEEFu32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, 0x381D_11E6, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        assert!(!st.livearea.bg_app_mode, "flag starts clear");
        assert_eq!(run(&mut st, &mut b), 0, "first call");
        assert!(st.livearea.bg_app_mode, "flag is recorded");
        assert_eq!(run(&mut st, &mut b), 0, "repeat call");
        assert!(st.livearea.bg_app_mode, "flag stays set");
        assert_eq!(b, before, "guest memory is byte-identical");
    }

    /// `sceLiveAreaReplaceAllForTitleSync`, dispatched by its raw
    /// NID: a NULL or over-255-character source path is the
    /// published invalid-argument refusal, a source outside the
    /// implicit-title allowlist holding no gate declaration is
    /// UNRESOLVED, and the same source holding one answers 0 for a
    /// named title and for the calling title alike, writing
    /// nothing to guest memory.
    #[test]
    fn replace_all_for_title_sync_bypasses_the_source_allowlist() {
        use crate::host_calls::GuestCtx;
        use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
        use crate::REG_COUNT;

        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x800];
        b[0x100..0x112].copy_from_slice(b"ux0:data/livearea\0");
        b[0x120..0x12A].copy_from_slice(b"PCSE00001\0");
        for x in &mut b[0x200..0x300] {
            *x = b'x';
        }
        b[0x300] = 0;
        let before = b.clone();
        let run = |st: &mut VitaState, b: &mut [u8], args: [u32; 3]| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x7F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::dispatch(0, 0xB057_1F88, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        let invalid = 0x8010_4002u32 as i32;
        assert_eq!(run(&mut st, &mut b, [0, 0x120, 0]), invalid, "null path");
        assert_eq!(
            run(&mut st, &mut b, [0x200, 0x120, 0]),
            invalid,
            "path longer than 255 characters"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0x120, 0]),
            0x8010_4003u32 as i32,
            "allowlist-external source with no gate declaration"
        );
        st.add_file(
            "ux0:data/livearea/template.xml",
            TEMPLATE.as_bytes().to_vec(),
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0x120, 0x140]),
            0,
            "named title, staged source holding a gate"
        );
        assert_eq!(
            run(&mut st, &mut b, [0x100, 0, 0]),
            0,
            "calling title, null last-modified"
        );
        assert_eq!(b, before, "guest memory is byte-identical");
    }
}
