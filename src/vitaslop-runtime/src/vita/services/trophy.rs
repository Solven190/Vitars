//! SceNpTrophy: the trophy family (contexts, handles, unlock state).
//! The TRP file reader itself stays in `crate::trophy` - a different layer.

use super::*;

use super::common::{SCE_SYSTEM_PARAM_LANG_ENGLISH_US, progress_percentage, write_icon, write_out_struct};
use super::rtc::{RTC_UNIX_EPOCH_TICKS};

const SCE_NP_TROPHY_ERROR_INVALID_CONTEXT: i32 = 0x8055_1609u32 as i32;

const SCE_NP_TROPHY_ERROR_INVALID_NPCOMMID: i32 = 0x8055_160Au32 as i32;

const SCE_NP_TROPHY_ERROR_INVALID_GROUP_ID: i32 = 0x8055_160Du32 as i32;

const SCE_NP_TROPHY_ERROR_INVALID_TROPHY_ID: i32 = 0x8055_160Eu32 as i32;

const SCE_NP_TROPHY_ERROR_TROPHY_ALREADY_UNLOCKED: i32 = 0x8055_160Fu32 as i32;

const SCE_NP_TROPHY_ERROR_PLATINUM_CANNOT_UNLOCK: i32 = 0x8055_1610u32 as i32;

const SCE_NP_TROPHY_ERROR_BROKEN_DATA: i32 = 0x8055_1614u32 as i32;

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
pub(in crate::vita) fn np_trophy_create_context(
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
pub(in crate::vita) fn np_trophy_destroy_context(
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
pub(in crate::vita) fn np_trophy_create_handle(ctx: &mut GuestCtx, st: &mut VitaState, handle: Ptr) -> i32 {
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
pub(in crate::vita) fn np_trophy_get_game_info(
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
pub(in crate::vita) fn np_trophy_get_group_info(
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
pub(in crate::vita) fn np_trophy_get_trophy_info(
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
pub(in crate::vita) fn np_trophy_get_game_icon(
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
pub(in crate::vita) fn np_trophy_get_group_icon(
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
pub(in crate::vita) fn np_trophy_get_trophy_icon(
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
pub(in crate::vita) fn np_trophy_get_trophy_unlock_state(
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
pub(in crate::vita) fn np_trophy_unlock_trophy(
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
