//! SceAppUtil: system parameters, savedata slots, photo export, store.

use super::*;

use super::common::{APP_EVENT_PARAM_SIZE, SCE_SYSTEM_PARAM_LANG_ENGLISH_US};
use crate::world::{CaptureCancel, ScreenshotConfig};

/// SceAppUtil system-parameter IDs (from the MIT `psp2/system_param.h`).
const SCE_SYSTEM_PARAM_ID_LANG: u32 = 1;

const SCE_SYSTEM_PARAM_ID_ENTER_BUTTON: u32 = 2;

/// The username system-parameter id (the sole string parameter).
const SCE_SYSTEM_PARAM_ID_USERNAME: u32 = 3;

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
pub(in crate::vita) fn apputil_system_param_get_int(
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
pub(in crate::vita) fn apputil_system_param_get_string(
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
pub(in crate::vita) fn apputil_drm_open(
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
    tracing::debug!(target: "vitars::cb", dir = %name, entitled, "sceAppUtilDrmOpen");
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
pub(in crate::vita) fn apputil_bgdl_get_status(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    stat: Ptr,
) -> i32 {
    if stat.is_null() {
        SCE_APPUTIL_ERROR_PARAMETER
    } else {
        ctx.write_bytes(stat.addr(), &[0u8; 0x2C]);
        0
    }
}

/// `SCE_BGAPP_UTIL_ERROR_INVALID_ARG`.
const SCE_BGAPP_UTIL_ERROR_INVALID_ARG: i32 = 0x8010_6502u32 as i32;

/// int sceBgAppUtilStartBgApp(int mode)
///
/// Start the background application. The published header says the mode
/// must be 1, and its only published error is
/// `SCE_BGAPP_UTIL_ERROR_INVALID_ARG`, so any other mode is refused with
/// that error. No background application is started here yet.
#[hostcall]
pub(in crate::vita) fn bgapp_start(_st: &mut VitaState, mode: i32) -> i32 {
    if mode == 1 {
        0
    } else {
        SCE_BGAPP_UTIL_ERROR_INVALID_ARG
    }
}

/// int sceAppUtilDrmClose(const SceAppUtilDrmAddcontId *dirName, SceAppUtilMountPoint *mountPoint)
#[hostcall]
pub(in crate::vita) fn apputil_drm_close(_st: &mut VitaState, _dir: Ptr, _mount: Ptr) -> i32 {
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
pub(in crate::vita) fn apputil_savedata_slot_get_param(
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
            tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotGetParam -> OK");
            0
        }
        None => {
            tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotGetParam -> SLOT_NOT_FOUND");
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
pub(in crate::vita) fn apputil_savedata_slot_create(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot_id: u32,
    param: Ptr,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    if st.savedata_slot_exists(&mount_name, slot_id) {
        tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotCreate -> SLOT_EXISTS");
        SCE_APPUTIL_ERROR_SAVEDATA_SLOT_EXISTS
    } else {
        let bytes = if param.is_null() {
            vec![0u8; SAVEDATA_SLOT_PARAM_SIZE]
        } else {
            ctx.read_bytes(param.addr(), SAVEDATA_SLOT_PARAM_SIZE)
        };
        st.savedata_slot_put(&mount_name, slot_id, bytes);
        tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotCreate -> OK");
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
pub(in crate::vita) fn apputil_savedata_slot_set_param(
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
        tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotSetParam -> OK");
        0
    } else {
        tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotSetParam -> SLOT_NOT_FOUND");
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
pub(in crate::vita) fn apputil_savedata_slot_delete(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    slot_id: u32,
    mount: Ptr,
) -> i32 {
    let mount_name = read_mount_name(ctx, mount);
    if st.savedata_slot_remove(&mount_name, slot_id) {
        tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotDelete -> OK");
        0
    } else {
        tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataSlotDelete -> SLOT_NOT_FOUND");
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

const SLOT_SEARCH_WORK_BUF_SIZE_OFF: u32 = 4;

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
pub(in crate::vita) fn apputil_savedata_slot_search(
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
        let mut capacity = u64::MAX;
        if !work_buf.is_null() {
            slot_list = ctx.read_u32(work_buf.addr() + SLOT_SEARCH_WORK_BUF_OFF);
            capacity =
                (ctx.read_u32(work_buf.addr() + SLOT_SEARCH_WORK_BUF_SIZE_OFF) / SAVE_DATA_SLOT_SIZE)
                    as u64;
            ctx.write_u32(result.addr() + SLOT_SEARCH_RESULT_SLOT_LIST_OFF, slot_list);
        }
        ctx.write_u32(result.addr() + SLOT_SEARCH_RESULT_HIT_NUM_OFF, 0);
        let mut hit_num: u32 = 0;
        let end = (from as u64 + range as u64).min(u32::MAX as u64 + 1);
        let entry_addr = |index: u64| {
            let at = slot_list as u64 + index * SAVE_DATA_SLOT_SIZE as u64;
            (at + SAVE_DATA_SLOT_SIZE as u64 <= u32::MAX as u64 + 1).then_some(at as u32)
        };
        let mut i = from as u64;
        while i < end {
            if hit_num as u64 >= capacity {
                break;
            }
            let slot_id = i as u32;
            let relative = i - from as u64;
            if slot_list != 0
                && relative < capacity
                && let Some(at) = entry_addr(relative)
            {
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
                    let Some(at) = entry_addr(hit_num as u64) else {
                        break;
                    };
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
pub(in crate::vita) fn apputil_psp_save_data_load(_st: &mut VitaState, _data: Ptr) -> i32 {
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
/// THE SLOT IS PART OF THE SAVE. `slot` is `{u32 id; SceAppUtilSaveDataSlotParam
/// *slotParam; u8 reserved[32]}`, and a save that carries a param creates or updates that slot
/// in the same call. Ignored, a title that saves this way and on its next boot checks the slot
/// before reading its file finds the file with no slot - which it reports as a save it cannot
/// read, offers a retry, and fails again forever.
/// The range check `sceAppUtil{Save,Load}SafeMemory` make: `size` bytes at `offset` must lie
/// inside [`crate::host_calls::SAFE_MEMORY_SIZE`], over a buffer that is not NULL.
fn safe_memory_range(buf: u32, size: u32, offset: u64) -> Option<(usize, usize)> {
    let end = offset.checked_add(u64::from(size))?;
    (buf != 0 && (offset as i64) >= 0 && end <= crate::host_calls::SAFE_MEMORY_SIZE as u64)
        .then_some((offset as usize, size as usize))
}

/// SceInt32 sceAppUtilSaveSafeMemory(const void *buf, SceSize size, SceOff offset) and
/// sceAppUtilLoadSafeMemory(void *buf, SceSize size, SceOff offset): the title's 64 KiB of
/// safe memory, a small store that persists with its saved data (`gamedata.rs`'s
/// `safememory.bin`). A save leaves the bytes outside its range alone; memory never written
/// reads as zeroes. Success answers the byte count. The 64-bit `offset` is the third
/// argument, so it arrives in r2:r3.
pub(in crate::vita) fn apputil_safe_memory(ctx: &mut GuestCtx, st: &mut VitaState, save: bool) {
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
pub(in crate::vita) fn apputil_savedata_data_save(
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
            tracing::debug!(target: "vitars::cb", slot = slot_id, "sceAppUtilSaveDataDataSave -> slot written");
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
            target: "vitars::io",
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
        // A whole-file guest write stamps like an fd write: the save is new now.
        let now = st.guest_wall_us() as i64;
        st.add_file_with_mtime(&full, cur, Some(now));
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
pub(in crate::vita) fn apputil_app_param_get_int(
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

/// int sceAppUtilReceiveAppEvent(SceAppUtilAppEventParam *eventParam)
///
/// The LiveArea / system event queue: an invite accepted from a message, a gift from
/// Near, a "resume this save" tile. None of those exist off-console, so the queue is
/// permanently empty - but the WHOLE param is zeroed rather than left alone, because
/// the type field is what the title switches on and a caller's uninitialised stack
/// would otherwise read as an event that never happened.
#[hostcall]
pub(in crate::vita) fn apputil_receive_app_event(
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
pub(in crate::vita) fn apputil_app_event_parse(_st: &mut VitaState) -> i32 {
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
pub(in crate::vita) fn apputil_savedata_data_remove(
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
        tracing::debug!(target: "vitars::io", path = %full, removed, "sceAppUtilSaveDataDataRemove");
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
pub(in crate::vita) fn apputil_savedata_get_quota(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    quota: Ptr,
    used: Ptr,
    mount: Ptr,
) -> i32 {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            target: "vitars::io",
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

/// `SCE_SHUTTER_SOUND_ERROR_INVALID_ARGUMENT`.
const SCE_SHUTTER_SOUND_ERROR_INVALID_ARGUMENT: i32 = 0x8010_5201u32 as i32;

/// int sceShutterSoundPlay(uint32_t type)
///
/// Plays the console's built-in camera shutter sound - a SYSTEM sound, mandated so a
/// photo cannot be taken silently, and not part of the title's own audio. There is no
/// camera here and no system sound bank, so nothing plays and the call succeeds, which
/// is what it does on a console too. Said once, so the silence is accounted for.
/// `type` is one of `SceShutterSoundType` (0, 1 and 2); a type outside it is
/// `SCE_SHUTTER_SOUND_ERROR_INVALID_ARGUMENT`.
#[hostcall]
pub(in crate::vita) fn shutter_sound_play(_st: &mut VitaState, kind: i32) -> i32 {
    if !matches!(kind, 0..=2) {
        SCE_SHUTTER_SOUND_ERROR_INVALID_ARGUMENT
    } else {
        static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(target: "vitars::cb", "sceShutterSoundPlay: no system sound bank offline");
        }
        0
    }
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
pub(in crate::vita) fn apputil_photo_mount(st: &mut VitaState) -> i32 {
    mount(&mut st.photo_mounted)
}

/// int sceAppUtilPhotoUmount(void)
///
/// Unmount the photo library. A title that unmounts twice is told the second time:
/// with nothing mounted there is nothing to unmount, and the family's own code for
/// it is the answer.
#[hostcall]
pub(in crate::vita) fn apputil_photo_umount(st: &mut VitaState) -> i32 {
    umount(&mut st.photo_mounted)
}

/// Mount one of the SceAppUtil devices. The device itself is the host file store,
/// which is always present, so the mount always succeeds; mounting twice is a
/// no-op rather than an error, the flag is simply set again.
fn mount(mounted: &mut bool) -> i32 {
    *mounted = true;
    0
}

/// Unmount one of the SceAppUtil devices, refusing with the family's own
/// not-mounted code when there is nothing to unmount.
fn umount(mounted: &mut bool) -> i32 {
    if std::mem::replace(mounted, false) {
        0
    } else {
        SCE_APPUTIL_ERROR_NOT_MOUNTED
    }
}

/// int sceAppUtilMusicMount(void)
///
/// Mount the music library, beside the photo mount and with the same lifecycle:
/// the library here is the host file store, empty of music until a title or the
/// front end puts some there, and the flag is what the title can observe.
#[hostcall]
pub(in crate::vita) fn apputil_music_mount(st: &mut VitaState) -> i32 {
    mount(&mut st.music_mounted)
}

/// int sceAppUtilMusicUmount(void)
#[hostcall]
pub(in crate::vita) fn apputil_music_umount(st: &mut VitaState) -> i32 {
    umount(&mut st.music_mounted)
}

/// int sceAppUtilCacheMount(void)
///
/// Mount the title's cache, beside the photo mount and with the same lifecycle:
/// what a title writes there lands in the host file store for the run, and the
/// flag is what the title can observe.
#[hostcall]
pub(in crate::vita) fn apputil_cache_mount(st: &mut VitaState) -> i32 {
    mount(&mut st.cache_mounted)
}

/// int sceAppUtilCacheUmount(void)
#[hostcall]
pub(in crate::vita) fn apputil_cache_umount(st: &mut VitaState) -> i32 {
    umount(&mut st.cache_mounted)
}

const CAPTURE_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);
const CAPTURE_POLL_ATTEMPTS: usize = 500;

enum CaptureStart {
    Done(i32),
    Parked,
}

fn await_capture_outcome(st: &mut VitaState, token: u64) -> bool {
    await_capture_outcome_attempts(st, token, CAPTURE_POLL_ATTEMPTS)
}

fn await_capture_outcome_attempts(st: &mut VitaState, token: u64, attempts: usize) -> bool {
    for attempt in 0..attempts {
        match st.world.capture_outcome(token) {
            Some(success) => return success,
            None if attempt + 1 < attempts => std::thread::sleep(CAPTURE_POLL_INTERVAL),
            None => {}
        }
    }
    for _ in 0..attempts {
        match st.world.cancel_capture(token) {
            CaptureCancel::Outcome(success) => return success,
            CaptureCancel::InProgress => {
                std::thread::sleep(CAPTURE_POLL_INTERVAL);
                if let Some(success) = st.world.capture_outcome(token) {
                    return success;
                }
            }
        }
    }
    st.world.abandon_capture(token)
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
) -> CaptureStart {
    if !is_exportable_image(&bytes) {
        return CaptureStart::Done(SCE_APPUTIL_ERROR_PARAMETER);
    }
    let ext = if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "jpg"
    } else {
        "png"
    };
    let index = st.next_photo_export_index();
    let name = format!("export{index:04}.{ext}");
    let path = format!("photo0:/{name}");
    if !out_path.is_null() && (out_path_size as usize) < path.len() + 1 {
        return CaptureStart::Done(SCE_APPUTIL_ERROR_PARAMETER);
    }
    let Some(token) = st.world.submit_photo_tracked(&name, &bytes) else {
        return CaptureStart::Done(SCE_APPUTIL_ERROR_NO_PERMISSION);
    };
    if st.is_preemptive() {
        match st.world.capture_outcome(token) {
            Some(true) => {}
            Some(false) => return CaptureStart::Done(SCE_APPUTIL_ERROR_NO_PERMISSION),
            None => {
                let pad = if out_path.is_null() {
                    [0; 3]
                } else {
                    let tail = ctx.read_bytes(out_path.addr() + path.len() as u32 + 1, 3);
                    let mut pad = [0; 3];
                    pad[..tail.len()].copy_from_slice(&tail);
                    pad
                };
                st.capture_park(
                    token,
                    crate::host_calls::CaptureWaitKind::Photo {
                        path,
                        bytes,
                        out_path: out_path.addr(),
                        pad,
                    },
                    0,
                    SCE_APPUTIL_ERROR_NO_PERMISSION,
                );
                return CaptureStart::Parked;
            }
        }
    } else if !await_capture_outcome(st, token) {
        return CaptureStart::Done(SCE_APPUTIL_ERROR_NO_PERMISSION);
    }
    // The captured image is a guest-authored file: its age is now.
    let now = st.guest_wall_us() as i64;
    st.add_file_with_mtime(&path, bytes, Some(now));
    if !out_path.is_null() {
        let mut buf = path.into_bytes();
        buf.push(0);
        ctx.write_bytes(out_path.addr(), &buf);
    }
    CaptureStart::Done(0)
}

fn capture_outcome(ctx: &mut GuestCtx, start: CaptureStart, failure: i32) -> SvcOutcome {
    match start {
        CaptureStart::Done(code) => {
            ctx.ret(code as u32);
            SvcOutcome::Continue
        }
        CaptureStart::Parked => {
            ctx.ret(failure as u32);
            SvcOutcome::Block
        }
    }
}

/// int scePhotoExportFromData(const void *photodata, SceSize photodataSize,
///     const ScePhotoExportParam *param, void *workMemory, void *cancelCb,
///     void *userdata, char *outPath, SceSize outPathSize)
///
/// Export an image into the console's photo library. There is no photo library, but
/// there IS a filesystem, so the bytes are written to a `photo0:` path and that path is
/// handed back: the title's own "saved to your photos" flow works, and what it exported
/// is inspectable afterwards rather than discarded.
pub(in crate::vita) fn photo_export_from_data(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    let (photodata, photodata_size) = (ctx.arg(0), ctx.arg(1));
    let start = if photodata == 0 || photodata_size == 0 {
        CaptureStart::Done(SCE_APPUTIL_ERROR_PARAMETER)
    } else {
        let bytes = ctx.read_bytes(photodata, photodata_size as usize);
        photo_export_store(ctx, st, bytes, Ptr(ctx.arg(6)), ctx.arg(7))
    };
    capture_outcome(ctx, start, SCE_APPUTIL_ERROR_NO_PERMISSION)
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
pub(in crate::vita) fn photo_export_from_file(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
) -> SvcOutcome {
    let path = ctx.arg(0);
    let start = if path == 0 {
        CaptureStart::Done(SCE_APPUTIL_ERROR_PARAMETER)
    } else {
        let name = ctx.read_cstr(path, 256);
        match st.read_guest_file(&name) {
            Some(bytes) => photo_export_store(ctx, st, bytes, Ptr(ctx.arg(5)), ctx.arg(6)),
            None => CaptureStart::Done(SCE_APPUTIL_ERROR_PARAMETER),
        }
    };
    capture_outcome(ctx, start, SCE_APPUTIL_ERROR_NO_PERMISSION)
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
/// THE RETURN CONVENTION IS UNVERIFIED. No published header declares these
/// two (vitasdk's `photoexport.h` has only the `From*` pair), and no reference
/// implements them - both are bare stubs elsewhere. The "Is" in the name is the
/// only evidence, and it points at a boolean predicate (1 = available, 0 = not),
/// so that is what they return: 1 when the source exists and starts with a JPEG
/// or PNG magic, 0 otherwise. If the real convention were an error code, the
/// values would read backwards - but either way the game keeps running, and the
/// availability test itself is real either way.
#[hostcall]
pub(in crate::vita) fn photo_export_is_available_from_data(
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
pub(in crate::vita) fn photo_export_is_available_from_file(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    path: Ptr,
) -> i32 {
    if path.is_null() {
        0
    } else {
        let name = ctx.read_cstr(path.addr(), 256);
        match st.read_guest_file(&name) {
            Some(bytes) => i32::from(is_exportable_image(&bytes)),
            None => 0,
        }
    }
}

// SceCoredump: the crash-handler registration a title makes at boot
//
// The signatures and error codes are `psp2/coredump.h` /
// `psp2/coredump_nounlink.h` (vitasdk). The registration itself is real state:
// the handler, its stack size and its argument are kept on [`VitaState`], so a
// second register reports "already registered" and an unregister with nothing
// registered reports "none registered", exactly as the header documents. The
// handler is never INVOKED here - no coredump is ever taken, so no capture is
// ever active and `sceCoredumpWriteUserData` always reports that (see below),
// rather than pretending bytes were appended to a dump that does not exist.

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
pub(in crate::vita) fn apputil_store_browse(_st: &mut VitaState, _param: u32) -> i32 {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(
            target: "vitars::status",
            "sceAppUtilStoreBrowse: there is no shell to switch to and no PS Store off-console, \
             so the request is refused (SCE_APPUTIL_ERROR_NO_PERMISSION) rather than reported as \
             a store visit that happened"
        );
    }
    SCE_APPUTIL_ERROR_NO_PERMISSION
}

/// int sceAppUtilLaunchWebBrowser(SceAppUtilWebBrowserParam *param)
///
/// The same shell switch as [`apputil_store_browse`], to the browser app:
/// no shell or browser exists here, so refuse with NO_PERMISSION rather
/// than report a visit that never happened. Said once at `info`.
#[hostcall]
pub(in crate::vita) fn apputil_launch_web_browser(_st: &mut VitaState, _param: u32) -> i32 {
    static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !REPORTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(
            target: "vitars::status",
            "sceAppUtilLaunchWebBrowser: there is no shell to switch to and no browser \
             off-console, so the request is refused (SCE_APPUTIL_ERROR_NO_PERMISSION) rather \
             than reported as a browser visit that happened"
        );
    }
    SCE_APPUTIL_ERROR_NO_PERMISSION
}

#[cfg(test)]
mod savedata_slot_tests {
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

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

    #[test]
    fn slot_search_respects_work_buffer_capacity() {
        let mut bytes = vec![0xA5u8; 0x1000];
        let mut st = VitaState::new(
            0,
            4096,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let work = 0x100u32;
        let cond = 0x200u32;
        let result = 0x300u32;
        let list = 0x400u32;
        for (addr, value) in [
            (work, list),
            (work + 4, 40),
            (cond, SLOT_SEARCH_TYPE_EMPTY_SLOT),
            (cond + 4, 10),
            (cond + 8, 10),
        ] {
            bytes[addr as usize..addr as usize + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            call(
                &mut bytes,
                &mut st,
                &[work, cond, result, 0],
                apputil_savedata_slot_search
            ),
            0
        );
        let word = |bytes: &[u8], addr: u32| {
            u32::from_le_bytes(bytes[addr as usize..addr as usize + 4].try_into().unwrap())
        };
        assert_eq!(word(&bytes, result), 2);
        assert_eq!(word(&bytes, list), 10);
        assert_eq!(word(&bytes, list + 16), 11);
        assert!(bytes[(list + 32) as usize..(list + 64) as usize]
            .iter()
            .all(|&b| b == 0xA5));
    }
}

const SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT: i32 = 0x8010_2F01u32 as i32;
const SCE_SCREENSHOT_ERROR_FILE_NOT_FOUND: i32 = 0x8010_2F03u32 as i32;
const SCE_SCREENSHOT_ERROR_NOT_SUPPORTED_FORMAT: i32 = 0x8010_2F04u32 as i32;
const SCE_SCREENSHOT_ERROR_INTERNAL: i32 = 0x8010_2F06u32 as i32;

/// int sceScreenShotEnable(void) / sceScreenShotDisable(void)
#[hostcall]
pub(in crate::vita) fn screenshot_enable(st: &mut VitaState) -> i32 {
    st.screenshot_enabled = true;
    0
}

#[hostcall]
pub(in crate::vita) fn screenshot_disable(st: &mut VitaState) -> i32 {
    st.screenshot_enabled = false;
    0
}

/// int sceScreenShotSetParam(const SceScreenShotParam *param)
#[hostcall]
pub(in crate::vita) fn screenshot_set_param(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    param: Ptr,
) -> i32 {
    screenshot_set_param_inner(ctx, st, param)
}
fn read_wchar32(ctx: &GuestCtx, addr: u32, max_len: usize) -> Option<Option<String>> {
    if addr == 0 {
        return Some(None);
    }
    let mut text = String::new();
    for i in 0..=max_len {
        let unit = ctx.read_u32(addr.wrapping_add((i * 4) as u32));
        if unit == 0 {
            return Some(Some(text));
        }
        if i == max_len {
            return None;
        }
        text.push(char::from_u32(unit)?);
    }
    None
}
fn screenshot_set_param_inner(ctx: &GuestCtx, st: &mut VitaState, param: Ptr) -> i32 {
    if param.is_null() || ctx.read_u32(param.addr().wrapping_add(12)) != 0 {
        return SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT;
    }
    let parsed = (|| {
        Some((
            read_wchar32(ctx, ctx.read_u32(param.addr()), 64)?,
            read_wchar32(ctx, ctx.read_u32(param.addr().wrapping_add(4)), 64)?,
            read_wchar32(ctx, ctx.read_u32(param.addr().wrapping_add(8)), 128)?,
        ))
    })();
    match parsed {
        Some(value) => {
            st.screenshot_param = Some(value);
            0
        }
        None => SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT,
    }
}

/// int sceScreenShotSetOverlayImage(const char *filepath, int x, int y)
#[hostcall]
pub(in crate::vita) fn screenshot_set_overlay(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    path: Ptr,
    x: i32,
    y: i32,
) -> i32 {
    screenshot_set_overlay_inner(ctx, st, path, x, y)
}
fn screenshot_set_overlay_inner(
    ctx: &GuestCtx,
    st: &mut VitaState,
    path: Ptr,
    x: i32,
    y: i32,
) -> i32 {
    if path.is_null() {
        return SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT;
    }
    let name = ctx.read_cstr(path.addr(), 1024);
    if name.is_empty() || name.len() >= 1024 {
        return SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT;
    }
    match st.read_guest_file(&name) {
        Some(bytes) if is_exportable_image(&bytes) => {
            st.screenshot_overlay = Some((name, bytes, x, y));
            0
        }
        Some(_) => SCE_SCREENSHOT_ERROR_NOT_SUPPORTED_FORMAT,
        None => SCE_SCREENSHOT_ERROR_FILE_NOT_FOUND,
    }
}

/// int sceScreenShotEnableNotification(void): accepted; the host
/// capture path reports through the gallery, not a guest event.
#[hostcall]
pub(in crate::vita) fn screenshot_enable_notification(st: &mut VitaState) -> i32 {
    st.screenshot_notification = true;
    0
}

/// int sceScreenShotCapture(void): queue a capture of the presented
/// picture into the host photo gallery.
pub(in crate::vita) fn screenshot_capture(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let start = screenshot_capture_inner(st);
    capture_outcome(ctx, start, SCE_SCREENSHOT_ERROR_INTERNAL)
}
fn screenshot_capture_inner(st: &mut VitaState) -> CaptureStart {
    if !st.screenshot_enabled {
        return CaptureStart::Done(SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT);
    }
    let (photo_title, game_title, comment) =
        st.screenshot_param.clone().unwrap_or((None, None, None));
    let config = ScreenshotConfig {
        photo_title,
        game_title,
        comment,
        overlay: st
            .screenshot_overlay
            .as_ref()
            .map(|(_, bytes, x, y)| (bytes.clone(), *x, *y)),
        notification: st.screenshot_notification,
    };
    let Some(token) = st.world.request_screenshot_tracked(&config) else {
        return CaptureStart::Done(SCE_SCREENSHOT_ERROR_INTERNAL);
    };
    if st.is_preemptive() {
        match st.world.capture_outcome(token) {
            Some(true) => CaptureStart::Done(0),
            Some(false) => CaptureStart::Done(SCE_SCREENSHOT_ERROR_INTERNAL),
            None => {
                st.capture_park(
                    token,
                    crate::host_calls::CaptureWaitKind::Screenshot,
                    0,
                    SCE_SCREENSHOT_ERROR_INTERNAL,
                );
                CaptureStart::Parked
            }
        }
    } else if await_capture_outcome(st, token) {
        CaptureStart::Done(0)
    } else {
        CaptureStart::Done(SCE_SCREENSHOT_ERROR_INTERNAL)
    }
}

#[cfg(test)]
mod screenshot_photo_tests {
    use super::*;
    use crate::world::World;
    use crate::{CtrlFrame, SliceMemory, VFP_ARG_COUNT};
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use crate::REG_COUNT;

    #[derive(Default)]
    struct GalleryShared {
        config: Option<ScreenshotConfig>,
        token: Option<u64>,
        polled_token: Option<u64>,
        polls: usize,
        cancels: usize,
        abandons: usize,
    }

    struct GalleryWorld {
        accept: bool,
        outcomes: VecDeque<Option<bool>>,
        cancels: VecDeque<CaptureCancel>,
        shared: Arc<Mutex<GalleryShared>>,
    }
    impl World for GalleryWorld {
        fn monotonic_us(&mut self) -> u64 {
            0
        }
        fn wall_us(&mut self) -> u64 {
            0
        }
        fn poll_ctrl(&mut self, _port: u32) -> CtrlFrame {
            CtrlFrame::default()
        }
        fn fill_random(&mut self, buf: &mut [u8]) {
            buf.fill(0);
        }
        fn submit_photo_tracked(&mut self, _name: &str, _bytes: &[u8]) -> Option<u64> {
            self.shared.lock().unwrap().token = self.accept.then_some(7);
            self.accept.then_some(7)
        }
        fn request_screenshot_tracked(&mut self, config: &ScreenshotConfig) -> Option<u64> {
            let mut shared = self.shared.lock().unwrap();
            shared.config = Some(config.clone());
            shared.token = self.accept.then_some(7);
            self.accept.then_some(7)
        }
        fn capture_outcome(&mut self, token: u64) -> Option<bool> {
            let mut shared = self.shared.lock().unwrap();
            shared.polled_token = Some(token);
            shared.polls += 1;
            drop(shared);
            self.outcomes.pop_front().unwrap_or(None)
        }
        fn cancel_capture(&mut self, _token: u64) -> CaptureCancel {
            self.shared.lock().unwrap().cancels += 1;
            self.cancels
                .pop_front()
                .unwrap_or(CaptureCancel::Outcome(false))
        }
        fn abandon_capture(&mut self, _token: u64) -> bool {
            self.shared.lock().unwrap().abandons += 1;
            false
        }
    }

    fn state(accept: bool) -> VitaState {
        state_with(accept, vec![None, Some(true)]).0
    }
    fn state_with(
        accept: bool,
        outcomes: Vec<Option<bool>>,
    ) -> (VitaState, Arc<Mutex<GalleryShared>>) {
        state_with_cancels(accept, outcomes, Vec::new())
    }
    fn state_with_cancels(
        accept: bool,
        outcomes: Vec<Option<bool>>,
        cancels: Vec<CaptureCancel>,
    ) -> (VitaState, Arc<Mutex<GalleryShared>>) {
        let shared = Arc::new(Mutex::new(GalleryShared::default()));
        let st = VitaState::new(
            0,
            4096,
            Box::new(GalleryWorld {
                accept,
                outcomes: outcomes.into(),
                cancels: cancels.into(),
                shared: Arc::clone(&shared),
            }),
        );
        (st, shared)
    }
    fn with_ctx<R>(bytes: &mut [u8], f: impl FnOnce(&mut GuestCtx) -> R) -> R {
        let mut regs = [0u32; REG_COUNT];
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut mem = SliceMemory(bytes);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
        f(&mut ctx)
    }

    fn done_code(start: CaptureStart) -> i32 {
        match start {
            CaptureStart::Done(code) => code,
            CaptureStart::Parked => panic!("parked"),
        }
    }

    #[test]
    fn photo_export_failure_stores_nothing() {
        let mut bytes = vec![0u8; 0x1000];
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0];
        let mut st = state(false);
        let result = with_ctx(&mut bytes, |ctx| {
            done_code(photo_export_store(ctx, &mut st, jpeg.to_vec(), Ptr(0x800), 64))
        });
        assert_eq!(result, SCE_APPUTIL_ERROR_NO_PERMISSION);
        assert!(st.read_file("photo0:/export0000.jpg").is_none());
        assert_eq!(&bytes[0x800..0x804], &[0, 0, 0, 0]);

        let mut st = state(true);
        let result = with_ctx(&mut bytes, |ctx| {
            done_code(photo_export_store(ctx, &mut st, jpeg.to_vec(), Ptr(0x800), 64))
        });
        assert_eq!(result, 0);
        assert_eq!(
            st.read_file("photo0:/export0000.jpg").as_deref(),
            Some(&jpeg[..])
        );
        assert_eq!(&bytes[0x800..0x800 + 23], b"photo0:/export0000.jpg\0");
    }

    #[test]
    fn photo_export_rejects_non_image_and_short_out_path() {
        let mut bytes = vec![0u8; 0x1000];
        let mut st = state(true);
        let result = with_ctx(&mut bytes, |ctx| {
            done_code(photo_export_store(ctx, &mut st, b"nope".to_vec(), Ptr(0), 0))
        });
        assert_eq!(result, SCE_APPUTIL_ERROR_PARAMETER);
        let png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        let result = with_ctx(&mut bytes, |ctx| {
            done_code(photo_export_store(ctx, &mut st, png.to_vec(), Ptr(0x800), 8))
        });
        assert_eq!(result, SCE_APPUTIL_ERROR_PARAMETER);
        assert!(st.read_file("photo0:/export0001.png").is_none());
    }

    #[test]
    fn screenshot_param_and_overlay_are_validated_and_stored() {
        let mut bytes = vec![0u8; 0x1000];
        for (i, unit) in [b'H' as u32, b'i' as u32, 0].iter().enumerate() {
            bytes[0x200 + i * 4..0x204 + i * 4].copy_from_slice(&unit.to_le_bytes());
        }
        bytes[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
        let mut st = state(true);
        let result = with_ctx(&mut bytes, |ctx| {
            screenshot_set_param_inner(ctx, &mut st, Ptr(0x100))
        });
        assert_eq!(result, 0);
        assert_eq!(
            st.screenshot_param,
            Some((Some("Hi".to_string()), None, None))
        );
        bytes[0x10C..0x110].copy_from_slice(&1u32.to_le_bytes());
        let result = with_ctx(&mut bytes, |ctx| {
            screenshot_set_param_inner(ctx, &mut st, Ptr(0x100))
        });
        assert_eq!(result, SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT);
        assert_eq!(
            st.screenshot_param,
            Some((Some("Hi".to_string()), None, None))
        );

        st.add_file(
            "app0:/overlay.png",
            vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A],
        );
        bytes[0x300..0x300 + 18].copy_from_slice(b"app0:/overlay.png\0");
        let result = with_ctx(&mut bytes, |ctx| {
            screenshot_set_overlay_inner(ctx, &mut st, Ptr(0x300), -2, 3)
        });
        assert_eq!(result, 0);
        assert_eq!(
            st.screenshot_overlay
                .as_ref()
                .map(|o| (o.0.as_str(), o.2, o.3)),
            Some(("app0:/overlay.png", -2, 3))
        );
        bytes[0x300..0x300 + 18].copy_from_slice(b"app0:/missing.png\0");
        let result = with_ctx(&mut bytes, |ctx| {
            screenshot_set_overlay_inner(ctx, &mut st, Ptr(0x300), 0, 0)
        });
        assert_eq!(result, SCE_SCREENSHOT_ERROR_FILE_NOT_FOUND);
    }

    #[test]
    fn screenshot_capture_reports_queue_failure_and_disabled() {
        let mut st = state(false);
        assert_eq!(
            done_code(screenshot_capture_inner(&mut st)),
            SCE_SCREENSHOT_ERROR_INTERNAL
        );
        let mut st = state(true);
        assert_eq!(
            done_code(screenshot_capture_inner(&mut st)),
            0
        );
        st.screenshot_enabled = false;
        assert_eq!(
            done_code(screenshot_capture_inner(&mut st)),
            SCE_SCREENSHOT_ERROR_INVALID_ARGUMENT
        );
    }

    #[test]
    fn photo_export_outcome_failure_stores_nothing() {
        let mut bytes = vec![0u8; 0x1000];
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0];
        let (mut st, shared) = state_with(true, vec![None, Some(false)]);
        let result = with_ctx(&mut bytes, |ctx| {
            done_code(photo_export_store(ctx, &mut st, jpeg.to_vec(), Ptr(0x800), 64))
        });
        assert_eq!(result, SCE_APPUTIL_ERROR_NO_PERMISSION);
        assert!(st.read_file("photo0:/export0000.jpg").is_none());
        assert_eq!(&bytes[0x800..0x804], &[0, 0, 0, 0]);
        let shared = shared.lock().unwrap();
        assert_eq!(shared.token, Some(7));
        assert_eq!(shared.polled_token, Some(7));
        assert_eq!(shared.polls, 2);
    }

    #[test]
    fn screenshot_capture_passes_stored_snapshot_and_waits_for_outcome() {
        let overlay = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        let (mut st, shared) = state_with(true, vec![None, Some(true)]);
        st.screenshot_param = Some((
            Some("Photo".to_string()),
            Some("Game".to_string()),
            Some("Comment".to_string()),
        ));
        st.screenshot_overlay = Some(("app0:/overlay.png".to_string(), overlay.clone(), -2, 3));
        st.screenshot_notification = true;
        assert_eq!(
            done_code(screenshot_capture_inner(&mut st)),
            0
        );
        let shared = shared.lock().unwrap();
        assert_eq!(
            shared.config,
            Some(ScreenshotConfig {
                photo_title: Some("Photo".to_string()),
                game_title: Some("Game".to_string()),
                comment: Some("Comment".to_string()),
                overlay: Some((overlay, -2, 3)),
                notification: true,
            })
        );
        assert_eq!(shared.token, Some(7));
        assert_eq!(shared.polled_token, Some(7));
        assert_eq!(shared.polls, 2);
    }

    #[test]
    fn screenshot_capture_outcome_failure_is_internal() {
        let (mut st, _shared) = state_with(true, vec![Some(false)]);
        assert_eq!(
            done_code(screenshot_capture_inner(&mut st)),
            SCE_SCREENSHOT_ERROR_INTERNAL
        );
    }

    #[test]
    fn capture_outcome_timeout_is_bounded_by_attempts() {
        let (mut st, shared) = state_with(true, vec![]);
        assert!(!await_capture_outcome_attempts(&mut st, 7, 3));
        let shared = shared.lock().unwrap();
        assert_eq!(shared.polls, 3);
        assert_eq!(shared.cancels, 1);
    }

    #[test]
    fn capture_claimed_work_that_never_acks_is_abandoned() {
        let (mut st, shared) = state_with_cancels(
            true,
            vec![],
            vec![CaptureCancel::InProgress, CaptureCancel::InProgress],
        );
        assert!(!await_capture_outcome_attempts(&mut st, 7, 2));
        let shared = shared.lock().unwrap();
        assert_eq!(shared.cancels, 2);
        assert_eq!(shared.abandons, 1);
    }

    #[test]
    fn capture_outcome_timeout_waits_for_claimed_work() {
        let (mut st, shared) = state_with_cancels(
            true,
            vec![None, None, Some(true)],
            vec![CaptureCancel::InProgress],
        );
        assert!(await_capture_outcome_attempts(&mut st, 7, 2));
        assert_eq!(shared.lock().unwrap().cancels, 1);
    }

    #[test]
    fn preemptive_photo_export_parks_until_outcome() {
        let mut bytes = vec![0u8; 0x1000];
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0];
        let (mut st, shared) = state_with(true, vec![None, Some(true)]);
        st.set_preemptive(true);
        let start = with_ctx(&mut bytes, |ctx| {
            photo_export_store(ctx, &mut st, jpeg.to_vec(), Ptr(0x800), 64)
        });
        assert!(matches!(start, CaptureStart::Parked));
        assert!(st.has_capture_waiters());
        assert!(st.read_file("photo0:/export0000.jpg").is_none());
        std::thread::sleep(std::time::Duration::from_millis(15));
        st.pump_capture_waiters();
        assert!(!st.has_capture_waiters());
        assert_eq!(
            st.read_file("photo0:/export0000.jpg").as_deref(),
            Some(&jpeg[..])
        );
        assert_eq!(shared.lock().unwrap().polls, 2);
    }

    #[test]
    fn a_parked_photo_export_is_stamped_like_an_immediate_one() {
        let mut bytes = vec![0u8; 0x1000];
        let jpeg = [0xFF, 0xD8, 0xFF, 0xE0];
        let (mut st, _shared) = state_with(true, vec![None, Some(true)]);
        // Unix microseconds: 2010-01-01T00:00:00Z, older than the 2017-era
        // guest wall clock, so a stamped parked photo is NEWER than it.
        const MTIME_2010: i64 = 1_262_304_000_000_000;
        st.add_file_with_mtime(
            "app0:data/export0000.jpg",
            b"old".to_vec(),
            Some(MTIME_2010),
        );
        st.fios_overlay_add(crate::host_calls::FiosOverlay {
            id: 0,
            kind: crate::host_calls::SCE_FIOS_OVERLAY_TYPE_NEWER,
            order: 0,
            pid: 0,
            dst: "app0:data".into(),
            src: "photo0:".into(),
        })
        .unwrap();
        // No parked photo yet: the older dst copy is the only one, so it wins.
        assert_eq!(
            st.fios_resolve("app0:data/export0000.jpg", 0, 255),
            "app0:data/export0000.jpg"
        );
        st.set_preemptive(true);
        let start = with_ctx(&mut bytes, |ctx| {
            photo_export_store(ctx, &mut st, jpeg.to_vec(), Ptr(0x800), 64)
        });
        assert!(matches!(start, CaptureStart::Parked));
        assert!(st.has_capture_waiters());
        let stamped_at = st.guest_wall_us() as i64;
        std::thread::sleep(std::time::Duration::from_millis(15));
        st.pump_capture_waiters();
        assert!(!st.has_capture_waiters());
        assert_eq!(
            st.read_file("photo0:/export0000.jpg").as_deref(),
            Some(&jpeg[..])
        );
        // The parked completion stamps with the guest wall clock, exactly as
        // the immediate completion does: getstat and NEWER see a real age.
        assert_eq!(st.io_mtime_us("photo0:/export0000.jpg"), Some(stamped_at));
        assert!(stamped_at > MTIME_2010);
        assert_eq!(
            st.fios_resolve("app0:data/export0000.jpg", 0, 255),
            "photo0:/export0000.jpg"
        );
    }
}

#[cfg(test)]
mod apputil_mount_tests {
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    #[test]
    fn apputil_music_and_cache_mounts_dispatch_with_lifecycle() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(outcome, SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        // SCE_APPUTIL_ERROR_NOT_MOUNTED, the family's published answer for an
        // unmount with nothing mounted (psp2/apputil.h).
        let not_mounted = 0x8010_0604u32 as i32;
        // Music: mounting twice is a no-op, the unmount succeeds, and a
        // second unmount is refused.
        assert_eq!(run(&mut st, &mut b, 0xB5ED_CBFF), 0);
        assert_eq!(run(&mut st, &mut b, 0xB5ED_CBFF), 0);
        assert_eq!(run(&mut st, &mut b, 0xA7FE_1BF7), 0);
        assert_eq!(run(&mut st, &mut b, 0xA7FE_1BF7), not_mounted);
        // Cache is its own mount: the music cycle above leaves it unmounted.
        assert_eq!(run(&mut st, &mut b, 0x72D2_6BF4), not_mounted);
        assert_eq!(run(&mut st, &mut b, 0x0AA5_6143), 0);
        assert_eq!(run(&mut st, &mut b, 0x0AA5_6143), 0);
        assert_eq!(run(&mut st, &mut b, 0x72D2_6BF4), 0);
        assert_eq!(run(&mut st, &mut b, 0x72D2_6BF4), not_mounted);
        // The photo mount beside them keeps its own lifecycle too.
        assert_eq!(run(&mut st, &mut b, 0xEE85_804D), 0);
        assert_eq!(run(&mut st, &mut b, 0x9651_B941), 0);
        assert_eq!(run(&mut st, &mut b, 0x9651_B941), not_mounted);
    }
}

#[cfg(test)]
mod shutter_sound_type_tests {
    use crate::host_calls::{GuestCtx, VitaState};
    use crate::world::DeterministicWorld;
    use crate::{SliceMemory, SvcOutcome, VFP_ARG_COUNT};
    use crate::REG_COUNT;

    /// `sceShutterSoundPlay`, dispatched by its raw NID: a type outside
    /// `SceShutterSoundType` (0, 1 and 2) is
    /// `SCE_SHUTTER_SOUND_ERROR_INVALID_ARGUMENT`, while the named types
    /// succeed as before.
    #[test]
    fn play_refuses_a_type_outside_the_enum() {
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], kind: i32| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = kind as u32;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, 0x7FFB_6D79, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        let invalid = 0x8010_5201u32 as i32;
        assert_eq!(run(&mut st, &mut b, 3), invalid, "type 3");
        assert_eq!(run(&mut st, &mut b, -1), invalid, "type -1");
        assert_eq!(run(&mut st, &mut b, 0), 0, "save image");
        assert_eq!(run(&mut st, &mut b, 1), 0, "save video start");
        assert_eq!(run(&mut st, &mut b, 2), 0, "save video end");
    }

    /// `sceBgAppUtilStartBgApp`, dispatched by its raw NID: the
    /// published mode 1 succeeds, and any other mode is
    /// `SCE_BGAPP_UTIL_ERROR_INVALID_ARG`.
    #[test]
    fn start_bg_app_refuses_a_mode_other_than_one() {
        const START_BG_APP: u32 = 0x7C35_25B5;
        let invalid = 0x8010_6502u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        let run = |st: &mut VitaState, b: &mut [u8], mode: i32| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = mode as u32;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, START_BG_APP, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, 1), 0, "published mode");
        for mode in [0, 2, -1, i32::MAX] {
            assert_eq!(run(&mut st, &mut b, mode), invalid, "mode {mode}");
        }
    }

    /// `sceAppUtilLaunchWebBrowser`, dispatched by its raw NID: there is
    /// no shell or browser to switch to, so the launch is refused with
    /// `SCE_APPUTIL_ERROR_NO_PERMISSION` and the parameter block is left
    /// untouched, as with `sceAppUtilStoreBrowse`.
    #[test]
    fn launch_web_browser_is_refused_without_a_shell() {
        const LAUNCH_WEB_BROWSER: u32 = 0xF19D_0423;
        let no_permission = 0x8010_0605u32 as i32;
        let mut st = VitaState::new(0, 0x4000, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x400];
        // SceAppUtilWebBrowserParam: str, strlen, launchMode, reserved.
        b[0x100..0x104].copy_from_slice(&0x200u32.to_le_bytes());
        b[0x104..0x108].copy_from_slice(&19u32.to_le_bytes());
        b[0x200..0x214].copy_from_slice(b"https://example.com\0");
        let before = b.clone();
        let run = |st: &mut VitaState, b: &mut [u8], param: u32| -> i32 {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = param;
            regs[13] = 0x3F0;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = super::super::super::dispatch(0, LAUNCH_WEB_BROWSER, &mut ctx, st);
            assert!(matches!(outcome, SvcOutcome::Continue));
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, 0x100), no_permission);
        assert_eq!(b, before, "parameter block untouched");
        assert_eq!(run(&mut st, &mut b, 0), no_permission, "null param");
    }
}
