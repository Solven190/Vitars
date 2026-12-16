//! SceFios2Kernel: the kernel-side path OVERLAY layer under FIOS2.
//!
//! FIOS2 is Sony's asynchronous file IO library, and titles ship its user-mode half
//! (`sce_module/libfios2.suprx`) inside their own package. That module runs as guest
//! code here like any other, and where it needs the kernel it calls into this
//! surface - so these are not "library" calls we could route elsewhere, they are the
//! floor the shipped library stands on.
//!
//! What the layer does is remap paths. A title registers overlays, each saying "`src`
//! stands in for `dst`", with a policy (opaque / translucent / newer / writable) and
//! an `order` that decides which applies first. Everything else here - resolve,
//! get-info, get-list, the directory-handle family - is built on that registry, which
//! lives in [`VitaState`] because it is state the guest can observe.
//!
//! Two struct layouts this file needs are NOT published in vita-headers or on the
//! wiki: `SceFiosNativeStat` and `SceFiosNativeDirEntry` (vitasdk declares both as
//! "missing structs"). They are implemented here as the platform's own `SceIoStat`
//! and `SceIoDirent`, which is what "native" denotes throughout FIOS2 - the layer
//! below FIOS2 is SceIo, and these calls are documented as passing its results
//! straight through. If that reading is wrong the failure is loud rather than subtle
//! (the caller reads a size or a name out of the wrong offset), which is why it is
//! worth taking rather than refusing the calls.

use crate::host_calls::{FiosOverlay, FiosOverlayModifyError, FiosResolveIntent, GuestCtx};
use crate::hostcall;

use super::iofilemgr::read_cstr;

/// `SCE_FIOS2_OVERLAY_PATH_SIZE` - the fixed path buffer inside `SceFiosOverlay`.
const OVERLAY_PATH_SIZE: u32 = 292;

/// Byte size of a guest `SceFiosOverlay` (vitasdk asserts 0x258), and the offsets
/// within it: type(u8), order(u8), dst_len(u16), src_len(u16), unk2(u16), pid(s32),
/// id(s32), dst[292], src[292].
const OVERLAY_SIZE: u32 = 0x258;
const OVERLAY_PID: u32 = 8;
const OVERLAY_ID: u32 = 12;
const OVERLAY_DST: u32 = 16;
const OVERLAY_SRC: u32 = OVERLAY_DST + OVERLAY_PATH_SIZE;

/// The whole overlay order range, for a resolve that does not name one.
const ORDER_MIN: u8 = 0;
const ORDER_MAX: u8 = u8::MAX;

/// `SCE_ERROR_ERRNO_EINVAL` / `ENOENT` / `EBADF`, the errnos this surface returns.
const EINVAL: i32 = 0x8001_0016u32 as i32;
const ENOENT: i32 = 0x8001_0002u32 as i32;
const EBADF: i32 = 0x8001_0009u32 as i32;
/// `SCE_ERROR_ERRNO_ENAMETOOLONG` (errno 36).
const ENAMETOOLONG: i32 = 0x8001_0024u32 as i32;

/// Read a guest `SceFiosOverlay` into the decoded record the registry holds.
///
/// The two path fields are fixed 292-byte buffers with an explicit length beside
/// them; the length is trusted when it is in range and the NUL used otherwise, which
/// covers a caller that fills the buffer but leaves the length at zero.
fn read_overlay(ctx: &GuestCtx, addr: u32) -> FiosOverlay {
    let path_at = |off: u32, len: u16| -> String {
        let bytes = ctx.read_bytes(addr + off, OVERLAY_PATH_SIZE as usize);
        let n = if len > 0 && (len as u32) < OVERLAY_PATH_SIZE {
            len as usize
        } else {
            bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())
        };
        String::from_utf8_lossy(&bytes[..n]).into_owned()
    };
    let header = ctx.read_u32(addr);
    let lens = ctx.read_u32(addr + 4);
    FiosOverlay {
        id: ctx.read_u32(addr + OVERLAY_ID) as i32,
        kind: header as u8,
        order: (header >> 8) as u8,
        pid: ctx.read_u32(addr + OVERLAY_PID) as i32,
        dst: path_at(OVERLAY_DST, (header >> 16) as u16),
        src: path_at(OVERLAY_SRC, lens as u16),
    }
}

/// Write a registry record back out as a guest `SceFiosOverlay`. The whole struct is
/// written (zeroed then filled) so the caller never reads its own stale buffer back
/// as overlay configuration.
fn write_overlay(ctx: &mut GuestCtx, addr: u32, o: &FiosOverlay) {
    let mut buf = vec![0u8; OVERLAY_SIZE as usize];
    let (dst, src) = (o.dst.as_bytes(), o.src.as_bytes());
    let dst_n = dst.len().min(OVERLAY_PATH_SIZE as usize - 1);
    let src_n = src.len().min(OVERLAY_PATH_SIZE as usize - 1);
    buf[0] = o.kind;
    buf[1] = o.order;
    buf[2..4].copy_from_slice(&(dst_n as u16).to_le_bytes());
    buf[4..6].copy_from_slice(&(src_n as u16).to_le_bytes());
    buf[OVERLAY_PID as usize..OVERLAY_PID as usize + 4].copy_from_slice(&o.pid.to_le_bytes());
    buf[OVERLAY_ID as usize..OVERLAY_ID as usize + 4].copy_from_slice(&o.id.to_le_bytes());
    let d = OVERLAY_DST as usize;
    buf[d..d + dst_n].copy_from_slice(&dst[..dst_n]);
    let s = OVERLAY_SRC as usize;
    buf[s..s + src_n].copy_from_slice(&src[..src_n]);
    ctx.write_bytes(addr, &buf);
}

/// int _sceFiosKernelOverlayAdd(const SceFiosKernelOverlay *overlay,
///                              SceFiosKernelOverlayID *out_id)
#[hostcall]
pub(super) fn overlay_add(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    overlay: Ptr,
    out_id: Ptr,
) -> i32 {
    if overlay.is_null() {
        EINVAL
    } else {
        let rec = read_overlay(ctx, overlay.addr());
        tracing::debug!(
            target: "vitars::io",
            kind = rec.kind, order = rec.order, dst = %rec.dst, src = %rec.src,
            "fios2 overlay add"
        );
        let line = format!(
            "fios overlay add kind {} order {} {:?} -> {:?}",
            rec.kind, rec.order, rec.dst, rec.src
        );
        match st.fios_overlay_add(rec) {
            Some(id) => {
                st.journal(|| format!("{line} = id {id}"));
                if !out_id.is_null() {
                    ctx.write_u32(out_id.addr(), id as u32);
                }
                0
            }
            None => EINVAL,
        }
    }
}

/// int _sceFiosKernelOverlayAddForProcess(SceUID target_process,
///     const SceFiosKernelOverlay *overlay, SceFiosKernelOverlayID *out_id)
/// int sceFiosKernelOverlayAddForProcess02(SceUID pid, SceFiosOverlay *overlay,
///     SceFiosOverlayID *outID)
///
/// The cross-process form. One process exists here, so the only target that can be
/// named is this one; naming another is an error rather than a silent add to ours,
/// because an overlay applied to the wrong process is not an overlay at all.
#[hostcall]
pub(super) fn overlay_add_for_process(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    target: i32,
    overlay: Ptr,
    out_id: Ptr,
) -> i32 {
    if !is_own_process(target) || overlay.is_null() {
        EINVAL
    } else {
        let rec = read_overlay(ctx, overlay.addr());
        let line = format!(
            "fios overlay add kind {} order {} {:?} -> {:?}",
            rec.kind, rec.order, rec.dst, rec.src
        );
        match st.fios_overlay_add(rec) {
            Some(id) => {
                st.journal(|| format!("{line} = id {id}"));
                if !out_id.is_null() {
                    ctx.write_u32(out_id.addr(), id as u32);
                }
                0
            }
            None => EINVAL,
        }
    }
}

/// The single process this kernel runs ([`super::threadmgr::PROCESS_ID`]). `0` and `-1` are the
/// usual "the calling process" spellings.
fn is_own_process(pid: i32) -> bool {
    pid == 0 || pid == -1 || pid == super::threadmgr::PROCESS_ID
}

/// int _sceFiosKernelOverlayGetInfo(SceFiosKernelOverlayID id,
///                                  SceFiosKernelOverlay *out_overlay)
#[hostcall]
pub(super) fn overlay_get_info(ctx: &mut GuestCtx, st: &mut VitaState, id: i32, out: Ptr) -> i32 {
    match st.fios_overlay(id) {
        Some(o) if !out.is_null() => {
            let o = o.clone();
            write_overlay(ctx, out.addr(), &o);
            0
        }
        Some(_) => EINVAL,
        None => ENOENT,
    }
}

/// int _sceFiosKernelOverlayGetInfoForProcess(SceUID target_process,
///     SceFiosKernelOverlayID id, SceFiosKernelOverlay *out_overlay)
/// int sceFiosKernelOverlayGetInfoForProcess02(SceUID pid, SceFiosOverlayID id,
///     SceFiosOverlay *out_overlay)
#[hostcall]
pub(super) fn overlay_get_info_for_process(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    target: i32,
    id: i32,
    out: Ptr,
) -> i32 {
    if !is_own_process(target) {
        EINVAL
    } else {
        match st.fios_overlay(id) {
            Some(o) if !out.is_null() => {
                let o = o.clone();
                write_overlay(ctx, out.addr(), &o);
                0
            }
            Some(_) => EINVAL,
            None => ENOENT,
        }
    }
}

/// int _sceFiosKernelOverlayModify(SceFiosKernelOverlayID id,
///                                 const SceFiosKernelOverlay *new_value)
#[hostcall]
pub(super) fn overlay_modify(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: i32,
    new_value: Ptr,
) -> i32 {
    if new_value.is_null() {
        EINVAL
    } else {
        let rec = read_overlay(ctx, new_value.addr());
        match st.fios_overlay_modify(id, rec) {
            Ok(()) => 0,
            Err(FiosOverlayModifyError::NotFound) => ENOENT,
            Err(FiosOverlayModifyError::Invalid) => EINVAL,
        }
    }
}

/// int _sceFiosKernelOverlayModifyForProcess(SceUID target_process,
///     SceFiosKernelOverlayID id, const SceFiosKernelOverlay *new_value)
/// int sceFiosKernelOverlayModifyForProcess02(SceUID pid, SceFiosOverlayID id,
///     const SceFiosOverlay *new_value)
#[hostcall]
pub(super) fn overlay_modify_for_process(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    target: i32,
    id: i32,
    new_value: Ptr,
) -> i32 {
    if !is_own_process(target) || new_value.is_null() {
        EINVAL
    } else {
        match st.fios_overlay_modify(id, read_overlay(ctx, new_value.addr())) {
            Ok(()) => 0,
            Err(FiosOverlayModifyError::NotFound) => ENOENT,
            Err(FiosOverlayModifyError::Invalid) => EINVAL,
        }
    }
}

/// int _sceFiosKernelOverlayRemove(SceFiosKernelOverlayID id)
#[hostcall]
pub(super) fn overlay_remove(st: &mut VitaState, id: i32) -> i32 {
    if st.fios_overlay_remove(id) {
        0
    } else {
        ENOENT
    }
}

/// int _sceFiosKernelOverlayRemoveForProcess(SceUID target_process,
///                                           SceFiosKernelOverlayID id)
/// int sceFiosKernelOverlayRemoveForProcess02(SceUID pid, SceFiosOverlayID id)
#[hostcall]
pub(super) fn overlay_remove_for_process(st: &mut VitaState, target: i32, id: i32) -> i32 {
    if !is_own_process(target) {
        EINVAL
    } else if st.fios_overlay_remove(id) {
        0
    } else {
        ENOENT
    }
}

/// Offsets within `SceFiosGetListSyscallArgs` (vitasdk asserts 0x18): the out-id
/// array pointer, then five words whose meanings are not published. The one that
/// matters is `data_0x0C`, a `SceSize` - the only size-typed field, so it is the
/// capacity of the caller's array.
const GET_LIST_OUT_IDS: u32 = 0;
const GET_LIST_CAPACITY: u32 = 0x0C;

/// int _sceFiosKernelOverlayGetList(SceUID pid, SceUInt8 min_order,
///     SceUInt8 max_order, SceFiosGetListSyscallArgs *args)
///
/// Fill the caller's array with the ids of the overlays in the order range, and
/// return how many there are. Bounded by the caller's capacity, which is what stops
/// an overlay-heavy title overrunning its own buffer.
#[hostcall]
pub(super) fn overlay_get_list(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    min_order: u32,
    max_order: u32,
    args: Ptr,
) -> i32 {
    if !is_own_process(pid) || args.is_null() {
        EINVAL
    } else {
        let out = ctx.read_u32(args.addr() + GET_LIST_OUT_IDS);
        let capacity = ctx.read_u32(args.addr() + GET_LIST_CAPACITY) as usize;
        if out == 0 && capacity > 0 {
            EINVAL
        } else {
            let ids = st.fios_overlay_ids(min_order as u8, max_order as u8);
            for (i, id) in ids.iter().take(capacity).enumerate() {
                ctx.write_u32(out + i as u32 * 4, *id as u32);
            }
            ids.len() as i32
        }
    }
}

/// int sceFiosOverlayGetList02(SceUID pid, SceUInt8 min_order,
///     SceUInt8 max_order, SceFiosOverlayID *out_ids, SceUInt32 max_ids,
///     SceUInt32 *actual_ids)
///
/// The user-side spelling takes flat arguments, unlike the kernel syscall's args
/// block. It returns success and reports the total through `actual_ids`; leaving
/// that count untouched lets the caller iterate over uninitialized overlay IDs.
#[hostcall]
#[allow(clippy::too_many_arguments)]
pub(super) fn overlay_get_list02(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    min_order: u32,
    max_order: u32,
    out_ids: Ptr,
    max_ids: u32,
    actual_ids: Ptr,
) -> i32 {
    if !is_own_process(pid) || (out_ids.is_null() && max_ids != 0) {
        EINVAL
    } else {
        let ids = st.fios_overlay_ids(min_order as u8, max_order as u8);
        if !actual_ids.is_null() {
            ctx.write_u32(actual_ids.addr(), ids.len() as u32);
        }
        if !out_ids.is_null() {
            for (i, id) in ids.iter().take(max_ids as usize).enumerate() {
                ctx.write_u32(out_ids.addr() + i as u32 * 4, *id as u32);
            }
        }
        0
    }
}

/// Offsets within `sceFiosKernelOverlayGetList02_opt` (vitasdk asserts
/// 0x18): the out-id array, its id capacity, the optional total count,
/// and the byte bound on the copy to the array; the two reserved words
/// after them are ignored on FW 3.60.
const GET_LIST_02_OUT_IDS: u32 = 0;
const GET_LIST_02_MAX_IDS: u32 = 4;
const GET_LIST_02_ACTUAL_IDS: u32 = 8;
const GET_LIST_02_BUFFER_SIZE: u32 = 12;

/// int sceFiosKernelOverlayGetList02(SceUID pid, SceUInt8 min_order,
///     SceUInt8 max_order, const sceFiosKernelOverlayGetList02_opt *opt)
///
/// The kernel `...02` spelling of the overlay enumeration, over the same
/// registry as every other form: it fills the opt block's array with the
/// ids in the order range, at most `max_ids` of them and at most
/// `out_ids_buffer_size` bytes, and reports the total matching through
/// `actual_ids` when supplied. FW 3.60 refuses a null opt, a null array
/// with a nonzero capacity, a capacity past 128, and a copy bound past
/// 0x200; another process is refused as the sibling forms refuse it.
#[hostcall]
pub(super) fn overlay_get_list_kernel02(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    min_order: u32,
    max_order: u32,
    opt: Ptr,
) -> i32 {
    if !is_own_process(pid) || opt.is_null() {
        EINVAL
    } else {
        let out = ctx.read_u32(opt.addr() + GET_LIST_02_OUT_IDS);
        let max_ids = ctx.read_u32(opt.addr() + GET_LIST_02_MAX_IDS);
        let actual = ctx.read_u32(opt.addr() + GET_LIST_02_ACTUAL_IDS);
        let buffer_size = ctx.read_u32(opt.addr() + GET_LIST_02_BUFFER_SIZE);
        if (out == 0 && max_ids != 0) || max_ids > 128 || buffer_size > 0x200 {
            EINVAL
        } else {
            let ids = st.fios_overlay_ids(min_order as u8, max_order as u8);
            if actual != 0 {
                ctx.write_u32(actual, ids.len() as u32);
            }
            if out != 0 {
                let mut bytes = Vec::new();
                for id in ids.iter().take(max_ids as usize) {
                    bytes.extend_from_slice(&id.to_le_bytes());
                }
                bytes.truncate(buffer_size as usize);
                ctx.write_bytes(out, &bytes);
            }
            0
        }
    }
}

/// Offsets within `SceFiosResolveSyncSyscallArgs` / the with-range variant (both
/// 0x18): the output path buffer, then its length. The range form additionally
/// carries the two order bounds as bytes at 0x08 and 0x09.
const RESOLVE_OUT_PATH: u32 = 0;
const RESOLVE_OUT_LEN: u32 = 4;
const RESOLVE_RANGE_ORDERS: u32 = 8;

/// Write a resolved path into the buffer an args block names, NUL-terminated and
/// bounded. Returns the errno, or 0.
fn write_resolved(ctx: &mut GuestCtx, args: u32, resolved: &str) -> i32 {
    let out = ctx.read_u32(args + RESOLVE_OUT_PATH);
    let max = ctx.read_u32(args + RESOLVE_OUT_LEN);
    write_resolved_to(ctx, out, max, resolved)
}

/// Write a resolved path into `out` (`max` bytes including the NUL),
/// NUL-terminated. A zero `max` names no buffer at all, and a path that does
/// not fit is an error rather than a truncation: a truncated path opens a
/// different file than the one that was resolved.
fn write_resolved_to(ctx: &mut GuestCtx, out: u32, max: u32, resolved: &str) -> i32 {
    if out == 0 || max == 0 {
        EINVAL
    } else if resolved.len() + 1 > max as usize {
        ENAMETOOLONG
    } else {
        let mut buf = resolved.as_bytes().to_vec();
        buf.push(0);
        ctx.write_bytes(out, &buf);
        0
    }
}

/// The resolve intent a guest `resolve_for_write` selects.
fn intent(resolve_for_write: i32) -> FiosResolveIntent {
    if resolve_for_write != 0 {
        FiosResolveIntent::Write
    } else {
        FiosResolveIntent::Read
    }
}

/// int _sceFiosKernelOverlayResolveSync(SceUID pid, int resolve_for_write,
///     const char *in_path, SceFiosResolveSyncSyscallArgs *args)
///
/// Run a path through every registered overlay and hand back what the filesystem
/// should actually see. This is the call the whole layer exists for: FIOS2's user
/// half resolves here and then opens the result with ordinary `sceIo*`. A nonzero
/// `resolve_for_write` selects the write intent, so a writable overlay lands in
/// its `src` even before anything is written there.
#[hostcall]
pub(super) fn overlay_resolve_sync(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: Ptr,
    args: Ptr,
) -> i32 {
    if !is_own_process(pid) || in_path.is_null() || args.is_null() {
        EINVAL
    } else {
        let path = read_cstr(ctx, in_path.addr());
        let resolved =
            st.fios_resolve_with_intent(&path, ORDER_MIN, ORDER_MAX, intent(resolve_for_write));
        tracing::trace!(target: "vitars::io", path, resolved, "fios2 resolve");
        st.journal(|| {
            format!(
                "fios resolve {path:?} -> {resolved:?} (disabled here: {})",
                st.fios_overlay_disabled()
            )
        });
        write_resolved(ctx, args.addr(), &resolved)
    }
}

/// int _sceFiosKernelOverlayResolveWithRangeSync(SceUID pid, int resolve_for_write,
///     const char *in_path, SceFiosResolveWithRangeSyncSyscallArgs *args)
///
/// The same resolve restricted to an `order` window, which is how a caller asks
/// "what would this path be with only the overlays below mine applied" - the question
/// an overlay's own implementation has to ask to reach the layer beneath it. The two
/// bounds are the byte fields at 0x08 and 0x09 of the args block.
#[hostcall]
pub(super) fn overlay_resolve_with_range_sync(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: Ptr,
    args: Ptr,
) -> i32 {
    if !is_own_process(pid) || in_path.is_null() || args.is_null() {
        EINVAL
    } else {
        let orders = ctx.read_u32(args.addr() + RESOLVE_RANGE_ORDERS);
        let (min_order, max_order) = (orders as u8, (orders >> 8) as u8);
        let path = read_cstr(ctx, in_path.addr());
        let resolved =
            st.fios_resolve_with_intent(&path, min_order, max_order, intent(resolve_for_write));
        st.journal(|| format!("fios resolve [{min_order}..{max_order}] {path:?} -> {resolved:?}"));
        write_resolved(ctx, args.addr(), &resolved)
    }
}

/// int sceFiosOverlayResolveSync02(SceUID pid, int resolve_for_write, const char *in_path,
///     char *out_path, SceSize max_path)
/// int sceFiosOverlayResolveWithRangeSync02(SceUID pid, int resolve_for_write,
///     const char *in_path, char *out_path, SceSize max_path, SceUInt8 min_order,
///     SceUInt8 max_order)
///
/// The user library's `...02` spellings take the output buffer, its size and the order
/// bounds as FLAT arguments, not the syscall's args block - the newer shipped
/// `libfios2.suprx` builds that import them (the older ones call the kernel names above)
/// pass them so: its wrapper for the range form loads the fifth argument and the two
/// stack bytes it zero-extends straight into the call, and the caller's `r3` points at
/// the path buffer it then opens. Read as an args block, `r3` handed this layer the
/// first bytes of the caller's (uninitialised) output buffer as an out pointer and a
/// length of zero, and the title opened whatever stack byte was left behind.
///
/// No shipped library seen imports `sceFiosOverlayResolveSync02`; its form is the range
/// form's without the two bounds, the same relation the kernel pair has.
#[hostcall]
pub(super) fn overlay_resolve_sync02(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: Ptr,
    out_path: Ptr,
    max_path: u32,
) -> i32 {
    if !is_own_process(pid) || in_path.is_null() || out_path.is_null() {
        EINVAL
    } else {
        let path = read_cstr(ctx, in_path.addr());
        let resolved =
            st.fios_resolve_with_intent(&path, ORDER_MIN, ORDER_MAX, intent(resolve_for_write));
        st.journal(|| format!("fios resolve02 {path:?} -> {resolved:?}"));
        write_resolved_to(ctx, out_path.addr(), max_path, &resolved)
    }
}

#[hostcall]
#[allow(clippy::too_many_arguments)]
pub(super) fn overlay_resolve_with_range_sync02(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: Ptr,
    out_path: Ptr,
    max_path: u32,
    min_order: u32,
    max_order: u32,
) -> i32 {
    if !is_own_process(pid) || in_path.is_null() || out_path.is_null() {
        EINVAL
    } else {
        let (min_order, max_order) = (min_order as u8, max_order as u8);
        let path = read_cstr(ctx, in_path.addr());
        let resolved =
            st.fios_resolve_with_intent(&path, min_order, max_order, intent(resolve_for_write));
        st.journal(|| format!("fios resolve02 [{min_order}..{max_order}] {path:?} -> {resolved:?}"));
        write_resolved_to(ctx, out_path.addr(), max_path, &resolved)
    }
}

/// Offsets within the kernel resolve `...02` opt blocks: the output
/// path buffer and `max_path` lead both forms; the range form then
/// carries the order bounds as bytes at 0x08 and 0x09. The copy bound
/// `out_path_buffer_size` sits at 0x0C in the sync form and 0x10 in
/// the range form; every reserved word is ignored on FW 3.60.
const RESOLVE_02_OUT_PATH: u32 = 0;
const RESOLVE_02_MAX_PATH: u32 = 4;
const RESOLVE_02_RANGE_ORDERS: u32 = 8;
const RESOLVE_02_SYNC_BUFFER_SIZE: u32 = 12;
const RESOLVE_02_RANGE_BUFFER_SIZE: u32 = 16;

/// int sceFiosKernelOverlayResolveSync02(SceUID pid,
///     int resolve_for_write, const char *in_path,
///     const sceFiosKernelOverlayResolveSync02_opt *opt)
/// int sceFiosKernelOverlayResolveWithRangeSync02(SceUID pid,
///     int resolve_for_write, const char *in_path,
///     const sceFiosKernelOverlayResolveWithRangeSync02_opt *opt)
///
/// The kernel opt-block spellings of the overlay resolve, over the
/// same registry as every other form. FW 3.60 requires the write flag
/// to be 0 or 1, a non-null opt, a `max_path` from 1 through 0x400
/// and a copy bound of at most 0x400; the range form additionally
/// requires its order window not to be inverted, and a thread that
/// disabled application overlays has its supplied minimum replaced
/// with 0x80 inside the resolver, as the underscore range form does.
/// `max_path` bounds the resolution itself, so a resolved path that
/// does not fit it with its NUL is `ENAMETOOLONG` and nothing is
/// written, as the other resolve forms answer; the independent copy
/// bound then limits how many bytes of the result reach the output
/// buffer, exactly as the get-list opt form's bound limits its copy.
/// Another process is refused as the sibling forms refuse it.
#[hostcall]
pub(super) fn overlay_resolve_kernel02(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: Ptr,
    opt: Ptr,
) -> i32 {
    overlay_resolve_kernel02_impl(
        ctx,
        st,
        pid,
        resolve_for_write,
        in_path.addr(),
        opt.addr(),
        false,
    )
}

#[hostcall]
pub(super) fn overlay_resolve_with_range_kernel02(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: Ptr,
    opt: Ptr,
) -> i32 {
    overlay_resolve_kernel02_impl(
        ctx,
        st,
        pid,
        resolve_for_write,
        in_path.addr(),
        opt.addr(),
        true,
    )
}

fn overlay_resolve_kernel02_impl(
    ctx: &mut GuestCtx,
    st: &mut crate::VitaState,
    pid: i32,
    resolve_for_write: i32,
    in_path: u32,
    opt: u32,
    range: bool,
) -> i32 {
    if !is_own_process(pid) || !matches!(resolve_for_write, 0 | 1) || in_path == 0 || opt == 0 {
        return EINVAL;
    }
    let out = ctx.read_u32(opt + RESOLVE_02_OUT_PATH);
    let max_path = ctx.read_u32(opt + RESOLVE_02_MAX_PATH);
    let buffer_size = ctx.read_u32(
        opt + if range {
            RESOLVE_02_RANGE_BUFFER_SIZE
        } else {
            RESOLVE_02_SYNC_BUFFER_SIZE
        },
    );
    let (min_order, max_order) = if range {
        let orders = ctx.read_u32(opt + RESOLVE_02_RANGE_ORDERS);
        (orders as u8, (orders >> 8) as u8)
    } else {
        (ORDER_MIN, ORDER_MAX)
    };
    if out == 0 || !(1..=0x400).contains(&max_path) || buffer_size > 0x400 || min_order > max_order
    {
        return EINVAL;
    }
    let path = read_cstr(ctx, in_path);
    let resolved =
        st.fios_resolve_with_intent(&path, min_order, max_order, intent(resolve_for_write));
    st.journal(|| format!("fios kernel resolve02 {path:?} -> {resolved:?}"));
    if resolved.len() + 1 > max_path as usize {
        ENAMETOOLONG
    } else {
        let mut buf = resolved.as_bytes().to_vec();
        buf.push(0);
        buf.truncate(buffer_size as usize);
        ctx.write_bytes(out, &buf);
        0
    }
}

/// int _sceFiosKernelOverlayThreadIsDisabled(void)
/// int _sceFiosKernelOverlayThreadSetDisabled(SceInt32 disabled)
///
/// Application-overlay resolution can be switched off PER THREAD, which is how a
/// loader reaches the real file underneath a path it has itself overlaid.
/// Per-thread is the whole point - a process-wide flag would disable it for every
/// other thread mid-load - so the flag is keyed by the calling thread. Only
/// application orders 0x00..=0x7F are skipped; privileged orders 0x80..=0xFF
/// remain active (see `fios_resolve_with_intent`).
#[hostcall]
pub(super) fn overlay_thread_is_disabled(st: &mut VitaState) -> i32 {
    i32::from(st.fios_overlay_disabled())
}

/// Returns the PREVIOUS setting, which is what a caller saves to restore.
#[hostcall]
pub(super) fn overlay_thread_set_disabled(st: &mut VitaState, disabled: i32) -> i32 {
    let was = st.fios_overlay_set_disabled(disabled != 0);
    st.journal(|| format!("fios thread overlay disabled {was} -> {}", disabled != 0));
    i32::from(was)
}

/// int sceFiosKernelOverlayThreadIsDisabled02(void)
/// int sceFiosKernelOverlayThreadSetDisabled02(int disabled)
///
/// The kernel `...02` spelling of the pair above, over the same per-thread
/// flag: the query answers 0 or 1 exactly as the underscore form does, so it
/// shares that handler. The setter differs only in its answer - 0 on
/// success, where the underscore form answers the previous setting - and the
/// published -1 case is the thread-local state being unavailable, which the
/// modelled per-thread flag never is.
#[hostcall]
pub(super) fn overlay_thread_set_disabled02(st: &mut VitaState, disabled: i32) -> i32 {
    let was = st.fios_overlay_set_disabled(disabled != 0);
    st.journal(|| format!("fios thread overlay disabled {was} -> {}", disabled != 0));
    0
}

/// The scheduler index for a path: 1 for a `host[0-9]:` path when more than one
/// scheduler is available, otherwise 0.
pub(super) fn recommended_scheduler(avail: i32, path: &str) -> i32 {
    let b = path.as_bytes();
    i32::from(
        avail > 1
            && b.len() >= 6
            && &b[..4] == b"host"
            && b[4].is_ascii_digit()
            && b[5] == b':',
    )
}

/// int _sceFiosKernelOverlayGetRecommendedScheduler(int avail,
///     const char *partially_resolved_path, SceUInt64 *args)
/// int sceFiosKernelOverlayGetRecommendedScheduler02(int scheduler_count,
///     const char *partially_resolved_path,
///     const sceFiosKernelOverlayGetRecommendedScheduler02_opt *opt)
///
/// The index is the return value. The args block (the `...02` form's 8-byte
/// opt block) is reserved input, not an out-parameter, so nothing is written
/// through it; it must still be non-null, and the path may be null.
#[hostcall]
pub(super) fn overlay_get_recommended_scheduler(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    avail: i32,
    path: Ptr,
    args: Ptr,
) -> i32 {
    if args.is_null() {
        EINVAL
    } else {
        let path = if path.is_null() {
            String::new()
        } else {
            read_cstr(ctx, path.addr())
        };
        recommended_scheduler(avail, &path)
    }
}

// the directory-handle family
//
// A `SceFiosKernelOverlayDH` enumerates a directory through the overlaid namespace.
// It is backed by the ordinary directory descriptor `sceIoDopen` returns, opened
// through the same merged enumeration bounded to the handle's order range - which
// is what makes it an overlay-aware handle rather than a second implementation.

/// int _sceFiosKernelOverlayDHOpenSync(SceFiosKernelOverlayDH *out_dh,
///     const char *path, SceUInt8 from_order, SceFiosDHOpenSyncSyscallArgs *args)
///
/// `from_order` and the args block's `to_order` bound which overlays apply, exactly
/// as in the with-range resolve.
#[hostcall]
pub(super) fn dh_open_sync(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    out_dh: Ptr,
    path: Ptr,
    from_order: u32,
    args: Ptr,
) -> i32 {
    if path.is_null() || out_dh.is_null() {
        EINVAL
    } else {
        let to_order = if args.is_null() {
            ORDER_MAX
        } else {
            ctx.read_u32(args.addr()) as u8
        };
        let raw = read_cstr(ctx, path.addr());
        let dh = st.io_dopen_range(&raw, from_order as u8, to_order);
        if dh < 0 {
            dh
        } else {
            ctx.write_u32(out_dh.addr(), dh as u32);
            0
        }
    }
}

/// int _sceFiosKernelOverlayDHReadSync(SceFiosKernelOverlayDH dh,
///                                     SceFiosNativeDirEntry *out_entry)
///
/// Read the next entry. Returns 1 for an entry, 0 at the end of the listing, or an
/// errno. `SceFiosNativeDirEntry` is written as the platform's `SceIoDirent` - see
/// this module's header for why.
#[hostcall]
pub(super) fn dh_read_sync(ctx: &mut GuestCtx, st: &mut VitaState, dh: i32, out_entry: Ptr) -> i32 {
    if out_entry.is_null() {
        EINVAL
    } else {
        super::iofilemgr::write_dirent(ctx, st, dh, out_entry.addr())
    }
}

/// int _sceFiosKernelOverlayDHStatSync(SceFiosKernelOverlayDH dh,
///                                     SceFiosNativeStat *out_stat)
///
/// Stat the directory the handle is open on. `SceFiosNativeStat` is written as the
/// platform's `SceIoStat` - see this module's header.
#[hostcall]
pub(super) fn dh_stat_sync(ctx: &mut GuestCtx, st: &mut VitaState, dh: i32, out_stat: Ptr) -> i32 {
    match st.io_dir_path(dh) {
        None => EBADF,
        Some(_) if out_stat.is_null() => EINVAL,
        Some(path) => {
            super::iofilemgr::write_dir_stat(ctx, st, out_stat.addr(), &path);
            0
        }
    }
}

/// int _sceFiosKernelOverlayDHChstatSync(SceFiosKernelOverlayDH dh,
///     const SceFiosNativeStat *new_stat, unsigned int cbit)
///
/// Change the status of the directory a handle is open on. The handle names a
/// directory descriptor, and this filesystem records status overrides by PATH, so
/// the descriptor's path is what the change is applied to - including a
/// directory that exists only through the overlay merge, whose stat
/// this handle already answers.
#[hostcall]
pub(super) fn dh_chstat_sync(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    dh: i32,
    new_stat: Ptr,
    cbit: u32,
) -> i32 {
    match st.io_dir_path(dh) {
        None => EBADF,
        Some(_) if new_stat.is_null() => EINVAL,
        Some(_) => {
            let over = super::iofilemgr::read_stat_override(ctx, new_stat.addr(), cbit as i32);
            // The handle's path is the directory copy resolution picked
            // when it opened; resolving again could land elsewhere.
            st.io_chstat_dir(dh, over).unwrap_or(EBADF)
        }
    }
}

/// int _sceFiosKernelOverlayDHSyncSync(SceFiosKernelOverlayDH dh, int flag)
///
/// Flush the directory's pending changes. Nothing is buffered behind this filesystem
/// (see `iofilemgr::io_sync`), so the only work is validating the handle - which
/// still matters, because syncing a closed handle is an error the caller wants back.
#[hostcall]
pub(super) fn dh_sync_sync(st: &mut VitaState, dh: i32, _flag: i32) -> i32 {
    if st.io_dir_is_open(dh) { 0 } else { EBADF }
}

/// int _sceFiosKernelOverlayDHCloseSync(SceFiosKernelOverlayDH dh)
#[hostcall]
pub(super) fn dh_close_sync(st: &mut VitaState, dh: i32) -> i32 {
    st.io_dclose(dh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_calls::{SliceMemory, VFP_ARG_COUNT, VitaState};
    use crate::world::DeterministicWorld;

    fn state() -> VitaState {
        VitaState::new(0, 64, Box::new(DeterministicWorld::default()))
    }

    fn with_ctx<R>(
        regs: &mut [u32; 16],
        mem: &mut [u8],
        f: impl FnOnce(&mut GuestCtx) -> R,
    ) -> R {
        let mut vfp = [0u32; VFP_ARG_COUNT];
        let mut slice = SliceMemory(mem);
        let mut ctx = GuestCtx::new(regs, &mut vfp, &mut slice, 0);
        f(&mut ctx)
    }

    #[test]
    fn resolve_for_write_lands_in_writable_overlay_src() {
        let mut st = state();
        st.add_file("app0:data/file", b"dst".to_vec());
        st.fios_overlay_add(FiosOverlay {
            id: 0,
            kind: 3,
            order: 0,
            pid: 0,
            dst: "app0:data".into(),
            src: "ux0:overlay".into(),
        })
        .unwrap();
        let mut mem = vec![0u8; 8192];
        mem[100..115].copy_from_slice(b"app0:data/file\0");
        // Args block at 200 names the output at 300; range bounds at +8.
        mem[200..204].copy_from_slice(&300u32.to_le_bytes());
        mem[204..208].copy_from_slice(&128u32.to_le_bytes());
        mem[208] = 0;
        mem[209] = 255;
        let out = |mem: &[u8]| {
            let end = mem[300..].iter().position(|&b| b == 0).unwrap();
            String::from_utf8(mem[300..300 + end].to_vec()).unwrap()
        };
        for (for_write, want) in [(0, "app0:data/file"), (1, "ux0:overlay/file")] {
            for range in [false, true] {
                let mut regs = [0u32; 16];
                regs[1] = for_write;
                regs[2] = 100;
                regs[3] = 200;
                with_ctx(&mut regs, &mut mem, |ctx| {
                    if range {
                        overlay_resolve_with_range_sync(ctx, &mut st)
                    } else {
                        overlay_resolve_sync(ctx, &mut st)
                    }
                });
                assert_eq!(regs[0], 0);
                assert_eq!(out(&mem), want, "args form range={range}");
                let mut regs = [0u32; 16];
                regs[1] = for_write;
                regs[2] = 100;
                regs[3] = 300;
                regs[13] = 4000;
                mem[4000..4004].copy_from_slice(&128u32.to_le_bytes());
                mem[4004..4008].copy_from_slice(&0u32.to_le_bytes());
                mem[4008..4012].copy_from_slice(&255u32.to_le_bytes());
                with_ctx(&mut regs, &mut mem, |ctx| {
                    if range {
                        overlay_resolve_with_range_sync02(ctx, &mut st)
                    } else {
                        overlay_resolve_sync02(ctx, &mut st)
                    }
                });
                assert_eq!(regs[0], 0);
                assert_eq!(out(&mem), want, "flat form range={range}");
            }
        }
    }

    #[test]
    fn recommended_scheduler_is_the_return_value() {
        assert_eq!(recommended_scheduler(2, "host0:file"), 1);
        assert_eq!(recommended_scheduler(1, "host0:file"), 0);
        assert_eq!(recommended_scheduler(2, "app0:file"), 0);
        assert_eq!(recommended_scheduler(2, ""), 0);
    }

    #[test]
    fn resolved_path_too_long_is_an_error_not_a_truncation() {
        let mut mem = vec![0xAAu8; 256];
        let mut regs = [0u32; 16];
        let ret = with_ctx(&mut regs, &mut mem, |ctx| {
            write_resolved_to(ctx, 100, 8, "ux0:overlay/file")
        });
        assert_eq!(ret, ENAMETOOLONG);
        assert!(mem[100..108].iter().all(|&b| b == 0xAA), "nothing written");
        let ret = with_ctx(&mut regs, &mut mem, |ctx| {
            write_resolved_to(ctx, 100, 0, "ux0:x")
        });
        assert_eq!(ret, EINVAL, "max=0 names no buffer");
        let ret = with_ctx(&mut regs, &mut mem, |ctx| {
            write_resolved_to(ctx, 0, 64, "ux0:x")
        });
        assert_eq!(ret, EINVAL);
        let ret = with_ctx(&mut regs, &mut mem, |ctx| {
            write_resolved_to(ctx, 100, 6, "ux0:x")
        });
        assert_eq!(ret, 0);
        assert_eq!(&mem[100..106], b"ux0:x\0");
    }

    #[test]
    fn dh_open_null_out_param_does_not_open() {
        let mut st = state();
        st.add_file("ux0:data/file", b"x".to_vec());
        let mut mem = vec![0u8; 4096];
        mem[100..109].copy_from_slice(b"ux0:data\0");
        let mut regs = [0u32; 16];
        regs[1] = 100; // path; out_dh (r0) stays null
        with_ctx(&mut regs, &mut mem, |ctx| dh_open_sync(ctx, &mut st));
        assert_eq!(regs[0] as i32, EINVAL);
        // A real open still works and lists the entry: nothing was consumed.
        let mut regs = [0u32; 16];
        regs[0] = 200;
        regs[1] = 100;
        with_ctx(&mut regs, &mut mem, |ctx| dh_open_sync(ctx, &mut st));
        assert_eq!(regs[0], 0);
        let dh = u32::from_le_bytes(mem[200..204].try_into().unwrap()) as i32;
        assert!(dh >= 3);
        // Null entry out-param does not consume the listing either.
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        with_ctx(&mut regs, &mut mem, |ctx| dh_read_sync(ctx, &mut st));
        assert_eq!(regs[0] as i32, EINVAL);
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        regs[1] = 300;
        with_ctx(&mut regs, &mut mem, |ctx| dh_read_sync(ctx, &mut st));
        assert_eq!(regs[0], 1);
    }

    #[test]
    fn dh_stat_and_chstat_agree_on_a_purely_virtual_directory() {
        // A directory that exists only through a descendant overlay
        // opens as a DH and stats as a bare directory; chstat on the
        // handle must record on that same directory instead of
        // answering ENOENT, and the next DH stat reads it back.
        let mut st = state();
        st.add_file("ux0:deep/file", b"src".to_vec());
        st.fios_overlay_add(FiosOverlay {
            id: 0,
            kind: 0,
            order: 0,
            pid: 0,
            dst: "app0:data".into(),
            src: "ux0:overlay".into(),
        })
        .unwrap();
        st.fios_overlay_add(FiosOverlay {
            id: 0,
            kind: 1,
            order: 1,
            pid: 0,
            dst: "ux0:overlay/Sub/Deep".into(),
            src: "ux0:deep".into(),
        })
        .unwrap();
        let mut mem = vec![0u8; 8192];
        mem[100..114].copy_from_slice(b"app0:data/Sub\0");
        let mut regs = [0u32; 16];
        regs[0] = 200;
        regs[1] = 100;
        with_ctx(&mut regs, &mut mem, |ctx| dh_open_sync(ctx, &mut st));
        assert_eq!(regs[0], 0);
        let dh = u32::from_le_bytes(mem[200..204].try_into().unwrap()) as i32;
        assert!(dh >= 3);
        // DH stat: a directory, no mtime recorded yet.
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        regs[1] = 300;
        with_ctx(&mut regs, &mut mem, |ctx| dh_stat_sync(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert_eq!(
            u32::from_le_bytes(mem[300..304].try_into().unwrap()) & 0o170000,
            0o10000,
            "directory mode"
        );
        assert!(mem[348..364].iter().all(|&b| b == 0), "no mtime yet");
        // DH chstat sets the mtime (SCE_CST_MT) on the virtual directory.
        mem[500 + 48..500 + 50].copy_from_slice(&2030u16.to_le_bytes());
        mem[500 + 50..500 + 52].copy_from_slice(&1u16.to_le_bytes());
        mem[500 + 52..500 + 54].copy_from_slice(&1u16.to_le_bytes());
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        regs[1] = 500;
        regs[2] = 0x20;
        with_ctx(&mut regs, &mut mem, |ctx| dh_chstat_sync(ctx, &mut st));
        assert_eq!(regs[0], 0);
        // The override is recorded on the resolved spelling, where an
        // ordinary stat of the guest name reads it.
        let over = st.io_stat_override("ux0:overlay/Sub").expect("override");
        assert_eq!(&over.times[2].unwrap()[0..2], &2030u16.to_le_bytes());
        // DH stat now reports the recorded mtime.
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        regs[1] = 300;
        with_ctx(&mut regs, &mut mem, |ctx| dh_stat_sync(ctx, &mut st));
        assert_eq!(regs[0], 0);
        assert_eq!(&mem[348..350], &2030u16.to_le_bytes());
        // A size change is refused as for a real directory.
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        regs[1] = 500;
        regs[2] = 0x04;
        with_ctx(&mut regs, &mut mem, |ctx| dh_chstat_sync(ctx, &mut st));
        assert_eq!(regs[0] as i32, 0x8001_0015u32 as i32, "EISDIR");
        // Bad handle and null stat keep their errnos.
        let mut regs = [0u32; 16];
        regs[0] = 999;
        regs[1] = 500;
        regs[2] = 0x20;
        with_ctx(&mut regs, &mut mem, |ctx| dh_chstat_sync(ctx, &mut st));
        assert_eq!(regs[0] as i32, EBADF);
        let mut regs = [0u32; 16];
        regs[0] = dh as u32;
        with_ctx(&mut regs, &mut mem, |ctx| dh_chstat_sync(ctx, &mut st));
        assert_eq!(regs[0] as i32, EINVAL);
    }

    #[test]
    fn get_list_null_array_with_capacity_is_einval() {
        let mut st = state();
        let mut mem = vec![0u8; 4096];
        // Args block at 200: out array null, capacity 4 at +0x0C.
        mem[212..216].copy_from_slice(&4u32.to_le_bytes());
        let mut regs = [0u32; 16];
        regs[2] = 255;
        regs[3] = 200;
        with_ctx(&mut regs, &mut mem, |ctx| overlay_get_list(ctx, &mut st));
        assert_eq!(regs[0] as i32, EINVAL);
        // Capacity zero with a null array is a count query, not an error.
        mem[212..216].copy_from_slice(&0u32.to_le_bytes());
        let mut regs = [0u32; 16];
        regs[2] = 255;
        regs[3] = 200;
        with_ctx(&mut regs, &mut mem, |ctx| overlay_get_list(ctx, &mut st));
        assert_eq!(regs[0], 0);
    }

    #[test]
    fn kernel_overlay_02_forms_share_the_registry() {
        // The SceFios2Kernel `...02` spellings whose marshalling is identical to
        // the implemented underscore forms, dispatched by raw NID.
        let mut st = state();
        let mut mem = vec![0u8; 8192];
        let put_overlay = |mem: &mut [u8], kind: u8, order: u8, dst: &str, src: &str| {
            mem[0x100..0x358].fill(0);
            mem[0x100] = kind;
            mem[0x101] = order;
            mem[0x102..0x104].copy_from_slice(&(dst.len() as u16).to_le_bytes());
            mem[0x104..0x106].copy_from_slice(&(src.len() as u16).to_le_bytes());
            mem[0x110..0x110 + dst.len()].copy_from_slice(dst.as_bytes());
            mem[0x234..0x234 + src.len()].copy_from_slice(src.as_bytes());
        };
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; 16];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x1F00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut slice = SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        let word = |mem: &[u8], at: usize| u32::from_le_bytes(mem[at..at + 4].try_into().unwrap());
        // sceFiosKernelOverlayAddForProcess02 for this process.
        put_overlay(&mut mem, 3, 7, "app0:data", "ux0:overlay");
        assert_eq!(run(&mut mem, 0xB77C_366D, [0x1000, 0x100, 0x400]), 0);
        let id = word(&mem, 0x400);
        assert_ne!(id, 0);
        // Naming another process is refused, as the underscore form refuses it.
        assert_eq!(run(&mut mem, 0xB77C_366D, [0x2000, 0x100, 0x400]), EINVAL);
        // sceFiosKernelOverlayGetInfoForProcess02 copies the record back out.
        assert_eq!(run(&mut mem, 0x111D_CCFA, [0x1000, id, 0x600]), 0);
        assert_eq!((mem[0x600], mem[0x601]), (3, 7));
        assert_eq!(word(&mem, 0x60C), id);
        assert_eq!(&mem[0x610..0x619], b"app0:data");
        assert_eq!(&mem[0x734..0x73F], b"ux0:overlay");
        // sceFiosKernelOverlayModifyForProcess02 replaces it under the same id.
        put_overlay(&mut mem, 3, 9, "app0:data", "ux0:other");
        assert_eq!(run(&mut mem, 0x6A97_6528, [0x1000, id, 0x100]), 0);
        assert_eq!(run(&mut mem, 0x111D_CCFA, [0x1000, id, 0x600]), 0);
        assert_eq!(mem[0x601], 9);
        assert_eq!(&mem[0x734..0x73D], b"ux0:other");
        // sceFiosKernelOverlayGetRecommendedScheduler02: 1 for a host path
        // when more than one scheduler exists, else 0; opt must be non-null.
        mem[0x900..0x90A].copy_from_slice(b"host0:file");
        assert_eq!(run(&mut mem, 0x26B9_D08A, [2, 0x900, 0x980]), 1);
        assert_eq!(run(&mut mem, 0x26B9_D08A, [1, 0x900, 0x980]), 0);
        assert_eq!(run(&mut mem, 0x26B9_D08A, [2, 0, 0x980]), 0);
        assert_eq!(run(&mut mem, 0x26B9_D08A, [2, 0x900, 0]), EINVAL);
        // sceFiosKernelOverlayRemoveForProcess02, then the id no longer resolves.
        assert_eq!(run(&mut mem, 0x50A7_167C, [0x1000, id, 0]), 0);
        assert_eq!(run(&mut mem, 0x111D_CCFA, [0x1000, id, 0x600]), ENOENT);
        assert_eq!(run(&mut mem, 0x50A7_167C, [0x1000, id, 0]), ENOENT);
    }

    #[test]
    fn kernel_overlay_thread_disabled_02_forms_share_the_flag() {
        // sceFiosKernelOverlayThreadIsDisabled02 /
        // sceFiosKernelOverlayThreadSetDisabled02, dispatched by raw NID:
        // the same per-thread flag the underscore forms read and write, but
        // the 02 setter answers 0 on success, not the previous setting.
        let mut st = state();
        let mut mem = vec![0u8; 4096];
        let mut run = |mem: &mut [u8], nid: u32, arg: u32| {
            let mut regs = [0u32; 16];
            regs[0] = arg;
            regs[13] = 0xF00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut slice = SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        assert_eq!(run(&mut mem, 0xD6A4_FDD6, 0), 0);
        assert_eq!(run(&mut mem, 0x7F26_D4DD, 1), 0);
        assert_eq!(run(&mut mem, 0xD6A4_FDD6, 0), 1);
        // Setting an already-disabled thread still answers 0, where the
        // underscore setter would answer the previous setting, 1.
        assert_eq!(run(&mut mem, 0x7F26_D4DD, 7), 0);
        assert_eq!(run(&mut mem, 0xD6A4_FDD6, 0), 1);
        assert_eq!(run(&mut mem, 0x7F26_D4DD, 0), 0);
        assert_eq!(run(&mut mem, 0xD6A4_FDD6, 0), 0);
        // One flag: the underscore forms see what the 02 forms set and the
        // other way round.
        assert_eq!(run(&mut mem, 0x7F26_D4DD, 1), 0);
        assert_eq!(run(&mut mem, 0x629F_4FE4, 0), 1);
        assert_eq!(run(&mut mem, 0x3E91_72EA, 0), 1);
        assert_eq!(run(&mut mem, 0xD6A4_FDD6, 0), 0);
    }

    #[test]
    fn disabled_thread_still_resolves_privileged_overlays() {
        // Disabling application overlays for a thread skips orders
        // 0x00..=0x7F only; privileged orders 0x80..=0xFF remain
        // active, and a range resolve's supplied min_order is
        // replaced with 0x80. Dispatched by raw NID.
        let mut st = state();
        for (order, src) in [(0x10u8, "ux0:app"), (0x80, "ux0:priv")] {
            st.fios_overlay_add(FiosOverlay {
                id: 0,
                kind: 0,
                order,
                pid: 0,
                dst: "app0:data".into(),
                src: src.into(),
            })
            .unwrap();
        }
        let mut mem = vec![0u8; 8192];
        mem[100..115].copy_from_slice(b"app0:data/file\0");
        // Args block at 200 names the output at 300; range at +8.
        mem[200..204].copy_from_slice(&300u32.to_le_bytes());
        mem[204..208].copy_from_slice(&128u32.to_le_bytes());
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x1F00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut slice = SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        let out = |mem: &[u8]| {
            let end = mem[300..].iter().position(|&b| b == 0).unwrap();
            String::from_utf8(mem[300..300 + end].to_vec()).unwrap()
        };
        // Enabled: the application overlay applies first.
        assert_eq!(run(&mut mem, 0xE9AE_60FB, [0, 0, 100, 200]), 0);
        assert_eq!(out(&mem), "ux0:app/file");
        // Disable application overlays for this thread.
        assert_eq!(run(&mut mem, 0x7F26_D4DD, [1, 0, 0, 0]), 0);
        // Disabled: the application order is skipped, the privileged
        // overlay still applies.
        assert_eq!(run(&mut mem, 0xE9AE_60FB, [0, 0, 100, 200]), 0);
        assert_eq!(out(&mem), "ux0:priv/file");
        // A range capped below the privileged orders applies nothing.
        mem[208] = 0;
        mem[209] = 0x7F;
        assert_eq!(run(&mut mem, 0x8CCA_471A, [0, 0, 100, 200]), 0);
        assert_eq!(out(&mem), "app0:data/file");
        // The supplied min_order is replaced with 0x80, even above it.
        mem[208] = 0x90;
        mem[209] = 255;
        assert_eq!(run(&mut mem, 0x8CCA_471A, [0, 0, 100, 200]), 0);
        assert_eq!(out(&mem), "ux0:priv/file");
        // Re-enabled: the application overlay applies again.
        assert_eq!(run(&mut mem, 0x7F26_D4DD, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0xE9AE_60FB, [0, 0, 100, 200]), 0);
        assert_eq!(out(&mem), "ux0:app/file");
    }

    #[test]
    fn kernel_overlay_get_list_02_reads_the_opt_block() {
        // sceFiosKernelOverlayGetList02, dispatched by raw NID: the kernel
        // 02 spelling takes the published 0x18-byte opt block, unlike the
        // user library's flat sceFiosOverlayGetList02 arguments.
        let mut st = state();
        let mut ids = Vec::new();
        for order in [5u8, 7, 9] {
            ids.push(
                st.fios_overlay_add(FiosOverlay {
                    id: 0,
                    kind: 3,
                    order,
                    pid: 0,
                    dst: "app0:data".into(),
                    src: "ux0:overlay".into(),
                })
                .unwrap(),
            );
        }
        let mut mem = vec![0xAAu8; 8192];
        let mut run = |mem: &mut [u8], args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x1F00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut slice = SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, 0xD90F_C293, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "sceFiosKernelOverlayGetList02 must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        let word = |mem: &[u8], at: usize| u32::from_le_bytes(mem[at..at + 4].try_into().unwrap());
        let put_opt = |mem: &mut [u8], out: u32, max: u32, actual: u32, buf: u32| {
            for (i, v) in [out, max, actual, buf, 0xDEAD_BEEF, 0x1234_5678]
                .iter()
                .enumerate()
            {
                mem[0xA00 + i * 4..0xA04 + i * 4].copy_from_slice(&v.to_le_bytes());
            }
        };
        // Orders 6..=9 match two overlays; max_ids 1 writes only the first
        // and actual_ids still reports both. Reserved words are ignored.
        put_opt(&mut mem, 0xB00, 1, 0xC00, 4);
        assert_eq!(run(&mut mem, [0x1000, 6, 9, 0xA00]), 0);
        assert_eq!(word(&mem, 0xB00), ids[1] as u32);
        assert_eq!(word(&mem, 0xB04), 0xAAAA_AAAA, "nothing past max_ids");
        assert_eq!(word(&mem, 0xC00), 2);
        // The byte copy bound is independent: max_ids 2 with a 4-byte
        // buffer copies one id, actual_ids still reports the total.
        put_opt(&mut mem, 0xB00, 2, 0xC00, 4);
        mem[0xB00..0xB08].fill(0xAA);
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0xA00]), 0);
        assert_eq!(word(&mem, 0xB00), ids[0] as u32);
        assert_eq!(
            word(&mem, 0xB04),
            0xAAAA_AAAA,
            "nothing past the copy bound"
        );
        assert_eq!(word(&mem, 0xC00), 3);
        // A count query: null out_ids with max_ids 0, no actual_ids needed
        // beyond the one supplied here.
        put_opt(&mut mem, 0, 0, 0xC00, 0);
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0xA00]), 0);
        assert_eq!(word(&mem, 0xC00), 3);
        // Refusals: null opt, another process, null out_ids with capacity,
        // max_ids past 128, and a copy bound past 0x200.
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0]), EINVAL);
        put_opt(&mut mem, 0xB00, 1, 0xC00, 4);
        assert_eq!(run(&mut mem, [0x2000, 0, 255, 0xA00]), EINVAL);
        put_opt(&mut mem, 0, 1, 0xC00, 4);
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0xA00]), EINVAL);
        put_opt(&mut mem, 0xB00, 129, 0xC00, 0x200);
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0xA00]), EINVAL);
        put_opt(&mut mem, 0xB00, 1, 0xC00, 0x204);
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0xA00]), EINVAL);
        // The boundary values themselves are accepted.
        put_opt(&mut mem, 0xB00, 128, 0xC00, 0x200);
        assert_eq!(run(&mut mem, [0x1000, 0, 255, 0xA00]), 0);
        assert_eq!(word(&mem, 0xC00), 3);
    }
}

#[cfg(test)]
mod kernel_resolve02_tests {
    use super::*;
    use crate::host_calls::{SliceMemory, VitaState, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;

    /// `sceFiosKernelOverlayResolveSync02` and
    /// `sceFiosKernelOverlayResolveWithRangeSync02`, dispatched by raw
    /// NID: the kernel opt-block spellings resolve through the same
    /// overlay registry as every other form. The published opt blocks
    /// carry the output buffer, a `max_path` from 1 through 0x400 and
    /// an independent `out_path_buffer_size` copy bound of at most
    /// 0x400, with reserved words ignored; the range form adds the
    /// order window, whose bounds must not be inverted.
    #[test]
    fn kernel_resolve02_opt_forms_resolve_through_overlays() {
        const RESOLVE: u32 = 0xD76F_046A;
        const RESOLVE_RANGE: u32 = 0x8DAD_1FED;
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        st.add_file("app0:data/file", b"dst".to_vec());
        st.fios_overlay_add(FiosOverlay {
            id: 0,
            kind: 3,
            order: 7,
            pid: 0,
            dst: "app0:data".into(),
            src: "ux0:overlay".into(),
        })
        .unwrap();
        let mut mem = vec![0xEEu8; 8192];
        mem[0x100..0x10F].copy_from_slice(b"app0:data/file\0");
        let put_word = |mem: &mut [u8], at: usize, value: u32| {
            mem[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        // Sync opt at 0x200: out_path, max_path, reserved, copy bound,
        // reserved. Reserved words carry garbage and are ignored.
        let put_sync_opt = |mem: &mut [u8], out: u32, max_path: u32, bound: u32| {
            put_word(mem, 0x200, out);
            put_word(mem, 0x204, max_path);
            put_word(mem, 0x208, 0xDEAD_BEEF);
            put_word(mem, 0x20C, bound);
            put_word(mem, 0x210, 0xDEAD_BEEF);
            put_word(mem, 0x214, 0xDEAD_BEEF);
        };
        // Range opt at 0x240: out_path, max_path, order bytes plus
        // reserved, reserved, copy bound, reserved.
        let put_range_opt =
            |mem: &mut [u8], out: u32, max_path: u32, min: u8, max: u8, bound: u32| {
                put_word(mem, 0x240, out);
                put_word(mem, 0x244, max_path);
                mem[0x248] = min;
                mem[0x249] = max;
                mem[0x24A] = 0xEE;
                mem[0x24B] = 0xEE;
                put_word(mem, 0x24C, 0xDEAD_BEEF);
                put_word(mem, 0x250, bound);
                put_word(mem, 0x254, 0xDEAD_BEEF);
                put_word(mem, 0x258, 0xDEAD_BEEF);
            };
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0x1F00;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut slice = SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        let out = |mem: &[u8]| {
            let end = mem[0x300..].iter().position(|&b| b == 0).unwrap();
            String::from_utf8(mem[0x300..0x300 + end].to_vec()).unwrap()
        };
        // A read resolve keeps the destination spelling; a write
        // resolve lands in the writable overlay source. Nothing past
        // the terminating NUL is written.
        for (for_write, want) in [(0, "app0:data/file"), (1, "ux0:overlay/file")] {
            mem[0x300..0x340].fill(0xEE);
            put_sync_opt(&mut mem, 0x300, 0x400, 0x400);
            assert_eq!(run(&mut mem, RESOLVE, [0x1000, for_write, 0x100, 0x200]), 0);
            assert_eq!(out(&mem), want);
            assert_eq!(mem[0x300 + want.len() + 1], 0xEE, "past the NUL");
        }
        // The range window selects by overlay order: order 7 is
        // outside 8..=255 and inside 0..=7.
        for (min, max, want) in [(8, 255, "app0:data/file"), (0, 7, "ux0:overlay/file")] {
            mem[0x300..0x340].fill(0xEE);
            put_range_opt(&mut mem, 0x300, 0x400, min, max, 0x400);
            assert_eq!(run(&mut mem, RESOLVE_RANGE, [0x1000, 1, 0x100, 0x240]), 0);
            assert_eq!(out(&mem), want, "range {min}..={max}");
        }
        // The copy bound is independent of max_path: a 5-byte bound
        // copies five bytes and no more, and a zero bound copies
        // nothing, both succeeding like the get-list opt form.
        mem[0x300..0x340].fill(0xEE);
        put_sync_opt(&mut mem, 0x300, 0x400, 5);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]), 0);
        assert_eq!(&mem[0x300..0x305], b"ux0:o");
        assert_eq!(mem[0x305], 0xEE, "past the copy bound");
        mem[0x300..0x340].fill(0xEE);
        put_sync_opt(&mut mem, 0x300, 0x400, 0);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]), 0);
        assert!(mem[0x300..0x340].iter().all(|&b| b == 0xEE));
        // A resolved path that does not fit max_path is an error, not
        // a truncation, and nothing is written.
        mem[0x300..0x340].fill(0xEE);
        put_sync_opt(&mut mem, 0x300, 8, 0x400);
        assert_eq!(
            run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]),
            ENAMETOOLONG
        );
        assert!(mem[0x300..0x340].iter().all(|&b| b == 0xEE));
        // Refusals: another process, a write flag other than 0 or 1,
        // null input or opt or output, max_path outside 1..=0x400, a
        // copy bound past 0x400, and an inverted order window.
        put_sync_opt(&mut mem, 0x300, 0x400, 0x400);
        assert_eq!(run(&mut mem, RESOLVE, [0x2000, 1, 0x100, 0x200]), EINVAL);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 2, 0x100, 0x200]), EINVAL);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0, 0x200]), EINVAL);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0]), EINVAL);
        put_sync_opt(&mut mem, 0, 0x400, 0x400);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]), EINVAL);
        put_sync_opt(&mut mem, 0x300, 0, 0x400);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]), EINVAL);
        put_sync_opt(&mut mem, 0x300, 0x401, 0x400);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]), EINVAL);
        put_sync_opt(&mut mem, 0x300, 0x400, 0x401);
        assert_eq!(run(&mut mem, RESOLVE, [0x1000, 1, 0x100, 0x200]), EINVAL);
        put_range_opt(&mut mem, 0x300, 0x400, 9, 7, 0x400);
        assert_eq!(
            run(&mut mem, RESOLVE_RANGE, [0x1000, 1, 0x100, 0x240]),
            EINVAL
        );
        assert!(mem[0x300..0x340].iter().all(|&b| b == 0xEE));
    }
}
