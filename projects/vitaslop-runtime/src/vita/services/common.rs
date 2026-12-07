//! Helpers genuinely shared by two or more service modules.

use super::*;

use super::rtc::{civil_from_days};

/// Language: English (US) - a neutral Western default. The title id is a North
/// American release; the old blanket-0 reported `LANG = Japanese` (enum value 0).
pub(super) const SCE_SYSTEM_PARAM_LANG_ENGLISH_US: u32 = 1;

/// SceRtc error codes (psp2common/kernel/rtc.h). sceRtcGetTick validates each field
/// of the broken-down time and reports the first one out of range, so a title that
/// probes validity by feeding a bad component sees the same rejection the kernel gives.
pub(super) const SCE_RTC_ERROR_INVALID_POINTER: i32 = 0x8025_1001u32 as i32;

pub(super) const SCE_RTC_ERROR_INVALID_YEAR: i32 = 0x8025_1081u32 as i32;

/// Write UNIX seconds plus microseconds into a broken-down `SceDateTime` at `time`, through
/// the same [`civil_from_days`] expansion as `sceRtcSetTick`; a date outside the RTC's
/// years is refused and nothing is written.
pub(super) fn write_date_time(ctx: &mut GuestCtx, time: u32, secs: i64, micro: i64) -> i32 {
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

/// `SCE_NP_TROPHY_ERROR_*` (psdevwiki error-code table).
pub(super) const SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT: i32 = 0x8055_1604u32 as i32;

pub(super) const SCE_NP_TROPHY_ERROR_INSUFFICIENT_BUFFER: i32 = 0x8055_1605u32 as i32;

pub(super) const SCE_NP_TROPHY_ERROR_ICON_FILE_NOT_FOUND: i32 = 0x8055_1618u32 as i32;

/// Check the caller-written `.size` version tag at offset 0 and write the struct when it
/// matches. These APIs take `.size` as an input version tag; a size the system does not
/// implement is `SCE_NP_TROPHY_ERROR_INVALID_ARGUMENT` on hardware, and refusing here also
/// means we never write a layout the caller did not allocate for.
///
/// A null pointer is not an error: a caller can request only one of the two OUT structs.
pub(super) fn write_out_struct(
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
pub(super) fn write_icon(ctx: &mut GuestCtx, buffer: Ptr, size: Ptr, icon: Option<&[u8]>) -> i32 {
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
pub(super) fn progress_percentage(
    unlocked: &crate::trophy::GradeCounts,
    total: &crate::trophy::GradeCounts,
) -> u32 {
    let denom = total.total - total.platinum;
    if denom == 0 {
        return 0;
    }
    ((unlocked.total - unlocked.platinum) * 100) / denom
}

/// Break the world wall clock, shifted by `tz_minutes`, down into the `SceDateTime` at `time`.
///
/// It is the SAME clock `sceRtcGetCurrentTick` reports ([`VitaState::guest_wall_us`]), so the
/// date a title displays and the tick it stamps or diffs agree. A fixed date here made the
/// two disagree: the tick advanced while the clock read 2016-01-01 00:00 for ever, and a
/// title that schedules by the hour or the day off the broken-down clock never saw it move.
pub(super) fn write_wall_date_time(ctx: &mut GuestCtx, st: &mut VitaState, time: Ptr, tz_minutes: i32) -> i32 {
    if time.is_null() {
        return SCE_RTC_ERROR_INVALID_POINTER;
    }
    let us = st.guest_wall_us() as i64 + i64::from(tz_minutes) * 60_000_000;
    write_date_time(ctx, time.addr(), us.div_euclid(1_000_000), us.rem_euclid(1_000_000))
}

/// Byte size of `SceAppUtilAppEventParam` (`{ SceUInt32 type; uint8_t dat[1024]; }`).
pub(super) const APP_EVENT_PARAM_SIZE: usize = 0x404;

/// `SCE_COMMON_DIALOG_ERROR_NOT_FINISHED`: the dialog has no result to hand over
/// (`psp2/common_dialog.h`).
pub(super) const SCE_COMMON_DIALOG_ERROR_NOT_FINISHED: i32 = 0x8002_0410u32 as i32;
