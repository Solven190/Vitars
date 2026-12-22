//! SceRtc: the whole clock family (ticks, RFC 3339/2822, DOS/Win32 time).

use super::*;

use super::common::{SCE_RTC_ERROR_INVALID_POINTER, SCE_RTC_ERROR_INVALID_YEAR, write_date_time, write_wall_date_time};

/// Microseconds from the SceRtc epoch (0001-01-01) to the Unix epoch (1970-01-01):
/// 719162 days. RTC ticks count from the former; the world clock from the latter.
pub(crate) const RTC_UNIX_EPOCH_TICKS: u64 = 719_162 * 86_400 * 1_000_000;

/// int sceRtcGetCurrentTick(SceRtcTick *tick)
/// The current time as a 64-bit microsecond tick since 0001-01-01, from the world
/// wall clock. A title polls this every frame for wall-time deltas; an unwritten
/// out-param would leave its delta computation on stack garbage.
#[hostcall]
pub(in crate::vita) fn rtc_get_current_tick(ctx: &mut GuestCtx, st: &mut VitaState, tick: Ptr) -> i32 {
    if !tick.is_null() {
        let t = RTC_UNIX_EPOCH_TICKS.wrapping_add(st.guest_wall_us());
        ctx.write_u32(tick.addr(), t as u32);
        ctx.write_u32(tick.addr().wrapping_add(4), (t >> 32) as u32);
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
pub(in crate::vita) fn rtc_get_accumulative_time(ctx: &mut GuestCtx, st: &mut VitaState) {
    let t = RTC_UNIX_EPOCH_TICKS.wrapping_add(st.guest_wall_us());
    ctx.regs[0] = t as u32;
    ctx.regs[1] = (t >> 32) as u32;
}

/// unsigned int sceRtcGetTickResolution(void)
/// Ticks per second in the unit the whole SceRtc family speaks. A title divides a
/// tick delta by this to get seconds, so the ONLY defensible value is the one our own
/// [`rtc_get_current_tick`] counts in - microseconds. Hardware reports the same
/// 1,000,000; a mismatch would not fail loudly, it would silently scale every
/// wall-time delta the title computes.
#[hostcall]
pub(in crate::vita) fn rtc_get_tick_resolution(_ctx: &mut GuestCtx, _st: &mut VitaState) -> u32 {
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
pub(in crate::vita) fn rtc_get_current_network_tick(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    tick: Ptr,
) -> i32 {
    if !tick.is_null() {
        let t = RTC_UNIX_EPOCH_TICKS.wrapping_add(st.guest_wall_us());
        ctx.write_u32(tick.addr(), t as u32);
        ctx.write_u32(tick.addr().wrapping_add(4), (t >> 32) as u32);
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
pub(in crate::vita) fn rtc_convert_time_zone(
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
pub(in crate::vita) fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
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
pub(in crate::vita) fn rtc_get_tick(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr, tick: Ptr) -> i32 {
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
fn broken_down_to_unix(raw: &[u8; 16]) -> Result<(i64, i64), i32> {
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

/// A stored broken-down mtime as UNIX microseconds, or `None` when a field is out
/// of range. FIOS2 NEWER compares a chstat override and a stored real mtime on this
/// one timeline; an invalid override is unknowable, never a garbage ordering.
pub(crate) fn datetime_raw_to_unix_us(raw: &[u8; 16]) -> Option<i64> {
    let (secs, micro) = broken_down_to_unix(raw).ok()?;
    Some(secs * 1_000_000 + micro)
}

fn rtc_decode_broken_down(ctx: &mut GuestCtx, time: Ptr) -> Result<(i64, i64), i32> {
    let raw = ctx.read_bytes(time.addr(), 16);
    let mut buf = [0u8; 16];
    buf.copy_from_slice(&raw);
    broken_down_to_unix(&buf)
}

/// Civil date `(year, month, day)` from a day count since 1970-01-01 - the exact inverse
/// of [`days_from_civil`], by the same proleptic-Gregorian construction, so a tick
/// converted out and back is unchanged across the whole SceRtcTime year range.
pub(in crate::vita) fn civil_from_days(z: i64) -> (i64, i64, i64) {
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
pub(in crate::vita) fn rtc_get_day_of_week(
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
pub(in crate::vita) fn rtc_get_days_in_month(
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
pub(in crate::vita) fn rtc_is_leap_year(_ctx: &mut GuestCtx, _st: &mut VitaState, year: i32) -> i32 {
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
pub(in crate::vita) fn rtc_check_valid(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr) -> i32 {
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
pub(in crate::vita) fn rtc_compare_tick(ctx: &mut GuestCtx, _st: &mut VitaState, a: Ptr, b: Ptr) -> i32 {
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

/// int sceRtcSetTime_t(SceDateTime *time, time_t iTime)
///
/// The inverse of [`rtc_get_time_t`]: a signed 32-bit UNIX second count (the Vita's
/// `time_t`) broken down, so a date before 1970 expands to the right day.
#[hostcall]
pub(in crate::vita) fn rtc_set_time_t(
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
pub(in crate::vita) fn rtc_set_win32_file_time(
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
pub(in crate::vita) fn rtc_get_dos_time(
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
pub(in crate::vita) fn rtc_set_dos_time(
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
pub(in crate::vita) fn rtc_format_rfc3339_local_time(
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
pub(in crate::vita) fn rtc_format_rfc3339(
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
pub(in crate::vita) fn rtc_format_rfc2822_local_time(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    out: Ptr,
    tick: Ptr,
) -> i32 {
    // The validation wants early exits, which a `#[hostcall]` body cannot have.
    rtc_format_rfc2822_impl(ctx, out, tick, 0)
}

/// int sceRtcFormatRFC2822(char *pszDateTime, const SceRtcTick *utc, int iTimeZoneMinutes)
///
/// [`rtc_format_rfc2822_local_time`] at an offset the caller names: the wall-clock fields
/// are the UTC tick moved by `iTimeZoneMinutes`, weekday included, and the zone printed
/// is that same amount, so the text names the tick it was given at that offset.
#[hostcall]
pub(in crate::vita) fn rtc_format_rfc2822(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    out: Ptr,
    tick: Ptr,
    tz_minutes: i32,
) -> i32 {
    rtc_format_rfc2822_impl(ctx, out, tick, tz_minutes)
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
pub(in crate::vita) fn rtc_parse_rfc3339(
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
pub(in crate::vita) fn rtc_set_tick(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr, tick: Ptr) -> i32 {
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
pub(in crate::vita) fn rtc_tick_add_fixed(ctx: &mut GuestCtx, us_per_unit: i64, wide: bool) {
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
pub(in crate::vita) fn rtc_tick_add_calendar(ctx: &mut GuestCtx, months_per_unit: i64) {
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
pub(in crate::vita) fn rtc_get_time64_t(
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
pub(in crate::vita) fn rtc_get_win32_file_time(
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
pub(in crate::vita) fn rtc_get_time_t(ctx: &mut GuestCtx, _st: &mut VitaState, time: Ptr, out: Ptr) -> i32 {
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

/// int sceRtcGetCurrentClock(SceDateTime *time, int tzMinutes)
/// The UTC wall clock adjusted by a caller-supplied timezone offset in minutes.
#[hostcall]
pub(in crate::vita) fn rtc_get_current_clock(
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
pub(in crate::vita) fn rtc_get_current_clock_local_time(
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
pub(in crate::vita) fn rtc_set_time64_t(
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
mod rtc_call_tests {
    //! The calendar calls through their guest-facing entry points: arguments in registers,
    //! structs in guest memory. Each new member is checked against an INVERSE it must agree
    //! with (a formatter against the parser, a setter against its getter), since a calendar
    //! bug shifts a date silently rather than failing.
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use crate::REG_COUNT;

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
    fn underscore_rtc_spellings_dispatch_like_sce_forms() {
        // Underscore rtc exports: same signatures as the sce forms.
        let mut r = Rig::new();
        let run = |r: &mut Rig, nid: u32, args: [u32; 2]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..2].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut r.bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = crate::vita::dispatch(0, nid, &mut ctx, &mut r.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let tick_at = |r: &mut Rig, a: u32| {
            u64::from(r.u32_at(a)) | u64::from(r.u32_at(a + 4)) << 32
        };
        // Both tick spellings read the one wall clock, past the RTC epoch.
        assert_eq!(run(&mut r, 0x247E_E33B, [TICK_A, 0]), 0);
        assert_eq!(run(&mut r, 0x06F7_34FE, [TICK_B, 0]), 0);
        let tick = tick_at(&mut r, TICK_A);
        assert!(tick > RTC_UNIX_EPOCH_TICKS, "tick {tick:#x}");
        assert_eq!(tick_at(&mut r, TICK_B), tick);
        // Both conversions copy the tick exactly (the zone offset is zero).
        r.with(&[], |ctx, _| {
            ctx.write_u32(TICK_A, 0x5566_7788);
            ctx.write_u32(TICK_A + 4, 0x1122_3344);
            ctx.write_u32(OUT, 0xFFFF_FFFF);
            ctx.write_u32(OUT + 4, 0xFFFF_FFFF);
        });
        assert_eq!(run(&mut r, 0x1E61_DDA4, [TICK_A, OUT]), 0);
        assert_eq!(tick_at(&mut r, OUT), 0x1122_3344_5566_7788);
        assert_eq!(run(&mut r, 0x0FC8_AC41, [OUT, TICK_B]), 0);
        assert_eq!(tick_at(&mut r, TICK_B), 0x1122_3344_5566_7788);
        assert_eq!(
            run(&mut r, 0x1E61_DDA4, [TICK_A, 0]),
            SCE_RTC_ERROR_INVALID_POINTER
        );
        // Both broken-down clocks expand that same tick; +90 shifts it.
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
        assert_eq!(run(&mut r, 0x41A6_C861, [TIME, 0]), 0);
        assert_eq!(r.date(), expect(0));
        assert_eq!(run(&mut r, 0x2494_7354, [TIME, 90]), 0);
        assert_eq!(r.date(), expect(90 * 60));
        assert_eq!(
            run(&mut r, 0x41A6_C861, [0, 0]),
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

    /// `sceRtcFormatRFC2822` at a named offset, dispatched by its raw NID: the
    /// wall clock and the printed zone move together, agreeing with the local
    /// form at zero and with the RFC 3339 form at the same offset, and the
    /// weekday follows the shifted day across midnight.
    #[test]
    fn rfc2822_at_an_offset_moves_the_wall_clock_and_zone_together() {
        const FORMAT_RFC2822: u32 = 0x147F_2138;
        let mut r = Rig::new();
        let run = |r: &mut Rig, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(&mut r.bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = crate::vita::dispatch(0, FORMAT_RFC2822, &mut ctx, &mut r.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{FORMAT_RFC2822:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let t = RTC_UNIX_EPOCH_TICKS as i64 + 1_760_000_000 * 1_000_000 + 250_000;
        r.with(&[], |ctx, _| write_tick(ctx, TICK_A, t));
        // Zero offset is the local form's text exactly.
        assert_eq!(run(&mut r, [TEXT, TICK_A, 0]), 0);
        let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
        assert_eq!(text, "Thu, 09 Oct 2025 08:53:20 +0000");
        // Half-hour and negative offsets move the clock and print as given.
        assert_eq!(run(&mut r, [TEXT, TICK_A, 330]), 0);
        let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
        assert_eq!(text, "Thu, 09 Oct 2025 14:23:20 +0530");
        assert_eq!(r.call(&[TEXT, TICK_A, 330], rtc_format_rfc3339), 0);
        let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
        assert!(text.starts_with("2025-10-09T14:23:20"), "{text}");
        assert!(text.ends_with("+05:30"), "{text}");
        assert_eq!(run(&mut r, [TEXT, TICK_A, (-300i32) as u32]), 0);
        let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
        assert_eq!(text, "Thu, 09 Oct 2025 03:53:20 -0500");
        // Across midnight the weekday and date follow the shifted day.
        r.with(&[], |ctx, _| {
            write_tick(ctx, TICK_A, RTC_UNIX_EPOCH_TICKS as i64)
        });
        assert_eq!(run(&mut r, [TEXT, TICK_A, (-60i32) as u32]), 0);
        let text = r.with(&[], |ctx, _| ctx.read_cstr(TEXT, 64));
        assert_eq!(text, "Wed, 31 Dec 1969 23:00:00 -0100");
        // Null pointers refuse like the local form.
        assert_eq!(run(&mut r, [0, TICK_A, 0]), SCE_RTC_ERROR_INVALID_POINTER);
        assert_eq!(run(&mut r, [TEXT, 0, 0]), SCE_RTC_ERROR_INVALID_POINTER);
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
