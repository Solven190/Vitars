//! SceCamera: host camera frames through the `World` seam.
//!
//! A host with no camera (or no permission) reports
//! `SCE_CAMERA_ERROR_NOT_MOUNTED`, the API's own absent-device state.
//! When a host supplies frames they arrive as RGBA8 and are converted
//! here into the format the guest opened.

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, Ptr, VitaState};
use crate::hostcall;
use crate::world::CameraRequest;

const ERR_PARAM: i32 = 0x802E_0000u32 as i32;
const ERR_ALREADY_OPEN: i32 = 0x802E_0003u32 as i32;
const ERR_NOT_OPEN: i32 = 0x802E_0004u32 as i32;
const ERR_ALREADY_START: i32 = 0x802E_0005u32 as i32;
const ERR_NOT_START: i32 = 0x802E_0006u32 as i32;
const ERR_FORMAT_UNKNOWN: i32 = 0x802E_0007u32 as i32;
const ERR_RESOLUTION_UNKNOWN: i32 = 0x802E_0008u32 as i32;
const ERR_BAD_FRAMERATE: i32 = 0x802E_0009u32 as i32;
const ERR_NOT_MOUNTED: i32 = 0x802E_0010u32 as i32;
const ERR_OTHER_ALREADY_START: i32 = 0x802E_0012u32 as i32;

#[derive(Clone, Copy, Default)]
struct Device {
    open: bool,
    started: bool,
    format: u16,
    width: u32,
    height: u32,
    framerate: u32,
    buffers: [u32; 3],
    sizes: [u32; 3],
    settings: [i32; 24],
    reverse: i32,
    backlight: i32,
    white_balance: i32,
    last_sequence: u64,
}

#[derive(Default)]
pub(crate) struct CameraState {
    devices: [Device; 2],
}

fn resolution(code: u16) -> Option<(u32, u32)> {
    Some(match code {
        1 => (640, 480),
        2 => (320, 240),
        3 => (160, 120),
        4 => (352, 288),
        5 => (176, 144),
        6 => (480, 272),
        8 => (640, 360),
        _ => return None,
    })
}

fn plane_sizes(format: u16, w: u32, h: u32) -> Option<[u32; 3]> {
    let px = w.checked_mul(h)?;
    Some(match format {
        1 => [px, px / 2, px / 2],
        2 => [px.checked_mul(2)?, 0, 0],
        3 => [px, px / 4, px / 4],
        4 | 5 => [px.checked_mul(4)?, 0, 0],
        6 => [px, 0, 0],
        _ => return None,
    })
}

fn request(st: &mut VitaState) {
    let req = st
        .camera
        .devices
        .iter()
        .enumerate()
        .find(|(_, d)| d.open && d.started)
        .or_else(|| st.camera.devices.iter().enumerate().find(|(_, d)| d.open))
        .map(|(i, d)| CameraRequest {
            device: i as u32,
            width: d.width,
            height: d.height,
            active: d.started,
            framerate: d.framerate,
        });
    st.world.set_camera_request(req);
}

/// int sceCameraOpen(int devnum, SceCameraInfo *pInfo)
#[hostcall]
pub(super) fn open(ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, info: Ptr) -> i32 {
    open_inner(ctx, st, devnum, info)
}
fn open_inner(ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, info: Ptr) -> i32 {
    if devnum > 1 || info.is_null() {
        return ERR_PARAM;
    }
    if st.camera.devices[devnum as usize].open {
        return ERR_ALREADY_OPEN;
    }
    if !st.world.camera_available(devnum) {
        return ERR_NOT_MOUNTED;
    }
    let base = info.addr();
    let format = ctx.read_u16(base + 6);
    let res = ctx.read_u16(base + 8);
    let framerate = ctx.read_u16(base + 10);
    let Some((width, height)) = resolution(res) else {
        return ERR_RESOLUTION_UNKNOWN;
    };
    let Some(sizes) = plane_sizes(format, width, height) else {
        return ERR_FORMAT_UNKNOWN;
    };
    if !matches!(framerate, 3 | 5 | 7 | 10 | 15 | 20 | 30 | 60 | 120) {
        return ERR_BAD_FRAMERATE;
    }
    let mut buffers = [
        ctx.read_u32(base + 32),
        ctx.read_u32(base + 36),
        ctx.read_u32(base + 40),
    ];
    for i in 0..3 {
        if sizes[i] > 0 && buffers[i] == 0 {
            buffers[i] = st.galloc(sizes[i], 64);
            if buffers[i] == 0 {
                return ERR_PARAM;
            }
        }
    }
    ctx.write_bytes(base + 12, &(width as u16).to_le_bytes());
    ctx.write_bytes(base + 14, &(height as u16).to_le_bytes());
    for i in 0..3 {
        ctx.write_u32(base + 20 + 4 * i as u32, sizes[i]);
        ctx.write_u32(base + 32 + 4 * i as u32, buffers[i]);
    }
    ctx.write_bytes(base + 44, &(width as u16).to_le_bytes());
    st.camera.devices[devnum as usize] = Device {
        open: true,
        format,
        width,
        height,
        framerate: u32::from(framerate),
        buffers,
        sizes,
        ..Device::default()
    };
    request(st);
    0
}

/// int sceCameraClose(int devnum)
#[hostcall]
pub(super) fn close(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    close_inner(_ctx, st, devnum)
}
fn close_inner(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    if devnum > 1 {
        return ERR_PARAM;
    }
    if !st.camera.devices[devnum as usize].open {
        return ERR_NOT_OPEN;
    }
    st.camera.devices[devnum as usize] = Device::default();
    request(st);
    0
}

/// int sceCameraStart(int devnum)
#[hostcall]
pub(super) fn start(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    start_inner(_ctx, st, devnum)
}
fn start_inner(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    if devnum > 1 {
        return ERR_PARAM;
    }
    if st
        .camera
        .devices
        .iter()
        .enumerate()
        .any(|(i, d)| i as u32 != devnum && d.started)
    {
        return ERR_OTHER_ALREADY_START;
    }
    let d = &mut st.camera.devices[devnum as usize];
    if !d.open {
        return ERR_NOT_OPEN;
    }
    if d.started {
        return ERR_ALREADY_START;
    }
    d.started = true;
    request(st);
    0
}

/// int sceCameraStop(int devnum)
#[hostcall]
pub(super) fn stop(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    stop_inner(_ctx, st, devnum)
}
fn stop_inner(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    if devnum > 1 {
        return ERR_PARAM;
    }
    let d = &mut st.camera.devices[devnum as usize];
    if !d.open {
        return ERR_NOT_OPEN;
    }
    if !d.started {
        return ERR_NOT_START;
    }
    d.started = false;
    request(st);
    0
}

fn rgb_to_yuv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    (
        y.clamp(0, 255) as u8,
        u.clamp(0, 255) as u8,
        v.clamp(0, 255) as u8,
    )
}

fn convert(
    format: u16,
    w: u32,
    h: u32,
    src_w: u32,
    src_h: u32,
    rgba: &[u8],
    reverse: i32,
) -> [Vec<u8>; 3] {
    let sizes = plane_sizes(format, w, h).unwrap_or([0; 3]);
    let mut planes = [
        vec![0u8; sizes[0] as usize],
        vec![0u8; sizes[1] as usize],
        vec![0u8; sizes[2] as usize],
    ];
    let px = |x: u32, y: u32| -> [u8; 4] {
        if src_w == 0 || src_h == 0 {
            return [0, 0, 0, 255];
        }
        // `SceCameraReverse`: mirror (1) reverses the columns and flip
        // (2) reverses the rows; mirror-plus-flip (3) does both.
        let x = if reverse & 1 != 0 {
            w.saturating_sub(1).saturating_sub(x)
        } else {
            x
        };
        let y = if reverse & 2 != 0 {
            h.saturating_sub(1).saturating_sub(y)
        } else {
            y
        };
        let sx = (u64::from(x) * u64::from(src_w) / u64::from(w.max(1))) as u32;
        let sy = (u64::from(y) * u64::from(src_h) / u64::from(h.max(1))) as u32;
        let i = ((sy.min(src_h - 1) * src_w + sx.min(src_w - 1)) * 4) as usize;
        rgba.get(i..i + 4)
            .map(|s| [s[0], s[1], s[2], s[3]])
            .unwrap_or([0, 0, 0, 255])
    };
    for y in 0..h {
        for x in 0..w {
            let [r, g, b, a] = px(x, y);
            let i = (y * w + x) as usize;
            match format {
                4 => planes[0][i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, a]),
                5 => planes[0][i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, a]),
                6 => planes[0][i] = rgb_to_yuv(r, g, b).0,
                1 | 3 => {
                    let (yy, u, v) = rgb_to_yuv(r, g, b);
                    planes[0][i] = yy;
                    let chroma = if format == 1 {
                        (y * (w / 2) + x / 2) as usize
                    } else {
                        ((y / 2) * (w / 2) + x / 2) as usize
                    };
                    if x % 2 == 0 && (format == 1 || y % 2 == 0) {
                        planes[1][chroma] = u;
                        planes[2][chroma] = v;
                    }
                }
                2 if x % 2 == 0 => {
                    let [r2, g2, b2, _] = px((x + 1).min(w - 1), y);
                    let (y0, u, v) = rgb_to_yuv(r, g, b);
                    let (y1, _, _) = rgb_to_yuv(r2, g2, b2);
                    planes[0][i * 2..i * 2 + 4].copy_from_slice(&[y0, u, y1, v]);
                }
                _ => {}
            }
        }
    }
    planes
}

/// int sceCameraRead(int devnum, SceCameraRead *pRead)
pub(super) fn read(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let (code, pace) = read_inner(ctx, st, ctx.arg(0), Ptr(ctx.arg(1)));
    ctx.ret(code as u32);
    if pace && st.is_preemptive() {
        st.park_for_us(2_000);
        SvcOutcome::Block
    } else {
        SvcOutcome::Continue
    }
}
fn read_inner(ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, read: Ptr) -> (i32, bool) {
    if devnum > 1 || read.is_null() {
        return (ERR_PARAM, false);
    }
    let d = st.camera.devices[devnum as usize];
    if !d.open {
        return (ERR_NOT_OPEN, false);
    }
    if !d.started {
        return (ERR_NOT_START, false);
    }
    if st.world.camera_failed(devnum) {
        return (ERR_NOT_MOUNTED, false);
    }
    let frame = st
        .world
        .poll_camera(devnum)
        .filter(|f| f.sequence > d.last_sequence);
    let Some(frame) = frame else {
        // No new frame yet (permission pending or sensor warming up):
        // report already-read so the title retries, paced briefly.
        ctx.write_u32(read.addr() + 12, 1);
        return (0, true);
    };
    let planes = convert(
        d.format,
        d.width,
        d.height,
        frame.width,
        frame.height,
        &frame.rgba,
        d.reverse,
    );
    for i in 0..3 {
        if d.buffers[i] != 0 && !planes[i].is_empty() {
            ctx.write_bytes(d.buffers[i], &planes[i]);
        }
    }
    st.camera.devices[devnum as usize].last_sequence = frame.sequence;
    let base = read.addr();
    ctx.write_u32(base + 12, 0);
    ctx.write_bytes(base + 16, &frame.sequence.to_le_bytes());
    ctx.write_bytes(base + 24, &frame.timestamp_us.to_le_bytes());
    let struct_size = ctx.read_u32(base);
    let (size_off, ptr_off) = if struct_size >= 72 {
        (48, 60)
    } else {
        (32, 44)
    };
    for i in 0..3 {
        ctx.write_u32(base + size_off + 4 * i as u32, d.sizes[i]);
        ctx.write_u32(base + ptr_off + 4 * i as u32, d.buffers[i]);
    }
    (0, false)
}

fn get_value(ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, out: Ptr, slot: usize) -> i32 {
    if devnum > 1 || out.is_null() {
        return ERR_PARAM;
    }
    let d = &st.camera.devices[devnum as usize];
    if !d.open {
        return ERR_NOT_OPEN;
    }
    let v = match slot {
        0 => d.reverse,
        1 | 5 => d.backlight,
        2 | 20 => d.white_balance,
        8 => devnum as i32,
        n => d.settings.get(n).copied().unwrap_or(0),
    };
    ctx.write_u32(out.addr(), v as u32);
    0
}

fn set_value(st: &mut VitaState, devnum: u32, value: u32, slot: usize) -> i32 {
    if devnum > 1 {
        return ERR_PARAM;
    }
    if !st.camera.devices[devnum as usize].open {
        return ERR_NOT_OPEN;
    }
    // Reverse is applied in `convert`. The remaining settings have no host
    // mapping here, so refuse them instead of storing a value nothing uses.
    if slot != 0 || value > 3 {
        return ERR_PARAM;
    }
    st.camera.devices[devnum as usize].reverse = value as i32;
    request(st);
    0
}

#[hostcall]
pub(super) fn get_reverse(ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, out: Ptr) -> i32 {
    get_value(ctx, st, devnum, out, 0)
}
/// int sceCameraSetReverse(int devnum, int mode)
///
/// Record the `SceCameraReverse` mode (off 0, mirror 1, flip 2 and
/// mirror-plus-flip 3) [`convert`] applies to each frame. A mode
/// outside the enum is `SCE_CAMERA_ERROR_PARAM` and keeps the
/// previous mode.
#[hostcall]
pub(super) fn set_reverse(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, v: u32) -> i32 {
    set_value(st, devnum, v, 0)
}
#[hostcall]
pub(super) fn set_backlight(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32, v: u32) -> i32 {
    set_value(st, devnum, v, 1)
}
#[hostcall]
pub(super) fn set_white_balance(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    devnum: u32,
    v: u32,
) -> i32 {
    set_value(st, devnum, v, 2)
}
pub(super) fn get_setting(ctx: &mut GuestCtx, st: &mut VitaState, slot: usize) {
    let r = get_value(ctx, st, ctx.arg(0), Ptr(ctx.arg(1)), slot);
    ctx.ret(r as u32);
}
pub(super) fn set_setting(ctx: &mut GuestCtx, st: &mut VitaState, slot: usize) {
    let r = set_value(st, ctx.arg(0), ctx.arg(1), slot);
    ctx.ret(r as u32);
}

/// int sceCameraIsActive(int devnum)
///
/// 1 when the named device is started and active, 0 when it is not. A
/// device outside `SceCameraDevice` (front 0, back 1) is
/// `SCE_CAMERA_ERROR_PARAM`, the answer every other camera call gives
/// for it, not the inactive answer.
#[hostcall]
pub(super) fn is_active(_ctx: &mut GuestCtx, st: &mut VitaState, devnum: u32) -> i32 {
    if devnum > 1 {
        ERR_PARAM
    } else {
        let started = st.camera.devices[devnum as usize].started;
        i32::from(started && st.world.camera_active(devnum))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_sizes_match_formats() {
        assert_eq!(plane_sizes(4, 640, 480), Some([640 * 480 * 4, 0, 0]));
        assert_eq!(plane_sizes(3, 640, 480), Some([307200, 76800, 76800]));
        assert_eq!(plane_sizes(0, 640, 480), None);
        assert_eq!(resolution(7), None);
    }

    #[test]
    fn reverse_flips_horizontally() {
        let planes = convert(5, 2, 1, 2, 1, &[1, 0, 0, 255, 2, 0, 0, 255], 1);
        assert_eq!(planes[0], vec![2, 0, 0, 255, 1, 0, 0, 255]);
    }

    #[test]
    fn reverse_flip_flips_vertically() {
        let frame = [1, 0, 0, 255, 2, 0, 0, 255];
        let planes = convert(5, 1, 2, 1, 2, &frame, 2);
        assert_eq!(planes[0], vec![2, 0, 0, 255, 1, 0, 0, 255]);
        let planes = convert(5, 1, 2, 1, 2, &frame, 0);
        assert_eq!(planes[0], vec![1, 0, 0, 255, 2, 0, 0, 255]);
    }

    /// `sceCameraIsActive`, dispatched by its raw NID: a device outside
    /// `SceCameraDevice` (front 0, back 1) is `SCE_CAMERA_ERROR_PARAM`,
    /// as every other camera call answers it, while the named devices
    /// answer 0 when not started.
    #[test]
    fn is_active_refuses_a_device_outside_the_enum() {
        use crate::host_calls::{GuestCtx, SliceMemory, VFP_ARG_COUNT, VitaState};
        use crate::world::DeterministicWorld;
        use crate::REG_COUNT;
        const IS_ACTIVE: u32 = 0x103A_75B8;
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        let run = |st: &mut VitaState, devnum: i32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = devnum as u32;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut bytes = vec![0u8; 64];
            let mut mem = SliceMemory(&mut bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, IS_ACTIVE, &mut ctx, st);
            assert!(matches!(out, crate::SvcOutcome::Continue));
            regs[0] as i32
        };
        assert_eq!(run(&mut st, 2), ERR_PARAM, "device 2");
        assert_eq!(run(&mut st, -1), ERR_PARAM, "device -1");
        assert_eq!(run(&mut st, 0), 0, "front inactive");
        assert_eq!(run(&mut st, 1), 0, "back inactive");
    }

    /// `sceCameraSetReverse` / `sceCameraGetReverse`, dispatched by raw
    /// NID: every `SceCameraReverse` mode (off 0, mirror 1, flip 2 and
    /// mirror-plus-flip 3) is accepted and read back, while a mode
    /// outside the enum is `SCE_CAMERA_ERROR_PARAM` and keeps the
    /// previous mode.
    #[test]
    fn set_reverse_accepts_every_published_mode() {
        use crate::host_calls::{GuestCtx, SliceMemory, VFP_ARG_COUNT, VitaState};
        use crate::world::DeterministicWorld;
        use crate::REG_COUNT;
        const GET_REVERSE: u32 = 0x44F6_043F;
        const SET_REVERSE: u32 = 0x1175_F477;
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        st.camera.devices[0].open = true;
        let mut bytes = vec![0u8; 64];
        let run = |st: &mut VitaState, bytes: &mut [u8], nid: u32, arg: i32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0;
            regs[1] = arg as u32;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(bytes);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(matches!(out, crate::SvcOutcome::Continue));
            regs[0] as i32
        };
        for mode in 0..=3 {
            assert_eq!(run(&mut st, &mut bytes, SET_REVERSE, mode), 0, "set {mode}");
            assert_eq!(run(&mut st, &mut bytes, GET_REVERSE, 16), 0, "get {mode}");
            assert_eq!(
                u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
                mode as u32,
                "read back {mode}"
            );
        }
        assert_eq!(
            run(&mut st, &mut bytes, SET_REVERSE, 4),
            ERR_PARAM,
            "mode 4"
        );
        assert_eq!(
            run(&mut st, &mut bytes, SET_REVERSE, -1),
            ERR_PARAM,
            "mode -1"
        );
        assert_eq!(run(&mut st, &mut bytes, GET_REVERSE, 16), 0);
        assert_eq!(
            u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            3,
            "refused modes keep the previous mode"
        );
    }

    #[test]
    fn argb_conversion_swaps_channels() {
        let planes = convert(4, 1, 1, 1, 1, &[10, 20, 30, 40], 0);
        assert_eq!(planes[0], vec![30, 20, 10, 40]);
    }
}
