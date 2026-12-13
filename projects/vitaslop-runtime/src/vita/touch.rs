//! SceTouch: the front and back touch panels.
//!
//! Touch enters through the [`World`](crate::world::World) seam, the same
//! determinism boundary the pad uses ([`World::poll_touch`]). A read reports a
//! well-formed sample carrying whatever points the world has down this frame, or a
//! sample with *no* active touch (`reportNum = 0`) when nothing is pressed. That
//! empty-but-valid sample is deliberately not the old zero-return stub:
//! `sceTouchRead`/`sceTouchPeek` return the number of buffers filled (between 1 and
//! `nBufs`), and a title's per-frame touch update can read a zero return as an error
//! (one observed title logs `touchUpdate::351 ret=0` every frame and wedges its input
//! pipeline on it). Reporting one valid sample keeps that update on its normal path.

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;

/// What SceTouch keeps between calls, owned here - `VitaState` holds one and nothing outside
/// this module reaches into it.
pub(crate) struct TouchState {
    /// Per-port touch sampling state (`sceTouchSetSamplingState`), front then back.
    /// Held only so `sceTouchGetSamplingState` reads back what the title set rather
    /// than a constant: the panels here always deliver a sample, so the value does not
    /// gate `sceTouchRead`/`Peek`. Starts at START, which is what every title that
    /// never calls the setter is already getting.
    sampling: [u32; 2],
    /// The touch panels' contact ids, per port: `(world id, panel id)` of each finger down at the
    /// last sample, and the next id a NEW contact gets - see [`panel_ids`].
    contacts: [Vec<(u8, u8)>; 2],
    next_id: u8,
    /// Ports whose FORCE output the title switched on (`sceTouchEnableTouchForce`); a report
    /// on any other port carries force 0.
    force: [bool; 2],
    /// The last sample each panel handed the guest, `(timestamp us, the SceTouchData bytes)`,
    /// so a read can report the samples taken SINCE it - see [`fill_touch`].
    last: [Option<(u64, Vec<u8>)>; 2],
    /// Panel period of the last blocking read on each panel, front then back:
    /// a repeat read of one panel inside its period waits for the next sample,
    /// while the other panel's sample for that period is already available.
    last_blocking_read_period: [Option<u64>; 2],
}

impl Default for TouchState {
    fn default() -> Self {
        TouchState {
            sampling: [1, 1],
            contacts: [Vec::new(), Vec::new()],
            next_id: 0,
            force: [false; 2],
            last: [None, None],
            last_blocking_read_period: [None, None],
        }
    }
}

/// Size of one `SceTouchData`: timeStamp(8) + status(4) + reportNum(4) +
/// report[8] * sizeof(SceTouchReport=0x10) = 0x90 bytes.
const TOUCH_DATA_SIZE: usize = 0x90;

/// Byte offset of `SceTouchReport[i]` within a `SceTouchData` (past the 16-byte
/// timeStamp/status/reportNum header).
const REPORT_BASE: usize = 16;
/// `sizeof(SceTouchReport)`: id(1) force(1) x(2) y(2) reserved[8] info(2).
const REPORT_SIZE: usize = 0x10;

/// Size of one `SceTouchPanelInfo`: 8 SceInt16 area/display bounds + minForce/maxForce
/// (u8 each) + reserved[30] = 0x30 bytes.
const PANEL_INFO_SIZE: usize = 0x30;

/// Upper bound on how many history samples we will materialise for one call, so a
/// bogus `nBufs` cannot ask for an unbounded write. The real panel keeps 64 internal
/// samples; a title asks for a handful.
const MAX_BUFS: u32 = 64;

/// Fill `nbufs` back-to-back `SceTouchData` samples at `data` from the world's
/// current touch frame for `port`, each stamped with the current time, and return
/// the count written (at least 1) - the "buffers count" both `sceTouchRead` and
/// `sceTouchPeek` are documented to return.
fn fill_touch(ctx: &mut GuestCtx, st: &mut VitaState, port: u32, data: u32, nbufs: u32, peek: bool) -> i32 {
    let ts = st.guest_mono_us();
    let touch = st.world.poll_touch(port);
    let points = touch.active();
    // Diagnostic (`RUST_LOG=vitaslop::input=trace`, `VITASLOP_LOG` in the browser): the
    // touch sample the guest was handed, at the moment it asked for it.
    //
    // The twin of the pad's trace in `ctrl.rs`, and the only way to tell "the scripted
    // tap never reached the guest" from "it reached the guest and the guest ignored it".
    // Those have nothing in common as bugs, and a front end that simply does not respond
    // looks exactly the same either way - which is how a browser run replaying the same
    // input script as a working native run sat on one menu for fifty thousand frames.
    if tracing::enabled!(target: "vitaslop::input", tracing::Level::TRACE) {
        tracing::trace!(
            target: "vitaslop::input",
            "touch poll port {port}: {} point(s){} at t={ts}us, {nbufs} buffer(s) asked",
            points.len(),
            points
                .iter()
                .map(|p| format!(" ({},{}) force {}", p.x, p.y, p.force))
                .collect::<String>(),
        );
    }
    // The panel reports at most report[8]; a world should never exceed that, but clamp
    // defensively so a bad frame cannot overrun the fixed report array.
    let report_count = points.len().min(8);
    let ids = panel_ids(st, port, &points[..report_count]);
    // Force is OPT-IN per port: without `sceTouchEnableTouchForce` the panel reports 0.
    let force_on = st.touch.force.get(port as usize).copied().unwrap_or(false);
    let mut now = [0u8; TOUCH_DATA_SIZE];
    now[0..8].copy_from_slice(&ts.to_le_bytes());
    now[12..16].copy_from_slice(&(report_count as u32).to_le_bytes());
    for (j, p) in points.iter().take(report_count).enumerate() {
        let off = REPORT_BASE + j * REPORT_SIZE;
        now[off] = ids[j];
        now[off + 1] = if force_on { p.force } else { 0 };
        now[off + 2..off + 4].copy_from_slice(&p.x.to_le_bytes());
        now[off + 4..off + 6].copy_from_slice(&p.y.to_le_bytes());
    }
    // >>> ONE BUFFER PER PANEL SAMPLE SINCE THE LAST READ, OLDEST FIRST - not `nBufs` copies of
    // this one. The panel samples at 60 Hz and a read returns what it took since the previous
    // read, each sample with its own timestamp. MEASURED: a pool title reads 4 buffers every
    // ~66 ms and drives its aim and power meter off the movement BETWEEN them; four identical
    // samples with one timestamp is a finger that never moved, and every drag was ignored.
    //
    // This host knows the contact only as it is NOW (input changes at frame boundaries), so
    // the earlier samples of the window carry the last sample the guest was handed, restamped
    // at their own panel times, and the newest carries the current contact.
    let slot = port as usize % 2;
    let n = match &st.touch.last[slot] {
        Some((last_ts, _)) => {
            let periods = ts.saturating_sub(*last_ts) / PANEL_PERIOD_US;
            (periods.max(1) as u32).min(nbufs.clamp(1, MAX_BUFS))
        }
        None => 1,
    };
    // >>> A PEEK FILLS EVERY BUFFER IT ASKS FOR. `sceTouchPeek` does not consume: like the pad's
    // peek it copies the newest `nBufs` samples of the panel's ring, so every slot the title
    // asked for is a real sample. Filling only the window since the last call left the rest of
    // the title's buffer as whatever its stack held. MEASURED on an action title: it peeks 16
    // buffers per panel from three threads and walks them into the gesture library, so stale
    // stack read as 22-24 phantom fingers on a title screen nobody touched. The slots older
    // than the window carry the contact the guest last saw, on earlier panel periods.
    let n = if peek { nbufs.clamp(1, MAX_BUFS).max(n) } else { n };
    if data != 0 {
        let prev = st.touch.last[slot].as_ref().map(|(_, b)| b.clone());
        for i in 0..n {
            let newest = i + 1 == n;
            let mut buf = match (&prev, newest) {
                (Some(p), false) => {
                    let mut b = [0u8; TOUCH_DATA_SIZE];
                    b.copy_from_slice(&p[..TOUCH_DATA_SIZE]);
                    b
                }
                _ => now,
            };
            let at = ts.saturating_sub(PANEL_PERIOD_US * u64::from(n - 1 - i));
            buf[0..8].copy_from_slice(&at.to_le_bytes());
            ctx.write_bytes(data + i * TOUCH_DATA_SIZE as u32, &buf);
        }
    }
    st.touch.last[slot] = Some((ts, now.to_vec()));
    n as i32
}

/// The panel's sampling period: 60 samples a second.
const PANEL_PERIOD_US: u64 = 16_667;

/// The panel's id for each of `points`: the id its contact got when it touched down, or a FRESH
/// one (a counter wrapping at 128) for a contact that was not down at the last sample.
///
/// The panel does not report a slot index: every new finger gets a new id, stable while it is
/// held, and a UI that keys contacts by id sees a press as an id it has not seen before. Every
/// host source here names a lone finger id 0, so to such a UI a second tap looked like the first
/// finger had never lifted. (A retail title's touch layer, read off its code, keys its contact
/// table by exactly this byte.)
fn panel_ids(st: &mut VitaState, port: u32, points: &[crate::world::TouchPoint]) -> [u8; 8] {
    let mut ids = [0u8; 8];
    let Some(prev) = st.touch.contacts.get(port as usize).cloned() else {
        return ids;
    };
    let mut now = Vec::with_capacity(points.len());
    for (j, p) in points.iter().enumerate() {
        let id = match prev.iter().find(|(w, _)| *w == p.id) {
            Some(&(_, id)) => id,
            None => {
                let id = st.touch.next_id;
                st.touch.next_id = (id + 1) & 0x7f;
                id
            }
        };
        ids[j] = id;
        now.push((p.id, id));
    }
    st.touch.contacts[port as usize] = now;
    ids
}

/// Front-panel port (SCE_TOUCH_PORT_FRONT). The back panel is port 1.
const PORT_FRONT: u32 = 0;

/// The inclusive maximum active-area Y for `port`. The panels differ only here: X runs
/// 0..1919 on both, the front panel is the full 0..1087 and the smaller back panel stops
/// at 889. Shared with [`super::gesture`], which needs the same extent to spell "the
/// whole panel" for a recognizer created without a rectangle.
pub(super) fn max_active_y(port: u32) -> i16 {
    if port == PORT_FRONT { 1087 } else { 889 }
}

/// The inclusive maximum active-area X, the same for both panels.
pub(super) const MAX_ACTIVE_X: i16 = 1919;

/// Fill one `SceTouchPanelInfo` (0x30 bytes) for `port`.
///
/// The active-area range we report is deliberately the SAME coordinate space our
/// `sceTouchRead`/`sceTouchPeek` samples emit (front 0..1919 x 0..1087, twice the
/// 960x544 screen; back 0..1919 x 0..889), so a title mapping a touch report through
/// `(coord - minAa) / (maxAa - minAa) * (maxDisp - minDisp)` lands exactly on the
/// screen pixel we intend. The display range is the physical 0..1919 x 0..1087 both
/// panels project onto. Reporting a zeroed struct (the un-implemented fall-through)
/// would give `maxAa - minAa == 0` and a divide-by-zero in that mapping, which is why
/// this is filled explicitly rather than left to the default `ret(0)`.
fn panel_info_bytes(port: u32) -> [u8; PANEL_INFO_SIZE] {
    // Active-area Y extent differs per panel; X and the display extent match.
    let max_aa_y: i16 = max_active_y(port);
    let mut buf = [0u8; PANEL_INFO_SIZE];
    let mut put = |off: usize, v: i16| buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    put(0x00, 0); // minAaX
    put(0x02, 0); // minAaY
    put(0x04, MAX_ACTIVE_X); // maxAaX
    put(0x06, max_aa_y); // maxAaY
    put(0x08, 0); // minDispX
    put(0x0a, 0); // minDispY
    put(0x0c, 1919); // maxDispX
    put(0x0e, 1087); // maxDispY
    buf[0x10] = 0; // minForce
    buf[0x11] = 128; // maxForce (matches the report force we emit)
    buf
}

/// int sceTouchGetPanelInfo(SceUInt32 port, SceTouchPanelInfo *pPanelInfo)
/// Report the panel's active area / display extent / force range so the title can map
/// raw touch samples to screen coordinates. See [`panel_info_bytes`].
#[hostcall]
pub(super) fn get_panel_info(ctx: &mut GuestCtx, _st: &mut VitaState, port: u32, info: Ptr) -> i32 {
    if !info.is_null() {
        ctx.write_bytes(info.addr(), &panel_info_bytes(port));
    }
    0
}

/// `SCE_TOUCH_ERROR_INVALID_ARG`: a port outside the two panels.
const SCE_TOUCH_ERROR_INVALID_ARG: i32 = 0x8035_0001u32 as i32;

/// int sceTouchSetSamplingState(SceUInt32 port, SceTouchSamplingState state)
///
/// STOP(0) / START(1) for one panel. Recorded so [`get_sampling_state`] reads back what
/// the title set; the panels here always deliver a sample, so this does not gate
/// `sceTouchRead`/`sceTouchPeek` - see [`TouchState`].
#[hostcall]
pub(super) fn set_sampling_state(st: &mut VitaState, port: u32, state: u32) -> i32 {
    match st.touch.sampling.get_mut(port as usize) {
        Some(slot) => {
            *slot = state;
            0
        }
        None => SCE_TOUCH_ERROR_INVALID_ARG,
    }
}

/// int sceTouchGetSamplingState(SceUInt32 port, SceTouchSamplingState *pState)
///
/// The read-back of [`set_sampling_state`]. A port with no panel behind it is an
/// argument error rather than a state, which is the answer the caller can act on.
#[hostcall]
pub(super) fn get_sampling_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    port: u32,
    out: Ptr,
) -> i32 {
    // One expression, no early return: a `#[hostcall]` body cannot `return`.
    match st.touch.sampling.get(port as usize) {
        Some(&state) => {
            if !out.is_null() {
                ctx.write_u32(out.addr(), state);
            }
            0
        }
        None => SCE_TOUCH_ERROR_INVALID_ARG,
    }
}

/// int sceTouchRead(SceUInt32 port, SceTouchData *pData, SceUInt32 nBufs)
///
/// The blocking read: it parks on the panel's sampling grid, exactly as the pad's
/// blocking read does (see [`super::ctrl::read_buffer_positive`]). Serving it
/// immediately left a dedicated touch thread with nothing pacing it before the
/// first display flip, so it could burn whole scheduler quanta while loading.
/// The sample is filled and the result written BEFORE parking, because a woken
/// thread resumes inside the call with the registers it parked with. The
/// run-to-completion host has no scheduler to park against and keeps continuing;
/// `sceTouchPeek` is the polling form and never parks. A panel's sample for the
/// current period is available immediately; only a repeat blocking read of the
/// same panel inside that period waits for the next sample, so reading the front
/// and back panels in one update never parks twice.
pub(super) fn read(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let (port, data, nbufs) = (ctx.arg(0), ctx.arg(1), ctx.arg(2));
    if port > 1 {
        ctx.ret(SCE_TOUCH_ERROR_INVALID_ARG as u32);
        return SvcOutcome::Continue;
    }
    let n = fill_touch(ctx, st, port, data, nbufs, false);
    ctx.ret(n as u32);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    let period = st.now_us() / PANEL_PERIOD_US;
    let repeat = st.touch.last_blocking_read_period[port as usize].is_some_and(|last| last >= period);
    if !repeat {
        st.touch.last_blocking_read_period[port as usize] = Some(period);
        return SvcOutcome::Continue;
    }
    // The park wakes into the next period and claims it, so a tight loop on one
    // panel runs at the panel rate, not twice it.
    st.touch.last_blocking_read_period[port as usize] = Some(period + 1);
    st.vblank_park(1, PANEL_PERIOD_US);
    SvcOutcome::Block
}

/// int sceTouchEnableTouchForce(SceUInt32 port)
/// Switch on the FORCE byte of `port`'s reports; until then it reads 0 (see `fill_touch`).
#[hostcall]
pub(super) fn enable_touch_force(_ctx: &mut GuestCtx, st: &mut VitaState, port: u32) -> i32 {
    match st.touch.force.get_mut(port as usize) {
        Some(on) => {
            *on = true;
            0
        }
        None => SCE_TOUCH_ERROR_INVALID_ARG,
    }
}

/// int sceTouchDisableTouchForce(SceUInt32 port)
/// Switch the FORCE byte of `port`'s reports back off, the counterpart of
/// [`enable_touch_force`]; the other panel keeps its own setting.
#[hostcall]
pub(super) fn disable_touch_force(_ctx: &mut GuestCtx, st: &mut VitaState, port: u32) -> i32 {
    match st.touch.force.get_mut(port as usize) {
        Some(on) => {
            *on = false;
            0
        }
        None => SCE_TOUCH_ERROR_INVALID_ARG,
    }
}

/// int sceTouchPeek(SceUInt32 port, SceTouchData *pData, SceUInt32 nBufs)
/// The non-blocking poll: the newest `nBufs` samples, every slot filled (see `fill_touch`).
#[hostcall]
pub(super) fn peek(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _port: u32,
    data: Ptr,
    nbufs: u32,
) -> i32 {
    if _port > 1 {
        SCE_TOUCH_ERROR_INVALID_ARG
    } else {
        fill_touch(ctx, st, _port, data.addr(), nbufs, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{DeterministicWorld, TouchPoint};

    fn finger(id: u8) -> TouchPoint {
        TouchPoint {
            id,
            force: 128,
            x: 960,
            y: 360,
        }
    }

    /// A world whose front panel and clock are whatever the test last set.
    struct Panel(std::sync::Arc<std::sync::Mutex<(crate::world::TouchFrame, u64)>>);
    impl crate::world::World for Panel {
        fn monotonic_us(&mut self) -> u64 {
            self.0.lock().unwrap().1
        }
        fn wall_us(&mut self) -> u64 {
            0
        }
        fn poll_ctrl(&mut self, _port: u32) -> crate::world::CtrlFrame {
            crate::world::CtrlFrame::default()
        }
        fn fill_random(&mut self, _buf: &mut [u8]) {}
        fn poll_touch(&mut self, port: u32) -> crate::world::TouchFrame {
            if port == 0 { self.0.lock().unwrap().0 } else { Default::default() }
        }
    }

    /// A read reports one buffer per panel sample since the last read (at most `nBufs`),
    /// oldest first, each at its own time: the earlier ones where the finger last was, the
    /// newest where it is now. Not `nBufs` copies of one sample at one time.
    #[test]
    fn a_read_reports_the_samples_since_the_last_read() {
        use crate::world::TouchFrame;
        let shared = std::sync::Arc::new(std::sync::Mutex::new((TouchFrame::default(), 1_000_000u64)));
        let mut st = VitaState::new(0, 0x1000, Box::new(Panel(shared.clone())));
        let set = |x: u16, t: u64| {
            let mut f = TouchFrame::default();
            f.points[0] = finger(0);
            f.points[0].x = x;
            f.count = 1;
            *shared.lock().unwrap() = (f, t);
        };
        let mut mem = vec![0u8; 0x1000];
        let mut regs = [0u32; vitaslop_transpiler::abi::REG_COUNT];
        let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
        let mut slice = crate::host_calls::SliceMemory(&mut mem);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
        let x_of = |ctx: &mut GuestCtx, i: u32| ctx.read_u16(0x100 + i * TOUCH_DATA_SIZE as u32 + 16 + 2);
        let t_of = |ctx: &mut GuestCtx, i: u32| {
            let a = 0x100 + i * TOUCH_DATA_SIZE as u32;
            u64::from(ctx.read_u32(a)) | (u64::from(ctx.read_u32(a + 4)) << 32)
        };
        set(100, 1_000_000);
        assert_eq!(fill_touch(&mut ctx, &mut st, 0, 0x100, 4, false), 1, "the first read has one sample");
        // Four panel periods later the finger is at 300: four buffers, oldest first.
        set(300, 1_000_000 + 4 * PANEL_PERIOD_US + 10);
        assert_eq!(fill_touch(&mut ctx, &mut st, 0, 0x100, 4, false), 4);
        assert_eq!([x_of(&mut ctx, 0), x_of(&mut ctx, 2), x_of(&mut ctx, 3)], [100, 100, 300]);
        assert!(t_of(&mut ctx, 0) < t_of(&mut ctx, 1) && t_of(&mut ctx, 2) < t_of(&mut ctx, 3));
        assert_eq!(t_of(&mut ctx, 3), 1_000_000 + 4 * PANEL_PERIOD_US + 10);
        // Ten periods later, asking for 4: capped at 4.
        set(300, 1_000_000 + 14 * PANEL_PERIOD_US);
        assert_eq!(fill_touch(&mut ctx, &mut st, 0, 0x100, 4, false), 4);
        // A read inside one period still returns one sample.
        assert_eq!(fill_touch(&mut ctx, &mut st, 0, 0x100, 4, false), 1);
    }

    /// A peek fills EVERY buffer it asks for - the newest `nBufs` samples, oldest first - so no
    /// slot of the title's buffer is left as stack; the newest is the current contact.
    #[test]
    fn a_peek_fills_every_buffer_it_asks_for() {
        use crate::world::TouchFrame;
        let shared = std::sync::Arc::new(std::sync::Mutex::new((TouchFrame::default(), 1_000_000u64)));
        let mut st = VitaState::new(0, 0x2000, Box::new(Panel(shared.clone())));
        let mut mem = vec![0xa5u8; 0x2000];
        let mut regs = [0u32; vitaslop_transpiler::abi::REG_COUNT];
        let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
        let mut slice = crate::host_calls::SliceMemory(&mut mem);
        let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
        assert_eq!(fill_touch(&mut ctx, &mut st, 0, 0x100, 16, true), 16);
        let mut last_t = 0;
        for i in 0..16u32 {
            let a = 0x100 + i * TOUCH_DATA_SIZE as u32;
            assert_eq!(ctx.read_u32(a + 12), 0, "slot {i}: no finger is down, so no reports");
            let t = u64::from(ctx.read_u32(a)) | (u64::from(ctx.read_u32(a + 4)) << 32);
            assert!(t > last_t, "slot {i}: oldest first");
            last_t = t;
        }
        assert_eq!(last_t, 1_000_000, "the newest slot is now");
    }

    /// A held finger keeps its id; a lift and a new touch get a NEW id even when the host names
    /// both fingers 0; two fingers down at once get two ids; the counter wraps at 128.
    #[test]
    fn every_new_contact_gets_a_fresh_id() {
        let mut st = VitaState::new(0, 0x100, Box::new(DeterministicWorld::default()));
        assert_eq!(panel_ids(&mut st, 0, &[finger(0)])[0], 0);
        assert_eq!(panel_ids(&mut st, 0, &[finger(0)])[0], 0, "held");
        panel_ids(&mut st, 0, &[]);
        assert_eq!(
            panel_ids(&mut st, 0, &[finger(0)])[0],
            1,
            "a second tap is a new contact"
        );
        assert_eq!(panel_ids(&mut st, 0, &[finger(0), finger(1)])[..2], [1, 2]);
        // The back panel tracks its own contacts.
        assert_eq!(panel_ids(&mut st, 1, &[finger(0)])[0], 3);
        st.touch.next_id = 127;
        panel_ids(&mut st, 0, &[]);
        assert_eq!(panel_ids(&mut st, 0, &[finger(0)])[0], 127);
        panel_ids(&mut st, 0, &[]);
        assert_eq!(panel_ids(&mut st, 0, &[finger(0)])[0], 0, "wraps at 128");
    }

    /// The blocking read parks until the next panel sample; the polling peek and a
    /// run-to-completion host do not. A dedicated touch thread looping on the read
    /// otherwise has nothing pacing it before the first display flip.
    #[test]
    fn a_blocking_read_parks_until_the_next_panel_sample() {
        let shared = std::sync::Arc::new(std::sync::Mutex::new((
            crate::world::TouchFrame::default(),
            1_000_000u64,
        )));
        let mut st = VitaState::new(0, 0x1000, Box::new(Panel(shared.clone())));
        st.set_preemptive(true);
        let mut mem = vec![0u8; 0x1000];
        let run = |mem: &mut [u8], st: &mut VitaState, nid: u32, port: u32, nbufs: u32| {
            let mut regs = [0u32; 16];
            regs[..3].copy_from_slice(&[port, 0x100, nbufs]);
            regs[13] = 0xF00;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0] as i32)
        };
        let stamp = |mem: &[u8]| u64::from_le_bytes(mem[0x100..0x108].try_into().unwrap());

        // Both panels' samples for the current period are available: reading
        // the front and back panels in one update does not park.
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 0, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, 1);
        assert_eq!(stamp(&mem), 0);
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 1, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, 1);

        // A repeat blocking read of one panel inside its period parks to the
        // first panel edge strictly after now.
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 0, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Block), "the blocking read parks");
        assert_eq!(n, 1);
        st.advance_time_to(PANEL_PERIOD_US - 1);
        assert!(st.take_wakes().is_empty(), "not woken before the panel edge");
        st.advance_time_to(PANEL_PERIOD_US);
        assert_eq!(st.take_wakes().len(), 1, "woken at the panel edge");

        // The park claimed the period it woke into: a tight loop on one panel
        // parks again at once, running at the panel rate, not twice it.
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 0, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Block));
        assert_eq!(n, 1);
        assert_eq!(stamp(&mem), PANEL_PERIOD_US);
        st.advance_time_to(2 * PANEL_PERIOD_US);
        assert_eq!(st.take_wakes().len(), 1);

        // A read in a later period than the last one claimed is available at
        // once, as a frame-paced title's once-per-frame read is.
        st.advance_time_to(4 * PANEL_PERIOD_US);
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 0, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, 1);
        assert_eq!(stamp(&mem), 4 * PANEL_PERIOD_US);

        // A port with no panel behind it is refused without parking.
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 2, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, SCE_TOUCH_ERROR_INVALID_ARG);

        // sceTouchPeek is the polling form: it fills every buffer and continues,
        // and refuses a port with no panel behind it like the read does.
        let (outcome, n) = run(&mut mem, &mut st, 0xFF08_2DF0, 0, 4);
        assert!(matches!(outcome, crate::SvcOutcome::Continue), "peek does not park");
        assert_eq!(n, 4);
        let (outcome, n) = run(&mut mem, &mut st, 0xFF08_2DF0, 2, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, SCE_TOUCH_ERROR_INVALID_ARG);

        // A run-to-completion host has no scheduler to park against, even on a
        // repeat read inside one period.
        let mut st = VitaState::new(0, 0x1000, Box::new(Panel(shared)));
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 0, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, 1);
        let (outcome, n) = run(&mut mem, &mut st, 0x169A_1D58, 0, 1);
        assert!(matches!(outcome, crate::SvcOutcome::Continue));
        assert_eq!(n, 1);
    }

    #[test]
    fn disabling_touch_force_zeroes_the_force_byte_again() {
        // sceTouchDisableTouchForce, dispatched by raw NID beside the
        // implemented sceTouchEnableTouchForce: force is opt-in per port,
        // and disabling the port returns its reports to force 0.
        let shared = std::sync::Arc::new(std::sync::Mutex::new((
            {
                let mut f = crate::world::TouchFrame::default();
                f.points[0] = finger(0);
                f.count = 1;
                f
            },
            1_000_000u64,
        )));
        let mut st = VitaState::new(0, 0x1000, Box::new(Panel(shared)));
        let mut mem = vec![0u8; 0x1000];
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
            regs[13] = 0xF00;
            let mut vfp = [0u32; crate::host_calls::VFP_ARG_COUNT];
            let mut slice = crate::host_calls::SliceMemory(mem);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, 0);
            let outcome = super::super::dispatch(0, nid, &mut ctx, &mut st);
            assert!(
                matches!(outcome, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            ctx.regs[0] as i32
        };
        // sceTouchRead(front, 0x100, 1): force starts opted out.
        let force = |mem: &mut [u8], run: &mut dyn FnMut(&mut [u8], u32, [u32; 4]) -> i32| {
            assert_eq!(run(mem, 0x169A_1D58, [0, 0x100, 1, 0]), 1);
            mem[0x100 + REPORT_BASE + 1]
        };
        assert_eq!(force(&mut mem, &mut run), 0);
        // sceTouchEnableTouchForce(front), then the report carries force.
        assert_eq!(run(&mut mem, 0xB183_70C2, [0, 0, 0, 0]), 0);
        assert_eq!(force(&mut mem, &mut run), 128);
        // Disabling the other panel leaves the front one on.
        assert_eq!(run(&mut mem, 0x4119_4411, [1, 0, 0, 0]), 0);
        assert_eq!(force(&mut mem, &mut run), 128);
        // sceTouchDisableTouchForce(front): back to force 0, and disabling
        // an already-off port still succeeds.
        assert_eq!(run(&mut mem, 0x4119_4411, [0, 0, 0, 0]), 0);
        assert_eq!(force(&mut mem, &mut run), 0);
        assert_eq!(run(&mut mem, 0x4119_4411, [0, 0, 0, 0]), 0);
        // A port with no panel behind it is refused, as enabling it is.
        let invalid = 0x8035_0001u32 as i32;
        assert_eq!(run(&mut mem, 0x4119_4411, [2, 0, 0, 0]), invalid);
        assert_eq!(run(&mut mem, 0xB183_70C2, [2, 0, 0, 0]), invalid);
    }
}
