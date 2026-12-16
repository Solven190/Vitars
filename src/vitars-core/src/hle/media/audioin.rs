//! SceAudioIn: the console's microphone, in a SILENT ROOM.
//!
//! # Why a silent microphone rather than an absent or a muted one
//! A Vita has a built-in microphone, so "there is no such device" is not a state this
//! API can report - it has no not-mounted error, unlike [`crate::vita::camera`]. Nothing
//! here opens a host capture device - the same boundary [`crate::vita::net`] draws, and
//! for the same reason: a run has to be reproducible from its own inputs, and a room's
//! noise is not one of them.
//!
//! So a port really opens, `sceAudioInInput` really delivers a grain, and the grain is
//! DIGITAL SILENCE - what a working microphone records in a quiet room. [`report_silent`]
//! says so out loud the first time, because a title that is listening for the player
//! deserves to have that visible in the log rather than inferred from a voice command that
//! never registers.
//!
//! >>> THE INPUT IS NOT MUTED, because a console's is not by default. This used to answer
//! >>> MUTED, and a title that waits for the microphone to be usable before it opens a port
//! >>> polled `sceAudioInGetStatus` for the rest of the run: MEASURED, 716 million calls in
//! >>> 5,000 frames (~140,000 a frame) from one thread that never reached its capture loop.
//!
//! # The pacing is the part that is easy to get wrong
//! On hardware `sceAudioInInput` BLOCKS until a grain has been captured, so a capture
//! loop built on it runs at the input's own rate whatever else it does. Returning
//! instantly would let that loop free-run - the same defect the pad's
//! `sceCtrlReadBufferPositive` had, where a non-blocking read turned a title's update
//! loop into a spin. So this parks the caller for the grain's own duration, exactly as
//! [`crate::vita::audio::out_output`] does on the output side.

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;

/// `SceAudioInErrorCode` values this surface uses, from `psp2/audioin.h`.
const SCE_AUDIO_IN_ERROR_INVALID_PORT: i32 = 0x8026_0101u32 as i32;
const SCE_AUDIO_IN_ERROR_INVALID_SIZE: i32 = 0x8026_0102u32 as i32;
const SCE_AUDIO_IN_ERROR_INVALID_SAMPLE_FREQ: i32 = 0x8026_0103u32 as i32;
const SCE_AUDIO_IN_ERROR_INVALID_POINTER: i32 = 0x8026_0105u32 as i32;
const SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE: i32 = 0x8026_0104u32 as i32;
const SCE_AUDIO_IN_ERROR_INVALID_PORT_PARAM: i32 = 0x8026_0106u32 as i32;

/// The sample rates `SceAudioIn` accepts. A title that asks for anything else has a bug
/// hardware would tell it about, so this refuses rather than quietly resampling nothing.
const VALID_FREQS: [i32; 3] = [16_000, 48_000, 8_000];

/// int sceAudioInOpenPort(SceAudioInPortType portType, int grain, int freq,
///                        SceAudioInParam param)
///
/// The parameters are really validated, because they are the one thing here that can be
/// wrong independently of the missing capture: a bad grain or rate is a caller bug and
/// hardware says so. `portType` is not checked - VOICE (0) and RAW (2) both exist, and
/// they differ in the processing applied to a signal there is none of.
#[hostcall]
pub(super) fn in_open_port(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    ty: i32,
    grain: i32,
    freq: i32,
    param: i32,
) -> i32 {
    open_port(st, ty, grain, freq, param, false)
}

/// int sceAudioInOpenPortForDiag(SceAudioInPortType port_type, int grain,
///                               int freq, SceAudioInParam param)
///
/// The diagnostic entry point: the same work as [`in_open_port`], except it
/// also accepts the DIAG profile (14) without validating its grain or rate -
/// both are still stored in the port configuration. The format parameter
/// and every other profile keep the normal validation, so a voice or raw
/// port opened here is refused exactly as the normal entry point refuses it.
#[hostcall]
pub(super) fn in_open_port_for_diag(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    ty: i32,
    grain: i32,
    freq: i32,
    param: i32,
) -> i32 {
    open_port(st, ty, grain, freq, param, true)
}

fn open_port(st: &mut VitaState, ty: i32, grain: i32, freq: i32, param: i32, diag: bool) -> i32 {
    // The diagnostic profile is accepted only through the diagnostic entry
    // point, and only there are its grain and rate left unvalidated.
    let diag_profile = diag && ty == 14;
    if !matches!(ty, 0 | 2) && !diag_profile {
        SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE
    } else if param != 0 {
        SCE_AUDIO_IN_ERROR_INVALID_PORT_PARAM
    } else if !diag_profile && (grain <= 0 || grain > 16384) {
        SCE_AUDIO_IN_ERROR_INVALID_SIZE
    } else if !diag_profile && !VALID_FREQS.contains(&freq) {
        SCE_AUDIO_IN_ERROR_INVALID_SAMPLE_FREQ
    } else {
        // Stored as handed over, bounded only where an unvalidated value
        // would otherwise size a capture allocation: a diagnostic grain
        // outside the stored range captures that many samples of silence,
        // and a non-positive rate paces nothing and starts no host capture.
        let stored_grain = grain.clamp(0, 1_048_576) as u32;
        let stored_freq = freq.max(0) as u32;
        let port = st.audio_state.in_open(stored_grain, stored_freq);
        if stored_freq > 0 {
            st.world.mic_port_opened(port, stored_freq);
        }
        port
    }
}

/// int sceAudioInReleasePort(int port)
#[hostcall]
pub(super) fn in_release_port(_ctx: &mut GuestCtx, st: &mut VitaState, port: i32) -> i32 {
    let freq = st.audio_state.in_format(port).map(|(_, freq)| freq);
    if st.audio_state.in_close(port) {
        if let Some(freq) = freq {
            st.world.mic_port_closed(port, freq);
        }
        0
    } else {
        SCE_AUDIO_IN_ERROR_INVALID_PORT
    }
}

/// int sceAudioInInput(int port, void *destPtr)
/// int sceAudioInInputWithInputDeviceState(int port, void *dest_ptr,
///                                         int *input_device_state)
///
/// The second form additionally reports a temporary input-route change, but
/// only on a port with device-state reporting enabled, such as the camera
/// profile; for other profiles FW 3.60 does not access the state pointer.
/// No camera port can exist here - [`open_port`] accepts only the voice, raw
/// and diagnostic profiles - so on every port this run can open the second
/// form is exactly the first, state pointer untouched, and both share this
/// handler so they cannot drift.
///
/// Fill one grain and block for its duration. The buffer is S16 MONO - the one input
/// format the API defines (`SCE_AUDIO_IN_PARAM_FORMAT_S16_MONO`) - so a grain is
/// `grain * 2` bytes.
///
/// The buffer is WRITTEN rather than left alone. A caller that ignores the return code
/// would otherwise process whatever the buffer already held as if it were freshly
/// captured audio, which is worse than silence: on a reused buffer it is the previous
/// grain, played back forever.
pub(super) fn in_input(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let (port, dest) = (ctx.arg(0) as i32, ctx.arg(1));
    let Some((grain, freq)) = st.audio_state.in_format(port) else {
        ctx.ret(SCE_AUDIO_IN_ERROR_INVALID_PORT as u32);
        return SvcOutcome::Continue;
    };
    if dest == 0 {
        ctx.ret(SCE_AUDIO_IN_ERROR_INVALID_POINTER as u32);
        return SvcOutcome::Continue;
    }
    let active = st.world.mic_active();
    let samples = if active {
        st.world.poll_mic(port, grain as usize, freq)
    } else {
        Vec::new()
    };
    let mut buf = vec![0u8; grain as usize * 2];
    for (i, sample) in samples.iter().take(grain as usize).enumerate() {
        buf[i * 2..i * 2 + 2].copy_from_slice(&sample.to_le_bytes());
    }
    ctx.write_bytes(dest, &buf);
    ctx.ret(0);
    // Park only for the part of the grain that has not been captured yet:
    // samples already in the host ring have waited their turn, and parking
    // for them again would add a grain of latency on every read. A muted
    // microphone delivers a full grain of silence at the same rate.
    let delivered = samples.len().min(grain as usize) as u64;
    let paced_us = if freq > 0 {
        ((u64::from(grain) - delivered) * 1_000_000) / u64::from(freq)
    } else {
        0
    };
    if paced_us > 0 && st.is_preemptive() {
        st.sleep_park(paced_us);
        SvcOutcome::Block
    } else {
        SvcOutcome::Continue
    }
}

/// int sceAudioInGetAdopt(SceAudioInPortType portType)
///
/// Only VOICE (0) and RAW (2) are accepted; the type is validated but
/// does not otherwise affect the result, which is whether this process
/// owns an input port, read off the same table the open and release
/// calls maintain.
#[hostcall]
pub(super) fn in_get_adopt(_ctx: &mut GuestCtx, st: &mut VitaState, ty: i32) -> i32 {
    if matches!(ty, 0 | 2) {
        i32::from(st.audio_state.in_owns_port())
    } else {
        SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE
    }
}

/// int sceAudioInGetStatus(int select)
///
/// `select` is `SCE_AUDIO_IN_GETSTATUS_MUTE` (1): 0, NOT muted - a console's default, and the
/// state [`in_input`]'s paced silence describes. See the module notes for what answering muted
/// cost.
pub(super) fn in_get_status(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    if ctx.arg(0) as i32 == 1 && !st.world.mic_active() {
        ctx.ret(1);
        if st.is_preemptive() {
            st.park_for_us(2_000);
            SvcOutcome::Block
        } else {
            SvcOutcome::Continue
        }
    } else {
        ctx.ret(0);
        SvcOutcome::Continue
    }
}

/// int sceAudioInGetMicGain(int port)
///
/// The mic-gain value stored for the port, sign-extended from the 16 bits
/// [`in_set_mic_gain`] kept. A handle that is not an open port of this process
/// is `SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE`, the answer the published header
/// gives for both halves of the pair.
#[hostcall]
pub(super) fn in_get_mic_gain(_ctx: &mut GuestCtx, st: &mut VitaState, port: i32) -> i32 {
    st.audio_state
        .in_mic_gain(port)
        .unwrap_or(SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE)
}

/// int sceAudioInSetMicGain(int port, int gain)
///
/// Store the low 16 bits of `gain` for the port. The field starts at 0x1060
/// when the port opens and nothing else in SceAudioin reads it, so this is
/// bookkeeping a title can read back, not a change to the captured signal.
#[hostcall]
pub(super) fn in_set_mic_gain(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    port: i32,
    gain: i32,
) -> i32 {
    if st.audio_state.in_set_mic_gain(port, gain) {
        0
    } else {
        SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE
    }
}

/// int sceAudioInGetInput(void)
///
/// The current input route: -1 (`SCE_AUDIO_IN_INPUT_MODE_NONE`) until
/// [`in_select_input`] records one, as after initialization on FW 3.60.
#[hostcall]
pub(super) fn in_get_input(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    st.audio_state.in_route()
}

/// int sceAudioInSelectInput(SceAudioInInputMode input_mode)
///
/// Record `input_mode` as the current input route. FW 3.60 does not
/// reject values outside `SceAudioInInputMode`: the worker records the
/// requested value but does not explicitly select an input source for
/// it, and this run's capture is the same silence on every route, so
/// recording is the whole observable effect. Selecting the route that
/// is already current succeeds, and a change is answered with the
/// modelled worker's success.
#[hostcall]
pub(super) fn in_select_input(_ctx: &mut GuestCtx, st: &mut VitaState, input_mode: i32) -> i32 {
    st.audio_state.in_select_route(input_mode);
    0
}

#[cfg(test)]
mod tests {
    use crate::host_calls::{GuestCtx, SliceMemory, VFP_ARG_COUNT, VitaState};
    use crate::world::DeterministicWorld;

    #[test]
    fn mic_gain_is_stored_per_port() {
        // sceAudioInGetMicGain / sceAudioInSetMicGain, dispatched by raw NID:
        // the field starts at 0x1060, stores the low 16 bits, and reads back
        // sign-extended; a port that is not open is refused.
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        let mut mem = vec![0u8; 4096];
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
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
        // sceAudioInOpenPort(VOICE, 256, 48000, 0), twice.
        let port = run(&mut mem, 0x39B5_0DC1, [0, 256, 48_000, 0]);
        let other = run(&mut mem, 0x39B5_0DC1, [0, 256, 48_000, 0]);
        assert!(port > 0 && other > 0 && port != other);
        // Fresh ports read the published initial value.
        assert_eq!(run(&mut mem, 0x8611_8097, [port as u32, 0, 0, 0]), 0x1060);
        assert_eq!(run(&mut mem, 0x8611_8097, [other as u32, 0, 0, 0]), 0x1060);
        // Only the low 16 bits are stored, sign-extended on the way out, and
        // the other port is untouched.
        assert_eq!(
            run(&mut mem, 0x0F34_DD73, [port as u32, 0x1234_8001, 0, 0]),
            0
        );
        assert_eq!(
            run(&mut mem, 0x8611_8097, [port as u32, 0, 0, 0]),
            0x8001u16 as i16 as i32
        );
        assert_eq!(run(&mut mem, 0x8611_8097, [other as u32, 0, 0, 0]), 0x1060);
        // A handle that is not an open port is refused both ways.
        let invalid = 0x8026_0104u32 as i32;
        assert_eq!(run(&mut mem, 0x8611_8097, [0x7FFF, 0, 0, 0]), invalid);
        assert_eq!(run(&mut mem, 0x0F34_DD73, [0x7FFF, 1, 0, 0]), invalid);
        // And so is a released port.
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [port as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x8611_8097, [port as u32, 0, 0, 0]), invalid);
    }

    #[test]
    fn diag_port_opens_without_grain_or_freq_validation() {
        // sceAudioInOpenPortForDiag, dispatched by raw NID: the diagnostic
        // profile (14) opens with grain/freq values the normal entry point
        // refuses, while other profiles keep the normal validation and a
        // bad format parameter or port type is still refused.
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        let mut mem = vec![0u8; 4096];
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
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
        // DIAG with a zero grain and rate opens, is owned, carries the
        // stored mic-gain field, captures an empty grain and releases.
        // The adopt query accepts only VOICE and RAW selectors.
        let diag = run(&mut mem, 0xC696_2E84, [14, 0, 0, 0]);
        assert!(diag > 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [0, 0, 0, 0]), 1);
        assert_eq!(
            run(&mut mem, 0x566A_C433, [14, 0, 0, 0]),
            0x8026_0104u32 as i32
        );
        assert_eq!(run(&mut mem, 0x8611_8097, [diag as u32, 0, 0, 0]), 0x1060);
        assert_eq!(run(&mut mem, 0x638A_DD2D, [diag as u32, 0x400, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [diag as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [0, 0, 0, 0]), 0);
        // Negative grain/rate are likewise not validated for DIAG, and a
        // capture on such a port answers instead of allocating for them.
        let neg = run(
            &mut mem,
            0xC696_2E84,
            [14, (-5i32) as u32, (-1i32) as u32, 0],
        );
        assert!(neg > 0);
        assert_eq!(run(&mut mem, 0x638A_DD2D, [neg as u32, 0x400, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [neg as u32, 0, 0, 0]), 0);
        // A DIAG port with a sane grain captures silence like any port.
        mem[0x400..0x400 + 512].fill(0xFF);
        let sane = run(&mut mem, 0xC696_2E84, [14, 256, 16_000, 0]);
        assert!(sane > 0);
        assert_eq!(run(&mut mem, 0x638A_DD2D, [sane as u32, 0x400, 0, 0]), 0);
        assert!(mem[0x400..0x400 + 512].iter().all(|&b| b == 0));
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [sane as u32, 0, 0, 0]), 0);
        // The format parameter and the port type are still validated.
        assert_eq!(
            run(&mut mem, 0xC696_2E84, [14, 256, 16_000, 1]),
            0x8026_0106u32 as i32
        );
        assert_eq!(
            run(&mut mem, 0xC696_2E84, [99, 256, 16_000, 0]),
            0x8026_0104u32 as i32
        );
        // Other profiles through the diagnostic entry point keep the
        // normal grain/rate validation, and open when valid.
        assert_eq!(
            run(&mut mem, 0xC696_2E84, [0, 0, 16_000, 0]),
            0x8026_0102u32 as i32
        );
        assert_eq!(
            run(&mut mem, 0xC696_2E84, [0, 256, 12_345, 0]),
            0x8026_0103u32 as i32
        );
        let voice = run(&mut mem, 0xC696_2E84, [0, 256, 16_000, 0]);
        assert!(voice > 0);
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [voice as u32, 0, 0, 0]), 0);
        // The normal entry point still refuses the diagnostic profile.
        assert_eq!(
            run(&mut mem, 0x39B5_0DC1, [14, 256, 16_000, 0]),
            0x8026_0104u32 as i32
        );
    }

    #[test]
    fn input_with_device_state_captures_without_writing_state() {
        // sceAudioInInputWithInputDeviceState, dispatched by raw NID: on a
        // port without device-state reporting it captures exactly as
        // sceAudioInInput does and does not access the state pointer, so a
        // sentinel there survives and even a null state pointer succeeds.
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        let mut mem = vec![0u8; 4096];
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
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
        // sceAudioInOpenPort(VOICE, 256, 16000, 0).
        let port = run(&mut mem, 0x39B5_0DC1, [0, 256, 16_000, 0]);
        assert!(port > 0);
        // One grain of silence lands in the destination; the state word
        // beside it keeps its sentinel.
        mem[0x400..0x400 + 512].fill(0xFF);
        mem[0x800..0x804].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        assert_eq!(
            run(&mut mem, 0x343E_8251, [port as u32, 0x400, 0x800, 0]),
            0
        );
        assert!(mem[0x400..0x400 + 512].iter().all(|&b| b == 0));
        assert_eq!(
            u32::from_le_bytes(mem[0x800..0x804].try_into().unwrap()),
            0x1122_3344
        );
        // The state pointer is not accessed, so null is accepted too.
        mem[0x400..0x400 + 512].fill(0xFF);
        assert_eq!(run(&mut mem, 0x343E_8251, [port as u32, 0x400, 0, 0]), 0);
        assert!(mem[0x400..0x400 + 512].iter().all(|&b| b == 0));
        // The plain capture form still answers on the same port.
        assert_eq!(run(&mut mem, 0x638A_DD2D, [port as u32, 0x400, 0, 0]), 0);
        // A port that is not open and a null destination are refused with
        // the same errors the plain capture form gives.
        assert_eq!(
            run(&mut mem, 0x343E_8251, [0x7FFF, 0x400, 0x800, 0]),
            0x8026_0101u32 as i32
        );
        assert_eq!(
            run(&mut mem, 0x343E_8251, [port as u32, 0, 0x800, 0]),
            0x8026_0105u32 as i32
        );
        // And so is a released port.
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [port as u32, 0, 0, 0]), 0);
        assert_eq!(
            run(&mut mem, 0x343E_8251, [port as u32, 0x400, 0x800, 0]),
            0x8026_0101u32 as i32
        );
    }

    #[test]
    fn input_route_is_recorded_and_read_back() {
        // sceAudioInGetInput / sceAudioInSelectInput, dispatched by raw
        // NID: no route is recorded after initialization (-1), selecting
        // a route records it (values outside SceAudioInInputMode are not
        // rejected), and reselecting the current route still succeeds.
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        let mut mem = vec![0u8; 4096];
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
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
        // SCE_AUDIO_IN_INPUT_MODE_NONE after initialization.
        assert_eq!(run(&mut mem, 0x0810_5392, [0, 0, 0, 0]), -1);
        // Built-in microphone (0), then reselecting it.
        assert_eq!(run(&mut mem, 0xA0EB_852F, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x0810_5392, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0xA0EB_852F, [0, 0, 0, 0]), 0);
        // Headset (1), Bluetooth (0x10) and Vita TV (0x20) routes.
        for route in [1, 0x10, 0x20] {
            assert_eq!(run(&mut mem, 0xA0EB_852F, [route as u32, 0, 0, 0]), 0);
            assert_eq!(run(&mut mem, 0x0810_5392, [0, 0, 0, 0]), route);
        }
        // A value outside the enum is recorded, not rejected, and -1
        // can be recorded again.
        assert_eq!(run(&mut mem, 0xA0EB_852F, [0x1234, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x0810_5392, [0, 0, 0, 0]), 0x1234);
        assert_eq!(run(&mut mem, 0xA0EB_852F, [(-1i32) as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x0810_5392, [0, 0, 0, 0]), -1);
    }

    #[test]
    fn get_adopt_validates_type_without_selecting_by_it() {
        // sceAudioInGetAdopt, dispatched by raw NID: only VOICE (0) and
        // RAW (2) are accepted, the type is validated but does not
        // otherwise affect the result, and owning a port of either
        // profile answers 1 for both selectors.
        let mut st = VitaState::new(0, 64, Box::new(DeterministicWorld::default()));
        let mut mem = vec![0u8; 4096];
        let mut run = |mem: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; 16];
            regs[..4].copy_from_slice(&args);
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
        let invalid = 0x8026_0104u32 as i32;
        // No port owned: both accepted selectors answer 0, every other
        // type is refused.
        assert_eq!(run(&mut mem, 0x566A_C433, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [2, 0, 0, 0]), 0);
        for ty in [1, 14, 0x20] {
            assert_eq!(run(&mut mem, 0x566A_C433, [ty, 0, 0, 0]), invalid);
        }
        // A RAW port answers 1 for the VOICE selector too.
        let raw = run(&mut mem, 0x39B5_0DC1, [2, 256, 16_000, 0]);
        assert!(raw > 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [0, 0, 0, 0]), 1, "raw via voice");
        assert_eq!(run(&mut mem, 0x566A_C433, [2, 0, 0, 0]), 1, "raw via raw");
        assert_eq!(run(&mut mem, 0x566A_C433, [14, 0, 0, 0]), invalid);
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [raw as u32, 0, 0, 0]), 0);
        // A VOICE port answers 1 for the RAW selector too, and
        // releasing it returns both selectors to 0.
        let voice = run(&mut mem, 0x39B5_0DC1, [0, 256, 16_000, 0]);
        assert!(voice > 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [2, 0, 0, 0]), 1, "voice via raw");
        assert_eq!(run(&mut mem, 0x3A61_B8C4, [voice as u32, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [0, 0, 0, 0]), 0);
        assert_eq!(run(&mut mem, 0x566A_C433, [2, 0, 0, 0]), 0);
    }
}
