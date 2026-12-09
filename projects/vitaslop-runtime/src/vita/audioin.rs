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
    if !matches!(ty, 0 | 2) {
        SCE_AUDIO_IN_ERROR_INVALID_PORT_TYPE
    } else if param != 0 {
        SCE_AUDIO_IN_ERROR_INVALID_PORT_PARAM
    } else if grain <= 0 || grain > 16384 {
        SCE_AUDIO_IN_ERROR_INVALID_SIZE
    } else if !VALID_FREQS.contains(&freq) {
        SCE_AUDIO_IN_ERROR_INVALID_SAMPLE_FREQ
    } else {
        let port = st.audio_state.in_open(ty, grain as u32, freq as u32);
        st.world.mic_port_opened(port, freq as u32);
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
/// Whether a port of `portType` is currently open, read off the same table the open and
/// release calls maintain - the input-side twin of `sceAudioOutGetAdopt`.
#[hostcall]
pub(super) fn in_get_adopt(_ctx: &mut GuestCtx, st: &mut VitaState, ty: i32) -> i32 {
    i32::from(st.audio_state.in_adopted(ty))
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
