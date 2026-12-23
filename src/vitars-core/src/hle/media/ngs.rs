//! SceNgsUser: the NGS software synthesizer, modeled at the API level (HLE). A
//! title builds a system, racks of voices, and patch routings, then plays AT9/PCM
//! sources through them and pumps the mix each frame. The real synthesizer runs on
//! a firmware audio DSP; here the NID surface is satisfied so a title's audio
//! subsystem initializes, allocates, and runs its per-frame update without stalling
//! or dereferencing a null handle. Actual sample synthesis is deferred - voices
//! report an idle/finished state, so a title that waits on a sound to end proceeds
//! rather than hanging. When synthesis lands, mixed output crosses the
//! [`AudioSink`](crate::audio::AudioSink) seam via the title's `sceAudioOut` port.
//!
//! Handle model: NGS handles are opaque to the guest. We hand back real, non-null
//! guest pointers - the caller's own system/rack buffers where NGS uses them, and
//! small allocated blocks for voices, definitions, and params buffers - so any
//! incidental read lands on valid, zeroed memory.

use crate::host_calls::{GuestCtx, VitaState};
use crate::hostcall;

/// Diagnostic (`RUST_LOG=vitars::ngs=trace`): dump an NGS param/output buffer to
/// understand AT9 routing.
fn dump_mem(ctx: &GuestCtx, label: &str, addr: u32, len: usize) {
    if addr == 0 {
        tracing::trace!(target: "vitars::ngs", label, "<null>");
        return;
    }
    let bytes = ctx.read_bytes(addr, len);
    let mut s = String::new();
    for (i, b) in bytes.iter().enumerate() {
        if i % 16 == 0 {
            s.push_str(&format!("\n    {:#010x}: ", addr + i as u32));
        }
        s.push_str(&format!("{b:02x} "));
    }
    tracing::trace!(target: "vitars::ngs", label, addr = format_args!("{addr:#010x}"), "dump:{s}");
}

/// SceInt32 sceNgsVoiceUnlockParams(SceNgsHVoice voice, SceUInt32 moduleId)
/// The title has just written its params into the buffer we handed back from
/// LockParams. For the AT9 player module (0), capture the AT9 source so the mixer
/// can decode it at output time.
pub(super) fn voice_unlock_params(ctx: &mut GuestCtx, st: &mut VitaState) {
    let voice = ctx.arg(0);
    let module = ctx.arg(1);
    let addr = st.audio_state.ngs_param_buf_for_module(voice, module);
    if let Some(addr) = addr {
        if tracing::enabled!(target: "vitars::ngs", tracing::Level::TRACE) {
            tracing::trace!(
                target: "vitars::ngs",
                voice = format_args!("{voice:#x}"), module = format_args!("{module:#x}"),
                "UnlockParams"
            );
            dump_mem(ctx, "params", addr, 96);
            let data_ptr = ctx.read_u32(addr + 0x08);
            if data_ptr != 0 {
                dump_mem(ctx, "at9data", data_ptr, 32);
            }
        }
        // Module 0 is the source player; its params carry the AT9 buffer + config.
        if module == 0 {
            st.audio_state.at9.set_player_params(ctx, voice, addr);
        } else if !st.audio_state.at9.set_module_params(ctx, voice, addr) {
            // An unrecognised non-source module. Dumped rather than dropped: one of
            // these turned out to carry the master level, and it was identified from
            // exactly this report.
            let id = ctx.read_u32(addr);
            // Onto the stack, not a `Vec`: this runs per params write (millions in a race).
            let mut bytes = [0u8; 48];
            ctx.read_into(addr, &mut bytes);
            tracing::debug!(
                target: "vitars::at9",
                voice = format_args!("{voice:#x}"),
                module,
                id = format_args!("{id:#010x}"),
                "non-source module params, not interpreted: {bytes:02x?}"
            );
            // ...and COUNTED, split by whether this voice is a buss. The debug line above is
            // one per write (millions in a race) and off by default, so the shape of what is
            // missing was only ever visible to whoever thought to turn it on.
            let is_buss = st.audio_state.at9.is_buss(voice);
            crate::vita::at9::note_unknown_module(id, module, is_buss, &bytes);
        }
    }
    ctx.ret(0);
}

/// SceInt32 sceNgsVoicePlay(SceNgsHVoice voice) - begin decoding this voice's AT9.
pub(super) fn voice_play(ctx: &mut GuestCtx, st: &mut VitaState) {
    let voice = ctx.arg(0);
    let silent_before = super::at9::voices_no_source();
    // A VOICE OF A BUSS RACK IS A BUSS BEFORE ANYTHING IS ROUTED INTO IT. A title plays its
    // mixer and master busses while it builds the graph, so judging by routing alone reported
    // all four of one title's busses as silent plays every boot.
    let a = &st.audio_state;
    let buss_rack = a
        .ngs_voice_handles
        .iter()
        .any(|&((rack, _), v)| v == voice && a.ngs_buss_racks.contains(&rack));
    st.audio_state.at9.play(voice, buss_rack);
    tracing::debug!(target: "vitars::ngs", voice = format_args!("{voice:#x}"), frame = st.cur_frame(), "voice played");
    if super::at9::voices_no_source() > silent_before {
        report_silent_play(st, voice);
    }
    ctx.ret(0);
}

/// Record one `sceNgsVoice*` call against the voice it names (argument 0) - see
/// `AudioState::ngs_voice_calls`.
pub(super) fn trace_voice_call(st: &mut VitaState, nid: u32, args: [u32; 4]) {
    let calls = &mut st.audio_state.ngs_voice_calls;
    if !calls.contains_key(&args[0]) && calls.len() >= 1024 {
        return;
    }
    let v = calls.entry(args[0]).or_default();
    // The MOST RECENT calls, not the first: a silent play is explained by what led up to it,
    // and a decode failure deep into a stream (see `report_failed_voices`) by the refills
    // just before it.
    if v.len() >= VOICE_CALL_HISTORY {
        v.pop_front();
    }
    v.push_back((nid, args));
}

/// How many of a voice's most recent `sceNgsVoice*` calls are kept for the reports.
const VOICE_CALL_HISTORY: usize = 64;

/// A VOICE WHOSE DECODE FAILED, EXPLAINED BY WHAT THE TITLE LAST DID TO IT. At DEBUG on
/// `vitars::ngs` (which also keeps the call history running past the silent-play reports):
/// the failure line in `vita::at9` names the buffer and the bytes; this names the handle and
/// the lock/unlock/state polls that should have refilled it.
pub(super) fn report_failed_voices(st: &mut VitaState) {
    let failed = st.audio_state.at9.take_failed();
    if failed.is_empty() || !tracing::enabled!(target: "vitars::ngs", tracing::Level::DEBUG) {
        return;
    }
    for voice in failed {
        let calls: Vec<String> = st
            .audio_state
            .ngs_voice_calls
            .get(&voice)
            .map(|v| {
                v.iter()
                    .map(|(nid, g)| {
                        format!(
                            "{}({:#x},{:#x},{:#x},{:#x})",
                            crate::nid::name(*nid),
                            g[0],
                            g[1],
                            g[2],
                            g[3]
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        tracing::debug!(
            target: "vitars::ngs",
            voice = format_args!("{voice:#x}"),
            frame = st.cur_frame(),
            "decode FAILED; the title's last calls on this voice, oldest first: {}",
            calls.join(" -> ")
        );
    }
}

/// A PLAY ON A VOICE WITH NO SOURCE, EXPLAINED BY EVERYTHING THE TITLE DID TO THAT VOICE.
///
/// The panel's `ngs silent voices` count says HOW MANY plays decode nothing; it cannot say why,
/// and a title's audio path is a sequence of calls on the handle - lock/write/unlock, a params
/// block, a module callback, a rack it came from. Printing the whole sequence for the first few
/// silent plays names the path the source should have arrived by, in one run, rather than one
/// hypothesis per run. Bounded to eight voices.
fn report_silent_play(st: &mut VitaState, voice: u32) {
    let a = &mut st.audio_state;
    if a.ngs_silent_reported >= 8 {
        return;
    }
    a.ngs_silent_reported += 1;
    let rack = a
        .ngs_voice_handles
        .iter()
        .find(|(_, v)| *v == voice)
        .map(|(k, _)| *k);
    let calls: Vec<String> = a
        .ngs_voice_calls
        .get(&voice)
        .map(|v| {
            v.iter()
                .map(|(nid, g)| {
                    format!(
                        "{}({:#x},{:#x},{:#x},{:#x})",
                        crate::nid::name(*nid),
                        g[0],
                        g[1],
                        g[2],
                        g[3]
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    tracing::warn!(
        target: "vitars::audio",
        "ngs SILENT PLAY on voice {voice:#x} (rack, index) = {rack:x?}: the title's calls on this handle, oldest first: {}",
        if calls.is_empty() { "NONE".to_string() } else { calls.join(" -> ") }
    );
}

/// SceInt32 sceNgsVoiceInit(SceNgsHVoice voice, const SceNgsVoicePreset *preset,
///                           SceUInt32 initFlags)
/// Reset a voice to its initial state, optionally from a preset. Whatever the flags
/// select, a reset voice is not playing - so the one part of this the engine DOES model,
/// the source player, is stopped. The preset itself configures module parameters that
/// only a real synthesizer would consume; there is nothing here to apply it to, and
/// pretending otherwise would put state in the mixer that no sample ever passes through.
pub(super) fn voice_init(ctx: &mut GuestCtx, st: &mut VitaState) {
    let voice = ctx.arg(0);
    // IS A PRESET HOW THE SILENT VOICES GET THEIR SOURCE?
    //
    // A race plays 11 voices (77 on a device) that never locked module-0 params through
    // EITHER of the two paths that carry them, so they decode nothing and are silent. A
    // preset is the remaining candidate: it configures module parameters, this handler
    // ignores it, and if a source can arrive that way then ignoring it IS the missing sound.
    // Counted rather than assumed - if no title ever passes one, the candidate is dead and
    // the next session should not re-walk it.
    super::at9::note_voice_init(ctx.arg(1) != 0);
    st.audio_state.at9.stop(voice);
    // FLAG BIT 0 RESETS THE VOICE'S ROUTING: its output patches are gone. EVIDENCE, off a
    // volleyball title: before each re-use of a voice it calls this with flags 1 and then
    // `sceNgsPatchCreateRouting` again to the SAME destination, never removing the old patch -
    // ~41 creates per source in one run. Kept, those patches summed: every voice heard dozens
    // of times over, the mix at 3.1x full scale. Only the voice's OWN outputs go; patches other
    // voices route into it are theirs.
    let mut dropped = 0usize;
    if ctx.arg(2) & 1 != 0 {
        let a = &mut st.audio_state;
        for patch in a.at9.forget_outputs(voice) {
            a.forget_patch(patch);
            dropped += 1;
        }
    }
    tracing::debug!(
        target: "vitars::at9",
        voice = format_args!("{voice:#x}"),
        flags = ctx.arg(2),
        preset = ctx.arg(1) != 0,
        dropped,
        "voice init"
    );
    ctx.ret(0);
}

/// `SceNgsVoiceInfo.uVoiceState` at offset 0: the voice's lifecycle state, a BITFIELD
/// (available 0, active 1, finalizing 2, unloading 4) - see [`voice_get_info`].
const NGS_VOICE_INFO_STATE_OFF: u32 = 0;

/// `SceNgsVoiceInfo` word 5 (offset 0x14): how many `sceNgsSystemUpdate` calls have
/// processed the voice since its key-on - see [`voice_get_info`].
const NGS_VOICE_INFO_UPDATES_OFF: u32 = 0x14;

/// `SCE_NGS_VOICE_STATE_AVAILABLE`: the voice is idle and holds nothing.
const NGS_VOICE_STATE_AVAILABLE: u32 = 0;
/// `SCE_NGS_VOICE_STATE_ACTIVE`: the voice is playing.
const NGS_VOICE_STATE_ACTIVE: u32 = 1;
/// `SCE_NGS_VOICE_STATE_PAUSED`, OR'd onto the state while `sceNgsVoicePause` holds the voice.
const NGS_VOICE_STATE_PAUSED: u32 = 0x20;

/// SceInt32 sceNgsVoiceGetInfo(SceNgsHVoice voice, SceNgsVoiceInfo *info)
///
/// Reports ACTIVE while the voice's source is playing and AVAILABLE otherwise. The
/// observed callers poll this two ways: one treats `state & (ACTIVE | UNLOADING)` as "still
/// playing" and releases its voice slot once that clears; another asks it IMMEDIATELY
/// after `sceNgsVoicePlay` and, seeing AVAILABLE, concludes the play failed and KILLS the
/// voice. That second caller is a streaming engine, and it was why one title never played
/// a sound: every stream it started was dead one call later.
///
/// THIS USED TO REPORT AVAILABLE UNCONDITIONALLY, ON THE ARGUMENT THAT NO SYNTHESIS
/// RUNS HERE. Synthesis does run here - the bank decodes and mixes every playing
/// voice - and a state that contradicts the mixer is what a title acts on.
///
/// WORD 5 IS THE UPDATE COUNT, AND A STREAMING ENGINE GATES ITS PLAY CURSOR ON IT.
/// `SceNgsVoiceInfo` is `{ uVoiceState, uNumModules, uNumInputs, uNumOutputs,
/// uNumPatchesPerOutput, uUpdateCallsActive }`: the last word counts the
/// `sceNgsSystemUpdate` calls that have processed the voice since its key-on. A streamer
/// reads it right after the state - MEASURED in one title's audio middleware: ACTIVE and
/// word 5 non-zero, and only then does it read the player's state block for the play cursor;
/// ACTIVE with word 5 ZERO means "not processed yet", and it takes the cursor as still at the
/// start. Left unwritten, word 5 was whatever the caller's stack held. While that happened to
/// be non-zero every stream advanced; the moment it read zero, every stream that engine ran
/// froze at once - nothing more decoded, no ring refilled - and a one-shot narration line
/// that never reached its end stayed "playing" for good, holding the scripted scene that
/// waited on it (and the touch input that scene blocks) forever.
///
/// Words 1-4 describe the voice's definition and routing, which this engine does not model
/// per voice; they stay as the caller left them rather than carry an invented count.
#[hostcall]
pub(super) fn voice_get_info(ctx: &mut GuestCtx, st: &mut VitaState, voice: u32, info: Ptr) -> i32 {
    if info.addr() != 0 {
        let bank = &st.audio_state.at9;
        let state = if bank.is_playing(voice) {
            NGS_VOICE_STATE_ACTIVE
        } else {
            NGS_VOICE_STATE_AVAILABLE
        } | if bank.is_paused(voice) {
            NGS_VOICE_STATE_PAUSED
        } else {
            0
        };
        ctx.write_u32(info.addr() + NGS_VOICE_INFO_STATE_OFF, state);
        ctx.write_u32(info.addr() + NGS_VOICE_INFO_UPDATES_OFF, bank.updates_active(voice));
    }
    0
}

/// SceInt32 sceNgsVoiceSetModuleCallback(SceNgsHVoice voice, SceUInt32 moduleId,
///                                       SceNgsModuleCallbackFunc callback, void *userData)
/// Record the callback; the player module raises it at every buffer boundary - see
/// [`player_event_calls`]. A null `callback` clears the registration.
#[hostcall]
pub(super) fn voice_set_module_callback(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    module: u32,
    callback: u32,
    userdata: u32,
) -> i32 {
    let cbs = &mut st.audio_state.ngs_module_cbs;
    cbs.retain(|(k, _)| *k != (voice, module));
    if callback != 0 {
        cbs.push(((voice, module), (callback, userdata)));
    }
    0
}

/// SceInt32 sceNgsVoiceSetFinishedCallback(SceNgsHVoice voice,
///                                         SceNgsCallbackFunc callback, void *userData)
/// Record the callback; raised once when the voice's data runs out.
#[hostcall]
pub(super) fn voice_set_finished_callback(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    callback: u32,
    userdata: u32,
) -> i32 {
    let cbs = &mut st.audio_state.ngs_finished_cbs;
    cbs.retain(|(v, _)| *v != voice);
    if callback != 0 {
        cbs.push((voice, (callback, userdata)));
    }
    0
}

/// The player module's index in every voice definition that has one.
const NGS_PLAYER_MODULE: u32 = 0;

/// Every module callback (and, at the end of a voice's data, the finished callback) the mix's
/// buffer boundaries owe the title, in event order: each callback's entry and the
/// `SceNgsCallbackInfo` it is handed. `audio::out_output` runs them on the thread whose grain
/// raised them, as the device does, or hands them to the serial callback thread.
///
/// The info is `{ voice, rack, module, reason, buffer index, callback pointer, user data }` -
/// see `VitaState::NGS_CB_INFO_BYTES` for the evidence on the last three. The rack is the one
/// the voice was fetched from with `sceNgsRackGetVoiceHandle`, or 0 for a voice this engine
/// never saw fetched.
pub(super) fn player_event_calls(st: &mut VitaState) -> Vec<(u32, [u8; 0x1c])> {
    let mut calls = Vec::new();
    let events = st.audio_state.at9.take_events();
    for (voice, event) in events {
        let rack = st
            .audio_state
            .ngs_voice_handles
            .iter()
            .find(|(_, v)| *v == voice)
            .map(|((rack, _), _)| *rack)
            .unwrap_or(0);
        let module_cb = st
            .audio_state
            .ngs_module_cbs
            .iter()
            .find(|(k, _)| *k == (voice, NGS_PLAYER_MODULE))
            .map(|(_, cb)| *cb);
        let finished_cb = if matches!(event, super::at9::PlayerEvent::EndOfData { .. }) {
            st.audio_state
                .ngs_finished_cbs
                .iter()
                .find(|(v, _)| *v == voice)
                .map(|(_, cb)| *cb)
        } else {
            None
        };
        tracing::trace!(
            target: "vitars::ngs",
            voice = format_args!("{voice:#x}"),
            ?event,
            module_cb = module_cb.is_some(),
            finished_cb = finished_cb.is_some(),
            "player event"
        );
        // A voice that runs out of data stops reporting ACTIVE, and a streaming engine that
        // polls `sceNgsVoiceGetInfo` reads that as "this sound is over". Rare enough to say at
        // debug, and the line a "sound never ends" or "sound ended early" question starts from.
        if let super::at9::PlayerEvent::EndOfData { last } = event {
            tracing::debug!(
                target: "vitars::ngs",
                voice = format_args!("{voice:#x}"),
                last,
                frame = st.cur_frame(),
                finished_cb = finished_cb.is_some(),
                "voice ENDED: its buffer chain ran out"
            );
        }
        for (entry, userdata) in module_cb.into_iter().chain(finished_cb) {
            let mut info = [0u8; 0x1c];
            let words = [
                voice,
                rack,
                NGS_PLAYER_MODULE,
                event.reason(),
                event.buffer(),
                entry,
                userdata,
            ];
            for (i, w) in words.iter().enumerate() {
                info[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            calls.push((entry, info));
        }
    }
    calls
}

/// Voice key-off / kill / pause - stop producing audio from this voice.
pub(super) fn voice_stop(ctx: &mut GuestCtx, st: &mut VitaState) {
    let voice = ctx.arg(0);
    // A sound the title stops part-way is the evidence for a "cut off" line: which voice,
    // when, and how far through its source it had got (`RUST_LOG=vitars::ngs=debug`).
    if let Some(w) = st.audio_state.at9.state_words(voice) {
        tracing::debug!(
            target: "vitars::ngs",
            voice = format_args!("{voice:#x}"),
            frame = st.cur_frame(),
            buffer = w[1],
            byte = w[0],
            bytes_since_keyon = w[3],
            buffer_bytes = st.audio_state.at9.buffer_bytes(voice),
            "voice stopped while playing"
        );
    } else {
        // The stop of a voice that had already ended - the title noticing late. Paired with a
        // `decode FAILED` line for the same voice, it says how long the decoder ran past what
        // the title considered the end of the sound.
        tracing::debug!(
            target: "vitars::ngs",
            voice = format_args!("{voice:#x}"),
            frame = st.cur_frame(),
            "voice stopped after it had ended"
        );
    }
    st.audio_state.at9.stop(voice);
    ctx.ret(0);
}

/// SceInt32 sceNgsVoicePause(SceNgsHVoice voice) / sceNgsVoiceResume(SceNgsHVoice voice)
///
/// A PAUSE IS NOT A STOP. Both used to be wrong in the same direction: pause STOPPED the
/// voice and resume was a constant `return 0`, so any sound paused mid-play (a game's pause
/// menu, a streaming engine parking a channel) never came back. A paused voice keeps its
/// source and position and is skipped by the mixer; resume carries on from there. A streaming
/// engine also pauses a voice BEFORE playing it, so it starts silent until it is resumed -
/// the order one fighting title's sound engine uses for every voice it starts.
pub(super) fn voice_set_paused(ctx: &mut GuestCtx, st: &mut VitaState, paused: bool) {
    let voice = ctx.arg(0);
    st.audio_state.at9.set_paused(voice, paused);
    ctx.ret(0);
}

/// SceInt32 sceNgsSystemUpdate(SceNgsHSynSystem system)
///
/// One update of the synthesizer: every active voice is processed once more, which is what
/// `sceNgsVoiceGetInfo` counts back to a title (see [`voice_get_info`]). At trace, also dump
/// the surrounding output/work region so the master-buss mix destination becomes visible.
pub(super) fn system_update(ctx: &mut GuestCtx, st: &mut VitaState) {
    st.audio_state.at9.note_system_update();
    if tracing::enabled!(target: "vitars::ngs", tracing::Level::TRACE) {
        let a3 = ctx.arg(3);
        dump_mem(ctx, "sysupdate-a3", a3, 64);
    }
    ctx.ret(0);
}

/// Bytes reported for a system's / rack's working memory. Any sane non-zero size
/// works: the title allocates this much and hands the buffer back as the handle,
/// which we treat opaquely. Kept modest.
const NGS_WORK_SIZE: u32 = 0x4000;

/// Size of the small blocks we allocate for voice handles, voice definitions, and
/// locked-params buffers. Generous enough to absorb any structured read the title
/// makes against a handle it believes NGS populated.
const NGS_BLOCK_SIZE: u32 = 256;

/// SceInt32 sceNgsSystemGetRequiredMemorySize(const SceNgsSystemInitParams *params,
///                                            SceUInt32 *size)
#[hostcall]
pub(super) fn system_get_required_memory_size(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _params: Ptr,
    size: Ptr,
) -> i32 {
    if size.addr() != 0 {
        ctx.write_u32(size.addr(), NGS_WORK_SIZE);
    }
    0
}

/// SceInt32 sceNgsSystemInit(void *memory, SceUInt32 memSize,
///                           const SceNgsSystemInitParams *params, SceNgsHSynSystem *handle)
/// The system handle is the title's own working memory; hand that back (or a fresh
/// block if it passed none) through `handle`.
#[hostcall]
pub(super) fn system_init(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    memory: Ptr,
    _mem_size: u32,
    _params: Ptr,
    handle: Ptr,
) -> i32 {
    let sys = if memory.addr() != 0 {
        memory.addr()
    } else {
        st.galloc(NGS_WORK_SIZE, 16)
    };
    if handle.addr() != 0 {
        ctx.write_u32(handle.addr(), sys);
    }
    0
}

/// SceInt32 sceNgsRackGetRequiredMemorySize(SceNgsHSynSystem system,
///                                          const SceNgsRackDescription *desc, SceUInt32 *size)
#[hostcall]
pub(super) fn rack_get_required_memory_size(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    _system: u32,
    _desc: Ptr,
    size: Ptr,
) -> i32 {
    if size.addr() != 0 {
        ctx.write_u32(size.addr(), NGS_WORK_SIZE);
    }
    0
}

/// SceInt32 sceNgsRackInit(SceNgsHSynSystem system, SceNgsBufferInfo *rackBuffer,
///                         const SceNgsRackDescription *desc, SceNgsHRack *handle)
/// `SceNgsBufferInfo` is `{ void *data; SceUInt32 size; }`; the rack handle is that
/// data pointer (or a fresh block if the title supplied none).
#[hostcall]
pub(super) fn rack_init(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    _system: u32,
    rack_buffer: Ptr,
    desc: Ptr,
    handle: Ptr,
) -> i32 {
    let data = if rack_buffer.addr() != 0 {
        ctx.read_u32(rack_buffer.addr())
    } else {
        0
    };
    let rack = if data != 0 {
        data
    } else {
        st.galloc(NGS_WORK_SIZE, 16)
    };
    if handle.addr() != 0 {
        ctx.write_u32(handle.addr(), rack);
    }
    // WHAT THIS RACK IS MADE OF, reported once per rack.
    //
    // The description was ignored entirely, so nothing in a run said whether a title's mix
    // passes through a MASTER or COMPRESSOR buss - and an unexplained attenuation the device
    // applies and we do not is precisely a question about which busses exist. Reporting it
    // is not implementing it: a buss named here is still a buss this engine does not run, and
    // the line says so rather than letting the name imply otherwise.
    //
    // `SceNgsRackDescription`: definition pointer, voice count, channels per voice, max
    // patches per input, patches per output, user release data.
    if !desc.is_null() {
        let d = desc.addr();
        let (defn, voices, channels, per_in, per_out) = (
            ctx.read_u32(d),
            ctx.read_u32(d + 4),
            ctx.read_u32(d + 8),
            ctx.read_u32(d + 12),
            ctx.read_u32(d + 16),
        );
        let def_name = voice_def_name(st, defn);
        st.audio_state.record_rack_channels(rack, channels);
        if def_name.is_some_and(|n| n.ends_with("Buss"))
            && !st.audio_state.ngs_buss_racks.contains(&rack)
        {
            st.audio_state.ngs_buss_racks.push(rack);
        }
        let name = match def_name {
            Some(n) => n.to_string(),
            // A definition pointer this run never handed out means the title got it from
            // somewhere we do not model. Say the address rather than a name we do not have.
            None => format!("an unrecognised definition at {defn:#010x}"),
        };
        // TWO DIFFERENT THINGS WERE ON ONE LINE, and it printed once per RACK - nine
        // near-identical paragraphs on one title, differing only in a count and an address.
        //
        //  * WHAT IS OWED A FIX, and so stays a warning: this engine runs NO buss processing.
        //    The mix is a sum of source voices scaled by their routing volumes, so whatever a
        //    definition implies - compression, EQ, delay - is silently absent from the sound.
        //    That is one defect per DEFINITION, not one per rack, so it is deduped on the name
        //    and a title with four buss kinds reports four, each naming a distinct missing DSP.
        //  * THE RACK'S GEOMETRY, which is not a defect at all - it describes what the title
        //    asked for and reads identically on a healthy run. That is STATUS.
        //
        // [[vitars-a-warning-means-we-owe-a-fix]]
        {
            use std::collections::HashSet;
            use std::sync::Mutex;
            static DEFS_WARNED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
            let first = DEFS_WARNED
                .lock()
                .map(|mut g| g.get_or_insert_with(HashSet::new).insert(name.clone()))
                .unwrap_or(false);
            if first {
                tracing::warn!(
                    target: "vitars::at9",
                    "NGS buss processing is NOT RUN for {name}: the mix is a sum of source \
                     voices scaled by their routing volumes, so any compression, EQ or delay \
                     this definition implies is missing from the sound."
                );
            }
        }
        tracing::info!(
            target: "vitars::status",
            rack = format_args!("{rack:#x}"),
            "sceNgsRackInit: {voices} voice(s) x {channels} channel(s) of {name} \
             (max {per_in} patches per input, {per_out} per output)."
        );
    }
    0
}

/// SceInt32 sceNgsRackGetVoiceHandle(SceNgsHRack rack, SceUInt32 index, SceNgsHVoice *handle)
///
/// THE SAME (RACK, INDEX) IS THE SAME VOICE. THIS IS A LOOKUP, NOT AN ALLOCATION, AND
/// GETTING THAT WRONG IS WHAT MADE ONE TITLE'S RACE 44% AUDIO.
///
/// A rack is a fixed array of voices; this hands back the handle of one of them, and a
/// title asks for it whenever it wants to play something. The first version allocated a
/// fresh block on every call, so every query for the same voice produced a DIFFERENT
/// handle - and the consequences are not subtle:
///
/// - the mixer's voice bank grew without bound, one entry per query;
/// - a voice the title later stopped was stopped by handle, and the handle it used was a
///   NEW one, so the voice actually playing was never stopped by anything;
/// - so every sound ever started kept playing, kept being decoded in full, and kept being
///   mixed, for the rest of the run.
///
/// MEASURED on a retail racer's race, 11,321 grains: **8,124 voices started, 217 stopped by
/// the title, 8,138 in the bank, 318 playing every grain with a peak of 843** - against a
/// console whose rack holds tens. With the handle memoised the same title's race is a
/// handful of voices, which is what a browser profile blaming ATRAC9 decode for a third of
/// its thread was really measuring.
/// SceInt32 sceNgsRackRelease(SceNgsHRack rack, SceNgsRackReleaseCallbackFunc callback)
///
/// A RELEASED RACK'S VOICES STOP. This was a stub returning 0, so every voice of a
/// released rack kept playing whatever its params last pointed at - and a title releases a
/// rack precisely so it can free the memory those params point INTO. MEASURED on a football
/// title: its menu music voice played on after the match load released its rack and freed
/// the 992 KB bank, decoded the allocator's `0xCD` fill and failed; the small looping SFX
/// rings did the same on zeros. The callback is not invoked - nothing here was invoking it
/// before either, and the release completes synchronously.
pub(super) fn rack_release(ctx: &mut GuestCtx, st: &mut VitaState) {
    let rack = ctx.arg(0);
    let a = &mut st.audio_state;
    for &((r, _), voice) in a.ngs_voice_handles.iter() {
        if r == rack {
            a.at9.stop(voice);
            // Its patches go with it, both ways: a released buss carries nothing onward.
            a.at9.forget_voice(voice);
        }
    }
    ctx.ret(0);
}

/// SceInt32 sceNgsSystemRelease(SceNgsHSynSystem system): every rack goes with the system, so
/// every voice stops - see [`rack_release`].
pub(super) fn system_release(ctx: &mut GuestCtx, st: &mut VitaState) {
    let a = &mut st.audio_state;
    for &(_, voice) in a.ngs_voice_handles.iter() {
        a.at9.stop(voice);
        a.at9.forget_voice(voice);
    }
    ctx.ret(0);
}

#[hostcall]
pub(super) fn rack_get_voice_handle(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    rack: u32,
    index: u32,
    handle: Ptr,
) -> i32 {
    // The A/B arm: `VITARS_NGS_VOICE_HANDLE_MEMO=0` restores the fresh-handle-per-call
    // behaviour, which is the one way to put a number on what it costs on any title.
    // Cached: asked per call.
    static MEMO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let memo = *MEMO.get_or_init(|| {
        !matches!(
            crate::knobs::var("VITARS_NGS_VOICE_HANDLE_MEMO").as_deref(),
            Ok("0")
        )
    });
    let found = if memo {
        st.audio_state.voice_handle(rack, index)
    } else {
        None
    };
    let voice = match found {
        Some(v) => v,
        None => {
            let v = st.galloc(NGS_BLOCK_SIZE, 16);
            st.audio_state.record_voice_handle(rack, index, v);
            v
        }
    };
    if handle.addr() != 0 {
        ctx.write_u32(handle.addr(), voice);
    }
    0
}

/// SceInt32 sceNgsVoiceGetStateData(SceNgsHVoice voice, SceUInt32 moduleId,
///                                  void *data, SceUInt32 dataSize)
///
/// Zero for every field except the PLAYER's read position, which is the one field a title
/// has been seen to read - and returning zero for THAT is a streaming title that never
/// streams.
///
/// THE EVIDENCE, off the calling code (one title's audio middleware, `lr=0x816e458b`).
/// It calls this with `moduleId = 0` (the player) and `dataSize = 0x18`, tests the return
/// code, and then reads the state buffer EXACTLY ONCE, at offset 0:
///
/// ```text
///   ldr.w r0, [r5, 0x268]   ; the voice handle
///   movs  r1, 0             ; module 0 - the source player
///   add   r2, sp, 0         ; the 24-byte state buffer
///   movs  r3, 0x18
///   blx.w sceNgsVoiceGetStateData
///   ...
///   ldr   r0, [sp]          ; state word 0, and nothing else
///   ...                     ; zero-extend to 64 bits, multiply by 8,
///   bl    <64-bit divide>   ; divide by the format's bits per sample
/// ```
///
/// `bytes * 8 / bits_per_sample` is a SAMPLE position, so word 0 is a BYTE position - and
/// the caller polls it about ten times a displayed frame to decide how much of its ring it
/// may refill. Held at zero, it concludes nothing has been consumed, never writes, and the
/// ring it handed NGS stays the silence it was allocated as. That is what made one title
/// silent from its splash movie onwards, with a voice that was playing correctly the whole
/// time. [[vitars-a-fallback-must-report]] does not apply to a value: there is nothing to
/// warn about here, only a number to get right.
///
/// The OTHER fields stay zero because nothing has been observed reading them, and a
/// plausible-looking number in a field this engine cannot check is worse than a zero: it
/// cannot be told from a measurement later.
#[hostcall]
pub(super) fn voice_get_state_data(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    module: u32,
    data: Ptr,
    size: u32,
) -> i32 {
    if data.addr() != 0 && size != 0 {
        ctx.write_bytes(data.addr(), &vec![0u8; size as usize]);
        // The whole state block, not just the byte position - see `At9::state_words` for
        // the streamer that reads word 3 before it queues anything.
        if module == NGS_PLAYER_MODULE
            && let Some(words) = st.audio_state.at9.state_words(voice)
        {
            for (i, w) in words.iter().enumerate() {
                if (i as u32 + 1) * 4 <= size {
                    ctx.write_u32(data.addr() + i as u32 * 4, *w);
                }
            }
            tracing::trace!(
                target: "vitars::ngs",
                voice = format_args!("{voice:#x}"),
                lr = format_args!("{:#010x}", ctx.regs[14]),
                "player state words {words:?}"
            );
        }
    }
    0
}

/// The declared size of a params interface, by id - what `uSize` must say for a reader
/// to recognise the struct. Sizes are the ones the layouts in [`crate::vita::at9`] were
/// established from; an id we do not know keeps the block size, which is the only
/// honest claim available for it and which every reader will (correctly) refuse.
fn params_interface_size(param_id: u32) -> u32 {
    match param_id {
        0x0101_5caa => 96, // the ATRAC9 player
        0x0101_5ce6 => 84, // the PCM player
        0x0101_5ce1 => 40, // the buss
        _ => NGS_BLOCK_SIZE,
    }
}

/// SceInt32 sceNgsVoiceLockParams(SceNgsHVoice voice, SceUInt32 moduleId,
///                                SceUInt32 paramInterfaceId, SceNgsBufferInfo *buffer)
/// Return a stable, writable params buffer as `{ data, size }` so the title's
/// per-frame lock/edit/unlock cycle reuses one block instead of leaking each frame.
///
/// THE BUFFER COMES BACK CARRYING ITS `SceNgsParamsDescriptor` HEADER
/// (`{ uId, uSize }`), AND THAT IS WHAT MAKES A TITLE'S MUSIC AUDIBLE.
///
/// Lock does not hand out blank memory on the device: it hands back the voice's
/// CURRENT parameters, which already begin with the descriptor naming which params
/// interface they are. A title therefore writes only the fields it wants to change
/// and never writes `uId` itself.
///
/// Handing back a zeroed block instead left `uId == 0`, so
/// [`At9Voice::load_params`](crate::vita::at9) rejected every source that arrived this
/// way at its first check - while the buffer's other fields (source pointer, byte
/// count, channel count, and a valid `0xFE` ATRAC9 config word) were all correct and
/// sitting right there. MEASURED on a title's music voice: every field parsed, only
/// the id was zero. The whole engine below this - decoder, mixer, sink, ring, worklet
/// - was correct and produced exactly nothing, because a stream of digital silence is
/// what a rejected source sounds like.
///
/// The id written is the one the CALLER asked for (`param`), which is the same
/// interface it is about to write params for; a buffer already handed out keeps its
/// contents, because it IS the voice's persistent parameter state across the cycle.
#[hostcall]
pub(super) fn voice_lock_params(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    module: u32,
    param: u32,
    buffer: Ptr,
) -> i32 {
    let buf = voice_params_state(ctx, st, voice, module, param);
    if buffer.addr() != 0 {
        ctx.write_u32(buffer.addr(), buf); // SceNgsBufferInfo.data
        ctx.write_u32(buffer.addr() + 4, NGS_BLOCK_SIZE); // .size
    }
    0
}

/// The voice's CURRENT parameters for one module's params interface - the block
/// `sceNgsVoiceLockParams` hands out, created (carrying its descriptor) on first use.
///
/// ONE state per `(voice, module, interface)`, whichever call writes it: a lock/unlock cycle
/// and a `sceNgsVoiceSetParamsBlock` entry update the SAME parameters on the device, which is
/// why a title can set a voice up whole through a block and then change one field through a
/// lock - see [`voice_set_params_block`].
fn voice_params_state(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    module: u32,
    param: u32,
) -> u32 {
    let key = (voice, module, param);
    match st.audio_state.ngs_param_buf(key) {
        Some(a) => a,
        None => {
            let a = st.galloc(NGS_BLOCK_SIZE, 16);
            st.audio_state.record_param_buf(key, a);
            // `uSize` is the size of the PARAMS INTERFACE being locked, not of the
            // block we happen to allocate for it.
            //
            // WRITING THE BLOCK SIZE HERE BROKE EVERY VOICE THAT ARRIVES THIS WAY.
            // The readers check `uSize` to confirm they are looking at the struct they
            // were REd from, which is exactly the check that keeps a wrong layout from
            // being applied to audio - so a descriptor claiming 256 was refused by name,
            // and a whole title's sound effects went silent behind a correct-looking
            // report. Measured on a retail title: every PCM voice refused with
            // "uSize 256, not the 84 this layout was REd from".
            ctx.write_u32(a, param);
            ctx.write_u32(a + NGS_PARAMS_DESC_SIZE_OFF, params_interface_size(param));
            a
        }
    }
}

/// The voice-definition getters (`sceNgsVoiceDefGet*`) each return a
/// `const SceNgsVoiceDefinition *` the title embeds in a rack description. It is an opaque
/// token to the guest, so a zeroed blob serves - but a DISTINCT one per getter, because the
/// pointer is the only thing that says what kind of voice a rack is made of. See
/// [`crate::vita::audio::AudioState::ngs_defs`]; `rack_init` is the reader.
///
/// Not `#[hostcall]`: the handler needs the NID it was reached by, which the macro does not
/// pass. The dispatch arm calls it directly.
pub(super) fn voice_def_get_for(st: &mut VitaState, func_nid: u32) -> u32 {
    // The SceNgsInternal getters (`psp2/ngs_internal.h`) are the twins of
    // the SceNgsUser ones, with identical declarations: one definition
    // per voice kind, however it is reached, so an internal call keys
    // the same blob as its user form and `rack_init` reads the same name.
    use crate::nid::ngs as ng;
    let func_nid = match func_nid {
        ng::VOICE_DEF_GET_ATRAC9_VOICE_INTERNAL => ng::VOICE_DEF_GET_ATRAC9_VOICE,
        ng::VOICE_DEF_GET_COMPRESSOR_BUSS_INTERNAL => ng::VOICE_DEF_GET_COMPRESSOR_BUSS,
        ng::VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS_INTERNAL => {
            ng::VOICE_DEF_GET_COMPRESSOR_SIDE_CHAIN_BUSS
        }
        ng::VOICE_DEF_GET_DELAY_BUSS_INTERNAL => ng::VOICE_DEF_GET_DELAY_BUSS,
        ng::VOICE_DEF_GET_DISTORTION_BUSS_INTERNAL => ng::VOICE_DEF_GET_DISTORTION_BUSS,
        ng::VOICE_DEF_GET_ENVELOPE_BUSS_INTERNAL => ng::VOICE_DEF_GET_ENVELOPE_BUSS,
        ng::VOICE_DEF_GET_EQ_BUSS_INTERNAL => ng::VOICE_DEF_GET_EQ_BUSS,
        ng::VOICE_DEF_GET_MASTER_BUSS_INTERNAL => ng::VOICE_DEF_GET_MASTER_BUSS,
        ng::VOICE_DEF_GET_MIXER_BUSS_INTERNAL => ng::VOICE_DEF_GET_MIXER_BUSS,
        ng::VOICE_DEF_GET_PAUSER_BUSS_INTERNAL => ng::VOICE_DEF_GET_PAUSER_BUSS,
        ng::VOICE_DEF_GET_PITCH_SHIFT_BUSS_INTERNAL => ng::VOICE_DEF_GET_PITCH_SHIFT_BUSS,
        ng::VOICE_DEF_GET_REVERB_BUSS_INTERNAL => ng::VOICE_DEF_GET_REVERB_BUSS,
        ng::VOICE_DEF_GET_SAS_EMU_VOICE_INTERNAL => ng::VOICE_DEF_GET_SAS_EMU_VOICE,
        ng::VOICE_DEF_GET_SCREAM_ATRAC9_VOICE_INTERNAL => ng::VOICE_DEF_GET_SCREAM_ATRAC9_VOICE,
        ng::VOICE_DEF_GET_SCREAM_VOICE_INTERNAL => ng::VOICE_DEF_GET_SCREAM_VOICE,
        ng::VOICE_DEF_GET_SIMPLE_ATRAC9_INTERNAL => ng::VOICE_DEF_GET_SIMPLE_ATRAC9,
        ng::VOICE_DEF_GET_SIMPLE_VOICE_INTERNAL => ng::VOICE_DEF_GET_SIMPLE_VOICE,
        ng::VOICE_DEF_GET_TEMPLATE1_INTERNAL => ng::VOICE_DEF_GET_TEMPLATE1,
        other => other,
    };
    if let Some((_, addr)) = st.audio_state.ngs_defs.iter().find(|(n, _)| *n == func_nid) {
        return *addr;
    }
    let addr = st.galloc(NGS_BLOCK_SIZE, 16);
    st.audio_state.ngs_defs.push((func_nid, addr));
    addr
}

/// Which voice definition a rack description points at, by name, or `None` if the pointer is
/// not one this run handed out.
fn voice_def_name(st: &VitaState, addr: u32) -> Option<&'static str> {
    st.audio_state
        .ngs_defs
        .iter()
        .find(|(_, a)| *a == addr)
        .map(|(nid, _)| crate::nid::name(*nid))
}

/// SceInt32 sceNgsPatchCreateRouting(const SceNgsPatchSetupInfo *info, SceNgsHPatch *handle)
///
/// `SceNgsPatchSetupInfo` opens with the SOURCE voice handle, which is what makes a patch
/// addressable back to the voice it carries - and that is what
/// [`voice_patch_set_volume`] needs to turn a routing volume into a voice gain. The
/// mapping is recorded here rather than rediscovered later, because the patch handle is
/// otherwise an opaque block with nothing linking it to anything.
#[hostcall]
pub(super) fn patch_create_routing(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    info: Ptr,
    handle: Ptr,
) -> i32 {
    let patch = st.galloc(NGS_BLOCK_SIZE, 16);
    if handle.addr() != 0 {
        ctx.write_u32(handle.addr(), patch);
    }
    if !info.is_null() {
        // `SceNgsPatchSetupInfo`: source voice at +0x00, destination voice at +0x0c.
        // Confirmed over 276 routings in one run - the destinations form a small tree
        // (many sources -> two sub-busses -> one -> one) and every destination is a
        // voice that never carries a source of its own.
        let source_voice = ctx.read_u32(info.addr());
        let destination_voice = ctx.read_u32(info.addr() + 0x0c);
        tracing::debug!(
            target: "vitars::at9",
            patch = format_args!("{patch:#x}"),
            source_voice = format_args!("{source_voice:#x}"),
            destination_voice = format_args!("{destination_voice:#x}"),
            "patch routing created"
        );
        st.audio_state
            .record_patch(patch, source_voice, destination_voice);
        st.audio_state
            .at9
            .add_patch(patch, source_voice, destination_voice);
    }
    0
}

/// SceInt32 sceNgsPatchRemoveRouting(SceNgsHPatch patch)
///
/// THE PATCH STOPS CARRYING ANYTHING. This was an inlined `ret 0` stub, which was harmless
/// only while each voice kept one route that the next `sceNgsPatchCreateRouting` overwrote.
/// With every patch kept (a voice can feed several busses), a title that tears its graph down
/// and builds it again - one does, at each scene load - would leave the old patches summing
/// beside the new ones, every voice heard twice. A handle this engine never created is not
/// established as an error on the device, so it answers 0 as the stub did and says so at DEBUG.
#[hostcall]
pub(super) fn patch_remove_routing(_ctx: &mut GuestCtx, st: &mut VitaState, patch: u32) -> i32 {
    let a = &mut st.audio_state;
    a.forget_patch(patch);
    let known = a.at9.remove_patch(patch);
    tracing::debug!(target: "vitars::at9", patch = format_args!("{patch:#x}"), known, "patch routing removed");
    0
}

/// SceInt32 sceNgsVoiceGetOutputPatch(SceNgsHVoice voice, SceInt32 outputIndex,
///                                    SceInt32 patchIndex, SceNgsHPatch *patch)
///
/// The reverse of [`patch_create_routing`]: which patch carries this voice's `patchIndex`-th
/// routing (on output `outputIndex` - every voice modelled here has the one output, so it
/// does not narrow the search). `ngs_patch_voice` records `(patch, source voice)` for every
/// routing the title created, in creation order.
///
/// FOUR ARGUMENTS, AND "NO PATCH" IS AN ERROR. EVIDENCE, off a football title's mixer
/// set-up: it calls this as `(voice, 0, 0, sp)` and reads the handle back from `[sp]`, then
/// `cmp r0, #0; beq` - on 0 it hands that handle to `sceNgsPatchGetInfo` and
/// `sceNgsVoicePatchSetVolumesMatrix`, on anything else it builds a setup struct and creates
/// the routing itself. Read as three arguments with the out-pointer in r2 (0 there) and 0
/// returned for "nothing routed", the handle was never written, the title used the 1.0f its
/// stack slot held as a patch, and never created a routing: every voice mixed at whatever
/// gain that produced, and 10-21% of its grains clipped. The title's own create path is the
/// proof that the device fails this call when no patch exists. WHICH error it returns is not
/// established - the title tests only for non-zero - so this answers the generic
/// `SCE_NGS_ERROR_INVALID_PARAM` and writes nothing.
///
/// It was first written for the same title's audio thread, after a refused event-flag wait let
/// that thread run on into it [[vitars-fast-fail-no-silent-success]].
#[hostcall]
pub(super) fn voice_get_output_patch(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    _output_index: i32,
    patch_index: i32,
    patch: Ptr,
) -> i32 {
    let found = st
        .audio_state
        .ngs_patch_voice
        .iter()
        .filter(|(_, v)| *v == voice)
        .nth(patch_index.max(0) as usize)
        .map(|(p, _)| *p);
    match found {
        Some(p) => {
            if !patch.is_null() {
                ctx.write_u32(patch.addr(), p);
            }
            0
        }
        None => SCE_NGS_ERROR_INVALID_PARAM,
    }
}

/// `SCE_NGS_ERROR_INVALID_PARAM` (the dev wiki's error table).
const SCE_NGS_ERROR_INVALID_PARAM: i32 = 0x804A_0002u32 as i32;

/// SceInt32 sceNgsPatchGetInfo(SceNgsHPatch patch, SceNgsPatchInfo *info)
///
/// `SceNgsPatchInfo` is `{ SceInt32 nOutputChannels; SceInt32 nInputChannels; }` - the
/// SOURCE voice's channels and the DESTINATION voice's, each its rack's channels per voice.
///
/// A TITLE SIZES ITS VOLUME MATRIX FROM THIS, AND THE STUB HANDED IT STACK GARBAGE.
/// EVIDENCE, off one title's mix code: it calls this with an 8-byte struct on its stack and
/// the 2x2 matrix immediately after it, then writes ONLY the cells the two counts cover -
/// `(1,1)` m00; `(1,2)` m00 and m01; `(2,1)` m00 and m10; `(2,2)` m00, m11 and zeros across -
/// and passes the matrix to `sceNgsVoicePatchSetVolumesMatrix`. Stubbed to `ret(0)`, the
/// counts were whatever the stack held: its stereo busses read as MONO, row 1 was never
/// written, and the 4-byte word left there (3.4e18 as a float) became two buss gains -
/// every voice mixed at ~1e37 and 68% of the title's audio grains clipped. That the struct
/// is exactly two words is pinned by the same code: the matrix begins 8 bytes after it.
#[hostcall]
pub(super) fn patch_get_info(ctx: &mut GuestCtx, st: &mut VitaState, patch: u32, info: Ptr) -> i32 {
    match patch_channels(st, patch) {
        Some((out, input)) => {
            if !info.is_null() {
                ctx.write_u32(info.addr(), out);
                ctx.write_u32(info.addr() + 4, input);
            }
        }
        // Once: a title whose patches all come from a path not modelled here asks per call.
        None => {
            static WARNED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                tracing::warn!(
                    target: "vitars::at9",
                    patch = format_args!("{patch:#x}"),
                    "sceNgsPatchGetInfo on a patch whose voices' racks are not known here (not \
                     created by sceNgsPatchCreateRouting) - the info is NOT written, so the title \
                     reads whatever its buffer held"
                );
            }
        }
    }
    0
}

/// SceInt32 sceNgsAT9GetSectionDetails(SceInt32 startSample, SceInt32 numSamples,
/// SceUInt32 configData, SceNgsAT9SkipBufferInfo *info) - which bytes of an ATRAC9 stream
/// hold a run of samples, and how many samples to drop off each end.
///
/// A TITLE READS ITS STREAM AT THE OFFSET THIS WRITES, AND THE STUB HANDED IT STACK.
/// EVIDENCE, off one title's streaming reader: it calls this with the struct on its stack,
/// then copies `numBytes` bytes from `buffer + startByte` into the voice's buffers and stores
/// the two skips as one word in the player params. Stubbed to `ret(0)`, `startByte` was
/// whatever the stack held (0xb5bdb000 once) and the copy faulted far outside guest memory.
/// The same code pins the layout: two words at +0/+4, then two signed halves at +8/+10.
///
/// The section is whole superframes, the unit the decoder consumes: from the one holding
/// `startSample` to the one holding the last sample, with the samples before the first and
/// after the last as the two skips.
#[hostcall]
pub(super) fn at9_get_section_details(
    ctx: &mut GuestCtx,
    _st: &mut VitaState,
    start: u32,
    count: u32,
    config: u32,
    info: Ptr,
) -> i32 {
    let section = vitars_atrac9::CodecInfo::parse(config.to_le_bytes())
        .ok()
        .and_then(|geo| at9_section(geo, start as i32, count as i32));
    match section {
        Some(s) if !info.is_null() => {
            ctx.write_u32(info.addr(), s.start_byte);
            ctx.write_u32(info.addr() + 4, s.num_bytes);
            ctx.write_u32(info.addr() + 8, s.start_skip as u16 as u32 | (s.end_skip as u16 as u32) << 16);
            0
        }
        _ => SCE_NGS_ERROR_INVALID_PARAM,
    }
}

/// [`at9_get_section_details`]'s answer, split out so it is testable without guest memory.
#[derive(Debug, PartialEq)]
struct At9Section {
    start_byte: u32,
    num_bytes: u32,
    start_skip: i16,
    end_skip: i16,
}

fn at9_section(geo: vitars_atrac9::CodecInfo, start: i32, count: i32) -> Option<At9Section> {
    let sf_samples = i64::from(geo.frame_samples) * i64::from(geo.frames_in_superframe);
    if start < 0 || count <= 0 || sf_samples <= 0 {
        return None;
    }
    let (start, end) = (i64::from(start), i64::from(start) + i64::from(count));
    let first = start / sf_samples;
    let last = (end + sf_samples - 1) / sf_samples;
    let sf_bytes = i64::from(geo.superframe_size);
    Some(At9Section {
        start_byte: u32::try_from(first * sf_bytes).ok()?,
        num_bytes: u32::try_from((last - first) * sf_bytes).ok()?,
        start_skip: i16::try_from(start - first * sf_samples).ok()?,
        end_skip: i16::try_from(last * sf_samples - end).ok()?,
    })
}

/// `(output channels, input channels)` of `patch`: its source voice's rack channels and its
/// destination voice's. `None` for a patch or voice this engine did not see created.
fn patch_channels(st: &VitaState, patch: u32) -> Option<(u32, u32)> {
    let a = &st.audio_state;
    let channels_of = |voice: u32| -> Option<u32> { a.rack_channels(a.voice_rack(voice)?) };
    let source = a.patch_source(patch)?;
    let dest = a.patch_dest(patch)?;
    Some((channels_of(source)?, channels_of(dest)?))
}

/// SceInt32 sceNgsVoicePatchSetVolume(SceNgsHPatch patch, SceInt32 outputChannel,
///                                    SceInt32 inputChannel, SceFloat32 volume)
///
/// WITHOUT THIS EVERY VOICE MIXES AT FULL SCALE, WHICH CLIPS.
///
/// The routing volume is how NGS actually balances a mix: a title sets many voices
/// playing and turns most of them well down. Stubbed to `ret(0)`, one title's front end
/// summed ~100 simultaneous voices at unity and CLAMPED 14.7% of its nonzero samples -
/// gross distortion that reads as a broken decoder. Applying the volume is not a
/// refinement, it is the difference between a mix and a clipped sum.
#[hostcall]
pub(super) fn voice_patch_set_volume(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    patch: u32,
    output_channel: i32,
    input_channel: i32,
    volume: f32,
) -> i32 {
    // ONE cell: the source's OUTPUT channel to the destination's INPUT channel - see
    // `At9Voice::patch`. Taking it as the whole patch gain made the LAST call win, so a title
    // writing its cross-feed cell (L->R = 0) after its straight cells went silent.
    st.audio_state.set_patch_cells(
        patch,
        Some((
            output_channel.clamp(0, 1) as usize,
            input_channel.clamp(0, 1) as usize,
        )),
        volume,
        [[0.0; 2]; 2],
    );
    0
}

/// SceInt32 sceNgsVoicePatchSetVolumes(SceNgsHPatch patch, SceInt32 outputChannel,
///                                     const SceFloat32 *volumes, SceInt32 volumeCount)
///
/// The row form of [`voice_patch_set_volume`]: the published header
/// (`psp2/ngs.h`) sets the one or two input-channel gains for one
/// output row of the patch, reading that many `SceFloat32` gains from
/// the caller's array. Each gain lands in its own cell through the
/// same path the one-cell form uses, so a gain this engine refuses
/// there (negative or non-finite) is refused for its cell here and
/// its neighbour still applies, and a patch this run never created
/// is dropped the same way. A null array or a count outside the
/// published one-or-two writes nothing beyond the cells the count
/// names, as the matrix form's null pointer writes nothing; every
/// path answers 0, as both sibling forms do.
#[hostcall]
pub(super) fn voice_patch_set_volumes(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    patch: u32,
    output_channel: i32,
    volumes: Ptr,
    volume_count: i32,
) -> i32 {
    if !volumes.is_null() {
        for input in 0..volume_count.clamp(0, 2) {
            let volume = f32::from_bits(ctx.read_u32(volumes.addr() + input as u32 * 4));
            st.audio_state.set_patch_cells(
                patch,
                Some((output_channel.clamp(0, 1) as usize, input as usize)),
                volume,
                [[0.0; 2]; 2],
            );
        }
    }
    0
}

/// SceInt32 sceNgsVoicePatchSetVolumesMatrix(SceNgsHPatch patch,
///                                           const SceNgsVolumeMatrix *matrix)
///
/// The matrix is a 2x2 of `SceFloat32` (source channels x destination channels). It is
/// reduced to ONE per-voice gain, because the mixer downstream is per voice: the loudest
/// entry is taken, which is the only reduction that cannot make a voice quieter than the
/// title asked for on any channel.
#[hostcall]
pub(super) fn voice_patch_set_volumes_matrix(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    patch: u32,
    matrix: Ptr,
) -> i32 {
    // No early `return` here: `#[hostcall]` rewrites the body, so one would not mean
    // what it reads as.
    if !matrix.is_null() {
        // Four f32 in memory order `[src0->dst0, src0->dst1, src1->dst0, src1->dst1]` -
        // `m[source][destination]`, copied whole. See `At9Voice::patch`.
        let cell = |i: u32| f32::from_bits(ctx.read_u32(matrix.addr() + i * 4));
        let mut m = [[cell(0), cell(1)], [cell(2), cell(3)]];
        // ONLY THE CELLS THE PATCH HAS. A source with one output channel has one ROW and a
        // destination with one input channel one COLUMN; a title fills exactly those (it sizes
        // the matrix with `sceNgsPatchGetInfo`) and leaves the rest as whatever its stack held -
        // a NaN or a huge word read as a float, which refused the whole matrix or became the
        // gain. MEASURED on a beach title: every mono source's row 1 was uninitialised.
        if let Some((out, input)) = patch_channels(st, patch) {
            for (s, row) in m.iter_mut().enumerate() {
                for (d, v) in row.iter_mut().enumerate() {
                    if s as u32 >= out || d as u32 >= input {
                        *v = 0.0;
                    }
                }
            }
        }
        tracing::debug!(
            target: "vitars::at9",
            patch = format_args!("{patch:#x}"),
            matrix = format_args!("{:#x}", matrix.addr()),
            cells = format_args!("{m:?}"),
            lr = format_args!("{:#x}", ctx.regs[14]),
            "patch volume matrix"
        );
        let loudest = m
            .iter()
            .flatten()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0f32, f32::max);
        if m.iter().flatten().all(|v| v.is_finite() && *v >= 0.0) {
            st.audio_state.set_patch_cells(patch, None, loudest, m);
        }
    }
    0
}

/// Byte size of the `SceNgsModuleParamHeader` that prefixes each entry in a params
/// BLOCK: `{ SceInt32 moduleId; SceInt32 chan; }`.
///
/// EVIDENCE, from the block this title passes: its first two words are `0` and
/// `0xffffffff` - module 0 (the source player) and "all channels" - and the AT9 params
/// descriptor id [`crate::vita::at9`] looks for (`0x01015caa`) sits at `+8`, with the
/// sample-buffer pointer and byte count following it exactly where
/// `At9Voice::load_params` reads them. So the module params start 8 bytes in, and the
/// same reader that serves `sceNgsVoiceUnlockParams` serves this untouched.
const NGS_MODULE_PARAM_HEADER_BYTES: u32 = 8;

/// Offset of `uSize` within the `SceNgsParamsDescriptor` that begins each module's
/// params (`{ SceUInt32 uId; SceUInt32 uSize; }`), used to step to the next entry.
const NGS_PARAMS_DESC_SIZE_OFF: u32 = 4;

/// SceInt32 sceNgsVoiceSetParamsBlock(SceNgsHVoice voice, const SceNgsModuleParamHeader
///     *pParamData, SceUInt32 uSize, SceInt32 *pnErrorCount)
///
/// Apply a whole block of module parameters in one call - the batch form of
/// lock / write / [`voice_unlock_params`], and the form this title's music path uses.
///
/// EVIDENCE for the shape, off the calling code: the caller initialises a stack local,
/// takes its address with `ADD r3, sp, #0`, loads the voice handle and the block pointer
/// from its own state, puts a byte count in `r2`, and then TESTS the return value. So the
/// fourth argument is a real out-parameter (not a leftover register) and the return code
/// is acted on.
///
/// The block holds one or more `(header, params)` entries back to back. Each is applied
/// through the SAME path a single unlocked params buffer takes, so an AT9 source set this
/// way plays exactly as one set the other way. The walk is self-checking: if the entries
/// do not tile `uSize` exactly then this reading of the layout is wrong for that block,
/// and it says so instead of applying whatever it happened to land on.
#[hostcall]
pub(super) fn voice_set_params_block(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    voice: u32,
    block: Ptr,
    size: u32,
    error_count: Ptr,
) -> i32 {
    let mut applied = 0u32;
    if !block.is_null() {
        let mut off = 0u32;
        while off + NGS_MODULE_PARAM_HEADER_BYTES + 8 <= size {
            let base = block.addr() + off;
            let module = ctx.read_u32(base);
            let entry = base + NGS_MODULE_PARAM_HEADER_BYTES;
            let entry_bytes = ctx.read_u32(entry + NGS_PARAMS_DESC_SIZE_OFF);
            // THE ENTRY BECOMES THE VOICE'S CURRENT PARAMETERS - the same state a later
            // `sceNgsVoiceLockParams` hands back - and is applied FROM there.
            //
            // A title sets a voice up whole through a block and then changes single fields
            // through lock/unlock, writing only those fields (it never re-writes the rest:
            // lock returns the voice's current parameters on the device). Applying the block
            // straight from the title's memory left the lock buffer holding only what locks had
            // written, so every later unlock read channels 0, format 0 and an EMPTY buffer
            // chain and was refused - MEASURED on one fighting title: 2,907 unlocks, every one
            // carrying only a new playback rate (22050..33600 Hz per sound) and every one
            // dropped, so its sounds played at whatever rate their block named.
            // `VITARS_NGS_BLOCK_STATE=0` is the arm back: apply from the title's memory only.
            static BLOCK_STATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let block_state = *BLOCK_STATE.get_or_init(|| {
                !matches!(
                    crate::knobs::var("VITARS_NGS_BLOCK_STATE").as_deref(),
                    Ok("0")
                )
            });
            let params = if block_state && entry_bytes != 0 && entry_bytes <= NGS_BLOCK_SIZE {
                let id = ctx.read_u32(entry);
                let state = voice_params_state(ctx, st, voice, module, id);
                // Onto the stack, not a `Vec`: an entry is at most
                // `NGS_BLOCK_SIZE` bytes and this runs per params write.
                // The borrow check keeps the old short-read behaviour for
                // an entry that runs past guest memory, which a stack
                // copy zero-filled by `read_into` would not.
                if ctx.borrow_bytes(entry, entry_bytes as usize).is_some() {
                    let mut bytes = [0u8; NGS_BLOCK_SIZE as usize];
                    ctx.read_into(entry, &mut bytes[..entry_bytes as usize]);
                    ctx.write_bytes(state, &bytes[..entry_bytes as usize]);
                } else {
                    let bytes = ctx.read_bytes(entry, entry_bytes as usize);
                    ctx.write_bytes(state, &bytes);
                }
                state
            } else {
                entry
            };
            // Module 0 is the source player; its params carry the AT9 buffer + config.
            // Of the rest, only the buss module is understood - see `set_module_params`.
            if module == 0 {
                st.audio_state.at9.set_player_params(ctx, voice, params);
            } else if !st.audio_state.at9.set_module_params(ctx, voice, params) {
                // COUNTED exactly as `voice_unlock_params` counts its unrecognised modules.
                // This path used to drop them without a trace, so a title that sets its
                // params through blocks showed an EMPTY unknown-module census while its
                // mix ran 5x hot - the one report that names the missing stage was blind
                // to the route the title actually used.
                let id = ctx.read_u32(params);
                let mut bytes = [0u8; 48];
                ctx.read_into(params, &mut bytes);
                let is_buss = st.audio_state.at9.is_buss(voice);
                crate::vita::at9::note_unknown_module(id, module, is_buss, &bytes);
            }
            applied += 1;
            // A zero or absurd size cannot be stepped over; stop rather than spin.
            if entry_bytes == 0 || entry_bytes > size {
                break;
            }
            off += NGS_MODULE_PARAM_HEADER_BYTES + entry_bytes;
        }
        if off != size {
            report_block_layout_mismatch(size, off, applied);
        }
    }
    // The caller reads this back; leaving its initialised local alone would let it act on
    // whatever it happened to put there.
    if !error_count.is_null() {
        ctx.write_u32(error_count.addr(), 0);
    }
    0
}

/// Say so, once, when a params block does not tile exactly - the entry layout above is
/// REd from one title's music path, and a block that does not fit it is evidence that the
/// reading is incomplete, not something to apply silently.
fn report_block_layout_mismatch(size: u32, walked: u32, entries: u32) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static DONE: AtomicBool = AtomicBool::new(false);
    if !DONE.swap(true, Ordering::Relaxed) {
        eprintln!(
            "sceNgsVoiceSetParamsBlock: block of {size} bytes did not tile into \
             (8-byte header + descriptor size) entries - walked {walked} bytes in \
             {entries} entr(ies). The entry layout is REd from one title; the remainder \
             was NOT applied."
        );
    }
}

#[cfg(test)]
mod at9_section_tests {
    use super::{at9_section, At9Section};

    /// 48 kHz mono, 256-sample frames, 4 per 256-byte superframe: 1024 samples a superframe.
    fn geo() -> vitars_atrac9::CodecInfo {
        vitars_atrac9::CodecInfo::parse([0xFE, 0x70, 0x07, 0xF0]).unwrap()
    }

    #[test]
    fn a_section_is_whole_superframes_with_the_overhang_as_skips() {
        // Samples 1500..4000 lie in superframes 1..=3: bytes 256..1024, skip 476 + 96.
        assert_eq!(
            at9_section(geo(), 1500, 2500),
            Some(At9Section { start_byte: 256, num_bytes: 768, start_skip: 476, end_skip: 96 })
        );
        // Aligned on both ends: no skips.
        assert_eq!(
            at9_section(geo(), 0, 2048),
            Some(At9Section { start_byte: 0, num_bytes: 512, start_skip: 0, end_skip: 0 })
        );
    }

    #[test]
    fn an_empty_or_negative_run_is_refused() {
        assert_eq!(at9_section(geo(), 0, 0), None);
        assert_eq!(at9_section(geo(), -1, 10), None);
    }
}

#[cfg(test)]
mod lock_params_tests {
    //! The lock/write/unlock cycle a title's music takes, end to end against real
    //! `VitaState` and guest memory.
    //!
    //! These pin the contract whose absence made EVERY title silent: a params buffer
    //! handed back by `sceNgsVoiceLockParams` must already carry its
    //! `SceNgsParamsDescriptor` id, because the title never writes one and the AT9
    //! reader rejects the source without it. The failure had no symptom other than
    //! correctly-paced digital silence, which is why it survived a working decoder, a
    //! working mixer and a working browser sink.
    use super::*;
    use crate::host_calls::{GuestCtx, SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use crate::REG_COUNT;

    /// The AT9 params descriptor id, as `vita::at9` matches it.
    const AT9_PLAYER_ID: u32 = 0x0101_5caa;
    /// Offsets inside the player params, mirrored from `vita::at9`.
    const OFF_BUFFER_PTR: u32 = 0x08;
    const OFF_BUFFER_BYTES: u32 = 0x0c;
    const OFF_CHANNELS: u32 = 0x58;
    const OFF_CONFIG: u32 = 0x5c;

    /// A real ATRAC9 config word (48 kHz stereo), taken from a title's music voice. It
    /// is a four-byte format descriptor, and the decoder must accept it for the voice
    /// to start - which is what makes `plays` below a genuine end-to-end assertion
    /// rather than a check that we set a flag.
    const AT9_CONFIG: [u8; 4] = [0xfe, 0x74, 0x09, 0xf0];

    /// Guest memory large enough for `galloc` (which starts a megabyte above the base)
    /// plus the 5 MB main-stack reserve it refuses to encroach on.
    const MEM_BYTES: u32 = 16 * 1024 * 1024;

    struct Harness {
        st: VitaState,
        mem: Vec<u8>,
        regs: [u32; REG_COUNT],
        vfp: [u32; VFP_ARG_COUNT],
    }

    impl Harness {
        fn new() -> Harness {
            Harness {
                st: VitaState::new(0, MEM_BYTES, Box::new(DeterministicWorld::default())),
                mem: vec![0u8; MEM_BYTES as usize],
                regs: [0u32; REG_COUNT],
                vfp: [0u32; VFP_ARG_COUNT],
            }
        }

        /// Call a host handler with the given guest arguments in r0..r3.
        fn call(&mut self, f: fn(&mut GuestCtx, &mut VitaState), args: [u32; 4]) {
            self.regs[..4].copy_from_slice(&args);
            let mut mem = SliceMemory(&mut self.mem);
            let mut ctx = GuestCtx::new(&mut self.regs, &mut self.vfp, &mut mem, 0);
            f(&mut ctx, &mut self.st);
        }

        fn read_u32(&self, addr: u32) -> u32 {
            let a = addr as usize;
            u32::from_le_bytes([
                self.mem[a],
                self.mem[a + 1],
                self.mem[a + 2],
                self.mem[a + 3],
            ])
        }

        fn write_u32(&mut self, addr: u32, v: u32) {
            let a = addr as usize;
            self.mem[a..a + 4].copy_from_slice(&v.to_le_bytes());
        }

        /// Lock module 0's AT9 player params and return the buffer the title gets.
        fn lock(&mut self, voice: u32) -> u32 {
            let info = 0x2000u32; // somewhere harmless for the SceNgsBufferInfo out-param
            self.call(voice_lock_params, [voice, 0, AT9_PLAYER_ID, info]);
            self.read_u32(info)
        }

        /// Fill in a params buffer the way a title does: everything but the id.
        fn write_source(&mut self, buf: u32, data_ptr: u32, data_bytes: u32) {
            self.write_u32(buf + OFF_BUFFER_PTR, data_ptr);
            self.write_u32(buf + OFF_BUFFER_BYTES, data_bytes);
            self.write_u32(buf + OFF_CHANNELS, 2);
            let a = (buf + OFF_CONFIG) as usize;
            self.mem[a..a + 4].copy_from_slice(&AT9_CONFIG);
        }
    }

    /// THE REGRESSION. Lock must hand back a buffer that already names which params
    /// interface it is - the title asked for one by id and writes only the fields it
    /// wants to change.
    #[test]
    fn locked_params_buffer_carries_its_descriptor_id() {
        let mut h = Harness::new();
        let buf = h.lock(0x1234);
        assert_ne!(buf, 0, "lock must hand back a buffer");
        assert_eq!(
            h.read_u32(buf),
            AT9_PLAYER_ID,
            "the params buffer must carry the descriptor id the caller locked; a zero here \
             is the defect that made every AT9 source be rejected and every title silent"
        );
        assert_eq!(
            h.read_u32(buf + NGS_PARAMS_DESC_SIZE_OFF),
            96,
            "uSize must be the size of the PARAMS INTERFACE locked (96 for the AT9 player), \
             not the size of the block allocated for it - the readers check it to confirm they \
             are looking at the struct they were REd from, so a block size here makes every \
             voice that arrives this way refuse itself"
        );
    }

    /// The same buffer, filled in as a title fills it, is accepted as an AT9 source and
    /// the voice actually starts - which requires the real decoder to accept the config.
    #[test]
    fn a_locked_and_unlocked_source_plays() {
        let mut h = Harness::new();
        let voice = 0x1234;
        let buf = h.lock(voice);
        // A source buffer somewhere in guest memory; the bytes need not decode for the
        // voice to START, which is the step this test is about.
        h.write_source(buf, 0x0020_0000, 0x3fc0);
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        h.call(voice_play, [voice, 0, 0, 0]);
        assert!(
            h.st.audio_state.at9.any_playing(),
            "after lock -> write -> unlock -> play the voice must be playing; if it is not, \
             the source was rejected and the title will be silent"
        );
    }

    /// A voice that is playing says so. The streaming engine that reads this right after
    /// `sceNgsVoicePlay` kills the voice on AVAILABLE, so an unconditional AVAILABLE here
    /// was a title with no sound at all.
    #[test]
    fn a_playing_voice_reports_active() {
        let mut h = Harness::new();
        let voice = 0x1234;
        let buf = h.lock(voice);
        h.write_source(buf, 0x0020_0000, 0x3fc0);
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        let info = 0x3000u32;
        h.write_u32(info, 0xdead_beef);
        h.call(voice_get_info, [voice, info, 0, 0]);
        assert_eq!(
            h.read_u32(info),
            0,
            "a voice that was never played is AVAILABLE"
        );
        h.call(voice_play, [voice, 0, 0, 0]);
        h.call(voice_get_info, [voice, info, 0, 0]);
        assert_eq!(h.read_u32(info), 1, "a playing voice is ACTIVE");
        h.call(voice_stop, [voice, 0, 0, 0]);
        h.call(voice_get_info, [voice, info, 0, 0]);
        assert_eq!(h.read_u32(info), 0, "a killed voice is AVAILABLE again");
    }

    /// THE REGRESSION. `SceNgsVoiceInfo` word 5 is the count of system updates that processed
    /// the voice since its key-on, and it is WRITTEN, whatever the caller's buffer held: a
    /// streamer reads the player's play cursor only once it is non-zero, so a stale zero
    /// there froze every stream of one title and kept a narration line "playing" forever.
    #[test]
    fn voice_info_counts_the_updates_since_key_on() {
        let mut h = Harness::new();
        let voice = 0x1234;
        let buf = h.lock(voice);
        h.write_source(buf, 0x0020_0000, 0x3fc0);
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        let info = 0x3000u32;
        let updates = |h: &mut Harness| {
            // Stack garbage in the word, as the caller's frame had it.
            h.write_u32(info + NGS_VOICE_INFO_UPDATES_OFF, 0xdead_beef);
            h.call(voice_get_info, [voice, info, 0, 0]);
            h.read_u32(info + NGS_VOICE_INFO_UPDATES_OFF)
        };
        assert_eq!(updates(&mut h), 0, "a voice that was never played has had no updates");
        h.call(system_update, [0, 0, 0, 0]);
        assert_eq!(updates(&mut h), 0, "an update does not count a voice that is not playing");
        h.call(voice_play, [voice, 0, 0, 0]);
        assert_eq!(
            updates(&mut h),
            0,
            "just keyed on, the voice has not been through an update yet - the streamer must \
             still see its cursor at the start"
        );
        h.call(system_update, [0, 0, 0, 0]);
        h.call(system_update, [0, 0, 0, 0]);
        assert_eq!(updates(&mut h), 2, "each system update that processes the voice counts");
        h.call(voice_set_paused_for_test, [voice, 1, 0, 0]);
        h.call(system_update, [0, 0, 0, 0]);
        assert_eq!(updates(&mut h), 2, "a paused voice is not processed, so it is not counted");
        h.call(voice_set_paused_for_test, [voice, 0, 0, 0]);
        h.call(system_update, [0, 0, 0, 0]);
        assert_eq!(updates(&mut h), 3);
        h.call(voice_play, [voice, 0, 0, 0]);
        assert_eq!(updates(&mut h), 0, "a new key-on starts the count again");
        h.call(system_update, [0, 0, 0, 0]);
        h.call(voice_stop, [voice, 0, 0, 0]);
        assert_eq!(updates(&mut h), 0, "a voice that is not playing reports no updates");
    }

    /// `voice_set_paused` with its `paused` flag taken from r1, so the harness can drive it.
    fn voice_set_paused_for_test(ctx: &mut GuestCtx, st: &mut VitaState) {
        let paused = ctx.arg(1) != 0;
        voice_set_paused(ctx, st, paused);
    }

    /// Releasing a rack stops the voices it handed out, and only those: a title frees the
    /// memory a released rack's params point into, so a voice left playing decodes freed
    /// memory.
    #[test]
    fn a_released_rack_stops_its_voices() {
        let mut h = Harness::new();
        let (rack_a, rack_b, out) = (0x5000u32, 0x6000u32, 0x2100u32);
        let voice_of = |h: &mut Harness, rack: u32| {
            h.call(rack_get_voice_handle, [rack, 0, out, 0]);
            let voice = h.read_u32(out);
            let buf = h.lock(voice);
            h.write_source(buf, 0x0020_0000, 0x3fc0);
            h.call(voice_unlock_params, [voice, 0, 0, 0]);
            h.call(voice_play, [voice, 0, 0, 0]);
            voice
        };
        let (va, vb) = (voice_of(&mut h, rack_a), voice_of(&mut h, rack_b));
        assert!(h.st.audio_state.at9.is_playing(va) && h.st.audio_state.at9.is_playing(vb));
        h.call(rack_release, [rack_a, 0, 0, 0]);
        assert!(
            !h.st.audio_state.at9.is_playing(va),
            "the released rack's voice must stop"
        );
        assert!(
            h.st.audio_state.at9.is_playing(vb),
            "another rack's voice must keep playing"
        );
        h.call(system_release, [0, 0, 0, 0]);
        assert!(
            !h.st.audio_state.at9.any_playing(),
            "releasing the system stops every voice"
        );
    }

    /// `sceNgsPatchGetInfo` reports the source voice's channels as the patch's OUTPUT channels
    /// and the destination's as its INPUT channels, each its rack's channels per voice - the
    /// counts a title sizes its volume matrix by.
    #[test]
    fn patch_info_reports_each_end_s_rack_channels() {
        let mut h = Harness::new();
        let (desc, handle, out, setup, info) =
            (0x3000u32, 0x3100u32, 0x3200u32, 0x3300u32, 0x3400u32);
        let voice_in_rack = |h: &mut Harness, def_nid: u32, channels: u32| {
            let def = voice_def_get_for(&mut h.st, def_nid);
            h.write_u32(desc, def);
            h.write_u32(desc + 4, 1);
            h.write_u32(desc + 8, channels);
            h.call(rack_init, [0, 0, desc, handle]);
            let rack = h.read_u32(handle);
            h.call(rack_get_voice_handle, [rack, 0, out, 0]);
            h.read_u32(out)
        };
        let mono = voice_in_rack(&mut h, crate::nid::ngs::VOICE_DEF_GET_ATRAC9_VOICE, 1);
        let buss = voice_in_rack(&mut h, crate::nid::ngs::VOICE_DEF_GET_MIXER_BUSS, 2);
        h.write_u32(setup, mono);
        h.write_u32(setup + 0x0c, buss);
        h.call(patch_create_routing, [setup, handle, 0, 0]);
        let patch = h.read_u32(handle);
        h.write_u32(info, 0xdead_beef);
        h.write_u32(info + 4, 0xdead_beef);
        h.call(patch_get_info, [patch, info, 0, 0]);
        assert_eq!(
            (h.read_u32(info), h.read_u32(info + 4)),
            (1, 2),
            "mono source into a stereo buss"
        );
    }

    /// A voice of a rack built from a BUSS definition is a buss from the start: playing it
    /// before anything routes into it is not a sound without a source. A voice of a source
    /// rack played the same way still is.
    #[test]
    fn a_buss_rack_voice_played_before_its_routing_is_not_a_silent_sound() {
        let mut h = Harness::new();
        let (desc, handle, out) = (0x3000u32, 0x3100u32, 0x3200u32);
        let rack_of = |h: &mut Harness, def_nid: u32| {
            let def = voice_def_get_for(&mut h.st, def_nid);
            h.write_u32(desc, def);
            h.write_u32(desc + 4, 1);
            h.call(rack_init, [0, 0, desc, handle]);
            let rack = h.read_u32(handle);
            h.call(rack_get_voice_handle, [rack, 0, out, 0]);
            h.read_u32(out)
        };
        let buss = rack_of(&mut h, crate::nid::ngs::VOICE_DEF_GET_MIXER_BUSS);
        let source = rack_of(&mut h, crate::nid::ngs::VOICE_DEF_GET_ATRAC9_VOICE);
        assert_ne!(buss, source);
        h.call(voice_play, [buss, 0, 0, 0]);
        h.call(voice_play, [source, 0, 0, 0]);
        assert!(!h.st.audio_state.at9.counted_without_source(buss));
        assert!(h.st.audio_state.at9.counted_without_source(source));
    }

    /// `sceNgsVoiceDefGetPauserBuss` and `sceNgsVoiceDefGetPitchShiftBuss`,
    /// dispatched by raw NID: the last two published voice-definition
    /// getters. Each hands back its own stable nonzero definition pointer,
    /// distinct from the other and from a sibling buss, and a rack built
    /// from either is recognised as a buss rack like every other buss.
    #[test]
    fn pauser_and_pitch_shift_buss_definitions_are_distinct_and_stable() {
        const PAUSER: u32 = 0x2144_85D6;
        const PITCH_SHIFT: u32 = 0xFBE5_15D4;
        const MIXER: u32 = 0xE0AC_8776;
        let mut h = Harness::new();
        let get = |h: &mut Harness, nid: u32| {
            h.regs = [0; REG_COUNT];
            h.regs[13] = 0x700;
            let mut mem = SliceMemory(&mut h.mem);
            let mut ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut h.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            h.regs[0]
        };
        let pauser = get(&mut h, PAUSER);
        let pitch = get(&mut h, PITCH_SHIFT);
        let mixer = get(&mut h, MIXER);
        assert!(pauser != 0 && pitch != 0 && mixer != 0);
        assert_ne!(pauser, pitch);
        assert_ne!(pauser, mixer);
        assert_ne!(pitch, mixer);
        // The same getter hands back the same definition every time.
        assert_eq!(get(&mut h, PAUSER), pauser);
        assert_eq!(get(&mut h, PITCH_SHIFT), pitch);
        // A rack described with either definition is a buss rack, so its
        // voice played before routing is not a sound without a source.
        let (desc, handle, out) = (0x3000u32, 0x3100u32, 0x3200u32);
        for def in [pauser, pitch] {
            h.write_u32(desc, def);
            h.write_u32(desc + 4, 1);
            h.call(rack_init, [0, 0, desc, handle]);
            let rack = h.read_u32(handle);
            h.call(rack_get_voice_handle, [rack, 0, out, 0]);
            let voice = h.read_u32(out);
            h.call(voice_play, [voice, 0, 0, 0]);
            assert!(!h.st.audio_state.at9.counted_without_source(voice));
        }
    }

    /// The PCM player's params descriptor id and the fields a raw-s16 source needs.
    const PCM_PLAYER_ID: u32 = 0x0101_5ce6;

    /// THE STREAMING CONTRACT. Two 12-byte buffer descriptors chained 0 -> 1 -> end play in
    /// order, raise a SWAPPED event naming the slot that finished, then END_OF_DATA naming
    /// the last slot - and a refill written while the voice plays does not restart it.
    #[test]
    fn a_buffer_chain_plays_through_and_raises_its_events() {
        use super::super::at9::PlayerEvent;
        let mut h = Harness::new();
        let voice = 0x1234;
        let info = 0x2000u32;
        h.call(voice_lock_params, [voice, 0, PCM_PLAYER_ID, info]);
        let buf = h.read_u32(info);
        // Two mono s16 slots of 8 frames each, holding 1.. and 101.. so the mix says
        // which slot it came from.
        let (a, b) = (0x0020_0000u32, 0x0020_1000u32);
        for i in 0..8u32 {
            h.mem[(a + i * 2) as usize..(a + i * 2 + 2) as usize]
                .copy_from_slice(&(1 + i as i16).to_le_bytes());
            h.mem[(b + i * 2) as usize..(b + i * 2 + 2) as usize]
                .copy_from_slice(&(101 + i as i16).to_le_bytes());
        }
        h.write_u32(buf + 0x08, a);
        h.write_u32(buf + 0x0c, 16);
        h.write_u32(buf + 0x10, 0x0001_0000); // loop 0, next 1
        h.write_u32(buf + 0x14, b);
        h.write_u32(buf + 0x18, 16);
        h.write_u32(buf + 0x1c, 0xffff_0000); // loop 0, next -1
        h.write_u32(buf + 0x38, 48000.0f32.to_bits());
        h.write_u32(buf + 0x3c, 1.0f32.to_bits());
        h.write_u32(buf + 0x4c, 1); // one channel, raw s16
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        h.call(voice_play, [voice, 0, 0, 0]);
        assert!(h.st.audio_state.at9.is_playing(voice));

        let grain = |h: &mut Harness| -> Vec<i32> {
            let mut mix = vec![0i32; 4];
            let mut mem = SliceMemory(&mut h.mem);
            let ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            h.st.audio_state.at9.mix_grain(&ctx, &mut mix, 4, 1, 48000);
            mix
        };
        assert_eq!(grain(&mut h), vec![1, 2, 3, 4]);
        assert!(
            h.st.audio_state.at9.take_events().is_empty(),
            "mid-buffer: no event"
        );
        assert_eq!(grain(&mut h), vec![5, 6, 7, 8]);
        // The refill: slot 0 rewritten while slot 1 is about to play. Must not restart.
        h.write_u32(buf + 0x08, a + 8);
        h.write_u32(buf + 0x0c, 8);
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        assert_eq!(
            grain(&mut h),
            vec![101, 102, 103, 104],
            "the chain moved to slot 1"
        );
        assert_eq!(
            h.st.audio_state.at9.take_events(),
            vec![(voice, PlayerEvent::Swapped { finished: 0 })]
        );
        assert_eq!(grain(&mut h), vec![105, 106, 107, 108]);
        assert_eq!(
            grain(&mut h),
            vec![0, 0, 0, 0],
            "slot 1 names no successor: silence"
        );
        assert_eq!(
            h.st.audio_state.at9.take_events(),
            vec![(voice, PlayerEvent::EndOfData { last: 1 })]
        );
        assert!(!h.st.audio_state.at9.is_playing(voice));
    }

    /// A voice set up WHOLE through `sceNgsVoiceSetParamsBlock` and then given a new playback
    /// rate through lock/unlock - writing ONLY the rate, as a title does - keeps its source,
    /// channels and format and plays at the new rate. Before the block and the lock shared one
    /// state, the unlock read an empty struct, was refused, and the rate change was lost.
    #[test]
    fn a_lock_after_a_params_block_changes_only_what_it_writes() {
        let mut h = Harness::new();
        let voice = 0x1234;
        let a = 0x0020_0000u32;
        for i in 0..64u32 {
            h.mem[(a + i * 2) as usize..(a + i * 2 + 2) as usize]
                .copy_from_slice(&(1 + i as i16).to_le_bytes());
        }
        // The block: module 0, all channels, then a whole PCM player struct.
        let block = 0x0030_0000u32;
        h.write_u32(block, 0);
        h.write_u32(block + 4, 0xffff_ffff);
        let p = block + NGS_MODULE_PARAM_HEADER_BYTES;
        h.write_u32(p, PCM_PLAYER_ID);
        h.write_u32(p + NGS_PARAMS_DESC_SIZE_OFF, 84);
        h.write_u32(p + 0x08, a);
        h.write_u32(p + 0x0c, 128);
        h.write_u32(p + 0x10, 0xffff_0000); // loop 0, next -1
        h.write_u32(p + 0x38, 48000.0f32.to_bits());
        h.write_u32(p + 0x4c, 1); // one channel, raw s16
        let errs = 0x0031_0000u32;
        h.call(
            voice_set_params_block,
            [voice, block, NGS_MODULE_PARAM_HEADER_BYTES + 84, errs],
        );
        h.call(voice_play, [voice, 0, 0, 0]);
        let grain = |h: &mut Harness| -> Vec<i32> {
            let mut mix = vec![0i32; 4];
            let mut mem = SliceMemory(&mut h.mem);
            let ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            h.st.audio_state.at9.mix_grain(&ctx, &mut mix, 4, 1, 48000);
            mix
        };
        assert_eq!(grain(&mut h), vec![1, 2, 3, 4]);
        // Lock hands back the CURRENT parameters - the block's - and the title writes the rate.
        let info = 0x2000u32;
        h.call(voice_lock_params, [voice, 0, PCM_PLAYER_ID, info]);
        let buf = h.read_u32(info);
        assert_eq!(
            h.read_u32(buf + 0x08),
            a,
            "lock must return the source the block set"
        );
        assert_eq!(
            h.mem[(buf + 0x4c) as usize],
            1,
            "lock must return the channel count the block set"
        );
        h.write_u32(buf + 0x38, 24000.0f32.to_bits());
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        assert!(
            h.st.audio_state.at9.is_playing(voice),
            "a rate change must not stop the voice"
        );
        let next = grain(&mut h);
        assert_eq!(
            next[0], 5,
            "a rate change continues from where the voice was"
        );
        assert_ne!(
            next,
            vec![5, 6, 7, 8],
            "the new rate must apply: half speed advances half as far"
        );
    }

    /// The negative control, which is what the engine did before: with the descriptor id
    /// cleared, the identical params are refused. Without this a future change that
    /// stops writing the id would leave both tests above passing for the wrong reason
    /// only if it also broke lock - this pins the id itself as the load-bearing field.
    #[test]
    fn a_source_without_its_descriptor_id_is_refused() {
        let mut h = Harness::new();
        let voice = 0x1234;
        let buf = h.lock(voice);
        h.write_source(buf, 0x0020_0000, 0x3fc0);
        h.write_u32(buf, 0); // undo the descriptor id
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        h.call(voice_play, [voice, 0, 0, 0]);
        assert!(
            !h.st.audio_state.at9.any_playing(),
            "a params buffer with no descriptor id is not an AT9 source and must not play"
        );
    }

    /// `sceNgsVoicePatchSetVolumes`, dispatched by its raw NID: the
    /// published row form of the patch-volume calls. A mono PCM voice
    /// routed through a patch mixes at the gains the row names, a
    /// one-gain row replaces only its first cell, the other output
    /// row does not touch this source, and a null array, a zero
    /// count or an unknown patch answers 0 and changes nothing.
    #[test]
    fn patch_set_volumes_sets_one_output_row_of_the_patch() {
        const SET_VOLUMES: u32 = 0xBD6F_57F0;
        let mut h = Harness::new();
        let voice = 0x1234u32;
        // A mono raw-s16 PCM source holding a constant 100.
        let info = 0x2000u32;
        h.call(voice_lock_params, [voice, 0, PCM_PLAYER_ID, info]);
        let buf = h.read_u32(info);
        let a = 0x0020_0000u32;
        for i in 0..64u32 {
            h.mem[(a + i * 2) as usize..(a + i * 2 + 2) as usize]
                .copy_from_slice(&100i16.to_le_bytes());
        }
        h.write_u32(buf + 0x08, a);
        h.write_u32(buf + 0x0c, 128);
        h.write_u32(buf + 0x10, 0xffff_0000);
        h.write_u32(buf + 0x38, 48000.0f32.to_bits());
        h.write_u32(buf + 0x3c, 1.0f32.to_bits());
        h.write_u32(buf + 0x4c, 1);
        h.call(voice_unlock_params, [voice, 0, 0, 0]);
        // Route the voice through a patch to a destination voice.
        let (setup, handle) = (0x3300u32, 0x3100u32);
        h.write_u32(setup, voice);
        h.write_u32(setup + 0x0c, 0x5678);
        h.call(patch_create_routing, [setup, handle, 0, 0]);
        let patch = h.read_u32(handle);
        assert_ne!(patch, 0, "routing hands back a patch");
        h.call(voice_play, [voice, 0, 0, 0]);
        assert!(h.st.audio_state.at9.is_playing(voice));
        let vols = 0x4000u32;
        let set = |h: &mut Harness, patch: u32, row: u32, gains: &[f32]| -> i32 {
            for (i, g) in gains.iter().enumerate() {
                h.write_u32(vols + i as u32 * 4, g.to_bits());
            }
            h.regs = [0; REG_COUNT];
            h.regs[0] = patch;
            h.regs[1] = row;
            h.regs[2] = vols;
            h.regs[3] = gains.len() as u32;
            h.regs[13] = 0x700;
            let mut mem = SliceMemory(&mut h.mem);
            let mut ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            let out = super::super::dispatch(0, SET_VOLUMES, &mut ctx, &mut h.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{SET_VOLUMES:#010x} must dispatch, not stop the run"
            );
            h.regs[0] as i32
        };
        let grain = |h: &mut Harness| -> Vec<i32> {
            let mut mix = vec![0i32; 8];
            let mut mem = SliceMemory(&mut h.mem);
            let ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            h.st.audio_state.at9.mix_grain(&ctx, &mut mix, 4, 2, 48000);
            mix
        };
        // Row 0 to both inputs: left at half, right at a quarter.
        assert_eq!(set(&mut h, patch, 0, &[0.5, 0.25]), 0, "two-gain row");
        assert_eq!(grain(&mut h), vec![50, 25, 50, 25, 50, 25, 50, 25]);
        // A one-gain row replaces only the first cell.
        assert_eq!(set(&mut h, patch, 0, &[1.0]), 0, "one-gain row");
        assert_eq!(grain(&mut h), vec![100, 25, 100, 25, 100, 25, 100, 25]);
        // The other output row is not this mono source's row.
        assert_eq!(set(&mut h, patch, 1, &[0.5, 0.5]), 0, "other row");
        assert_eq!(grain(&mut h), vec![100, 25, 100, 25, 100, 25, 100, 25]);
        // A negative gain is refused for its cell; its neighbour applies.
        assert_eq!(set(&mut h, patch, 0, &[-1.0, 0.5]), 0, "negative gain");
        assert_eq!(grain(&mut h), vec![100, 50, 100, 50, 100, 50, 100, 50]);
        // Null array, zero count and unknown patch change nothing.
        h.regs = [0; REG_COUNT];
        h.regs[0] = patch;
        h.regs[2] = 0;
        h.regs[3] = 2;
        h.regs[13] = 0x700;
        {
            let mut mem = SliceMemory(&mut h.mem);
            let mut ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            let out = super::super::dispatch(0, SET_VOLUMES, &mut ctx, &mut h.st);
            assert!(matches!(out, crate::SvcOutcome::Continue));
        }
        assert_eq!(h.regs[0] as i32, 0, "null volumes");
        assert_eq!(set(&mut h, patch, 0, &[]), 0, "zero count");
        assert_eq!(set(&mut h, 0x9999, 0, &[0.0, 0.0]), 0, "unknown patch");
        assert_eq!(grain(&mut h), vec![100, 50, 100, 50, 100, 50, 100, 50]);
        // The gains array is read, never written.
        assert_eq!(h.read_u32(vols), 0.0f32.to_bits());
        assert_eq!(h.read_u32(vols + 4), 0.0f32.to_bits());
    }

    /// The internal voice-definition getters
    /// (`sceNgsVoiceDefGet*Internal`, `psp2/ngs_internal.h`), dispatched
    /// by raw NID: each is the SceNgsInternal twin of a published
    /// SceNgsUser getter with the identical declaration, so it hands
    /// back the same definition pointer as its user form, stable
    /// across calls and distinct from every other definition. A rack
    /// described with an internal buss definition is a buss rack, and
    /// one described with an internal source definition is not.
    #[test]
    fn internal_voice_definition_getters_match_the_user_forms() {
        // (internal NID, user NID, internal name), derived from
        // db/360 SceNgs.yml and SceNgsUser.yml.
        const DEFS: [(u32, u32, &str); 18] = [
            (
                0xA907_D598,
                0x14EF_65A0,
                "sceNgsVoiceDefGetAtrac9VoiceInternal",
            ),
            (
                0x61DD_58F9,
                0x0E0A_CB68,
                "sceNgsVoiceDefGetCompressorBussInternal",
            ),
            (
                0xE962_F447,
                0x1AF8_3512,
                "sceNgsVoiceDefGetCompressorSideChainBussInternal",
            ),
            (
                0xAF82_77C3,
                0x4D70_5E3E,
                "sceNgsVoiceDefGetDelayBussInternal",
            ),
            (
                0x8D01_4678,
                0xAAD9_0DEB,
                "sceNgsVoiceDefGetDistortionBussInternal",
            ),
            (
                0xE063_536C,
                0xF6B6_8C31,
                "sceNgsVoiceDefGetEnvelopeBussInternal",
            ),
            (0x251F_58F5, 0xF964_120E, "sceNgsVoiceDefGetEqBussInternal"),
            (
                0xE204_946B,
                0x79A1_21D1,
                "sceNgsVoiceDefGetMasterBussInternal",
            ),
            (
                0xB863_6646,
                0xE0AC_8776,
                "sceNgsVoiceDefGetMixerBussInternal",
            ),
            (
                0x96FE_3B3C,
                0x2144_85D6,
                "sceNgsVoiceDefGetPauserBussInternal",
            ),
            (
                0x1876_116F,
                0xFBE5_15D4,
                "sceNgsVoiceDefGetPitchshiftBussInternal",
            ),
            (
                0x6A63_7E1C,
                0x9DCF_50F5,
                "sceNgsVoiceDefGetReverbBussInternal",
            ),
            (
                0x3051_D319,
                0x1F51_C2BA,
                "sceNgsVoiceDefGetSasEmuVoiceInternal",
            ),
            (
                0x1045_7017,
                0xCD63_A2BF,
                "sceNgsVoiceDefGetScreamVoiceAT9Internal",
            ),
            (
                0x5E4A_DC7F,
                0xCE53_BC33,
                "sceNgsVoiceDefGetScreamVoiceInternal",
            ),
            (
                0x6A76_8149,
                0x45CF_2A73,
                "sceNgsVoiceDefGetSimpleAtrac9VoiceInternal",
            ),
            (
                0x41C1_D637,
                0x0D53_99CF,
                "sceNgsVoiceDefGetSimpleVoiceInternal",
            ),
            (
                0x1224_105B,
                0xE9B5_72B7,
                "sceNgsVoiceDefGetTemplate1Internal",
            ),
        ];
        let mut h = Harness::new();
        let get = |h: &mut Harness, nid: u32| {
            h.regs = [0; REG_COUNT];
            h.regs[13] = 0x700;
            let mut mem = SliceMemory(&mut h.mem);
            let mut ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut h.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            h.regs[0]
        };
        let mut pointers = Vec::new();
        for (index, (internal, user, name)) in DEFS.iter().enumerate() {
            assert_eq!(crate::nid::name(*internal), *name, "name table");
            // Alternate which spelling is asked first: the definition
            // is one object however it is reached.
            let (first, second) = if index % 2 == 0 {
                (get(&mut h, *internal), get(&mut h, *user))
            } else {
                (get(&mut h, *user), get(&mut h, *internal))
            };
            assert_ne!(first, 0, "{name} hands back a definition");
            assert_eq!(first, second, "{name} is its user form's definition");
            assert_eq!(get(&mut h, *internal), first, "{name} is stable");
            pointers.push(first);
        }
        let mut distinct = pointers.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), DEFS.len(), "every definition is distinct");
        // A rack described with an internal buss definition is a buss
        // rack, so its voice played before routing is not a sound
        // without a source; an internal source definition's is.
        let (desc, handle, out) = (0x3000u32, 0x3100u32, 0x3200u32);
        let rack_voice = |h: &mut Harness, def: u32| {
            h.write_u32(desc, def);
            h.write_u32(desc + 4, 1);
            h.call(rack_init, [0, 0, desc, handle]);
            let rack = h.read_u32(handle);
            h.call(rack_get_voice_handle, [rack, 0, out, 0]);
            h.read_u32(out)
        };
        let buss = rack_voice(&mut h, pointers[8]);
        let source = rack_voice(&mut h, pointers[0]);
        h.call(voice_play, [buss, 0, 0, 0]);
        h.call(voice_play, [source, 0, 0, 0]);
        assert!(!h.st.audio_state.at9.counted_without_source(buss));
        assert!(h.st.audio_state.at9.counted_without_source(source));
    }
    /// The internal size and voice-handle getters
    /// (`psp2/ngs_internal.h`), dispatched by raw NID: each is the
    /// SceNgsInternal twin of a published SceNgsUser getter with the
    /// identical declaration, so the required sizes match the user
    /// forms and a voice handle is the same memoised voice however
    /// it is reached.
    #[test]
    fn internal_size_and_voice_handle_getters_match_user_forms() {
        // Raw NIDs derived from db/360 SceNgs.yml and SceNgsUser.yml.
        const SYSTEM_SIZE_INTERNAL: u32 = 0x19FF_8A35;
        const SYSTEM_SIZE_USER: u32 = 0x6CE8_B36F;
        const RACK_SIZE_INTERNAL: u32 = 0x47F1_3846;
        const RACK_SIZE_USER: u32 = 0x4773_18C0;
        const VOICE_HANDLE_INTERNAL: u32 = 0x8DA7_8916;
        const VOICE_HANDLE_USER: u32 = 0xFE1A_98E9;
        assert_eq!(
            crate::nid::name(SYSTEM_SIZE_INTERNAL),
            "sceNgsSystemGetRequiredMemorySizeInternal"
        );
        assert_eq!(
            crate::nid::name(RACK_SIZE_INTERNAL),
            "sceNgsRackGetRequiredMemorySizeInternal"
        );
        assert_eq!(
            crate::nid::name(VOICE_HANDLE_INTERNAL),
            "sceNgsRackGetVoiceHandleInternal"
        );
        let mut h = Harness::new();
        let call = |h: &mut Harness, nid: u32, args: [u32; 4]| {
            h.regs = [0; REG_COUNT];
            h.regs[..4].copy_from_slice(&args);
            h.regs[13] = 0x700;
            let mut mem = SliceMemory(&mut h.mem);
            let mut ctx = GuestCtx::new(&mut h.regs, &mut h.vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, &mut h.st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            h.regs[0] as i32
        };
        let (params, desc) = (0x3100u32, 0x3200u32);
        for addr in [params, desc] {
            h.write_u32(addr, 0xA5A5_A5A5);
        }
        let (sys_internal, sys_user) = (0x3000u32, 0x3004u32);
        h.write_u32(sys_internal, 0x1111_1111);
        h.write_u32(sys_user, 0x2222_2222);
        assert_eq!(call(&mut h, SYSTEM_SIZE_INTERNAL, [params, sys_internal, 0, 0]), 0);
        assert_eq!(call(&mut h, SYSTEM_SIZE_USER, [params, sys_user, 0, 0]), 0);
        assert_ne!(h.read_u32(sys_internal), 0, "system size is nonzero");
        assert_eq!(h.read_u32(sys_internal), h.read_u32(sys_user));
        assert_eq!(call(&mut h, SYSTEM_SIZE_INTERNAL, [params, 0, 0, 0]), 0);
        let (rack_internal, rack_user) = (0x3010u32, 0x3014u32);
        h.write_u32(rack_internal, 0x3333_3333);
        h.write_u32(rack_user, 0x4444_4444);
        assert_eq!(
            call(&mut h, RACK_SIZE_INTERNAL, [0x1234, desc, rack_internal, 0]),
            0
        );
        assert_eq!(call(&mut h, RACK_SIZE_USER, [0x1234, desc, rack_user, 0]), 0);
        assert_ne!(h.read_u32(rack_internal), 0, "rack size is nonzero");
        assert_eq!(h.read_u32(rack_internal), h.read_u32(rack_user));
        assert_eq!(call(&mut h, RACK_SIZE_INTERNAL, [0x1234, desc, 0, 0]), 0);
        assert_eq!(h.read_u32(params), 0xA5A5_A5A5, "params untouched");
        assert_eq!(h.read_u32(desc), 0xA5A5_A5A5, "description untouched");
        let (voice_internal, voice_user) = (0x3020u32, 0x3024u32);
        assert_eq!(
            call(&mut h, VOICE_HANDLE_INTERNAL, [0x4000, 2, voice_internal, 0]),
            0
        );
        assert_eq!(call(&mut h, VOICE_HANDLE_USER, [0x4000, 2, voice_user, 0]), 0);
        let voice = h.read_u32(voice_internal);
        assert_ne!(voice, 0, "voice handle is nonzero");
        assert_eq!(voice, h.read_u32(voice_user), "same rack voice either way");
        assert_eq!(
            call(&mut h, VOICE_HANDLE_INTERNAL, [0x4000, 3, voice_user, 0]),
            0
        );
        assert_ne!(h.read_u32(voice_user), voice, "next index is another voice");
        assert_eq!(
            call(&mut h, VOICE_HANDLE_INTERNAL, [0x5000, 2, voice_user, 0]),
            0
        );
        assert_ne!(h.read_u32(voice_user), voice, "another rack is another voice");
        assert_eq!(call(&mut h, VOICE_HANDLE_INTERNAL, [0x6000, 0, 0, 0]), 0);
        assert_eq!(
            call(&mut h, VOICE_HANDLE_USER, [0x6000, 0, voice_user, 0]),
            0
        );
        assert_ne!(h.read_u32(voice_user), 0, "null output still memoises");
    }

    /// Price the per-frame NGS crossings: params-block writes in their
    /// shapes and patch volume/info against a full routing graph.
    /// `cargo test --release -p vitars-core --lib ngs_crossing_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn ngs_crossing_bench() {
        use crate::nid::{lib, ngs};
        const BASE: u32 = 0x1000_0000;
        const ITERS: u32 = 200_000;
        let bench = |name: &str, mut f: Box<dyn FnMut() -> u32>| {
            for _ in 0..10_000 {
                std::hint::black_box(f());
            }
            let mut best = u128::MAX;
            for _ in 0..5 {
                let start = std::time::Instant::now();
                for _ in 0..ITERS {
                    std::hint::black_box(f());
                }
                best = best.min(start.elapsed().as_nanos() / u128::from(ITERS));
            }
            eprintln!("{name}: {best} ns/call");
        };
        let mk = |setup: &dyn Fn(&mut Vec<u8>)| {
            let mut mem = vec![0u8; 0x400_0000];
            setup(&mut mem);
            let mut st = VitaState::new(
                BASE,
                0x400_0000,
                Box::new(DeterministicWorld::default()),
            );
            st.set_preemptive(true);
            st.set_current(0x1234);
            (mem, st)
        };
        let word = |mem: &mut Vec<u8>, addr: u32, v: u32| {
            let o = (addr - BASE) as usize;
            mem[o..o + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Params block shapes. Block: header(module, chan) + params(id, size, ...).
        // The block sits high, clear of the guest allocator.
        for (name, module, id, size) in [
            ("ngs-block module0-unknown-id", 0u32, 0x0101_0001u32, 96u32),
            ("ngs-block module1-unknown", 1, 0x0101_0002, 40),
            ("ngs-block module0-at9", 0, 0x0101_5caa, 96),
            ("ngs-block module1-buss", 1, 0x0101_5ce1, 40),
        ] {
            let block = BASE + 0x30_0000;
            let (mut mem, mut st) = mk(&|mem| {
                word(mem, block, module);
                word(mem, block + 4, 0xffff_ffff);
                word(mem, block + 8, id);
                word(mem, block + 12, size);
                word(mem, block + 8 + 0x08, BASE + 0x20_0000);
                word(mem, block + 8 + 0x0c, 0x3fc0);
                word(mem, block + 8 + 0x58, 2);
                let o = (block + 8 + 0x5c - BASE) as usize;
                mem[o..o + 4].copy_from_slice(&[0xfe, 0x74, 0x09, 0xf0]);
                word(mem, block + 8 + 0x10, 0.5f32.to_bits());
            });
            let total = 8 + size;
            bench(name, Box::new(move || {
                let mut regs = [0u32; REG_COUNT];
                regs[..4].copy_from_slice(&[0x1234, block, total, BASE + 0x3000]);
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut slice = SliceMemory(&mut mem);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
                crate::vita::dispatch(lib::SCE_NGS, ngs::VOICE_SET_PARAMS_BLOCK, &mut ctx, &mut st);
                regs[0]
            }));
        }
        for (name, fill) in [
            ("ngs-block module0-pcm", true),
            ("ngs-block module0-pcm-nosrc", false),
        ] {
            let block = BASE + 0x30_0000;
            let (mut mem, mut st) = mk(&|mem| {
                word(mem, block, 0);
                word(mem, block + 4, 0xffff_ffff);
                word(mem, block + 8, 0x0101_5ce6);
                word(mem, block + 12, 84);
                if fill {
                    word(mem, block + 8 + 0x08, BASE + 0x20_0000);
                    word(mem, block + 8 + 0x0c, 0x4000);
                }
                word(mem, block + 8 + 0x38, 48000f32.to_bits());
                word(mem, block + 8 + 0x3c, 0.5f32.to_bits());
                let o = (block + 8 + 0x4c - BASE) as usize;
                mem[o] = 2; // channels
                mem[o + 3] = 0; // format s16 at +0x4f
            });
            bench(name, Box::new(move || {
                let mut regs = [0u32; REG_COUNT];
                regs[..4].copy_from_slice(&[0x1234, block, 92, BASE + 0x3000]);
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut slice = SliceMemory(&mut mem);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
                crate::vita::dispatch(lib::SCE_NGS, ngs::VOICE_SET_PARAMS_BLOCK, &mut ctx, &mut st);
                regs[0]
            }));
        }
        {
            // Four unknown-module entries in one block.
            let block = BASE + 0x30_0000;
            let (mut mem, mut st) = mk(&|mem| {
                for e in 0..4u32 {
                    let at = block + e * 48;
                    word(mem, at, e + 1);
                    word(mem, at + 4, 0xffff_ffff);
                    word(mem, at + 8, 0x0101_1000 + e);
                    word(mem, at + 12, 40);
                }
            });
            bench("ngs-block 4x-unknown-module", Box::new(move || {
                let mut regs = [0u32; REG_COUNT];
                regs[..4].copy_from_slice(&[0x1234, block, 192, BASE + 0x3000]);
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut slice = SliceMemory(&mut mem);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
                crate::vita::dispatch(lib::SCE_NGS, ngs::VOICE_SET_PARAMS_BLOCK, &mut ctx, &mut st);
                regs[0]
            }));
        }
        {
            // Unknown generator id, params bytes varying per call.
            let block = BASE + 0x30_0000;
            let (mut mem, mut st) = mk(&|mem| {
                word(mem, block, 0);
                word(mem, block + 4, 0xffff_ffff);
                word(mem, block + 8, 0x0101_0001);
                word(mem, block + 12, 96);
            });
            let mut tick = 0u32;
            bench("ngs-block unknown-id-varying", Box::new(move || {
                tick = (tick + 1) % 64;
                let o = (block + 8 + 0x08 - BASE) as usize;
                mem[o..o + 4].copy_from_slice(&(BASE + tick * 0x100).to_le_bytes());
                let mut regs = [0u32; REG_COUNT];
                regs[..4].copy_from_slice(&[0x1234, block, 104, BASE + 0x3000]);
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut slice = SliceMemory(&mut mem);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
                crate::vita::dispatch(lib::SCE_NGS, ngs::VOICE_SET_PARAMS_BLOCK, &mut ctx, &mut st);
                regs[0]
            }));
        }
        // Patch volumes matrix / get info, last of 256 patches registered.
        for (name, nid) in [
            ("patch-volumes-matrix", ngs::VOICE_PATCH_SET_VOLUMES_MATRIX),
            ("patch-get-info", ngs::PATCH_GET_INFO),
        ] {
            let (mut mem, mut st) = mk(&|mem| {
                for i in 0..4 {
                    word(mem, BASE + 0x4000 + i * 4, 0.5f32.to_bits());
                }
            });
            for i in 0..256u32 {
                st.audio_state
                    .record_patch(0x10_0000 + i * 0x100, 0x20_0000 + i, 0x30_0000 + i);
                st.audio_state
                    .record_voice_handle(0x40_0000, i, 0x20_0000 + i);
                st.audio_state
                    .record_voice_handle(0x50_0000, i, 0x30_0000 + i);
                st.audio_state
                    .at9
                    .add_patch(0x10_0000 + i * 0x100, 0x20_0000 + i, 0x30_0000 + i);
            }
            st.audio_state.record_rack_channels(0x40_0000, 2);
            st.audio_state.record_rack_channels(0x50_0000, 2);
            bench(name, Box::new(move || {
                let mut regs = [0u32; REG_COUNT];
                regs[..4].copy_from_slice(&[0x10_0000 + 255 * 0x100, BASE + 0x4000, 0, 0]);
                let mut vfp = [0u32; VFP_ARG_COUNT];
                let mut slice = SliceMemory(&mut mem);
                let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut slice, BASE);
                crate::vita::dispatch(lib::SCE_NGS, nid, &mut ctx, &mut st);
                regs[0]
            }));
        }
    }
}
