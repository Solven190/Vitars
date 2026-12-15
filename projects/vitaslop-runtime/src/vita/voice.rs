//! SceVoice: voice chat, modelled as a console with NO MICROPHONE and no peers.
//!
//! Same shape as [`super::camera`] and [`super::net`], and for the same reason: the
//! honest thing is a real console state, not a fabricated success. A Vita has a
//! microphone and a voice-chat service that carries its audio to other players; a
//! machine running this emulator has neither a session nor anyone to talk to.
//!
//! # Why the lifecycle SUCCEEDS and the data path is empty
//! This library is not optional decoration for the titles that use it - a retail
//! fighting game calls `sceVoiceInit` during BOOT, before any menu, and a failed init
//! there is an error path taken while the game is still starting up. Refusing the whole
//! library would be modelling a console whose voice service is broken, which is not a
//! state a Vita has. What it DOES have is a voice service with nothing coming in: the
//! ports open, the connections are made, and every read returns zero bytes.
//!
//! That distinction is the whole design. Nothing here invents audio:
//! - `sceVoiceReadFromOPort` reports ZERO bytes available, every time. A title mixing
//!   that gets silence, which is what a player who is not speaking sounds like.
//! - `sceVoiceWriteToIPort` accepts the guest's microphone-bound bytes and drops them,
//!   which is what happens to speech with no session to carry it.
//! - `sceVoiceGetPortInfo` reports a live port with an empty queue, agreeing with the
//!   reads. A title that checks the queue before reading and one that just reads are
//!   told the same thing.
//!
//! # Where the prototypes come from
//! vitasdk publishes NO header for SceVoice, and neither wiki carries a prototype - only
//! the names against their NIDs (`devwiki` "VSH Exports"). So the shapes below are
//! recovered from the CALLSITE, in the way [[re-undocumented-nid-from-callsite]]
//! describes, and the argument each entry point actually uses is the one this module
//! reads. `sceVoiceInit`'s second argument is `100` at the one callsite seen, which is
//! the published `SCE_VOICE_VERSION_100` constant of the same API on its predecessor
//! console, and its first is a small struct pointer - consistent with
//! `sceVoiceInit(SceVoiceInitParam *, SceVoiceVersion)`. Nothing here depends on that
//! struct's layout: it is never read, because a service with no session has nothing to
//! configure.
//!
//! # Ports
//! A port id is a real allocated handle, not a constant, so a title that opens several
//! and closes one gets coherent answers about the others, and one that uses a stale id
//! after deleting it is told so rather than silently working.

use crate::host_calls::VitaState;
use crate::hostcall;

/// SceVoice error codes are in the `0x8010_4???` facility range. Only the two that
/// describe a real state here are used, and both are reported by more than one entry
/// point, so a title reading them gets one consistent story:
///   `ARG_INVALID`     - a port id that was never created (or has been deleted)
///   `TOPOLOGY`        - a connection asked for between ports that cannot carry audio
const SCE_VOICE_ERROR_ARG_INVALID: i32 = 0x8010_4001u32 as i32;

/// The published FW 3.60 codes [`init`] and [`set_port_attr`] answer
/// with: the header names both, unlike the sibling entry points above,
/// which keep the modelled code until their own codes are published
/// per function.
const SCE_VOICE_ERROR_INVALID_PORT_ID: i32 = 0x804E_0804u32 as i32;
const SCE_VOICE_ERROR_INVALID_ARGUMENT: i32 = 0x804E_0805u32 as i32;

/// Every live port, in creation order. A `Vec` and not a counter: `sceVoiceDeletePort`
/// has to make an id STOP working, which a high-water mark cannot express.
#[derive(Default)]
pub struct VoiceState {
    initialised: bool,
    started: bool,
    /// The process-wide mute-reporting override: while set, every port
    /// reports muted, whatever its own flag says.
    mute_all: bool,
    ports: Vec<VoicePort>,
    next_port: u32,
}

/// One live port and its local settings: muted or not, and its playback volume.
/// Both are the title's own state and are kept for real - a title that mutes a
/// port and reads it back must be told the same thing - even though nothing is
/// ever heard through a port with no session behind it.
struct VoicePort {
    id: u32,
    muted: bool,
    /// Full volume, until the title says otherwise.
    volume: f32,
}

impl VoiceState {
    fn create_port(&mut self) -> u32 {
        // Port ids start away from zero so a title that treats 0 as "no port" (several
        // do) is not handed one that looks like the absence of one.
        self.next_port = if self.next_port == 0 {
            0x100
        } else {
            self.next_port + 1
        };
        self.ports.push(VoicePort {
            id: self.next_port,
            muted: false,
            volume: 1.0,
        });
        self.next_port
    }
    fn has(&self, id: u32) -> bool {
        self.ports.iter().any(|p| p.id == id)
    }
    fn port_mut(&mut self, id: u32) -> Option<&mut VoicePort> {
        self.ports.iter_mut().find(|p| p.id == id)
    }
    fn delete(&mut self, id: u32) -> bool {
        let n = self.ports.len();
        self.ports.retain(|p| p.id != id);
        self.ports.len() != n
    }
}

/// The one report that this console has no voice session. STATUS, not a warning: it is
/// an accepted limitation of the model, not something owed a fix - the same call this
/// module's siblings make. See `vitaslop_platform::diag`.
fn report_no_session(st: &VitaState) {
    tracing::info!(
        target: "vitaslop::status",
        thread = st.current_thread(),
        "SceVoice: voice chat runs with no microphone and no session - ports open, reads return \
         no data, and anything written to an input port is dropped"
    );
}

/// int sceVoiceInit(const SceVoiceInitParam *param, SceUInt32 version)
///
/// The parameter block is not read: a service with no session has nothing to configure.
/// `version` must be `SCE_VOICE_VERSION` (100); any other version is
/// `SCE_VOICE_ERROR_INVALID_ARGUMENT` and does not initialise the library.
#[hostcall]
pub(super) fn init(_ctx: &mut GuestCtx, st: &mut VitaState, _param: Ptr, version: u32) -> i32 {
    if version != 100 {
        SCE_VOICE_ERROR_INVALID_ARGUMENT
    } else {
        report_no_session(st);
        st.voice.initialised = true;
        0
    }
}

/// int sceVoiceEnd(void)
#[hostcall]
pub(super) fn end(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    st.voice.initialised = false;
    st.voice.started = false;
    st.voice.mute_all = false;
    st.voice.ports.clear();
    0
}

/// int sceVoiceStart(SceVoiceStartParam *pArg)
#[hostcall]
pub(super) fn start(_ctx: &mut GuestCtx, st: &mut VitaState, _param: Ptr) -> i32 {
    st.voice.started = true;
    0
}

/// int sceVoiceStop(void)
#[hostcall]
pub(super) fn stop(_ctx: &mut GuestCtx, st: &mut VitaState) -> i32 {
    st.voice.started = false;
    0
}

/// int sceVoiceCreatePort(SceUInt32 *pPortId, const SceVoicePortParam *pArg)
///
/// The id is written through the out pointer, which is how the callsite uses it.
#[hostcall]
pub(super) fn create_port(ctx: &mut GuestCtx, st: &mut VitaState, out: Ptr, _param: Ptr) -> i32 {
    let id = st.voice.create_port();
    if out.addr() != 0 {
        ctx.write_u32(out.addr(), id);
    }
    0
}

/// int sceVoiceDeletePort(SceUInt32 portId)
#[hostcall]
pub(super) fn delete_port(_ctx: &mut GuestCtx, st: &mut VitaState, id: u32) -> i32 {
    if st.voice.delete(id) {
        0
    } else {
        SCE_VOICE_ERROR_ARG_INVALID
    }
}

/// int sceVoiceConnectIPortToOPort(SceUInt32 ips, SceUInt32 ops)
///
/// Both ports must exist; the connection itself carries nothing, because nothing is
/// ever written into an input port that an output port could deliver.
#[hostcall]
pub(super) fn connect(_ctx: &mut GuestCtx, st: &mut VitaState, ips: u32, ops: u32) -> i32 {
    if st.voice.has(ips) && st.voice.has(ops) {
        0
    } else {
        SCE_VOICE_ERROR_ARG_INVALID
    }
}

/// int sceVoiceDisconnectIPortFromOPort(SceUInt32 ips, SceUInt32 ops)
#[hostcall]
pub(super) fn disconnect(_ctx: &mut GuestCtx, st: &mut VitaState, ips: u32, ops: u32) -> i32 {
    if st.voice.has(ips) && st.voice.has(ops) {
        0
    } else {
        SCE_VOICE_ERROR_ARG_INVALID
    }
}

/// int sceVoiceWriteToIPort(SceUInt32 portId, const void *data, SceUInt32 *size)
///
/// Accepts everything and carries it nowhere. `size` is left as the guest set it: the
/// bytes really were taken from the caller, and reporting fewer would make a title
/// retry forever with audio that has no session to go to.
#[hostcall]
pub(super) fn write_to_iport(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: u32,
    _data: Ptr,
    _size: Ptr,
) -> i32 {
    if st.voice.has(id) {
        0
    } else {
        SCE_VOICE_ERROR_ARG_INVALID
    }
}

/// int sceVoiceReadFromOPort(SceUInt32 portId, void *data, SceUInt32 *size)
///
/// ZERO BYTES, always, and that is the whole point of this module. The out size is set
/// to 0 rather than left alone: a title that reads it would otherwise treat whatever it
/// asked for as decoded speech and mix a buffer nobody filled.
#[hostcall]
pub(super) fn read_from_oport(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: u32,
    _data: Ptr,
    size: Ptr,
) -> i32 {
    if !st.voice.has(id) {
        SCE_VOICE_ERROR_ARG_INVALID
    } else {
        if size.addr() != 0 {
            ctx.write_u32(size.addr(), 0);
        }
        0
    }
}

/// int sceVoiceGetPortInfo(SceUInt32 portId, SceVoiceBasePortInfo *pInfo)
///
/// Zeroed: a live port with an empty queue and no connected peers. It agrees with
/// [`read_from_oport`], which is the point - a title that checks the queue depth before
/// reading and one that reads blind must be told the same thing. The struct's published
/// size is not known, so a conservative 32 bytes is cleared: every layout the callsite
/// could use has its counters inside that, and clearing more could tread on the caller's
/// own stack.
#[hostcall]
pub(super) fn get_port_info(ctx: &mut GuestCtx, st: &mut VitaState, id: u32, info: Ptr) -> i32 {
    if !st.voice.has(id) {
        SCE_VOICE_ERROR_ARG_INVALID
    } else {
        if info.addr() != 0 {
            for w in 0..8u32 {
                ctx.write_u32(info.addr() + w * 4, 0);
            }
        }
        0
    }
}

/// int sceVoiceSetMuteFlag(SceUInt32 portId, SceBool muteFlag)
///
/// Mute the port: its reads stay silent either way, but the flag is the port's own
/// state and is kept, so a title muting and unmuting a port across a menu is
/// answered consistently.
#[hostcall]
pub(super) fn set_mute_flag(_ctx: &mut GuestCtx, st: &mut VitaState, id: u32, mute: u32) -> i32 {
    match st.voice.port_mut(id) {
        Some(p) => {
            p.muted = mute != 0;
            0
        }
        None => SCE_VOICE_ERROR_ARG_INVALID,
    }
}

/// int sceVoiceSetMuteFlagAll(SceBool mute)
///
/// The process-wide mute-reporting override: a nonzero value forces
/// [`get_mute_flag`] to report every port as muted, and zero reports each
/// port's own flag again. It changes no port's own flag, and the audio
/// processing reads those directly, so nothing is silenced by it either
/// way - there is no session here for it to silence.
#[hostcall]
pub(super) fn set_mute_flag_all(_ctx: &mut GuestCtx, st: &mut VitaState, mute: u32) -> i32 {
    st.voice.mute_all = mute != 0;
    0
}

/// int sceVoiceGetMuteFlag(SceUInt32 portId, SceUInt16 *mute)
///
/// The port's reported mute flag: 1 while the process-wide override is
/// set or the port's own flag is, 0 otherwise. An unknown or deleted
/// port is refused with the setter's error and writes nothing.
#[hostcall]
pub(super) fn get_mute_flag(ctx: &mut GuestCtx, st: &mut VitaState, id: u32, out: Ptr) -> i32 {
    match st.voice.ports.iter().find(|p| p.id == id) {
        Some(p) => {
            if out.addr() != 0 {
                let reported: u16 = u16::from(st.voice.mute_all || p.muted);
                ctx.write_bytes(out.addr(), &reported.to_le_bytes());
            }
            0
        }
        None => SCE_VOICE_ERROR_ARG_INVALID,
    }
}

/// int sceVoiceSetVolume(SceUInt32 portId, float volume)
///
/// The port's playback volume, kept with the port like the mute flag. Nothing is
/// ever heard through a port with no session behind it, so the value changes
/// nothing audible - but it is the title's own setting, and it is stored rather
/// than dropped.
#[hostcall]
pub(super) fn set_volume(_ctx: &mut GuestCtx, st: &mut VitaState, id: u32, volume: f32) -> i32 {
    match st.voice.port_mut(id) {
        Some(p) => {
            p.volume = volume;
            0
        }
        None => SCE_VOICE_ERROR_ARG_INVALID,
    }
}

/// int sceVoiceGetVolume(SceUInt32 portId, float *volume)
///
/// The stored volume [`set_volume`] kept on the port, unity until the title
/// sets it and unclamped as stored; an unknown or deleted port is refused
/// with the setter's error and writes nothing.
#[hostcall]
pub(super) fn get_volume(ctx: &mut GuestCtx, st: &mut VitaState, id: u32, out: Ptr) -> i32 {
    match st.voice.ports.iter().find(|p| p.id == id) {
        Some(p) => {
            if out.addr() != 0 {
                ctx.write_u32(out.addr(), p.volume.to_bits());
            }
            0
        }
        None => SCE_VOICE_ERROR_ARG_INVALID,
    }
}

/// int sceVoiceGetResourceInfo(SceVoiceResourceInfo *info)
///
/// The port limits assigned to this instance: on FW 3.60, seven
/// encoded input ports, seven encoded output ports, one device input
/// port, one device output port, and 64 ports in total, written as
/// the five u16 fields of `SceVoiceResourceInfo`. The limits are the
/// instance's assignment, not a count of its live ports, so they do
/// not change as ports open and close.
#[hostcall]
pub(super) fn get_resource_info(ctx: &mut GuestCtx, _st: &mut VitaState, out: Ptr) -> i32 {
    if out.addr() != 0 {
        let limits: [u16; 5] = [7, 7, 1, 1, 64];
        let mut bytes = [0u8; 10];
        for (i, limit) in limits.iter().enumerate() {
            bytes[i * 2..i * 2 + 2].copy_from_slice(&limit.to_le_bytes());
        }
        ctx.write_bytes(out.addr(), &bytes);
    }
    0
}

/// int sceVoiceSetPortAttr(SceVoicePortId port_id, SceVoicePortAttr attr,
///                          const SceInt32 *value)
///
/// Exported, but FW 3.60 rejects every attribute for an existing port
/// with `SCE_VOICE_ERROR_INVALID_ARGUMENT`; a port id that identifies no
/// existing port is refused with `SCE_VOICE_ERROR_INVALID_PORT_ID`, the
/// code the published error enum gives an out-of-range or unallocated
/// id. Nothing is stored and the value is never read, so the port is
/// exactly as it was after the call.
#[hostcall]
pub(super) fn set_port_attr(
    _ctx: &mut GuestCtx,
    st: &mut VitaState,
    id: u32,
    _attr: u32,
    _value: Ptr,
) -> i32 {
    if st.voice.has(id) {
        SCE_VOICE_ERROR_INVALID_ARGUMENT
    } else {
        SCE_VOICE_ERROR_INVALID_PORT_ID
    }
}

/// int sceVoiceResetPort(SceVoicePortId port_id)
///
/// Clear one port's buffered data and reset its processing state
/// (`psp2/voice.h`): an ACTIVE port becomes IDLE and the other
/// states keep theirs. No port here ever holds buffered data or
/// reaches ACTIVE - there is no session behind it and its reads
/// already return zero bytes - so resetting an existing port
/// answers 0 and changes nothing a title can observe, and the
/// port stays live with its mute flag and volume. An id that
/// names no existing port is refused with
/// `SCE_VOICE_ERROR_INVALID_PORT_ID`, the code the published
/// error enum gives an out-of-range or unallocated id and the
/// one [`set_port_attr`] answers for the same case. Nothing is
/// written to guest memory either way.
#[hostcall]
pub(super) fn reset_port(_ctx: &mut GuestCtx, st: &mut VitaState, id: u32) -> i32 {
    if st.voice.has(id) {
        0
    } else {
        SCE_VOICE_ERROR_INVALID_PORT_ID
    }
}

/// int sceVoicePausePort(SceVoicePortId port_id)
///
/// Pause processing for one port (`psp2/voice.h`): pausing
/// retains buffered data, and the reported state is not
/// updated while a port is paused, so `sceVoiceGetPortInfo`
/// can keep reporting the state from before the pause. No
/// port here holds buffered data or processes anything -
/// there is no session behind it and its reads already
/// return zero bytes - so pausing an existing port answers
/// 0 and changes nothing a title can observe, and the port
/// stays live with its mute flag and volume. An id that
/// names no existing port is refused with
/// `SCE_VOICE_ERROR_INVALID_PORT_ID`, the code the published
/// error enum gives an out-of-range or unallocated id and
/// the one [`reset_port`] answers for the same case.
/// Nothing is written to guest memory either way.
#[hostcall]
pub(super) fn pause_port(_ctx: &mut GuestCtx, st: &mut VitaState, id: u32) -> i32 {
    if st.voice.has(id) {
        0
    } else {
        SCE_VOICE_ERROR_INVALID_PORT_ID
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host_calls::{GuestCtx, SliceMemory, VFP_ARG_COUNT};
    use crate::world::DeterministicWorld;
    use crate::REG_COUNT;

    type Entry = fn(&mut GuestCtx, &mut VitaState);

    const STACK: u32 = 0x700;

    struct Run {
        regs: [u32; REG_COUNT],
        vfp: [u32; VFP_ARG_COUNT],
        bytes: Vec<u8>,
        st: VitaState,
    }

    impl Run {
        fn new() -> Self {
            Run {
                regs: [0; REG_COUNT],
                vfp: [0; VFP_ARG_COUNT],
                bytes: vec![0u8; 0x800],
                st: VitaState::new(0, 0x800, Box::new(DeterministicWorld::default())),
            }
        }

        fn call(&mut self, f: Entry, args: &[u32]) -> i32 {
            self.regs = [0; REG_COUNT];
            for (i, a) in args.iter().enumerate() {
                if i < 4 {
                    self.regs[i] = *a;
                } else {
                    let at = (STACK + 4 * (i as u32 - 4)) as usize;
                    self.bytes[at..at + 4].copy_from_slice(&a.to_le_bytes());
                }
            }
            self.regs[13] = STACK;
            {
                let mut mem = SliceMemory(&mut self.bytes);
                let mut ctx = GuestCtx::new(&mut self.regs, &mut self.vfp, &mut mem, 0);
                f(&mut ctx, &mut self.st);
            }
            self.regs[0] as i32
        }

        /// The first float argument rides in the first VFP register.
        fn call_f32(&mut self, f: Entry, id: u32, volume: f32) -> i32 {
            self.vfp = [0; VFP_ARG_COUNT];
            self.vfp[0] = volume.to_bits();
            self.call(f, &[id])
        }

        fn port(&self, id: u32) -> Option<&VoicePort> {
            self.st.voice.ports.iter().find(|p| p.id == id)
        }

        fn word(&self, at: u32) -> u32 {
            u32::from_le_bytes(self.bytes[at as usize..at as usize + 4].try_into().unwrap())
        }
    }

    /// Mute and volume are kept on the port (a fresh port is unmuted at full
    /// volume); an unknown port id is refused.
    #[test]
    fn mute_flag_and_volume_are_kept_per_port() {
        let mut r = Run::new();
        assert_eq!(r.call(init, &[0x100, 100]), 0);
        assert_eq!(r.call(create_port, &[0x40, 0x100]), 0);
        let port = r.word(0x40);
        assert_eq!(port, 0x100);
        assert_eq!(r.port(0x100).map(|p| p.muted), Some(false));
        assert_eq!(r.port(0x100).map(|p| p.volume), Some(1.0));
        assert_eq!(r.call(set_mute_flag, &[0x100, 1]), 0);
        assert_eq!(r.port(0x100).map(|p| p.muted), Some(true));
        assert_eq!(r.call(set_mute_flag, &[0x100, 0]), 0);
        assert_eq!(r.port(0x100).map(|p| p.muted), Some(false));
        assert_eq!(r.call_f32(set_volume, 0x100, 0.5), 0);
        assert_eq!(r.port(0x100).map(|p| p.volume), Some(0.5));
        assert_eq!(
            r.call(set_mute_flag, &[0x999, 1]),
            SCE_VOICE_ERROR_ARG_INVALID
        );
        assert_eq!(
            r.call_f32(set_volume, 0x999, 0.5),
            SCE_VOICE_ERROR_ARG_INVALID
        );
        // Deleting the port takes its settings with it.
        assert_eq!(r.call(delete_port, &[0x100]), 0);
        assert_eq!(
            r.call(set_mute_flag, &[0x100, 1]),
            SCE_VOICE_ERROR_ARG_INVALID
        );
    }

    /// `sceVoiceGetVolume`, dispatched by its raw NID: a fresh port
    /// reports the unity volume it opened with, the implemented setter's
    /// stored value reads back unclamped, and an unknown or deleted port
    /// is refused with the setter's error and writes nothing.
    #[test]
    fn get_volume_reports_the_stored_port_volume() {
        const INIT: u32 = 0x805C_C20F;
        const CREATE_PORT: u32 = 0xFA4E_57B1;
        const DELETE_PORT: u32 = 0xAE46_564D;
        const SET_VOLUME: u32 = 0xD937_69E6;
        const GET_VOLUME: u32 = 0x875C_C80D;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg0: u32, arg1: u32, vol: f32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg0;
            regs[1] = arg1;
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            vfp[0] = vol.to_bits();
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        assert_eq!(run(&mut st, &mut b, INIT, 0x100, 100, 0.0), 0);
        assert_eq!(run(&mut st, &mut b, CREATE_PORT, 0x40, 0x100, 0.0), 0);
        let port = word(&b, 0x40);
        assert_eq!(port, 0x100);
        b[0x80..0x84].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut st, &mut b, GET_VOLUME, port, 0x80, 0.0), 0);
        assert_eq!(f32::from_bits(word(&b, 0x80)), 1.0, "fresh port is unity");
        assert_eq!(run(&mut st, &mut b, SET_VOLUME, port, 0, 0.5), 0);
        assert_eq!(run(&mut st, &mut b, GET_VOLUME, port, 0x80, 0.0), 0);
        assert_eq!(f32::from_bits(word(&b, 0x80)), 0.5);
        // The setter stores without limiting the range, so 2.5 reads back.
        assert_eq!(run(&mut st, &mut b, SET_VOLUME, port, 0, 2.5), 0);
        assert_eq!(run(&mut st, &mut b, GET_VOLUME, port, 0x80, 0.0), 0);
        assert_eq!(f32::from_bits(word(&b, 0x80)), 2.5);
        b[0x80..0x84].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(
            run(&mut st, &mut b, GET_VOLUME, 0x999, 0x80, 0.0),
            SCE_VOICE_ERROR_ARG_INVALID
        );
        assert_eq!(word(&b, 0x80), 0xDEAD_BEEF, "unknown port writes nothing");
        assert_eq!(run(&mut st, &mut b, DELETE_PORT, port, 0, 0.0), 0);
        assert_eq!(
            run(&mut st, &mut b, GET_VOLUME, port, 0x80, 0.0),
            SCE_VOICE_ERROR_ARG_INVALID
        );
        assert_eq!(word(&b, 0x80), 0xDEAD_BEEF, "deleted port writes nothing");
    }

    /// `sceVoiceGetMuteFlag` with `sceVoiceSetMuteFlagAll`, dispatched by
    /// raw NID: the reported flag is the port's own until the process-wide
    /// override forces it to one, and an unknown or deleted port is
    /// refused with the setter's error and writes nothing.
    #[test]
    fn get_mute_flag_reports_individual_and_all_override() {
        const INIT: u32 = 0x805C_C20F;
        const CREATE_PORT: u32 = 0xFA4E_57B1;
        const DELETE_PORT: u32 = 0xAE46_564D;
        const SET_MUTE_FLAG: u32 = 0x0B9E_4AE2;
        const GET_MUTE_FLAG: u32 = 0xC913_F7E9;
        const SET_MUTE_FLAG_ALL: u32 = 0xDB90_EAC4;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg0: u32, arg1: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg0;
            regs[1] = arg1;
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let half = |b: &[u8], at: usize| u16::from_le_bytes(b[at..at + 2].try_into().unwrap());
        assert_eq!(run(&mut st, &mut b, INIT, 0x100, 100), 0);
        assert_eq!(run(&mut st, &mut b, CREATE_PORT, 0x40, 0x100), 0);
        let port = u32::from_le_bytes(b[0x40..0x44].try_into().unwrap());
        assert_eq!(port, 0x100);
        b[0x80..0x84].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80), 0);
        assert_eq!(half(&b, 0x80), 0, "fresh port is unmuted");
        assert_eq!(half(&b, 0x82), 0xDEAD, "only the u16 out is written");
        assert_eq!(run(&mut st, &mut b, SET_MUTE_FLAG, port, 1), 0);
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80), 0);
        assert_eq!(half(&b, 0x80), 1);
        assert_eq!(run(&mut st, &mut b, SET_MUTE_FLAG, port, 0), 0);
        // Any nonzero override forces the reported flag to one...
        assert_eq!(run(&mut st, &mut b, SET_MUTE_FLAG_ALL, 2, 0), 0);
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80), 0);
        assert_eq!(half(&b, 0x80), 1, "override forces reported mute");
        // ...without changing the port's own flag.
        assert_eq!(run(&mut st, &mut b, SET_MUTE_FLAG_ALL, 0, 0), 0);
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80), 0);
        assert_eq!(half(&b, 0x80), 0, "individual flag reads back again");
        b[0x80..0x84].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert_eq!(
            run(&mut st, &mut b, GET_MUTE_FLAG, 0x999, 0x80),
            SCE_VOICE_ERROR_ARG_INVALID
        );
        assert_eq!(
            u32::from_le_bytes(b[0x80..0x84].try_into().unwrap()),
            0xDEAD_BEEF,
            "unknown port writes nothing"
        );
        assert_eq!(run(&mut st, &mut b, DELETE_PORT, port, 0), 0);
        assert_eq!(
            run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80),
            SCE_VOICE_ERROR_ARG_INVALID
        );
        assert_eq!(
            u32::from_le_bytes(b[0x80..0x84].try_into().unwrap()),
            0xDEAD_BEEF,
            "deleted port writes nothing"
        );
    }

    /// `sceVoiceGetResourceInfo`, dispatched by its raw NID: the port
    /// limits assigned to this instance are the published FW 3.60 ones
    /// (seven encoded input, seven encoded output, one device input,
    /// one device output, 64 in total), written as the five u16 fields
    /// of `SceVoiceResourceInfo` and nothing past its 0xA bytes.
    #[test]
    fn resource_info_reports_the_published_port_limits() {
        const INIT: u32 = 0x805C_C20F;
        const GET_RESOURCE_INFO: u32 = 0x6E46_950E;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg0: u32, arg1: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg0;
            regs[1] = arg1;
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        let half = |b: &[u8], at: usize| u16::from_le_bytes(b[at..at + 2].try_into().unwrap());
        assert_eq!(run(&mut st, &mut b, INIT, 0x100, 100), 0);
        b[0x80..0x90].copy_from_slice(&[0xEE; 16]);
        assert_eq!(run(&mut st, &mut b, GET_RESOURCE_INFO, 0x80, 0), 0);
        assert_eq!(half(&b, 0x80), 7, "encoded input ports");
        assert_eq!(half(&b, 0x82), 7, "encoded output ports");
        assert_eq!(half(&b, 0x84), 1, "device input ports");
        assert_eq!(half(&b, 0x86), 1, "device output ports");
        assert_eq!(half(&b, 0x88), 64, "ports in total");
        assert_eq!(&b[0x8A..0x90], &[0xEE; 6], "nothing past the struct");
        // The limits are the instance's, not a snapshot of its ports:
        // asking again answers the same.
        assert_eq!(run(&mut st, &mut b, GET_RESOURCE_INFO, 0x80, 0), 0);
        assert_eq!(half(&b, 0x88), 64);
    }

    /// `sceVoiceSetPortAttr`, dispatched by its raw NID: FW 3.60 rejects
    /// every attribute for an existing port with the published
    /// invalid-argument error, and a port id that identifies no existing
    /// port with the published invalid-port-id error. The rejection
    /// changes nothing: the port stays usable afterwards.
    #[test]
    fn set_port_attr_rejects_every_attribute() {
        const INIT: u32 = 0x805C_C20F;
        const CREATE_PORT: u32 = 0xFA4E_57B1;
        const DELETE_PORT: u32 = 0xAE46_564D;
        const GET_MUTE_FLAG: u32 = 0xC913_F7E9;
        const SET_PORT_ATTR: u32 = 0x9B0D_3490;
        const INVALID_PORT_ID: i32 = 0x804E_0804u32 as i32;
        const INVALID_ARGUMENT: i32 = 0x804E_0805u32 as i32;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 3]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..3].copy_from_slice(&args);
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, INIT, [0x100, 100, 0]), 0);
        assert_eq!(run(&mut st, &mut b, CREATE_PORT, [0x40, 0x100, 0]), 0);
        let port = u32::from_le_bytes(b[0x40..0x44].try_into().unwrap());
        assert_eq!(port, 0x100);
        // The one published attribute selector, an unpublished one, and a
        // null value pointer are all rejected the same way.
        assert_eq!(
            run(&mut st, &mut b, SET_PORT_ATTR, [port, 1000, 0x80]),
            INVALID_ARGUMENT,
            "published attribute on an existing port"
        );
        assert_eq!(
            run(&mut st, &mut b, SET_PORT_ATTR, [port, 0, 0x80]),
            INVALID_ARGUMENT,
            "unpublished attribute on an existing port"
        );
        assert_eq!(
            run(&mut st, &mut b, SET_PORT_ATTR, [port, 1000, 0]),
            INVALID_ARGUMENT,
            "null value on an existing port"
        );
        // The rejection left the port alone.
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, [port, 0x80, 0]), 0);
        // An id that identifies no existing port, in range or not.
        for id in [0, 0x999, 0xFFFF_FFFF] {
            assert_eq!(
                run(&mut st, &mut b, SET_PORT_ATTR, [id, 1000, 0x80]),
                INVALID_PORT_ID,
                "unknown port {id:#x}"
            );
        }
        assert_eq!(run(&mut st, &mut b, DELETE_PORT, [port, 0, 0]), 0);
        assert_eq!(
            run(&mut st, &mut b, SET_PORT_ATTR, [port, 1000, 0x80]),
            INVALID_PORT_ID,
            "deleted port"
        );
    }

    /// `sceVoiceInit`, dispatched by its raw NID: a version other than
    /// `SCE_VOICE_VERSION` (100) is
    /// `SCE_VOICE_ERROR_INVALID_ARGUMENT`, while the published version
    /// succeeds as before.
    #[test]
    fn init_refuses_a_version_other_than_the_published_one() {
        const INIT: u32 = 0x805C_C20F;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], version: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = 0x100;
            regs[1] = version;
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, INIT, &mut ctx, st);
            assert!(matches!(out, crate::SvcOutcome::Continue));
            regs[0] as i32
        };
        let invalid = 0x804E_0805u32 as i32;
        assert_eq!(run(&mut st, &mut b, 99), invalid, "version 99");
        assert_eq!(run(&mut st, &mut b, 101), invalid, "version 101");
        assert_eq!(run(&mut st, &mut b, 0), invalid, "version 0");
        assert_eq!(run(&mut st, &mut b, 100), 0, "published version");
    }

    /// `sceVoiceResetPort`, dispatched by its raw NID: an unknown
    /// port id is refused with the published invalid-port-id
    /// error, an existing port resets to 0 and stays live with
    /// its settings, and a deleted port is refused again,
    /// writing nothing to guest memory.
    #[test]
    fn reset_port_clears_a_live_port_and_refuses_unknown_ids() {
        const INIT: u32 = 0x805C_C20F;
        const CREATE_PORT: u32 = 0xFA4E_57B1;
        const DELETE_PORT: u32 = 0xAE46_564D;
        const SET_MUTE_FLAG: u32 = 0x0B9E_4AE2;
        const GET_MUTE_FLAG: u32 = 0xC913_F7E9;
        const RESET_PORT: u32 = 0x5E1C_E910;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg0: u32, arg1: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg0;
            regs[1] = arg1;
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, INIT, 0x100, 100), 0);
        assert_eq!(
            run(&mut st, &mut b, RESET_PORT, 0x999, 0),
            0x804E_0804u32 as i32,
            "unknown port id"
        );
        assert_eq!(run(&mut st, &mut b, CREATE_PORT, 0x40, 0x100), 0);
        let port = u32::from_le_bytes(b[0x40..0x44].try_into().unwrap());
        assert_eq!(port, 0x100);
        assert_eq!(run(&mut st, &mut b, SET_MUTE_FLAG, port, 1), 0);
        let before = b.clone();
        assert_eq!(run(&mut st, &mut b, RESET_PORT, port, 0), 0, "live port");
        assert_eq!(b, before, "guest memory is byte-identical");
        // The port stays live with its settings after the reset.
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80), 0);
        assert_eq!(
            u16::from_le_bytes(b[0x80..0x82].try_into().unwrap()),
            1,
            "mute flag survives the reset"
        );
        assert_eq!(run(&mut st, &mut b, DELETE_PORT, port, 0), 0);
        assert_eq!(
            run(&mut st, &mut b, RESET_PORT, port, 0),
            0x804E_0804u32 as i32,
            "deleted port id"
        );
    }

    /// `sceVoicePausePort`, dispatched by its raw NID: an unknown
    /// port id is refused with the published invalid-port-id
    /// error, an existing port pauses to 0 and stays live with
    /// its settings, and a deleted port is refused again,
    /// writing nothing to guest memory.
    #[test]
    fn pause_port_pauses_a_live_port_and_refuses_unknown_ids() {
        const INIT: u32 = 0x805C_C20F;
        const CREATE_PORT: u32 = 0xFA4E_57B1;
        const DELETE_PORT: u32 = 0xAE46_564D;
        const SET_MUTE_FLAG: u32 = 0x0B9E_4AE2;
        const GET_MUTE_FLAG: u32 = 0xC913_F7E9;
        const PAUSE_PORT: u32 = 0x23C6_B16B;
        let mut st = VitaState::new(0, 0x800, Box::new(DeterministicWorld::default()));
        let mut b = vec![0xA5u8; 0x800];
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, arg0: u32, arg1: u32| {
            let mut regs = [0u32; REG_COUNT];
            regs[0] = arg0;
            regs[1] = arg1;
            regs[13] = 0x700;
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let out = super::super::dispatch(0, nid, &mut ctx, st);
            assert!(
                matches!(out, crate::SvcOutcome::Continue),
                "{nid:#010x} must dispatch, not stop the run"
            );
            regs[0] as i32
        };
        assert_eq!(run(&mut st, &mut b, INIT, 0x100, 100), 0);
        assert_eq!(
            run(&mut st, &mut b, PAUSE_PORT, 0x999, 0),
            0x804E_0804u32 as i32,
            "unknown port id"
        );
        assert_eq!(
            run(&mut st, &mut b, PAUSE_PORT, 0, 0),
            0x804E_0804u32 as i32,
            "zero port id"
        );
        assert_eq!(run(&mut st, &mut b, CREATE_PORT, 0x40, 0x100), 0);
        let port = u32::from_le_bytes(b[0x40..0x44].try_into().unwrap());
        assert_eq!(port, 0x100);
        assert_eq!(run(&mut st, &mut b, SET_MUTE_FLAG, port, 1), 0);
        let before = b.clone();
        assert_eq!(run(&mut st, &mut b, PAUSE_PORT, port, 0), 0, "live port");
        assert_eq!(b, before, "guest memory is byte-identical");
        // The port stays live with its settings while paused.
        assert_eq!(run(&mut st, &mut b, GET_MUTE_FLAG, port, 0x80), 0);
        assert_eq!(
            u16::from_le_bytes(b[0x80..0x82].try_into().unwrap()),
            1,
            "mute flag survives the pause"
        );
        assert_eq!(run(&mut st, &mut b, DELETE_PORT, port, 0), 0);
        assert_eq!(
            run(&mut st, &mut b, PAUSE_PORT, port, 0),
            0x804E_0804u32 as i32,
            "deleted port id"
        );
    }
}
