//! SceDisplayUser: the scanout. The cube reaches this only through the display
//! queue callback (deferred), but a direct call is also supported: it records the
//! presented framebuffer address.

use crate::SvcOutcome;
use crate::host_calls::{GuestCtx, Ptr, VitaState};
use crate::hostcall;

/// The virtual duration of one display vblank interval at 60 Hz, in microseconds.
pub(crate) const VBLANK_US: u64 = 1_000_000 / 60;

/// int sceDisplayWaitVblankStartMulti(unsigned int vcount)
///
/// Block the caller until the `vcount`th vblank EDGE from now. Preemptive: a REAL
/// timed park until the virtual clock reaches that edge - the same mechanism as
/// `sceKernelDelayThread`, so a frame-pacing loop that waits on vblank yields the CPU
/// to the threads doing work instead of busy-spinning. A `vcount` of
/// 0 is a plain yield - NOT a frame boundary (see [`SvcOutcome::Flip`]); it asks for
/// no wait at all, so a loop doing it spins as fast as the scheduler allows and must
/// not be allowed to advance the display frame count. Single-thread model: nothing to
/// yield to, so it just succeeds (the clock is host-driven). Returns 0.
///
/// **An EDGE, not a duration.** The scanout's vblanks are a free-running 60 Hz
/// heartbeat that this call joins; it does not start a stopwatch. Parking a whole
/// period from wherever the guest happened to call over-waits by half a period on
/// average and never phase-locks - see [`VitaState::vblank_park`].
pub(super) fn wait_vblank_start_multi(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let vcount = ctx.arg(0);
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    if vcount == 0 {
        return SvcOutcome::Reschedule;
    }
    st.vblank_park(vcount as u64, VBLANK_US);
    SvcOutcome::Block
}

/// int sceDisplayWaitVblankStart(void)
///
/// Wait for exactly one vblank - the no-argument form of
/// [`wait_vblank_start_multi`], and identical to it with a `vcount` of 1. Kept as a
/// separate entry point rather than folded in because it is a DIFFERENT NID and a title
/// that links only this one must not hard-fail; the behaviour is shared so the two cannot
/// diverge. Note this is a wait, NOT a frame boundary: only the display-queue flip counts
/// a frame (see [`SvcOutcome::Flip`]), and letting a vblank wait advance the frame count
/// runs the clock at the rate of the pacing loop rather than the rate of presentation.
pub(super) fn wait_vblank_start(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    st.vblank_park(1, VBLANK_US);
    SvcOutcome::Block
}

/// int sceDisplayWaitSetFrameBuf(void)
///
/// Block until the framebuffer queued by the most recent `sceDisplaySetFrameBuf` has
/// been latched, which hardware does at the next vblank. So the wait is until the next
/// vblank EDGE (preemptive), which paces a present-then-wait loop to 60 Hz and yields
/// the CPU, or a plain yield in the single-thread model.
///
/// **This waits whatever `sync` the buffer was set with**, and the attempt to make
/// IMMEDIATE return at once - on the reasoning that a buffer already applied has nothing
/// left to wait for - LIVELOCKED the one retail title that asks for it: it spins on this
/// call, and the run reached frame 3 with 34.3 million thread resumes. What this call
/// waits for is the DISPLAY updating, which is a vblank event either way; `sync` only
/// decides whether the pointer changes mid-scan. See [`VitaState::set_display_sync`].
/// Returns 0.
pub(super) fn wait_set_frame_buf(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    // The LATCH the display queue already scheduled for the frame in flight - which may be
    // now, if this caller arrived after it. Parking a whole vblank regardless is what put a
    // third display period into every frame of a 30 fps title; see
    // [`VitaState::park_until_latched`] for the measurement.
    //
    // With NOTHING queued there is no latch to name, and the old behaviour stands: one
    // vblank. That is the case the unconditional park was really defending - a title that
    // SPINS on this call with no present outstanding livelocked when it returned at once
    // (frame 3, 34.3 million thread resumes), and a spin still costs a vblank an iteration.
    // A frame reached the panel inside `sceGxmDisplayQueueAddEntry`, and `pace_flip` has
    // already held that queueing thread to the panel's latch rate. Parking here as well
    // charges the title a SECOND display period for one frame - see
    // [`VitaState::take_present_since_wait`] for the 2.99x that measured.
    // The latch of the buffer the last `sceDisplaySetFrameBuf` named, when there is one - see
    // [`VitaState::take_frame_buf_latch`]. Only with NO buffer named since the last wait does
    // the present-based rule below decide.
    if let Some(latch) = st.take_frame_buf_latch() {
        st.take_present_since_wait();
        let park = latch.saturating_sub(st.now_us());
        if park == 0 {
            return SvcOutcome::Reschedule;
        }
        st.sleep_park(park);
        return SvcOutcome::Block;
    }
    let latched = st.take_present_since_wait();
    // Diagnostic (`RUST_LOG=vitaslop::display=trace`): WHO waited and whether the wait cost a
    // vblank. `present_since_wait` is ONE flag for every thread, so the first waiter after a
    // present consumes it and the second parks a whole period - and when the second is the
    // display-queue CALLBACK thread, the callback rate halves and the guest's own display
    // bookkeeping falls behind the queue.
    tracing::trace!(
        target: "vitaslop::display",
        thid = st.current_thread(),
        latched,
        us = st.now_us(),
        vcount = vcount(st),
        "wait set frame buf"
    );
    if !latched {
        st.vblank_park(1, VBLANK_US);
        return SvcOutcome::Block;
    }
    SvcOutcome::Reschedule
}

/// int sceDisplayWaitSetFrameBufMulti(SceUInt vcount)
///
/// The multi-vblank form of [`wait_set_frame_buf`]: wait until `vcount` vblanks after the
/// queued buffer is latched, which is how a title asks for a 30 Hz (or slower) cadence
/// without doing the arithmetic itself.
///
/// A `vcount` of 0 is a plain yield, exactly as in [`wait_vblank_start_multi`] - it asks
/// for no wait, so it must not park a whole period, and it must not count a frame.
pub(super) fn wait_set_frame_buf_multi(ctx: &mut GuestCtx, st: &mut VitaState) -> SvcOutcome {
    let vcount = ctx.arg(0);
    ctx.ret(0);
    if !st.is_preemptive() {
        return SvcOutcome::Continue;
    }
    if vcount == 0 {
        return SvcOutcome::Reschedule;
    }
    // `vcount` counts vblanks from the latch: the named buffer's own latch edge when there is
    // one (see [`wait_set_frame_buf`]), then `vcount - 1` more.
    if let Some(latch) = st.take_frame_buf_latch() {
        st.take_present_since_wait();
        let edge = latch.saturating_add((vcount as u64 - 1).saturating_mul(VBLANK_US));
        let park = edge.saturating_sub(st.now_us());
        if park == 0 {
            return SvcOutcome::Reschedule;
        }
        st.sleep_park(park);
        return SvcOutcome::Block;
    }
    // With no buffer named: the latch itself has already happened when a present is
    // outstanding, so only the remainder is a wait.
    let after_latch = if st.take_present_since_wait() {
        vcount as u64 - 1
    } else {
        vcount as u64
    };
    if after_latch == 0 {
        return SvcOutcome::Reschedule;
    }
    st.vblank_park(after_latch, VBLANK_US);
    SvcOutcome::Block
}

/// int sceDisplayGetVcount(void)
///
/// The scanout's vertical-blank counter: how many vblanks the display has produced
/// since boot, free-running at 60 Hz whether or not the guest presents. A title uses
/// it to measure elapsed display time and to detect dropped frames (comparing the
/// vcount delta across its own frame against 1), so it must be derived from the CLOCK
/// rather than from the frame count - counting presented frames would report exactly
/// one vblank per frame no matter how long the frame took, which is precisely the
/// dropped-frame signal being asked for, inverted.
///
/// This NID is also served INLINE, out of a host-mirror word, because a vblank spin
/// calls it tens of thousands of times a frame; [`vcount`] is the one definition both
/// forms compute, so they cannot drift.
#[hostcall]
pub(super) fn get_vcount(st: &mut VitaState) -> u32 {
    vcount(st)
}

/// int sceDisplayGetRefreshRate(float *pFps)
///
/// The rate of the vblank grid this engine's clock runs - one edge every [`VBLANK_US`] -
/// rather than the panel's nominal 59.94 Hz: a title that derives its frame time from this
/// and then counts vblanks with `sceDisplayGetVcount` must see the two agree, and they are
/// both this one grid here.
pub(super) fn get_refresh_rate(ctx: &mut GuestCtx, _st: &mut VitaState) {
    let out = ctx.arg(0);
    if out != 0 {
        ctx.write_u32(out, (1_000_000.0f32 / VBLANK_US as f32).to_bits());
    }
    ctx.ret(0);
}

/// The vblank counter the display has reached: the virtual clock in units of one
/// vblank period.
///
/// A pure function of the game clock, which is exactly what lets the inline form
/// exist - the clock changes only at a scheduler quantum boundary, a display flip or
/// the idle path, none of which can happen while guest code is running.
pub(crate) fn vcount(st: &VitaState) -> u32 {
    (st.now_us() / VBLANK_US) as u32
}

/// The inline form of a SceDisplay host import, or `None` for the ones with real
/// behaviour. Reached through [`crate::vita::inline_op`], which owns the on/off switch.
///
/// Only the vblank counter qualifies, and it qualifies because it is a pure function of
/// the game clock - see [`crate::vita::mirror`] for the rule and why the two waits
/// below can never join it (they block, which is behaviour, not a read).
pub(crate) fn inline_op(func_nid: u32) -> Option<vitaslop_transpiler::InlineOp> {
    use vitaslop_transpiler::InlineOp::{LoadMirror, LoadMirrorParking};
    match func_nid {
        // >>> THE READ CARRIES A SPIN GUARD, AND THAT IS THE DEFAULT.
        //
        // The ordinary vblank wait is `do { v = sceDisplayGetVcount(); } while (v == last);`
        // and the mirror made each turn of it one `i32.load` - which removed the host calls
        // and left the SPIN. It ends only when the clock reaches the next vblank, and the
        // only thing advancing the clock is the spin's own fuel, so the emulator executes
        // however much guest code the clock model says fits in the rest of the frame.
        // MEASURED in the browser on a retail racer's race: that single function is **26% of
        // all translated guest code**, 1.6 ms of a 16.7 ms frame, the largest guest function
        // in the profile by a factor of four.
        //
        // The guard parks the thread on the next vblank instead - the same wait
        // `sceDisplayWaitVblankStart` performs, reached from the loop that is asking for it.
        // `VITASLOP_VBLANK_PARK=0` is the A/B arm and restores the bare read.
        crate::nid::display::GET_VCOUNT => Some(if vblank_park_spin() {
            LoadMirrorParking {
                slot: crate::vita::mirror::SLOT_VCOUNT,
                budget: crate::vita::mirror::SLOT_SPIN_BUDGET,
            }
        } else {
            LoadMirror {
                slot: crate::vita::mirror::SLOT_VCOUNT,
            }
        }),
        _ => None,
    }
}

/// Whether an inlined `sceDisplayGetVcount` carries the spin guard (`VITASLOP_VBLANK_PARK`,
/// default ON; `=0` is the A/B arm that restores the bare mirror read).
///
/// VALUE-sensitive, and read through the knob seam rather than the environment because the
/// browser is where the spin costs the most and the browser has no environment.
fn vblank_park_spin() -> bool {
    !matches!(
        crate::knobs::var("VITASLOP_VBLANK_PARK").as_deref(),
        Ok("0")
    )
}

/// Report a distinct display-buffer shape once. Unconditional: an approximation the screen
/// cannot distinguish from a faithful result has to announce itself.
fn report_geometry_once(pitch: u32, fmt: u32, w: u32, h: u32) {
    use std::sync::{Mutex, OnceLock};
    static SEEN: OnceLock<Mutex<std::collections::BTreeSet<(u32, u32, u32, u32)>>> =
        OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(std::collections::BTreeSet::new()));
    if !seen.lock().unwrap().insert((pitch, fmt, w, h)) {
        return;
    }
    let note = if w == crate::host_calls::VitaState::PANEL_W && h == crate::host_calls::VitaState::PANEL_H {
        "the full panel, so nothing is scaled"
    } else {
        "NOT THE PANEL - the display controller stretches this onto 960x544, so the frame is rendered at this size and scaled up to present. Everything in it, text included, carries only this much detail"
    };
    tracing::info!(
        target: "vitaslop::status",
        "display: sceDisplaySetFrameBuf declares a {w}x{h} buffer (pitch {pitch}, format {fmt:#x}) - {note}."
    );
}

/// int sceDisplaySetFrameBuf(const SceDisplayFrameBuf *pParam, int sync)
/// SceDisplayFrameBuf: { SceSize size; void *base; uint32 pitch; uint32 fmt;
///                       uint32 width; uint32 height; } (0x18 bytes).
///
/// `sync` is a `SceDisplaySetBufSync`: `SCE_DISPLAY_SETBUF_NEXTFRAME` (1) asks for the
/// buffer change to take effect at the next vblank, `SCE_DISPLAY_SETBUF_IMMEDIATE` (0)
/// for it to take effect at once - which tears, and does not pace. That is the whole of
/// the argument: it is NOT a swap interval and cannot ask for a 2-vblank one (the enum
/// has exactly these two values). A title runs at 30 Hz either by taking longer than a
/// vblank to draw, which [`VitaState::pace_flip`]'s grid now models, or by waiting two
/// vblanks itself, which [`wait_vblank_start_multi`] models.
///
/// Under GXM this is the display-queue CALLBACK, and the flip it describes was
/// submitted by `sceGxmDisplayQueueAddEntry`, which is where the pacing lives.
/// Without a GXM scene behind the buffer it is the present itself: the pixels
/// are snapshotted here (see [`VitaState::present_display_buffer`]). A null
/// struct, or a null `base`, blacks the display out.
#[hostcall]
pub(super) fn set_frame_buf(ctx: &mut GuestCtx, st: &mut VitaState, param: Ptr, sync: i32) -> i32 {
    set_frame_buf_impl(ctx, st, param, sync)
}

fn set_frame_buf_impl(ctx: &mut GuestCtx, st: &mut VitaState, param: Ptr, sync: i32) -> i32 {
    st.set_display_sync(sync as u32);
    // SCE_DISPLAY_SETBUF_IMMEDIATE is 0; NEXTFRAME (1) latches at the next vblank.
    st.note_set_frame_buf(sync == 0);
    if param.is_null() {
        st.set_display_frame_buf([0; 6]);
        st.present_blackout();
        0
    } else {
        set_frame_buf_words(ctx, st, param, sync)
    }
}

fn set_frame_buf_words(ctx: &mut GuestCtx, st: &mut VitaState, param: Ptr, sync: i32) -> i32 {
    let words = [
        ctx.read_u32(param.addr()),
        ctx.read_u32(param.addr() + 4),
        ctx.read_u32(param.addr() + 8),
        ctx.read_u32(param.addr() + 12),
        ctx.read_u32(param.addr() + 16),
        ctx.read_u32(param.addr() + 20),
    ];
    let [_, base, pitch, fmt, w, h] = words;
    // The geometry the guest declares: the display controller scales this
    // buffer onto the 960x544 panel, so a smaller declaration is a smaller
    // picture stretched to fill, not a corner of a panel-sized one. The
    // frontends ask for it (`display_size`) and scale; a CPU frame carries
    // its own size as well.
    report_geometry_once(pitch, fmt, w, h);
    st.set_display_geometry(w, h);
    // Diagnostic (`RUST_LOG=vitaslop::display=trace`), the partner of the one in
    // `sceGxmDisplayQueueAddEntry`: this is the call that actually names the scanout
    // buffer, and its `sync` says whether the change lands at the next vblank or at once.
    tracing::trace!(
        target: "vitaslop::display",
        thid = st.current_thread(),
        buffer = format_args!("{base:#010x}"),
        sync,
        us = st.now_us(),
        vcount = vcount(st),
        "set frame buf"
    );
    // Kept whole so `sceDisplayGetFrameBuf` can report the scanout: the `pitch` and `fmt`
    // words exist nowhere else in this engine, and the only truthful source for what the
    // display controller holds is what the guest just handed it.
    st.set_display_frame_buf(words);
    if base == 0 {
        st.present_blackout();
    } else {
        st.flip_candidates.insert(base);
        // The flip is the latest moment the GPU can still be reading this frame's buffers.
        st.resolve_at_flip(ctx);
        st.present_display_buffer(ctx, base, pitch, fmt, w, h);
    }
    0
}

/// `SCE_DISPLAY_ERROR_INVALID_ADDR`: the error for a null struct pointer
/// (`psp2common/display.h`).
const SCE_DISPLAY_ERROR_INVALID_ADDR: i32 = 0x8029_0002u32 as i32;

/// `SCE_DISPLAY_ERROR_INVALID_VALUE`: the error for a value outside the
/// accepted set (`psp2common/display.h`).
const SCE_DISPLAY_ERROR_INVALID_VALUE: i32 = 0x8029_0001u32 as i32;

/// int sceDisplayGetFrameBuf(SceDisplayFrameBuf *pParam, SceDisplaySetBufSync sync)
///
/// Reads back the six-word struct the last [`set_frame_buf`] declared. A title calls it to
/// recover the scanout it is presenting into - its size, its pitch and its address - usually
/// so a screenshot or an overlay can write into the same buffer.
///
/// **Before the guest has set one, this reports the buffer as BLACKED OUT** (`base` null,
/// every other field zero) rather than inventing a panel-sized buffer. There is no shell
/// here, so nothing owns the scanout until the title does; a fabricated address would be one
/// a caller could write through, and 960x544 with a null base is a shape that reads as real.
/// `sceDisplaySetFrameBuf` documents null as exactly this state, so it is a state the API
/// already describes rather than one invented for the answer.
///
/// `sync` selects WHICH buffer a real display reports - the one being scanned out or the one
/// queued - and this engine has one: the queue is drained at the flip
/// (`sceGxmDisplayQueueAddEntry`), so the set that was made is the set that is live.
#[hostcall]
pub(super) fn get_frame_buf(ctx: &mut GuestCtx, st: &mut VitaState, param: Ptr, _sync: i32) -> i32 {
    // The null check wants an early exit, which a `#[hostcall]` body cannot have.
    get_frame_buf_impl(ctx, st, param)
}

fn get_frame_buf_impl(ctx: &mut GuestCtx, st: &mut VitaState, param: Ptr) -> i32 {
    if param.is_null() {
        return SCE_DISPLAY_ERROR_INVALID_ADDR;
    }
    let fb = st.display_frame_buf().unwrap_or([0; 6]);
    // Word 0 is `size`, which the CALLER fills in - it is the struct-version field the
    // library reads to know how much it may write. Overwriting it with the size a previous
    // set declared would hand the caller back somebody else's version number, so the five
    // fields the library actually reports start at word 1.
    for (i, w) in fb.iter().enumerate().skip(1) {
        ctx.write_u32(param.addr() + i as u32 * 4, *w);
    }
    0
}

/// int _sceDisplayGetFrameBuf(SceDisplayFrameBuf *frame_buf,
///     SceDisplaySetBufSync sync, const SceDisplayGetFrameBufOpt *opt)
///
/// The underscore spelling of the readback above. The published declaration
/// requires the opt block, whose `frame_buf_size` FW 3.60 accepts as 0x18
/// or 0x1C (the ext form still receives only the first 0x18 bytes), or as
/// 0 when `frame_buf` is NULL, and whose reserved word is ignored, so a
/// null opt or any other size is refused without writing; a valid call,
/// and the NULL size-0 encoding, are the sce form exactly.
#[hostcall]
pub(super) fn get_frame_buf_underscore(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    param: Ptr,
    _sync: i32,
    opt: Ptr,
) -> i32 {
    // The null checks want early exits, which a `#[hostcall]` body cannot have.
    get_frame_buf_underscore_impl(ctx, st, param, opt)
}

fn get_frame_buf_underscore_impl(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    param: Ptr,
    opt: Ptr,
) -> i32 {
    if opt.is_null() {
        return SCE_DISPLAY_ERROR_INVALID_ADDR;
    }
    let size = ctx.read_u32(opt.addr());
    if !matches!(size, 0x18 | 0x1C) && !(param.is_null() && size == 0) {
        return SCE_DISPLAY_ERROR_INVALID_VALUE;
    }
    get_frame_buf_impl(ctx, st, param)
}

/// int _sceDisplaySetFrameBuf(const SceDisplayFrameBuf *frame_buf,
///     SceDisplaySetBufSync sync, const SceDisplaySetFrameBufOpt *opt)
///
/// The underscore spelling of the declaration above. The published
/// declaration requires the opt block, whose `frame_buf_size` is 0x18
/// or 0x1C for a declared buffer (the ext form is read as its first
/// 0x18 bytes) and 0 when `frame_buf` is NULL to disable scanout, and
/// whose reserved word is ignored, so a null opt or any other size is
/// refused with the scanout unchanged; a valid call is the sce form
/// exactly.
#[hostcall]
pub(super) fn set_frame_buf_underscore(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    param: Ptr,
    sync: i32,
    opt: Ptr,
) -> i32 {
    // The null checks want early exits, which a `#[hostcall]` body cannot have.
    set_frame_buf_underscore_impl(ctx, st, param, sync, opt)
}

fn set_frame_buf_underscore_impl(
    ctx: &mut GuestCtx,
    st: &mut VitaState,
    param: Ptr,
    sync: i32,
    opt: Ptr,
) -> i32 {
    if opt.is_null() {
        return SCE_DISPLAY_ERROR_INVALID_ADDR;
    }
    let size = ctx.read_u32(opt.addr());
    let accepted = if param.is_null() {
        size == 0
    } else {
        matches!(size, 0x18 | 0x1C)
    };
    if !accepted {
        return SCE_DISPLAY_ERROR_INVALID_VALUE;
    }
    set_frame_buf_impl(ctx, st, param, sync)
}

#[cfg(test)]
mod underscore_get_frame_buf_tests {
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn underscore_get_frame_buf_honours_opt_size() {
        // `_sceDisplayGetFrameBuf(frame_buf, sync, opt)` requires the opt
        // block, whose frame_buf_size is 0x18 or 0x1C (the ext form still
        // receives only the first 0x18 bytes), or 0 when frame_buf is NULL,
        // and whose reserved word is ignored; a valid call is the sce form
        // exactly, an invalid one is refused without writing.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut b = vec![0u8; 0x400];
        let put = |b: &mut [u8], at: usize, words: &[u32]| {
            for (i, w) in words.iter().enumerate() {
                b[at + i * 4..at + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        let get = |b: &[u8], at: usize, n: usize| -> Vec<u32> {
            (0..n)
                .map(|i| u32::from_le_bytes(b[at + i * 4..at + i * 4 + 4].try_into().unwrap()))
                .collect()
        };
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = crate::vita::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0] as i32)
        };
        // Declare a scanout through the sce form (null base: blackout).
        put(&mut b, 0x80, &[0x18, 0, 960, 0, 960, 544]);
        let (out, code) = run(&mut st, &mut b, 0x7A41_0B64, [0x80, 0, 0, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(code, 0);
        // Valid 0x18: same five reported words as the sce form, the
        // caller's size word and the reserved opt word untouched.
        put(&mut b, 0x100, &[0xAAAA_AAAA; 6]);
        put(&mut b, 0x180, &[0x18, 0xDEAD_BEEF]);
        let (out, code) = run(&mut st, &mut b, 0xA753_B0CA, [0x100, 1, 0x180, 0]);
        assert!(
            matches!(out, SvcOutcome::Continue),
            "0xa753b0ca must dispatch, not stop the run"
        );
        assert_eq!(code, 0);
        assert_eq!(get(&b, 0x100, 6), [0xAAAA_AAAA, 0, 960, 0, 960, 544]);
        assert_eq!(get(&b, 0x180, 2), [0x18, 0xDEAD_BEEF]);
        put(&mut b, 0x100, &[0xAAAA_AAAA; 6]);
        let (out, code) = run(&mut st, &mut b, 0x42AE_6BBC, [0x100, 1, 0, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(code, 0);
        assert_eq!(get(&b, 0x100, 6), [0xAAAA_AAAA, 0, 960, 0, 960, 544]);
        // Valid 0x1C ext: only the first 0x18 bytes are received.
        put(&mut b, 0x140, &[0xBBBB_BBBB; 7]);
        put(&mut b, 0x180, &[0x1C, 0xDEAD_BEEF]);
        let (out, code) = run(&mut st, &mut b, 0xA753_B0CA, [0x140, 0, 0x180, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(code, 0);
        assert_eq!(
            get(&b, 0x140, 7),
            [0xBBBB_BBBB, 0, 960, 0, 960, 544, 0xBBBB_BBBB]
        );
        // Refusals write nothing: null opt, a size FW 3.60 does not
        // accept, and size 0 with a non-null frame_buf.
        for (opt, size, want) in [
            (0u32, 0u32, 0x8029_0002u32 as i32),
            (0x180, 0x14, 0x8029_0001u32 as i32),
            (0x180, 0, 0x8029_0001u32 as i32),
        ] {
            put(&mut b, 0x100, &[0xCCCC_CCCC; 6]);
            put(&mut b, 0x180, &[size, 0xDEAD_BEEF]);
            let (out, code) = run(&mut st, &mut b, 0xA753_B0CA, [0x100, 0, opt, 0]);
            assert!(matches!(out, SvcOutcome::Continue));
            assert_eq!(code, want);
            assert_eq!(get(&b, 0x100, 6), [0xCCCC_CCCC; 6]);
        }
        // Null frame_buf: with a valid opt, and with the documented
        // size-0 encoding, both get the sce form's invalid-addr.
        for size in [0x18, 0] {
            put(&mut b, 0x180, &[size, 0xDEAD_BEEF]);
            let (out, code) = run(&mut st, &mut b, 0xA753_B0CA, [0, 0, 0x180, 0]);
            assert!(matches!(out, SvcOutcome::Continue));
            assert_eq!(code, 0x8029_0002u32 as i32);
        }
    }
}

#[cfg(test)]
mod underscore_set_frame_buf_tests {
    use super::*;
    use crate::{SliceMemory, VFP_ARG_COUNT};
    use vitaslop_transpiler::abi::REG_COUNT;

    #[test]
    fn underscore_set_frame_buf_honours_opt_size() {
        // `_sceDisplaySetFrameBuf(frame_buf, sync, opt)` requires the opt
        // block, whose frame_buf_size is 0x18 or 0x1C for a declared
        // buffer and 0 when frame_buf is NULL (disable scanout), and
        // whose reserved word is ignored; a valid call is the sce form
        // exactly, an invalid one is refused with the scanout unchanged.
        let mut st = VitaState::new(
            0,
            0x400,
            Box::new(crate::world::DeterministicWorld::default()),
        );
        let mut b = vec![0u8; 0x400];
        let put = |b: &mut [u8], at: usize, words: &[u32]| {
            for (i, w) in words.iter().enumerate() {
                b[at + i * 4..at + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        let get = |b: &[u8], at: usize, n: usize| -> Vec<u32> {
            (0..n)
                .map(|i| u32::from_le_bytes(b[at + i * 4..at + i * 4 + 4].try_into().unwrap()))
                .collect()
        };
        let run = |st: &mut VitaState, b: &mut [u8], nid: u32, args: [u32; 4]| {
            let mut regs = [0u32; REG_COUNT];
            regs[..4].copy_from_slice(&args);
            let mut vfp = [0u32; VFP_ARG_COUNT];
            let mut mem = SliceMemory(b);
            let mut ctx = GuestCtx::new(&mut regs, &mut vfp, &mut mem, 0);
            let outcome = crate::vita::dispatch(0, nid, &mut ctx, st);
            (outcome, ctx.regs[0] as i32)
        };
        // Read the scanout back through the sce get form.
        let readback = |st: &mut VitaState, b: &mut [u8]| -> Vec<u32> {
            put(b, 0x200, &[0xAAAA_AAAA; 6]);
            let (out, code) = run(st, b, 0x42AE_6BBC, [0x200, 0, 0, 0]);
            assert!(matches!(out, SvcOutcome::Continue));
            assert_eq!(code, 0);
            get(b, 0x200, 6)
        };
        // Valid 0x18: declares the scanout (null base: blackout), the
        // reserved opt word untouched.
        put(&mut b, 0x80, &[0x18, 0, 960, 0, 960, 544]);
        put(&mut b, 0x180, &[0x18, 0xDEAD_BEEF]);
        let (out, code) = run(&mut st, &mut b, 0xF515_23CB, [0x80, 0, 0x180, 0]);
        assert!(
            matches!(out, SvcOutcome::Continue),
            "0xf51523cb must dispatch, not stop the run"
        );
        assert_eq!(code, 0);
        assert_eq!(get(&b, 0x180, 2), [0x18, 0xDEAD_BEEF]);
        assert_eq!(
            readback(&mut st, &mut b),
            [0xAAAA_AAAA, 0, 960, 0, 960, 544]
        );
        // Valid 0x1C ext: only the first 0x18 bytes are read, so the
        // ext word never reaches the scanout.
        put(&mut b, 0xC0, &[0x1C, 0, 480, 0, 480, 272, 0xBBBB_BBBB]);
        put(&mut b, 0x180, &[0x1C, 0xDEAD_BEEF]);
        let (out, code) = run(&mut st, &mut b, 0xF515_23CB, [0xC0, 1, 0x180, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(code, 0);
        assert_eq!(get(&b, 0xC0, 7)[6], 0xBBBB_BBBB);
        assert_eq!(
            readback(&mut st, &mut b),
            [0xAAAA_AAAA, 0, 480, 0, 480, 272]
        );
        // Refusals leave the scanout unchanged: null opt, a size the
        // declaration does not accept, size 0 with a declared buffer,
        // and a nonzero size with a NULL frame_buf.
        for (param, opt, size, want) in [
            (0x80u32, 0u32, 0u32, 0x8029_0002u32 as i32),
            (0x80, 0x180, 0x14, 0x8029_0001u32 as i32),
            (0x80, 0x180, 0, 0x8029_0001u32 as i32),
            (0, 0x180, 0x18, 0x8029_0001u32 as i32),
        ] {
            put(&mut b, 0x80, &[0x18, 0, 960, 0, 960, 544]);
            put(&mut b, 0x180, &[size, 0xDEAD_BEEF]);
            let (out, code) = run(&mut st, &mut b, 0xF515_23CB, [param, 0, opt, 0]);
            assert!(matches!(out, SvcOutcome::Continue));
            assert_eq!(code, want);
            assert_eq!(
                readback(&mut st, &mut b),
                [0xAAAA_AAAA, 0, 480, 0, 480, 272]
            );
        }
        // NULL frame_buf with size 0 disables scanout, as the sce form.
        put(&mut b, 0x180, &[0, 0xDEAD_BEEF]);
        let (out, code) = run(&mut st, &mut b, 0xF515_23CB, [0, 0, 0x180, 0]);
        assert!(matches!(out, SvcOutcome::Continue));
        assert_eq!(code, 0);
        assert_eq!(readback(&mut st, &mut b), [0xAAAA_AAAA, 0, 0, 0, 0, 0]);
    }
}
