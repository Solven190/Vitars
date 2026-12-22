//! Process-wide overrides for the `VITARS_*` knobs, for a platform that has no
//! environment to read them from.
//!
//! # Why this exists, and why it lives in the LOWEST crate
//! Android gives the app no environment to set knobs from, so a front end there sets them
//! through this table instead. Without it every knob would read as unset, and there would
//! be no way to tell that apart from "the knob is off" - which silently changes what the
//! emulator IS (the renderer's master switch `VITARS_GXP_LIVE` is read this way).
//!
//! The table lives here rather than in `vitars-core` because the readers span
//! crates in both directions: `vitars-core` depends on `vitars-platform`, so the
//! renderer in [`crate::gpu`] cannot reach a table owned by the runtime.
//! `vitars_core::knobs` re-exports these so the public API is unchanged, and keeps
//! the generated `knobs.md` index, which needs the whole workspace on disk.
//!
//! # Fail loudly, never partially
//! [`set_override`] PANICS on a name whose reader still calls `std::env::var` directly.
//! A silently-ignored override would leave the caller believing it had configured a run
//! it had not - the exact failure this module exists to prevent. A name earns its place
//! in [`OVERRIDABLE`] only once its reader goes through [`var`] / [`var_os`] / [`flag`].

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Knobs whose readers go through this module, so [`set_override`] can reach them.
///
/// For example `VITARS_FRAME_TOPUP` (one retail racer never finishes loading without
/// it) and `VITARS_GXP_*` (the shader recompiler's master switch and its diagnostics).
///
/// The per-entry notes below call this "browser-reachable": that is historical
/// wording from the retired browser build. The live meaning is narrower - the
/// knob is settable through this override table by a front end with no
/// environment to read (Android today) - and the browser measurements in the
/// notes are the evidence that put each entry here, not a current host.
pub const OVERRIDABLE: &[&str] = &[
    // `0`: pass arenas are never dropped (grow-only for the run, the old behaviour).
    "VITARS_ARENA_TRIM",
    "VITARS_ARENA_UPLOAD_PROBE",
    "VITARS_ARM_AT_FRAME",
    // `0`: recompiled pipelines are created synchronously in the frame that first draws them
    // (the old rule), not started with `createRenderPipelineAsync` ahead of it - see
    // `GxmRenderer::warm_pipelines`.
    "VITARS_ASYNC_PIPELINES",
    // `0`: sceAudioOutOutput sleeps one grain from the call instead of following the port schedule.
    "VITARS_AUDIO_SCHEDULE",
    // `0`: sceAudioOutOutput paces on the guest's virtual clock instead of the host's wall.
    "VITARS_AUDIO_WALL",
    // The negative control for what `RenderSceneBuilder` stopped re-deriving and stopped
    // timing every frame - see `software_rasterizer::build_fastpath`. Overridable because the only rig
    // that can price it is a browser run.
    "VITARS_BUILD_FASTPATH",
    // `<from>-<to>` display frames: the diagnostics panel's CALL TABLE - every distinct
    // (host call, thread, return address) with counts. See `vitars_core::call_table`.
    "VITARS_CALL_TABLE",
    // `1`: the CALL TABLE also prints r0..r12 at each row's first occurrence.
    "VITARS_CALL_TABLE_REGS",
    // `0` drops an unpresented frame's scenes whole instead of carrying its offscreen renders (lib.rs).
    "VITARS_CARRY_UNPRESENTED",
    // `1` / `all` / `[all:]<from>-<to>`: per-draw sampled-target trace of each pass (gpu.rs).
    "VITARS_CHAIN_DRAWS",
    // `VITARS_SMP`: `0` lets the game clock fall behind real time (no wall-clock floor).
    "VITARS_CLOCK_WALL_FLOOR",
    // Per-tick clamp (ms) of that floor; held (gated/paused) time is never counted.
    "VITARS_CLOCK_WALL_STEP_MS",
    // Dynarmic code cache per backend, in MB (default 32, clamped 8..=128): the arm
    // back if the larger cache's resident cost ever outweighs the retranslation it
    // removes. Read in `vitars-native`'s threaded engine.
    "VITARS_CODE_CACHE_MB",
    // `0` = the negative control for the sparse-draw compaction (the min..max window read).
    "VITARS_COMPACT_SPARSE",
    // Mirror the run's status notes and heartbeat to the browser console. Off by default:
    // a clean run's console shows warnings and nothing else; the panel carries the rest.
    "VITARS_CONSOLE",
    // Start the scheduler CPU-share counters at this frame - see `sched::cpu_share_from`.
    "VITARS_CPU_SHARE_FROM",
    // `1` = a blocking sceCtrlReadBuffer* returns only the samples since the last read.
    "VITARS_CTRL_READ_NEW",
    // Hard-pause the emulator when the window loses focus or the tab is hidden. ON by
    // default; `0` keeps the guest running unfocused. Read on both engines: the desktop's
    // window event and the browser page's visibility/blur handlers.
    // The per-NID / per-call-site host-call histogram. Reachable from the browser because that
    // is where the host-call boundary costs the most: a phone spends roughly 16 ms of a 56 ms
    // guest frame on ~4,950 calls, and the only way to spend less is to make fewer of them -
    // which needs to know WHICH ones. Read through this seam rather than `std::env` for exactly
    // that reason; see `vitars_core::vita::DBG_CALLSITES`.
    "VITARS_DBG_CALLSITES",
    // ONE switch for every expensive instrument, chosen before a run starts and never turned on
    // by anything but a human asking for it. The individual knobs above and `VITARS_PERF` below
    // still exist for a harness that wants exactly one of them; this is what a person picks, and
    // its default of OFF is the point - profiling machinery does not belong in an ordinary run.
    "VITARS_DEBUG_CAPTURE",
    // Budget for the decoded-texture cache, in MB. Reachable from the browser because that
    // is where outgrowing it costs the most: a wholesale clear there re-decodes hundreds of
    // textures inside one frame's `build`.
    "VITARS_DECODE_CACHE_MB",
    // Every `sceKernelDelayThread` tallied by (call site, requested microseconds). Browser-
    // reachable for the same reason the call-site profiler is: a polling thread's cost is
    // iterations times crossings, and a crossing costs twenty times more on the phone than
    // here - so the phase where the count matters is the one only that engine can be asked.
    // Read a draw's vertices and indices at `sceGxmEndScene` rather than at the draw call -
    // ON by default. Browser-reachable because it is a DEFAULT-BEARING arm over what the
    // engine reads, not a diagnostic, and the browser is where the picture is judged.
    "VITARS_DEFER_GEOMETRY",
    // The negative control for skipping the draw-time snapshot of a guest-memory window the
    // end-of-scene resolve replaces anyway - see `vitars_core`'s `defer_window_bytes`.
    "VITARS_DEFER_WINDOW_BYTES",
    "VITARS_DELAY_CENSUS",
    // The A/B arm for the guest-store dirty map's RUN COALESCER: `=0` gives every store its
    // own mark again. Browser-reachable because the browser is where it has to be priced -
    // the coalescer only removes operators, so neither the game clock (billed in guest
    // instructions) nor the expansion factor can see it, and V8 wall-clock is the only
    // instrument that can. VALUE-sensitive: anything but `0` is ON.
    "VITARS_DIALOG_RUNNING_FRAMES",
    // `0` is the arm back to a display pass reading guest bytes for its own buffer - see
    // `snapshot_display`. Reachable from the browser, where the instant replay was black.
    "VITARS_DISPLAY_SNAPSHOT",
    // Every draw of the listed frames (program, blend, vertices, uniforms, textures) to the console (lib.rs).
    "VITARS_DRAW_NOTE_AT",
    // With VITARS_DRAW_NOTE_AT: only scenes whose colour target is <w>x<h> (lib.rs).
    "VITARS_DRAW_NOTE_TARGET",
    // With VITARS_DRAW_NOTE_AT: also every bound texture's bytes, hex (lib.rs).
    "VITARS_DRAW_NOTE_TEX",
    // The A/B arm for `emit_flags_add`'s carry and overflow forms. It is here because the
    // BROWSER is the engine that has to answer: `flags-add` was 39% of every operator the
    // transpiler emitted, the closed forms cut the module 5.3% and executed operators 8.7%,
    // and three interleaved desktop repeats put the wall-clock difference inside the noise.
    // Encode only draws `lo..=hi` of every pass. Browser-reachable because the question it
    // answers - "which draw put this on screen, and which one covered it" - is asked of a
    // PICTURE, and the pictures that need it are the ones only a device or a browser produces.
    // `VITARS_CHAIN_LIMIT` bisects by PASS and cannot touch a title whose frame is one pass.
    "VITARS_DRAW_RANGE",
    // The per-draw dump of one display frame, readable from the browser's knob box.
    "VITARS_DUMP_DRAW_GXP",
    // Dynarmic is the only engine; `0` is warned about and ignored, never a fallback.
    "VITARS_DYNARMIC",
    // Serve parked GPU waits before each present, waiting up to <ms> for one; -1 = after it.
    "VITARS_EARLY_GRACE_MS",
    // `1`: an early completion waits for every in-flight readback of its targets (old rule).
    "VITARS_EARLY_WAIT_ANY",
    // `1`: guest memory accesses are bounds-checked in code instead of by signal-based
    // traps. Read in `vitars-native`'s threaded engine; listed so Android, which has
    // no environment to set, can reach the opt-in through the override table.
    "VITARS_EXPLICIT_BOUNDS",
    "VITARS_FAST_FORWARD",
    // `0`: every import dispatches through the host again; the default answers
    // trivial context setters in the Dynarmic engine without the host lock.
    // Read at engine construction - set it before the run starts.
    "VITARS_FAST_IMPORTS",
    // `1`: a fiber's backing thread runs at its runner's priority and mask (default: priority 0xA0, any core).
    "VITARS_FIBER_RUNNER_PRIORITY",
    "VITARS_FLAGS_WIDE_C",
    "VITARS_FLIP_SETTLE_OVERLAP",
    // The one frame whose per-SCENE digests are printed, so a cross-engine difference lands on
    // a PASS instead of on a whole frame.
    "VITARS_FRAME_CAPSULE",
    "VITARS_FRAME_DIGEST",
    "VITARS_FRAME_TOPUP",
    // Start the guest arena later by N bytes (host/state_kobjects.rs `galloc`): address-vs-timing A/B.
    "VITARS_GALLOC_SKEW",
    // A drag begins only past this many panel units (`hle/input/gesture.rs`
    // `drag_slop`): the A/B for a
    // title whose taps stop landing while a drag recognizer is live.
    "VITARS_GESTURE_DRAG_SLOP",
    // The GPU budget's arm back (`=0`), and the desktop rig that saturates a GPU so the budget
    // can be exercised off the phone - see `LivePlayback::gpu_budget` and `GxmRenderer::gpu_burn`.
    "VITARS_GPU_BUDGET",
    "VITARS_GPU_BURN",
    // `1`: the run worker counts live WebGPU objects by kind from the JS side and logs a
    // `[gpu-census]` line every 10 s (web/gpu-census.js). Read by the worker, not by Rust.
    "VITARS_GPU_CENSUS",
    // How many GPU submits may be in flight before a present declines to make another.
    // Default 2, `0` disables the bound. Browser-reachable because the browser is the only
    // engine where an unbounded queue is a HANG rather than latency: `queue.write_buffer`
    // blocks the worker thread when the staging ring cannot retire, and a blocked worker turns
    // no event loop at all. See `LivePlayback::gpu_in_flight`.
    "VITARS_GPU_QUEUE_DEPTH",
    // `1` = the GPU budget's stale rule as it was (a second without a new measurement, even
    // with no readback in flight) - the arm back for the latch fix.
    "VITARS_GPU_STALE_OLD",
    // `1` lists every pass in the GPU TIME report, in frame order (default: the costliest five).
    "VITARS_GPU_TIME_ALL",
    // The clock's core model, so a browser run can be A/B'd against native without an
    // environment to set it in.
    "VITARS_GUEST_CORES",
    // The per-pass arena's minimum size in KB. Browser-reachable because the only machine
    // whose `write_buffer` stalls on a growing arena is the user's phone.
    "VITARS_GXM_ALPHA_SINGLE",
    "VITARS_GXM_ARENA_FLOOR_KB",
    // Force every pass to ONE sample, whatever `SceGxmMultisampleMode` the guest asked for.
    // Reachable from the browser because that is the ONLY place the cost of multisampling can
    // be priced: the phone is the target hardware and its GPU is a tile-based PowerVR, where
    // MSAA is cheap for entirely different reasons than on this desktop. A render change that
    // cannot be turned off on the machine that pays for it cannot be measured at all.
    //
    // Missing from this list when the knob was added, which is the third time that has
    // happened here (the call-site profiler, then the inline-imports switch). It is not a
    // silent omission: `set_override` PANICS on an unregistered name, so a phone run that
    // typed it into the knobs box died on boot with a black canvas and no output.
    // Per-draw occlusion counts: how many samples each draw of the frame actually wrote. See
    // `gpu::DrawCoverage`. Registered here so a browser run that sets it does not panic on
    // boot, though the READBACK is native-only and the run says so.
    // The destination-colour SPLIT stopwatch: alternate the pass cut on and off every <n> frames
    // within one run and report the GPU time each arm measured. Browser-reachable because the
    // question it answers - what a tile store/reload costs - only a TILING GPU can answer.
    // `=1` pools the six per-pass staging arenas across passes, capacity bounded, instead of a
    // fresh `Vec::new()` each. OFF by default: it buys the desktop 0.2 ms and the BROWSER
    // nothing, and the unbounded version of it cost the target device real frame rate. Reachable
    // from the browser because a DEVICE run is the only thing that can settle it, and a desktop
    // measurement already failed to [[vitars-desktop-cannot-price-a-count-win]].
    "VITARS_GXM_ARENA_POOL",
    // What share of arena uploads repeat last frame's bytes - the residency question, asked
    // of the engine that pays for it.
    "VITARS_GXM_ARENA_REPEAT",
    "VITARS_GXM_BACKGROUND_DEPTH",
    // `0` is the arm back to the old (wrong) colour-mask bit order - see `gpu::gxm_color_mask`.
    "VITARS_GXM_COLOR_MASK_ORDER",
    // `0`: a cut and a whole destination copy in front of EVERY destination reader - the arm
    // back from `gpu::dest_coalesce_enabled`.
    "VITARS_GXM_DEST_COALESCE",
    // `0`: destination-copy footprints from the draw's VIEWPORT only - the arm back from
    // `gpu::dest_geom_bounds_enabled`.
    "VITARS_GXM_DEST_GEOM",
    // `0`: vertex footprints in every pass, every frame, with no CPU budget - the arm back from
    // the per-pass profitability gate (`gpu::dest_geom_gate_enabled`).
    "VITARS_GXM_DEST_GEOM_GATE",
    // `0`: interpret a draw's whole vertex program for its footprint rather than only the
    // instructions that reach its position (`gpu::dest_geom_slice_enabled`).
    "VITARS_GXM_DEST_GEOM_SLICE",
    "VITARS_GXM_DEST_SPLIT_AB",
    "VITARS_GXM_DRAW_COVERAGE",
    "VITARS_GXM_FLOAT_TARGETS",
    "VITARS_GXM_FLOAT_TARGETS_WIDE",
    // `0`: a FORCE_LOADed stencil plane that a fragment program STORED to starts at the
    // surface's background value again, and a FORCE_STORE does not write it back into the
    // store mirror (`store_mirror`). Browser-reachable because the browser is the product path.
    "VITARS_GXM_GUEST_STENCIL",
    // `0`: a frame whose last scene is not a flipped (display) buffer shows that LAST SCENE
    // (an offscreen pass) - the old rule. See `GxmRenderer::display_choice`.
    "VITARS_GXM_HOLD_FLIP",
    // Destination reads split the pass for an attachment copy again,
    // instead of reading the colour attachment as an input attachment.
    "VITARS_GXM_NO_INPUT_DEST",
    "VITARS_GXM_NO_MULTISAMPLE",
    // Restores the pre-2026-09-12 behaviour in which the frame's FIRST pass into an offscreen
    // render target CLEARED it, discarding what earlier frames had rendered there. The default
    // is to LOAD, which is what a GXM tiler does at `sceGxmBeginScene`. See
    // `gpu::rtt_clear_every_frame` and `GxmRenderer::rtt_ever_rendered`.
    "VITARS_GXM_RTT_CLEAR_EVERY_FRAME",
    // The render-target writeback cap in texels; `0` is the arm back. See
    // `vitars_core::rtt_writeback`.
    "VITARS_GXM_RTT_WRITEBACK",
    // The arm back to a fresh vertex program per identical create - see `gxm::create_vertex_program`.
    "VITARS_GXM_SHARE_PROGRAMS",
    // `0` is the arm back to the pre-staging texture upload path. Its own doc says the browser
    // is the ONLY place the old path's hundreds of milliseconds are visible - and it was not
    // listed here, so setting it in the browser PANICKED the run on boot. An arm that cannot be
    // taken where the effect lives is not an arm.
    "VITARS_GXM_STAGING",
    "VITARS_GXM_STALE_UNIFORMS",
    // `=1` runs the packed-geometry budget check and the promotion-map sweep every frame
    // instead of every eighth - the OFF arm of that cut.
    // `0` rebinds a draw's whole state even when nothing changed - the off arm for the
    // per-pass redundant-state elimination in `gpu::BoundState`. Browser-reachable because the
    // browser frame is where the encode cost lands and the phone is where a state change is
    // dearest.
    "VITARS_GXM_STATE_DEDUP",
    "VITARS_GXM_SWEEP_EVERY",
    // Poisons a freshly reserved default uniform buffer, so a lane the guest never wrote is
    // distinguishable from one it wrote as zero. NOTE it only covers the RESERVE path, never a
    // precomputed state's guest-owned buffer - so its silence is not evidence until the pattern
    // is seen SOMEWHERE. Browser-reachable because the value it has to decide about
    // (`screenTintColour`) only ever appears there.
    "VITARS_GXM_TEX_UNWRITTEN",
    // `0` is the arm back to rendering a scene whose programs blend at half precision straight
    // into its 8-bit attachment - see `GxmRenderer::tile_shadow`.
    "VITARS_GXM_TILE_SHADOW",
    "VITARS_GXM_UNIFORM_POISON",
    // `0` stops the guest's `sceGxmSetViewport` reaching the FIXED-FUNCTION GPU arm and the
    // SOFTWARE rasteriser - the negative control for that change, scoped to the two paths it
    // touched (the recompiled arm always applied it). See `gpu::viewport_reaches_fixed_function`.
    "VITARS_GXM_VIEWPORT",
    "VITARS_GXM_ZLS",
    // The negative control for 4-ALIGNING each stream's column in the interleaved vertex row and
    // the row's own stride. Without it a stream whose column is not a multiple of four puts every
    // later attribute at an offset WebGPU refuses, and the guest's row has to be copied rather
    // than bound - 154 of one title's 185 pipelines. See `vitars_core`'s `align_packed_row`.
    "VITARS_GXP_ALIGN_ROW",
    "VITARS_GXP_ALLOW_FIXED_FUNCTION",
    "VITARS_GXP_ARENA_RING",
    // What an attribute lane the vertex stream does not supply is FILLED with. Browser-reachable
    // because the fill value is a picture question and the phone is where wrong pictures are
    // reported from.
    "VITARS_GXP_ATTR_FILL",
    // The negative control for laying the interleaved vertex row out per ATTRIBUTE rather than
    // per stream column - see `vitars_core`'s `attr_packed_row`.
    "VITARS_GXP_ATTR_ROW",
    // Which sampler descriptors the bind-group builder DECODED out of guest bytes and which
    // fell back. Browser-reachable because a wrong texture is reported from the phone.
    "VITARS_GXP_BIND_TRACE",
    // `0`: a bank read dynamically keeps all 512 registers - `link::bound_dynamic_reads`.
    "VITARS_GXP_BOUND_READS",
    // The capsule capture. Reachable from the browser like every other knob here, but the
    // WRITE will fail there - a browser worker has no filesystem to put a capsule on - and the
    // capture reports that failure by name rather than dropping the draw in silence.
    "VITARS_GXP_CAPSULE",
    "VITARS_GXP_CAPSULE_MIN_INDICES",
    "VITARS_GXP_CAPSULE_SKIP",
    // The interpreter's SA file after the clip sampler has run the prologue - see
    // `gpu::count_clip_w_signs`. Overridable so a browser run can ask it too.
    "VITARS_GXP_CLIP_DUMP_SA",
    // The OFF arm of the clip-verdict retry backoff: re-measure a no-evidence pair on EVERY
    // appearance. It was unreachable from the browser, which is where the cut was aimed.
    "VITARS_GXP_CLIP_RETRY_EVERY_FRAME",
    "VITARS_GXP_CULL",
    "VITARS_GXP_DEPTH24",
    "VITARS_GXP_DEST",
    "VITARS_GXP_DEST_BLEND",
    // `0` = the arm back for the repeating-DP bit-48 rule (both internal sources walk when bit 47
    // is clear) - two normalised vectors in one repeat; see `usse::decode::repeat_operands`.
    "VITARS_GXP_DP_B48_BOTH",
    // `0` = the arm back for the bit-47 DP repeat rule (intrinsic four-register source walk for
    // every repeating DP). A decode rule that changes skinned meshes on three titles has to be
    // switchable where the phone runs it. Forwarded to the emitter by `set_override`.
    "VITARS_GXP_DP_MOE_BIT47",
    // Whether a destination-reading fragment program linear in the destination is lowered
    // to a dual-source blend instead of a pass split; `0` is the arm back.
    "VITARS_GXP_DUAL_SOURCE",
    "VITARS_GXP_DUMP",
    // The negative control for eliding a draw whose colour is provably the destination
    // unchanged (default ON). Browser-reachable because the saving is the PHONE's - it is fill
    // in a GPU-bound world pass - so the arm has to be switchable where it is felt.
    "VITARS_GXP_ELIDE_NOOP",
    "VITARS_GXP_EXCLUDE",
    // `1`: the f16 saturation test as a finite test and a `clamp`; `0`/unset (the default)
    // is the bit-pattern test.
    "VITARS_GXP_F16_FCMP",
    // The f16 rounding arm (`vitars_shader::link::F16_ROUND_ARM`): `0` = the device's own
    // `pack2x16float` mode. Missing here, setting it in the browser PANICKED the run worker at
    // "reserving the guest region" (`guest region: unreachable`, 2026-09-25).
    "VITARS_GXP_F16_RTE",
    "VITARS_GXP_FMEM",
    "VITARS_GXP_FORCE",
    // Whether a 16-bit guest index buffer stays 16-bit to the GPU. Browser-reachable because
    // the bytes it saves are `writeBuffer` bytes, and `writeBuffer` is the hottest single item
    // in a profile of the browser worker - the arm belongs where its price is measured.
    // `0` keeps every 16-bit register in a PACKED word, so each half read and write stays a
    // `pack2x16float`/`unpack2x16float` conversion - the off arm for the unpacked half-register
    // file (`vitars_shader::link::unpack_half_registers`). Browser-reachable because a
    // TILER is what pays for those conversions and a desktop compiler folds most of them away,
    // so the engine that can price this arm is the one on the phone.
    // The negative control for TELLING THE LINK WHAT THE GUEST BOUND, which is what lets an
    // attribute be fetched as an integer (`VertexAttribute::int_fetch`) and its surplus lanes be
    // baked as constants (`VertexAttribute::guest_components`). With it off both are unavailable
    // and the streams carrying either go back on the repack, which is what this did before.
    // Browser-reachable because the repack it removes is only large at wasm speed.
    "VITARS_GXP_GUEST_ATTRS",
    "VITARS_GXP_HALF_REGS",
    // The three decoder arms of the 2026-09-15a skinning work: the group-0x14 index load's
    // ORDINARY-REGISTER destination, the stride it multiplies its source by, and bit 7 as
    // comp0's high selector bit on a 16-bit PACK source. Browser-reachable for the reason every
    // other emission arm is - a picture that only goes wrong on the engine that ships cannot be
    // bisected from the desktop.
    "VITARS_GXP_IDX_MUL",
    "VITARS_GXP_IDX_REGDEST",
    // `0` = rcp/rsq as the bare WGSL builtins (their IEEE edges undecided) - see wgsl::IEEE_HELPERS.
    "VITARS_GXP_IEEE_RCP",
    // `1` = a group-0x1a IMA32 step's 16-bit multiplier input is src0 (the old reading), not src1.
    "VITARS_GXP_IMA32_STEP_SRC0",
    // `1` = a 16-bit integer MAD's src1 read WHOLE when its half bit is clear (the old reading).
    "VITARS_GXP_IMAD_SRC1_WHOLE",
    "VITARS_GXP_INDEX16",
    // `0`: an indexed table's window sized as declared - `module::indexed_reach`.
    "VITARS_GXP_INDEXED_REACH",
    // What a draw was FED - its default uniform bank decoded per parameter, its attribute
    // ranges and its bound textures. Reachable from the browser because the defect it is
    // pointed at (a composite that blows out to white from measurably correct inputs)
    // reproduces THERE, and the values it prints come from the guest, which is the half that
    // differs between engines.
    "VITARS_GXP_INPUTS",
    // The same, one line per SUBMISSION in order - which is how the frame's LAST pair (the
    // composite) is identified at all.
    "VITARS_GXP_INPUTS_ORDER",
    // The per-VERTEX half of `..._INPUTS`, on its own name because it is unbounded in the one
    // place that cannot afford it: the browser panel keeps 96 distinct lines, and a 288-vertex
    // composite grid evicts every other finding - including the uniforms the run was taken for.
    // How many DISTINCT INPUT SETS one pair may print under `VITARS_GXP_INPUTS` (default 8).
    // The report dedupes per (pair, inputs), which on a pair resubmitted with new uniforms every
    // draw is no dedupe at all: unaimed, it wrote 914 MB in eight minutes. Browser-reachable
    // like the report it bounds.
    "VITARS_GXP_INPUTS_SETS",
    "VITARS_GXP_INPUTS_VERTS",
    // `1` keeps every linked shader module for the run, `0` releases each once its pipeline is
    // built; unset keeps them. See `gpu::gxm::build_pipeline::keep_linked_modules`.
    "VITARS_GXP_KEEP_MODULES",
    // Shade every pair a flat colour derived from its key, so ONE run says which pair owns
    // which region of the screen. Browser-reachable because that is where the regions that
    // need naming are: this title's black sideline characters, its green scorebar slot and its
    // black slab all reproduce in the browser and NOT natively, and without this the only
    // attribution instrument for them was one that cannot run there.
    "VITARS_GXP_KEYCOLOR",
    "VITARS_GXP_KEYS",
    "VITARS_GXP_LIVE",
    // Turns OFF the generated mip chain. Found missing by
    // `a_knob_routed_through_this_module_is_override_reachable`, which is the FIFTH
    // instance of this omission - and it belongs here for the same reason `VITARS_TEX_COMPRESS`
    // does: the chain is a third of every uploaded RGBA8 texture's bytes, so on the device that
    // runs out of GPU memory it is both a memory lever and the A/B for whether the chain is what
    // prevents speckle.
    // Whether a 0xE8 memory load's REGISTER offset is read as 16 bits (the default) or
    // full-width. Browser-reachable because it decides a picture - one title's particle quads
    // read 64 KB past their window under the full-width reading - and a wrong picture is
    // reported from the phone.
    "VITARS_GXP_MEM_OFFSET16",
    // Print the guest words at a memory window's base and at base + this many bytes (hex),
    // once per (vertex program, buffer). What settled whether a load's addend is a byte
    // displacement at all - see `wgsl::emit_mem_load`.
    "VITARS_GXP_MEM_PEEK",
    // `0`: four consecutive memory-window word loads stay four `_word` calls (`module::quad_mem_reads`).
    "VITARS_GXP_MEM_QUAD",
    // `0`: a fragment program that STORES to guest memory is refused again (what every build
    // did before the store windows) - forwarded to the emitter's arm table (`link::set_arm`).
    "VITARS_GXP_MEM_STORE",
    // `0`: a fragment program's statically unbounded memory windows bind at their DECLARED
    // extent instead of being sized per draw from the draw's inputs (`reach::DrawReach`).
    "VITARS_GXP_MEM_WINDOW_PER_DRAW",
    "VITARS_GXP_MIPS",
    "VITARS_GXP_MIPS_GUEST_LEVELS",
    // Report the first non-finite instruction per vertex program (`count_clip_w_signs`).
    "VITARS_GXP_NAN_SITES",
    // The portable f16 narrowing on a device that offers `shader-f16` - see `gpu.rs`.
    "VITARS_GXP_NATIVE_F16",
    "VITARS_GXP_NEGW",
    "VITARS_GXP_NOBLEND",
    "VITARS_GXP_NODEPTH",
    // The arm back to a depth-only attachment with no stencil - see `gpu::depth_format`.
    "VITARS_GXP_NO_STENCIL",
    "VITARS_GXP_ONLY",
    // Substitute a default-uniform register before a draw is submitted - the causality half of
    // `VITARS_GXP_INPUTS`. Reachable from the browser for the same reason as that one: the
    // white-out it is aimed at reproduces there and nowhere a file can be written.
    // For a title whose `sceGxmShaderPatcherCreateFragmentProgram` passes a NULL vertexProgram -
    // so the call names no shader PAIR and nothing can be prepared from it - offer the CROSS
    // PRODUCT of its created fragment and vertex programs and keep the ones that LINK.
    // The shader PAIRS a run linked, one line each. Browser-reachable because a pair that links
    // on the desktop and not on the device is exactly the failure this names.
    "VITARS_GXP_PACK_COMP0",
    "VITARS_GXP_PAIRS",
    "VITARS_GXP_PASS_SPLIT_EVERY",
    // Compile a title's shader pairs AHEAD of the draw that needs them. Browser-reachable
    // because an in-frame shader compile costs the most there - it is the hitch itself.
    "VITARS_GXP_PRECOMPILE",
    // Speculative work paid on a loading screen; how much of it is wasted is a per-title
    // measurement, which is what this exists to take. Reachable from the browser because that
    // is where an in-frame shader compile costs the most.
    "VITARS_GXP_PRECOMPILE_CROSS",
    // `0` = a one-register prefetch is always one full-precision component (the old reading).
    "VITARS_GXP_PREFETCH_U8",
    // THE SHADER PROBES. The instruments that say WHICH term of a lit material is the
    // zero, and they were desktop-only: read through `std::env::var`, which the browser does
    // not have. That is backwards - the pictures under investigation are browser pictures.
    // Forwarded to the emitter's own arm table by `set_override`; see `link::set_arm`.
    "VITARS_GXP_PROBE",
    "VITARS_GXP_PROBE_SCALE",
    // `0`: an unpacked pair store narrows as two scalar round trips, not one vector one.
    "VITARS_GXP_Q2_VEC",
    // Every SUBMISSION of one pair that lands in a screen-space box, with its full vertex
    // record. The per-DRAW half `..._INPUTS_VERTS` cannot be: that dump dedupes by input
    // set, so a UI pair submitted a thousand times a frame almost never prints the element
    // under investigation. Browser-reachable for the same reason the other input dumps are.
    "VITARS_GXP_QUADS",
    // Replace every recompiled fragment's final return with this WGSL expression (gpu.rs).
    "VITARS_GXP_RETURN",
    // With VITARS_GXP_RETURN: only these pair keys (`!keys` = all but these) (gpu.rs).
    "VITARS_GXP_RETURN_KEYS",
    "VITARS_GXP_SA",
    // The SHADER EMITTER's two arms, forwarded into `vitars_shader::link` by
    // `set_override` below rather than read through `var` - that crate has no dependencies by
    // design and cannot see this table. Both are here because of the black race: a phone whose
    // driver refused four pipelines could not be handed either arm, and `SIZE_BANKS=0` alone
    // would have bisected it in one run. `SA_DIRECT` also takes `unroll`, which is the control
    // that separates a value change from a driver-codegen one.
    "VITARS_GXP_SA_DIRECT",
    "VITARS_GXP_SIZE_BANKS",
    "VITARS_GXP_SOLID",
    // `1`: the arm back to widening a vertex stream's column to an attribute that overhangs its
    // stride - see `vitars_core`'s `set_vertex_program`. Browser-reachable because a
    // misstepped mesh is a picture defect reported from the phone.
    "VITARS_GXP_STREAM_COLUMN_MAX",
    // The strict stop, so a browser run can be made to fail at the first pair the recompiler
    // cannot translate instead of dropping that pair's draws - see `gpu::report_fallback` for
    // the three choices and why dropping is the default.
    "VITARS_GXP_STRICT",
    // Add this epsilon to every 2-D textureSample coordinate (gpu.rs `nudge_texcoords`).
    "VITARS_GXP_TEXCOORD_NUDGE",
    // Restores `unclipped_depth` on every recompiled pipeline - the NEAR and FAR z clip planes
    // off together, which is what `depth-clip-control` actually buys. The default is OFF because
    // the near half of that bargain drew geometry BEHIND the eye at the plane, magnified, with
    // its depth clamped to nearest: a flat field decal straddling the camera plane covered 55%
    // of a world pass. Browser-reachable so the far-plane half can be re-measured where it is
    // seen.
    "VITARS_GXP_UNCLIPPED_DEPTH",
    "VITARS_GXP_VARYING_CODE_ORDER",
    // The arm back for binding the guest's own vertex row instead of repacking it to f32.
    // Browser-reachable because the browser is where its cost lives: the repack it removes was
    // most of a `prepare` stage that reached 82% of a 265 ms render frame there, so the A/B has
    // to be runnable on the engine that pays for it.
    "VITARS_GXP_VERTEX_PASSTHROUGH",
    // Return an interpolated VARYING as the colour - the half of the probe family a register
    // probe cannot reach, because a texture coordinate is consumed straight out of the varying
    // and never lands in a register.
    "VITARS_GXP_VPROBE",
    "VITARS_GXP_VP_TRACE",
    // Every linked GXP module's WGSL, at WARN, as it is built (gpu.rs).
    "VITARS_GXP_WGSL_LOG",
    // A directory of hand-edited `<key>.wgsl` modules that replace the generated ones.
    "VITARS_GXP_WGSL_OVERRIDE_DIR",
    // The WGSL override as a knob string, "<hex key>\n<wgsl>" (a browser has no override dir).
    "VITARS_GXP_WGSL_OVERRIDE_TEXT",
    "VITARS_GXP_YFLIP",
    "VITARS_GXP_ZFIX",
    // `<KB>`: arm the Rust heap's OWNER ledger for blocks of at least that size and print who
    // holds them in the MEMORY panel (`heap::owners`). Thrown by the web front end's `set_knob`.
    "VITARS_HEAP_OWNERS",
    // Rig: spin the browser run worker `<ms>` once after frame `<frame>` (`<frame>:<ms>`).
    "VITARS_HITCH_AT",
    // Report every write a HOST CALL makes to these guest addresses / values (host/memory.rs).
    "VITARS_HOST_WRITE_WATCH",
    // `0`: every import exits the JIT again; the default dispatches a
    // Continue import inside the SVC callback. Read at engine
    // construction - set it before the run starts.
    "VITARS_INLINE_IMPORTS",
    // The negative control for the instanced expansion memo - see
    // `vitars_core`'s `instanced_memo_enabled`.
    // `0` skips the in-place compare of a dirty snapshot range (its exactness control).
    "VITARS_INPLACE_COMPARE",
    "VITARS_INSTANCED_MEMO",
    // Internal resolution from Settings: `1` is the device behaviour,
    // `2` renders the chain's final pass at twice the guest extent in
    // each axis and box-resolves it back, where the pass shape allows
    // it. Read through `internal_resolution` below.
    "VITARS_INTERNAL_RESOLUTION",
    // The storage model (vitars-core `hle/io/iofilemgr.rs`): bandwidth (`0` = model off),
    // per-request cost, park threshold. Their readers already go through `knobs::var`, but
    // they were missing here, so setting one in the browser ASSERTED in `set_override` and
    // the run died reserving its guest region ("unreachable", phone jobs 451/452/472/473).
    "VITARS_IO_BANDWIDTH_KIBPS",
    "VITARS_IO_JOURNAL_FULL",
    "VITARS_IO_PARK_THRESHOLD_US",
    "VITARS_IO_REQUEST_US",
    // `0`: the wall-clock floor no longer advances the storage clock (host/state_clock.rs `wall_floor_tick`).
    "VITARS_IO_WALL_FLOOR",
    // `<start frame>:<duration ms>`: JS Self-Profiling sample of each SMP guest worker (smp-worker.js).
    "VITARS_JS_PROFILE",
    // `0`: a late present's retire of an old untaken frame drops every resolved scene and keeps
    // every pending one, instead of dropping what a newer frame renders again (capture.rs).
    "VITARS_LATE_RETIRE_SUPERSEDED",
    "VITARS_LINK_VAR_ADDEND",
    "VITARS_LOG",
    // `app0:<self>`: the executable to boot in the main executable's slot instead of
    // `eboot.bin` (the `sceAppMgrLoadExec` replacement), read by the native
    // `dump_segment` tool. Not a tuning knob.
    "VITARS_MAIN_EXEC",
    // The SCOPED switch for the three `sceClibMem*` bulk primitives. Reachable from the
    // browser on both counts at once: they are 13% of a real title's host calls, so pricing
    // them is a device question; and they are the only inline forms that write a range the
    // GUEST sizes and the only ones that stamp the guest-store dirty map, which is a path
    // that exists on the browser and nowhere else. Read at LINK time; set it before the run.
    // Refuse BC texture formats and take the transcode path the phone's GPU forces. Browser-
    // reachable because the phone has no BC at all ([[vitars-phone-gpu-has-no-bc]]), so this
    // is how a desktop browser is made to render what the device renders.
    // The movie diagnostics, and they belong here more than most: the phone is where a movie
    // has looked wrong, the phone has no environment, and a rendered frame is not an oracle
    // for a movie (which picture a run lands on is decided by the host's decoder).
    // `..._PICTURE_HASH` says which picture reached guest memory and what its mean luma was;
    // `..._DUMP_DIR` writes the picture out, which separates "the decoder produced black"
    // from "the conversion is wrong" from "the draw never sampled it".
    // Report when a guest range's bytes change (host/state_mem_windows.rs `watch_guest_range_changes`).
    "VITARS_MEM_CHANGE_WATCH",
    "VITARS_MEM_DUMP",
    "VITARS_MEM_DUMP_AT",
    // Scan guest memory for byte patterns at a frame (lib.rs `mem_find_at`).
    "VITARS_MEM_FIND",
    // Find every guest address holding a word, once at a frame (host/state_mem_windows.rs `scan_guest_words`).
    "VITARS_MEM_SCAN",
    // Fill a shader's guest-memory window from the 64-bit target this frame rendered at that
    // memory, on the GPU, instead of from guest bytes the GPU never wrote back
    // (gpu/gxm/pass.rs `fill_windows_from_raw_targets`). `0` is the arm back.
    // Reachable from the browser because the browser is the product path it changes.
    "VITARS_MEM_WINDOW_FROM_TARGET",
    // `0`: a memory window's bytes that window fill overwrites are still read from guest
    // memory, copied into the arena and uploaded (`gpu::mem_window_skip_covered`).
    "VITARS_MEM_WINDOW_SKIP_COVERED",
    "VITARS_MOVIE_AUDIO_BACKLOG",
    "VITARS_MOVIE_DUMP_DIR",
    "VITARS_MOVIE_DUMP_EVERY",
    "VITARS_MOVIE_PICTURE_HASH",
    // Withholds a movie's AUDIO units from the title: the A/B arm for any title whose
    // own demux behaves differently once a movie turns out to have a second stream.
    // Opens a different movie than the title asked for. The one way to exercise the movie
    // AUDIO path without first playing most of a game: a front-screen movie may have no
    // audio track while the ones that do are behind thousands of frames of menus.
    "VITARS_MOVIE_SUBSTITUTE",
    "VITARS_MP4_AUDIO",
    "VITARS_MP4_AUDIO_READ_AHEAD_MS",
    "VITARS_MP4_GUEST_IO_KB",
    "VITARS_MP4_GUEST_OPS",
    "VITARS_MP4_READ_AHEAD_MS",
    // The anti-aliasing row: native, off, or a forced MSAA count (2 or 4).
    // Read through `msaa_mode` below.
    "VITARS_MSAA",
    // One params state per voice: a params block and a lock/unlock write the same thing.
    "VITARS_NGS_BLOCK_STATE",
    // `0`: the NGS callbacks a grain raised run on the serial callback thread, not on the audio thread.
    "VITARS_NGS_CB_SYNC",
    "VITARS_NGS_VOICE_HANDLE_MEMO",
    "VITARS_NGS_ZERO_LEVEL",
    // The falsifier for the voice-handle LOOKUP: with it off, every query for a rack's
    // voice allocates a fresh handle again, which is what left 8,138 voices in the bank and
    // 318 of them playing every grain. It is here so a device can price the difference.
    // The CROSS-ENGINE host-call digest. Browser-reachable by construction: the whole point
    // is to line a browser run's frames up against a desktop run's and find the first one
    // that differs, and half of that comparison has no environment to read a knob from.
    "VITARS_NID_DIGEST",
    "VITARS_NO_BC",
    // The A/B arm that turns the NGS decode-and-mix OFF. Browser-reachable because that is
    // where the audio path had to be priced - it decodes and mixes up to ~100 voices a grain,
    // which is guest-CPU work on the machine that has the least of it.
    "VITARS_NO_NGS_MIX",
    // Canvas size in device pixels for a page that sends none (debug/runner); see present_scale.rs.
    "VITARS_OUTPUT_SIZE",
    // The repacked-geometry cache's bound in MEGABYTES, and `0` is the arm back to the entry
    // `0`: the live loop charges the wall floor's clock gain as game time (the old pacing).
    "VITARS_PACE_FLOOR_FREE",
    // `0`: the live loop charges short frames a whole period with no refund (the old pacing).
    "VITARS_PACE_REFUND",
    // cap alone. Browser-reachable because the browser is where the bound is load-bearing: an
    // entry cap of 4,096 meshes let this heap grow 40-80 MB per rendered frame on one title,
    // 252 MB to 3,751 MB in a hundred frames, and wasm32's ceiling is 4,096 MB.
    "VITARS_PACKED_CACHE_MB",
    "VITARS_PAUSE_ON_BLUR",
    "VITARS_PERF",
    // Whether the per-window performance report is ALSO written to the browser console. The
    // panel and the sink always get it; this is the console copy, off by default because the
    // page is the product and eight multi-line blocks a window is a firehose. Overridable
    // because a HARNESS reads the console and nothing else - a browser measurement with this
    // unset reports a frame rate and no breakdown, which is the sixth instance of this
    // omission and cost a run to find.
    "VITARS_PERF_CONSOLE",
    // `0`: the driver pipeline cache stays in memory only instead of
    // persisting in the cache directory (driver_cache.rs).
    "VITARS_PIPELINE_CACHE",
    "VITARS_PIPELINE_DEFER",
    // How long declined presents may run before the present waits for its compiles.
    "VITARS_PIPELINE_DEFER_MAX_MS",
    // One status line per pipeline built, with its baked state - `gpu::log_pipe`.
    "VITARS_PIPE_LOG",
    // `0`: unresolved variable imports stay unbound instead of bound to a poison address
    // that traps on first access (`vitars-core` link.rs).
    "VITARS_POISON_UNRESOLVED_VARS",
    // `0`: the renderer's buffer pool charges a buffer its own size against its cap (so tiny
    // buffers never reach it) and the stencil row copy creates its parameter block fresh every
    // time instead of taking one from the pool. See `BufferPool::charge`.
    "VITARS_POOL_SMALL_BUFFERS",
    // Sample the PRESENTED surface every N presents and describe it in the diagnostics panel.
    // Reachable from the browser because it exists for a defect only the browser has: a blank
    // screen over a healthy set of render counters, where the fault is either a blank picture
    // or a picture the compositor never showed and no counter upstream of the surface can say
    // which. The device has no screenshot tool and no console, so the answer has to arrive as
    // text in the panel. Read when the surface is configured; set it before the run.
    // Break `prepare`'s milliseconds down INSIDE one draw (hash / repack / arena copy /
    // uniforms / samplers / depth) and count the bytes each phase moved. Reachable from the
    // browser because that is where a per-draw cost is amplified, and gated because it is the
    // one instrument here that reads a CLOCK on a path making no WebGPU call - six reads a
    // draw across several hundred draws a frame would move the number they report.
    "VITARS_PREPARE_SPLIT",
    // Present filter from Settings: `sharp-bilinear` (the default),
    // `bilinear` or `nearest`, for the final scale to the screen.
    // Read through `present_filter` below.
    "VITARS_PRESENT_FILTER",
    // Per-present note for the first N frames: flipped buffers vs scene targets (lib.rs).
    "VITARS_PRESENT_LOG",
    // `0`: present synchronously on the render thread instead of
    // pipelining one frame behind the guest (vitars-android lib.rs).
    "VITARS_PRESENT_PIPELINE",
    "VITARS_PRESENT_PROBE",
    // With VITARS_PRESENT_PROBE: each sampled surface, half size, as a base64 console line (lib.rs).
    "VITARS_PRESENT_SHOT",
    // Whether PVRTC decodes a whole face at a time or one texel at a time. Reachable from
    // the browser because that is where PVRTC decode volume costs the most, so that is where
    // the exactness falsifier has to be runnable.
    "VITARS_PVRTC_DECODE",
    "VITARS_RAW_WORD_VIEW",
    // Keep geometry that has not changed since the renderer first saw it RESIDENT on the GPU
    // instead of copying it into a per-frame arena and uploading it again. `0` sends every draw
    // back through the arenas, which is the A/B arm. Reachable from the browser because that is
    // where a per-frame upload costs the most.
    // A/B arm for making the region clip SCENE state: `0` restores the old behaviour, in which
    // a rectangle set for one render target stays in the GXM context and scissors the next
    // scene. Browser-reachable because the picture defect it fixes was reported from a phone.
    "VITARS_REGION_CLIP_SCENE",
    // `1`: the frame replay holds its targets in Bgra8Unorm, as a desktop canvas makes the live
    // page do (frame_replay.rs).
    "VITARS_REPLAY_BGRA",
    // `1`: the frame replay renders early-completed scenes too (frame_replay.rs).
    "VITARS_REPLAY_EARLY",
    // frame-replay (web): read back this offscreen target (hex guest address) instead of the display.
    "VITARS_REPLAY_TARGET",
    // `0`: a resident heap below its budget always DOUBLES when full instead of compacting a
    // mostly-dead heap at its current size.
    "VITARS_RESIDENT_COMPACT_EARLY",
    "VITARS_RESIDENT_GEOM",
    // The byte budget for each of the two resident geometry heaps, in MB (default 128). A heap
    // that fills at its budget COMPACTS (or, if its live set is most of it, RESETS and says so);
    // a reset every few frames means the working set does not fit and this is the number to change.
    "VITARS_RESIDENT_GEOM_MB",
    // Frames a resident geometry slice may go unbound before it (and the guest stream it pins on
    // the Rust heap) is forgotten (default 600); `0` = never, the old unbounded behaviour.
    "VITARS_RESIDENT_IDLE_FRAMES",
    // `<draws>` the resolver reads per hold of the snapshot lock (default 64); `0` = the whole job.
    "VITARS_RESOLVE_CHUNK",
    "VITARS_RTT_BG_CACHE",
    // The render-target CLEAR probe. Browser-reachable like the rest of the RTT diagnostics.
    "VITARS_RTT_CLEAR_PROBE",
    // `0`: the arm back to decoding every sampler over a gamma-correct target, whatever its
    // texture's own gamma mode - see `gpu::rtt_gamma_by_texture`.
    "VITARS_RTT_GAMMA_BY_TEXTURE",
    // Stamp the early-completion grid lines with the frame, at the first completion at or after each listed frame.
    "VITARS_RTT_GRID_FRAMES",
    // DIAGNOSTIC, not a shipped behaviour: cap how many runnable threads may hold the baton,
    // by priority, as the console's core count would. Unset (the default) keeps the current
    // discipline, where the spin cooldown eventually admits every runnable thread whatever its
    // priority - which is why a below-third-priority thread can run in a quantum the hardware
    // would not have given it. Set to 3 to ask whether a bug depends on that.
    //
    // It is a knob rather than a default because a strict core cap can LIVELOCK on priority
    // inversion (a high-priority thread spinning on a lock a capped-out low-priority thread
    // holds), and the cooldown it replaces is the anti-starvation mechanism. Answering the
    // question is worth a run that may hang; shipping it is not, until it has an escape hatch.
    // The negative control for narrowing a draw's texture decode to the units its fragment
    // program DECLARES. Browser-reachable because the cost it removes - a decode per bound slot
    // per draw - is only large where the engine runs at wasm speed.
    // Per-frame trace of a written-back render target's probe texel and mean - `1` for every
    // target, or a `+`-separated hex address list. See `vitars_core::rtt_writeback`.
    // Name every written-back target containing one of these rrggbb colours (rtt_writeback.rs).
    "VITARS_RTT_PROBE_FIND",
    "VITARS_RTT_PROBE_LOG",
    // Hold each browser RTT writeback copy this long after capture - see `RttWriteback`.
    "VITARS_RTT_SELF_WINDOW",
    "VITARS_RTT_SELF_WINDOW_SCENE_START",
    "VITARS_RTT_STALE_EXTENT",
    "VITARS_RTT_SUBRECT",
    "VITARS_RTT_SUBRECT_HELD",
    "VITARS_RTT_SUBRECT_HELD_INTERIOR",
    "VITARS_RTT_WRITEBACK_DELAY_MS",
    "VITARS_RTT_WRITEBACK_FLOAT",
    // Decline a present while the oldest RTT writeback copy is older than this - see `LivePlayback::wb_max_age_ms`.
    "VITARS_RTT_WRITEBACK_MAX_AGE_MS",
    // Wait up to this long for render-target copies before the next guest frame (browser).
    "VITARS_RTT_WRITEBACK_SYNC_MS",
    "VITARS_SAMPLER_NARROW",
    "VITARS_SCHED_CORES",
    // Round-robin the scheduler's pick instead of the priority discipline, and TRACE what it
    // picked. Both browser-reachable because the scheduler behaves differently there (JSPI
    // suspends, no fuel) and a scheduling question asked on the desktop answers about the
    // desktop.
    "VITARS_SCHED_RR",
    "VITARS_SCHED_TRACE",
    // Guest frames to photograph (comma list): full-size presentshot lines; the runner's params.shots.
    "VITARS_SHOT_FRAMES",
    // Fold the determinism signature (printed at the end of a browser run). The fold hashes
    // every retired scene's vertices, indices and uniforms - about 3 MB a frame on a race,
    // MEASURED at 7.7% of the guest window - so it is off unless asked for.
    "VITARS_SIGNATURE",
    // How often the RUNNING signature is printed (`sigtrace f<frame> <hash>`), so a
    // browser-only divergence can be bisected against the desktop's identical line instead of
    // by re-running the pair per halving.
    "VITARS_SIGNATURE_EVERY",
    // Microseconds of artificial cost added to every guest frame, so a machine with headroom
    // can exercise the live loop's behind-the-clock pacing. Browser-reachable because the loop
    // it tests only exists there, and because the device this models has no console.
    "VITARS_SLOW_FRAME_US",
    // `=1`: run the guest's threads IN PARALLEL on several browser workers (the Vita's three
    // cores) instead of one at a time on the run worker. OFF by default, and off is the
    // DETERMINISTIC engine every scripted A/B, capsule and bisection assumes: a parallel run's
    // interleaving depends on host timing and does not replay. See the retired browser build's SMP notes.
    "VITARS_SMP",
    // `1` moves the flip's geometry resolve from the guest render thread to the run worker.
    "VITARS_SMP_ASYNC_RESOLVE",
    // `VITARS_SMP`: presents frame N while the guest workers build N+1 (the gate runs one
    // frame ahead). ON by default under SMP; `=0` stops every worker for each present instead.
    // `VITARS_SMP`: comma-separated NID-name prefixes to FORWARD to the run worker in addition
    // to `vita::smp_owner_only`'s own list - bisects a defect that appears when a family runs
    // on the guest workers.
    "VITARS_SMP_DEFER_TEXTURES",
    // `VITARS_SMP`: `1` pauses every guest for a small-target completion's whole render (default: only its write).
    "VITARS_SMP_EARLY_PAUSE_ALL",
    // `1`: a fiber's backing thread is placed on its runner's worker (default: like any new thread).
    "VITARS_SMP_FIBER_NEAR",
    "VITARS_SMP_FORWARD",
    // Spin x times each guest slice on the SMP workers: a phone-slow guest on the desktop.
    "VITARS_SMP_GUEST_SLOW",
    // `0`: a slow present holds the whole guest at the frame gate (default: it runs on in real
    // time and the next present takes the newest frame - `smp::late_present`).
    "VITARS_SMP_LATE_PRESENT",
    // `<guest instructions>`: the emulated cores' lockstep window (smp::lockstep).
    "VITARS_SMP_LOCKSTEP",
    "VITARS_SMP_OVERLAP",
    // `VITARS_SMP`: thread placement. `apart` (default) = fewest live threads first, never
    // beside the main thread when the mask allows another worker; `spread` = fewest live
    // threads first; `load` = least recent work first (the old default).
    "VITARS_SMP_PLACE",
    // `0`: a real-time (wall-parked, e.g. audio output) thread stops at a shut frame gate too.
    "VITARS_SMP_RT_THROUGH_GATE",
    // Rig: leave GXM capture time out of the VITARS_SMP_GUEST_SLOW spin (see perf.rs).
    "VITARS_SMP_SLOW_EXCLUDE_GXM",
    // `VITARS_SMP`: ceiling in microseconds on the ADAPTIVE poll a guest worker makes before
    // sleeping, when at least half its recent mid-frame waits ended within it (default 400; 0 off).
    "VITARS_SMP_SPIN_CAP_US",
    // `VITARS_SMP`: microseconds a guest worker polls its doorbell before sleeping on it
    // (default 0) - trades CPU for the wake-up latency of a cross-worker handoff.
    "VITARS_SMP_SPIN_US",
    // `0`: a thread released by a timed wait expiring (or a sleep ending) competes for its
    // worker at once, instead of yielding to threads already runnable (the old rule). See the
    // note in `smp.rs` `drain`.
    "VITARS_SMP_TIMEOUT_YIELDS",
    // `VITARS_SMP`: `<from frame>:<frames>` records every resume span, wake, idle clock jump
    // and flip for that window and prints it as `smptrace` console lines - the frame timeline.
    "VITARS_SMP_TRACE",
    // `0`: a thread pinned to a core that already carries a better-priority thread keeps the
    // pin instead of being placed as if unpinned (smp.rs `place`).
    "VITARS_SMP_UNPIN_STARVED",
    // How many guest workers `VITARS_SMP` runs (default 3, one per Vita core).
    "VITARS_SMP_WORKERS",
    // Byte budget for retained texture snapshots. Reachable from the browser because
    // exceeding it there costs a full re-decode of the working set in one frame.
    "VITARS_SNAPSHOT_BUDGET_MB",
    // `0`: surplus free staging-belt chunks are never destroyed (the old unbounded free list).
    "VITARS_STAGING_TRIM",
    // `0`: no stamp prover worker on Android; deferred texture sets are
    // proven on the guest thread at settle, as before the worker. On by
    // default - see `spawn_stamp_prover` in the Android host.
    "VITARS_STAMP_PROVER",
    // `1`: re-read every snapshot the dirty stamps call clean and warn when its bytes changed.
    "VITARS_STAMP_VERIFY",
    // `0`: the transpiler keeps every function on the `br_table` dispatch loop instead of
    // emitting structured control flow (`emit::structured`).
    "VITARS_STRUCTURED_CF",
    // `0`: sub-rectangle copy textures are dropped each frame instead of pooled.
    "VITARS_SUBRECT_POOL",
    // `1`: every thirtieth Vulkan chain reads every pass back for the
    // per-scene surface-statistics diagnostic. Off by default: the
    // readback tax belongs to a diagnostic run, not ordinary play.
    "VITARS_SURFACE_STATS",
    // `0`: a sync point (sceGxmFinish) reads its deferred geometry inline under the host lock.
    "VITARS_SYNC_RESOLVE_ASYNC",
    // Path of the font that STANDS IN for the console's system font, which is not shipped.
    // `VITARS_SMP`: `0` serves a sync point's resolve-only park on the run worker, not the guest's own.
    "VITARS_SYNC_RESOLVE_ON_WORKER",
    "VITARS_SYSTEM_FONT",
    // The texture-expansion scratch sized to the texture at hand when the kept largest-seen
    // buffers do not fit (texenc.rs `shrink_scratch_to_fit`); `0` = refuse to the CPU, as before.
    "VITARS_TEXENC_SHRINK_SCRATCH",
    // How often a retained texture snapshot is re-checked against guest memory: `scene`
    // (the default, exact) or `frame` (faster, one scene of staleness the first time a
    // texture changes). Reachable from the browser because that is where the check costs
    // the most.
    // Texture anisotropy cap from Settings: `1` is the device behaviour,
    // `2`/`4`/`8`/`16` sharpen grazing-angle textures where every filter is
    // linear. Read through `texture_anisotropy` below.
    "VITARS_TEXTURE_ANISOTROPY",
    "VITARS_TEXTURE_CHECK",
    "VITARS_TEX_CACHE_MB",
    // Turns the compressed-texture upload OFF, for an A/B against the plain decode. That is the
    // whole surface: the feature is ON, its measurement PRINTS, and there is nothing here to
    // turn on. It began as four knobs - a passthrough switch, a transcode switch defaulting to
    // OFF, a mip probe and a working-set report - and every one of them was a decision or a
    // measurement that belonged in the default path rather than behind a flag the user would
    // never set. Browser-reachable because the A/B is only interesting on the device whose GPU
    // allocation fails at 274 MB and draws WHITE.
    "VITARS_TEX_COMPRESS",
    // The A/B arm for the texture memos surviving a scene: `1` restores the per-scene clear.
    // Browser-reachable because the desktop CANNOT see this win (0.28 ms/frame under a 5% noise
    // floor) - the browser pays it as sceGxmDraw* handler time at wasm speed, which is the
    // entire point of the change.
    // How much of a re-read texture the guest had actually written, and the falsifier for
    // the page-granular re-read that census motivated.
    "VITARS_TEX_DIRTY_CENSUS",
    // Milliseconds of one frame the INLINE block encode may spend. Default 2.0; `0` removes
    // the budget. A texture refused by it takes the ordinary RGBA8 path and is encoded on a
    // later frame. See `software_rasterizer::inline_encode_budget_ms`.
    "VITARS_TEX_ENCODE_BUDGET_MS",
    // The deferred ETC2 encode (gpu.rs `tex_encode_defer`) and its per-frame budget. Browser-
    // reachable because only a phone's GPU makes the inline encode a freeze.
    "VITARS_TEX_ENCODE_DEFER",
    "VITARS_TEX_ENCODE_DEFER_UNITS",
    // `0` restores the one-shot encode: an encode that starts runs to completion however long
    // it takes, and a texture too large for a frame is refused outright. The A/B arm for the
    // RESUMABLE encode - see `software_rasterizer::PartialEncode`.
    "VITARS_TEX_ENCODE_RESUME",
    "VITARS_TEX_MEMO_PER_SCENE",
    // Names the guest code that WROTE a uniform, by parameter name, with its `lr`. Needed in
    // the browser because `screenTintColour` - the white-out - is written there and never on
    // the desktop.
    "VITARS_TEX_PAGE_READ",
    // `0`: a texture unused THIS frame is a retention-eviction candidate again, however recently
    // it was used - see `gpu::tex_recent_frames`.
    "VITARS_TEX_RECENT_FRAMES",
    // How many MB of GPU texture the recompiler's VIEW cache may retain across frames, as
    // distinct from the budget above - which also gates the BC -> ETC2 re-encode, so it cannot
    // be lowered to bound memory without silently trading picture. See
    // `gpu::tex_retain_budget_bytes`. Browser-reachable because the device measured at 343 MB
    // retained against a 14 MB working set is a phone.
    "VITARS_TEX_RETAIN_MB",
    // `<frame>`: each guest thread prints its return-address trail once from that frame on.
    "VITARS_THREAD_TRAILS_AT",
    // `<hex nid>`: ...only at calls of that function.
    "VITARS_THREAD_TRAILS_NID",
    // The per-basic-block execution tracer's address ranges. Browser-reachable because the
    // trace is emitted at TRANSPILE time and the browser transpiles in a throwaway worker
    // with no environment: without this the one instrument that says "which path did this
    // function actually take" could not be pointed at the engine whose behaviour DIVERGES
    // from the desktop's, which is the only reason anyone asks.
    "VITARS_TRACE_BLOCKS",
    // Rig: hold a landed GPU timestamp readback until it has been in flight this many ms (a
    // phone's late map callbacks, on a desktop) - see the GPU budget in the web runner.
    "VITARS_TS_DELAY_MS",
    "VITARS_UNIFORM_WATCH",
    // The A/B arm for the vblank SPIN GUARD (`=0` restores the bare mirror read). Here
    // because the browser is where the spin costs the most - 26% of all translated guest
    // code on a retail racer's race - and because a default that cannot be turned off on
    // the machine that pays for it cannot be measured at all.
    "VITARS_VBLANK_PARK",
    // The guest-address name section. Browser-reachable so a V8 CPU profile taken in the
    // browser can NAME the guest functions it samples instead of reporting `wasm-function[N]`.
    // The arm for vertex interning: giving a rebuilt-but-identical vertex stream the identity
    // of the buffer already held. Browser-reachable because what it buys is identity-keyed
    // caches hitting instead of a whole-stream hash and memcmp per draw, which only costs where
    // the engine runs at wasm speed.
    "VITARS_VERTEX_INTERN",
    // Whether a content-index HIT on the single-stream snapshot path counts as a USE. `=0` is
    // the old behaviour, in which it did not and the index evicted what it was answering from.
    "VITARS_VERTEX_INTERN_USE",
    // `1`: a desktop guest movie decodes on the HARDWARE decoder (default software - video.rs
    // `movie_hardware`; the browser keeps WebCodecs' own choice).
    "VITARS_VIDEO_HARDWARE",
    // A/B arm for resetting the viewport to the whole target at `sceGxmBeginScene` (`0` keeps
    // the last scene's). Browser-reachable for the same reason as `VITARS_REGION_CLIP_SCENE`.
    "VITARS_VIEWPORT_SCENE",
    // Presentation vsync from Settings: on matches the screen refresh
    // (FIFO), `0` prefers mailbox/immediate where the surface offers
    // them. Read through `flag_or` at swapchain creation.
    "VITARS_VSYNC",
    // The direct Vulkan presentation takes the Android window from wgpu
    // by default (gfx.rs `Gfx::from_window`; the Settings record carries
    // the same default), falling back to wgpu on the same window if it
    // cannot open or a present fails. `=0` is the opt-out arm. An
    // eligible guest GXM frame draws on Vulkan pipelines there; every
    // other frame software-renders whole before presenting through Vulkan.
    "VITARS_VULKAN_PRESENT",
    // The format-keyed pipeline warm fallback (gpu.rs `warm_by_format`); `=0` is the arm back.
    "VITARS_WARM_BY_FORMAT",
    // `0`: a target with no recorded pass shape is left to synchronous pipeline builds in the
    // encode instead of being guessed and warmed async (gpu/gxm/warm.rs).
    "VITARS_WARM_NEW_TARGETS",
    "VITARS_WATCH_READ",
    "VITARS_WATCH_READ_SKIP",
    // The emit-time diagnostic family: the store and read watchpoints and the frame gate that
    // arms them. Browser-reachable for the reason the two above are - they are woven into the
    // guest's code at TRANSPILE time - and because "who wrote this word, and when" is the
    // question a browser-only divergence from a working desktop always comes down to.
    "VITARS_WATCH_STORE",
    "VITARS_WATCH_STORE_ARM",
    "VITARS_WATCH_STORE_LOG",
    "VITARS_WATCH_STORE_NZ",
    "VITARS_WATCH_STORE_SKIP",
    // The uniform-rewrite watch (SA buffers rewritten after their draw was recorded) - the
    // instrument that cleared "stale data" for a phone-only skinning defect; it reads through
    // `var`, so it must be listed or setting it in the browser panics the run on boot.
    "VITARS_WATCH_UNIFORM_REWRITES",
    // Turn a profile address into module+offset and a NID. A browser PROFILE is the thing that
    // produces those addresses, so this has to be settable there.
    "VITARS_WHICH_EXPORT",
    // Measure the window re-read census's slot-blank count exactly under the default rule.
    "VITARS_WINDOW_CENSUS",
    // The arm back to suspending on EVERY `sceKernelDelayThread(0)`, including the ones with
    // no other runnable thread to yield to. Browser-reachable because the browser is where
    // this is priced: a suspend there is a JSPI round trip, and a football title takes 2,377
    // of them a frame from one guest spin.
    // WHICH windows the guest's own GPU wait re-reads - see `vitars_core`'s
    // `window_wants_reread`. `blank` (the DEFAULT) is the standing whole-window rule, `slot`
    // also takes a window with an unwritten 16-byte row, `all` is the negative control.
    // `slot` is REFUTED as a fix - see the census in `window_reread_rule`.
    "VITARS_WINDOW_REREAD",
    // `1`: a draw's window capture waits for a busy snapshot lock instead of reading uncached.
    "VITARS_WINDOW_WAIT",
    // `0`: render-target write-backs go into guest memory after the present (old rule), not
    // at the next flip - see `writeback_at_flip` in vitars-web.
    "VITARS_WRITEBACK_AT_FLIP",
    "VITARS_YIELD_ELIDE",
    // `<hex depth addr>[@<frame>]`: trace the depth hand-off (zls load/store) of passes into it.
    "VITARS_ZLS_PROBE",
];

/// The override map, consulted by every reader in this module BEFORE the environment.
fn overrides() -> &'static Mutex<HashMap<String, String>> {
    static CELL: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    CELL.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Read a knob: the process-wide override if one is set, else the environment.
/// Whether the guest's own vertex attribute layout is handed to the GXP link (so an attribute
/// can be integer-fetched or have its surplus lanes baked). OFF under any of the three arms that
/// convert vertex data on the CPU instead: `VITARS_GXP_GUEST_ATTRS=0`,
/// `VITARS_GXP_VERTEX_PASSTHROUGH=0`, and `VITARS_GXP_ATTR_FILL`. One definition, read by the
/// renderer's draw path AND the runtime's patcher-time prelink, so the two build the same
/// link options.
pub fn gxp_guest_attrs_in_link() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        var("VITARS_GXP_GUEST_ATTRS").ok().as_deref() != Some("0")
            && var("VITARS_GXP_VERTEX_PASSTHROUGH").map(|v| v.trim() != "0").unwrap_or(true)
            && var("VITARS_GXP_ATTR_FILL").is_err()
    })
}

pub fn var(name: &str) -> Result<String, std::env::VarError> {
    if let Some(v) = overrides().lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Ok(v.clone());
    }
    std::env::var(name)
}

/// Whether a knob is SET at all, regardless of value - the `std::env::var_os(..).is_some()`
/// shape most flags here use.
pub fn var_os(name: &str) -> Option<String> {
    if let Some(v) = overrides().lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Some(v.clone());
    }
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
}

/// The `tracing` filter directive every vitars binary installs: `VITARS_LOG` if it is set
/// and non-empty, else `RUST_LOG`, else nothing.
///
/// `VITARS_LOG` is the primary name because it is the only one that works everywhere:
/// Android has no environment to read and takes its knobs through the override table
/// above, which is keyed by `VITARS_*` names. Every note and repro command in this project
/// is written against it, so a desktop binary answering only to `RUST_LOG` turns a documented
/// invocation into silence - which is indistinguishable from a diagnostic that never fires,
/// and that is exactly how it was found. `RUST_LOG` still works, for the ordinary Rust habit.
/// The target `report_status!` emits on. Forced ON below whenever a filter was NAMED.
///
/// Status rides at `info` so it never claims to be a warning, but a channel the DEFAULT filter
/// switches off is a channel that does not exist - and that is precisely the trade that put this
/// material at `warn` in the first place. The web logger forces the same directive; this is the
/// native half, and without it every `VITARS_LOG=warn` desktop run (which is all of them,
/// including every headless oracle) silently loses the frame-shape trace, the precompile counts
/// and the pair-hash lines.
pub const STATUS_TARGET_DIRECTIVE: &str = "vitars::status=info";

pub fn log_filter() -> String {
    // A RUN NOBODY CONFIGURED PRINTS NOTHING UNLESS SOMETHING IS WRONG.
    //
    // The status channel used to be appended to EVERY filter, the default included, so a
    // clean run of a working title wrote a dozen `INFO vitars::status` lines (the image
    // span, the mounted archive, the adapter's texture families, every NGS rack) before its
    // first frame. Those answer questions a developer asks; the product's answer to "how is
    // it going" is silence. So with no filter NAMED the directive is `warn` alone, and
    // status is forced on only when one was - `VITARS_LOG=warn` is a debugging session,
    // and every recorded repro command keeps exactly the output it had.
    //
    // Appended LAST so it wins: a user narrowing `VITARS_LOG` must not lose the status
    // channel by accident, and a user who deliberately names `vitars::status` still can
    // (their directive is more specific than the level default they are overriding).
    match log_filter_base() {
        Some(base) if base.contains("vitars::status") => base,
        Some(base) => format!("{base},{STATUS_TARGET_DIRECTIVE}"),
        None => "warn".to_string(),
    }
}

/// The filter the user NAMED, or `None` when neither knob is set.
fn log_filter_base() -> Option<String> {
    match var("VITARS_LOG") {
        Ok(v) if !v.is_empty() => Some(v),
        _ => match std::env::var("RUST_LOG") {
            Ok(v) if !v.is_empty() => Some(v),
            // WARN by default, not silence. Everything this engine approximates is required
            // to report itself - a shader pair that falls back to fixed-function, a dropped
            // draw, an unplaced scene - and those reports are `warn`. With an empty filter
            // they were all discarded, so the DEFAULT invocation was the one that could not
            // see them: a run that quietly drew a whole title through the fallback looked
            // exactly like a run that recompiled it. A knob nobody sets is not a report.
            _ => None,
        },
    }
}

/// A boolean knob: set means on, EXCEPT for the values that plainly mean off.
///
/// # `NAME=0` used to mean ON, and that cost a whole measurement
/// This was a pure presence flag - set to anything, including `0` and the empty string,
/// meant on - on the reasoning that that is what a shell does. It is also what nobody
/// expects, and the failure is silent in the worst way: an A/B needs an OFF arm, and
/// `VITARS_PROMOTE_REGS=0` typed into the page's knobs box produced a promoted build in
/// BOTH arms. The run compared a build against itself and reported no difference - a clean,
/// plausible, meaningless zero (27 matched frame pairs, +0.12%, median ratio exactly
/// 1.0000). Nothing about it looked wrong.
///
/// The same trap was latent on `VITARS_GXP_LIVE`, the renderer's master switch, where
/// `=0` would have turned the recompiler ON.
///
/// So the off values are honoured: `0`, `false`, `no`, `off` (any case, surrounding space
/// ignored). Everything else set - including the empty string, which is how a shell writes
/// "present" - is on, so `NAME=` and `NAME=1` are unchanged. The transpiler's own
/// environment readers already worked this way; this makes the two agree.
pub fn flag(name: &str) -> bool {
    flag_or(name, false)
}

/// A boolean knob with a product default: unset reads as `default`, and a
/// set value keeps [`flag`]'s spelling, so `NAME=0` is the opt-out arm of a
/// default-on feature rather than a second copy of the default.
pub fn flag_or(name: &str, default: bool) -> bool {
    match var(name) {
        Err(_) => default,
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
    }
}

/// The internal resolution scale: 2 where Settings named it, else 1,
/// the device behaviour. Read per chain, so a changed setting needs
/// no renderer rebuild; the Settings screen still applies it at game
/// restart, as it does the other graphics rows.
pub fn internal_resolution() -> u32 {
    let parse = |v: &str| if v.trim() == "2" { 2 } else { 1 };
    if let Some(v) = overrides()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get("VITARS_INTERNAL_RESOLUTION")
    {
        return parse(v);
    }
    std::env::var("VITARS_INTERNAL_RESOLUTION")
        .map(|v| parse(&v))
        .unwrap_or(1)
}

/// The texture anisotropy cap: 1 unless Settings named 2, 4, 8 or 16.
pub fn texture_anisotropy() -> u32 {
    // Parsed under the lock without cloning: sampler planning asks
    // per bound texture.
    let parse = |v: &str| match v.trim() {
        "2" => 2,
        "4" => 4,
        "8" => 8,
        "16" => 16,
        _ => 1,
    };
    if let Some(v) = overrides()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get("VITARS_TEXTURE_ANISOTROPY")
    {
        return parse(v);
    }
    std::env::var("VITARS_TEXTURE_ANISOTROPY").map(|v| parse(&v)).unwrap_or(1)
}

/// How the finished picture is filtered in the final scale to the
/// screen. Sharp bilinear is the default and the behaviour every
/// present had before the setting existed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PresentFilter {
    /// Exact texel colour inside a source pixel, one output pixel
    /// of blend across each seam.
    #[default]
    SharpBilinear,
    /// Plain linear resample across the whole picture.
    Bilinear,
    /// The nearest source texel, hard edges.
    Nearest,
    /// FXAA edge smoothing over the source picture, then the
    /// scale to the screen.
    Fxaa,
    /// FSR upscaling: edge adaptive reconstruction of the
    /// source picture with contrast adaptive sharpening.
    Fsr,
}

impl PresentFilter {
    /// The Settings/knob spelling; anything else reads as the default.
    pub fn parse(value: &str) -> PresentFilter {
        let value = value.trim();
        if value.eq_ignore_ascii_case("bilinear") {
            PresentFilter::Bilinear
        } else if value.eq_ignore_ascii_case("nearest") {
            PresentFilter::Nearest
        } else if value.eq_ignore_ascii_case("fxaa") {
            PresentFilter::Fxaa
        } else if value.eq_ignore_ascii_case("fsr") {
            PresentFilter::Fsr
        } else {
            PresentFilter::SharpBilinear
        }
    }

    /// The mode the present shaders branch on, pushed or uniformed
    /// beside the source extent: 0 sharp, 1 bilinear, 2 nearest,
    /// 3 FXAA, 4 FSR.
    pub fn mode(self) -> f32 {
        match self {
            PresentFilter::SharpBilinear => 0.0,
            PresentFilter::Bilinear => 1.0,
            PresentFilter::Nearest => 2.0,
            PresentFilter::Fxaa => 3.0,
            PresentFilter::Fsr => 4.0,
        }
    }
}

/// The present filter Settings named, sharp bilinear unless it named
/// bilinear or nearest. Read per present, so both present paths
/// (direct Vulkan and wgpu) take the same answer; the Settings
/// screen still applies it at game restart, as it does the other
/// graphics rows, because a run's knobs are set at boot.
pub fn present_filter() -> PresentFilter {
    if let Some(v) = overrides()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get("VITARS_PRESENT_FILTER")
    {
        return PresentFilter::parse(v);
    }
    std::env::var("VITARS_PRESENT_FILTER")
        .map(|v| PresentFilter::parse(&v))
        .unwrap_or_default()
}

/// The anti-aliasing Settings named: the guest's own multisample
/// mode, none, or a forced MSAA count on eligible passes. Native
/// is the default and the device behaviour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MsaaMode {
    /// Honour each title's multisample mode, as the device does.
    #[default]
    Native,
    /// Force single-sample passes.
    Off,
    /// Force 2 samples per pixel where the pass shape allows it.
    Force2,
    /// Force 4 samples per pixel where the pass shape allows it.
    Force4,
}

impl MsaaMode {
    /// The Settings/knob spelling; anything else reads as native.
    pub fn parse(value: &str) -> MsaaMode {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "1" => MsaaMode::Off,
            "2" | "msaa2x" | "2x" => MsaaMode::Force2,
            "4" | "msaa4x" | "4x" => MsaaMode::Force4,
            _ => MsaaMode::Native,
        }
    }

    /// The sample count one target rasterises at under this mode,
    /// or `None` when the guest mode has no exact spelling (the
    /// caller refuses or falls back by name, as it did before the
    /// setting existed). `guest_mode` is the target's
    /// `SceGxmMultisampleMode` (0 none, 1 is 2x, 2 is 4x) and
    /// `msaa_downscale` whether its colour surface stores the
    /// resolve. A forced count only replaces the guest's where
    /// the stored picture stays the resolved image: a surface
    /// storing raw samples keeps the guest count, because its
    /// guest memory layout is that count's sample grid and a
    /// different count would write the wrong bytes at the wrong
    /// size. Every other refusal (gamma surfaces on the wgpu
    /// path, raw64, a device without the count) stays with the
    /// caller that already owned it.
    pub fn samples(self, guest_mode: u32, msaa_downscale: bool) -> Option<u32> {
        let guest = match guest_mode {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => return None,
        };
        Some(match self {
            MsaaMode::Native => guest,
            MsaaMode::Off => 1,
            MsaaMode::Force2 | MsaaMode::Force4
                if guest > 1 && !msaa_downscale =>
            {
                guest
            }
            MsaaMode::Force2 => 2,
            MsaaMode::Force4 => 4,
        })
    }
}

/// The anti-aliasing mode Settings named, native unless it named
/// off or a forced count. The older no-multisample A/B knob still
/// wins when set, so a diagnostic run can price MSAA off without
/// editing the Settings row. Read per pass, so a title restarted
/// in the same process sees its new value.
pub fn msaa_mode() -> MsaaMode {
    if flag("VITARS_GXM_NO_MULTISAMPLE") {
        return MsaaMode::Off;
    }
    if let Some(v) = overrides()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get("VITARS_MSAA")
    {
        return MsaaMode::parse(v);
    }
    std::env::var("VITARS_MSAA")
        .map(|v| MsaaMode::parse(&v))
        .unwrap_or_default()
}

/// Set a knob for this process, for a platform where the environment cannot be.
///
/// Panics on a name not in [`OVERRIDABLE`] - see the module docs for why a silently
/// ignored override is worse than a missing one.
pub fn set_override(name: &str, value: &str) {
    assert!(
        OVERRIDABLE.contains(&name),
        "{name} is not overridable - its reader still calls std::env::var directly. \
         Route that reader through vitars_platform::knobs and add the name to \
         vitars_platform::knobs::OVERRIDABLE."
    );
    overrides()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.to_string(), value.to_string());
    // The shader emitter keeps its own arm table: `vitars-shader` has NO dependencies on
    // purpose (it is the game-data-free half of the renderer), so it cannot read this one.
    // Forwarding here is what makes those arms reachable from a front end with no
    // environment, and `set_arm` ignores every name it does not own.
    vitars_shader::link::set_arm(name, value);
}

/// WHICH SHADER EMISSION ARMS THIS RUN IS ON, for a diagnostic to name itself with.
///
/// Same bridge as [`set_override`] and for the same reason: the emitter's arm table lives in a
/// crate that depends on nothing, so the only way a diagnostic can report the arm it is
/// running is through here.
pub fn shader_arms_line() -> String {
    vitars_shader::link::arms_line()
}

/// HOW MUCH MEMORY THE MACHINE THIS IS RUNNING ON ACTUALLY HAS, AND WHAT THE CACHES DO
/// ABOUT IT.
///
/// # The problem this exists for, in the user's own words
/// "My whole phone feels sluggish", "my phone angry as a whole" - said across three separate
/// sessions about the target device, a phone, while every cache budget in this project was an
/// absolute constant fitted on a desktop:
/// ```text
///   texture snapshots (guest bytes)   192 MB
///   decode cache (RGBA8)              256 MB
///   vertex + index snapshots           64 MB each
///   GPU texture views                 477 MB   (the CONSOLE's own resident ceiling)
/// ```
/// Close to a gigabyte of caching before the guest's own memory, the wasm heap (measured at
/// 438 MB and never returned to the OS) or the render targets. MEASURED here on a 48,000-frame
/// session: a browser renderer process at **1.53 GB**. Nothing anywhere read a single property
/// of the device.
///
/// # Why it could not be fixed before, and can be now
/// Lowering these budgets used to make things WORSE, because every one of these caches dropped
/// EVERYTHING at its cap: a smaller budget bought more cliffs rather than less memory pressure.
/// They evict per entry now, oldest-first, so a smaller budget costs proportionally more
/// re-decode of the COLDEST entries instead of a full rebuild of the working set.
///
/// # The scale, and why a desktop cannot move
/// `navigator.deviceMemory` is capped at 8 by its own specification, so every desktop and most
/// tablets report exactly 8 and get a scale of 1.0 - the budgets they have today, unchanged, by
/// construction. A 4 GB phone gets 0.5 and a 2 GB one 0.25, which is the floor: below that the
/// caches stop being able to hold a frame's working set, and a cache that cannot hold one frame
/// re-decodes inside the frame, which is the failure the floors on the individual budgets exist
/// to prevent.
///
/// Unknown (nothing called the setter - the desktop and the headless oracle) is 1.0, so those
/// paths are exactly what they were.
static DEVICE_MEMORY_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Record what the host says this device has, in gigabytes. Called once by the frontend at
/// startup, BEFORE the first frame - the budgets read the scale on every call rather than
/// caching it, so a late call is merely late rather than ignored.
pub fn set_device_memory_gb(gb: f64) {
    // NaN included: `gb <= 0.0` would let a NaN through, and a NaN budget is worse than none.
    if gb.is_nan() || gb <= 0.0 {
        return;
    }
    let tenths = (gb * 10.0).round().clamp(1.0, 2550.0) as u32;
    DEVICE_MEMORY_TENTHS.store(tenths, std::sync::atomic::Ordering::Relaxed);
}

/// What every memory budget in this project is multiplied by. `1.0` when the device is a
/// desktop, is unknown, or reports the specification's 8 GB cap.
pub fn memory_scale() -> f64 {
    let tenths = DEVICE_MEMORY_TENTHS.load(std::sync::atomic::Ordering::Relaxed);
    if tenths == 0 {
        return 1.0;
    }
    ((tenths as f64 / 10.0) / 8.0).clamp(0.25, 1.0)
}

/// The device memory that was reported, for the diagnostics panel. `None` when nothing set it.
pub fn device_memory_gb() -> Option<f64> {
    let tenths = DEVICE_MEMORY_TENTHS.load(std::sync::atomic::Ordering::Relaxed);
    (tenths != 0).then(|| tenths as f64 / 10.0)
}

/// Apply [`memory_scale`] to a byte budget. Kept as one function so every budget scales the same
/// way and a reader can find them all from here.
pub fn scale_budget(bytes: usize) -> usize {
    let scale = memory_scale();
    if scale >= 1.0 {
        return bytes;
    }
    ((bytes as f64) * scale) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list is the contract `set_override` enforces, so a duplicate or an unsorted
    /// entry is a maintenance hazard rather than a style point: both make "is this name
    /// already here?" answerable only by reading every line.
    #[test]
    fn overridable_is_sorted_and_unique() {
        let mut sorted = OVERRIDABLE.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted, OVERRIDABLE);
    }

    /// THE OVERRIDE TABLE IS PROCESS-GLOBAL AND `cargo test` IS PARALLEL.
    ///
    /// Two tests below set the SAME knob and then read it back, and nothing stopped one of them
    /// running between the other's write and its assertion. It failed exactly that way in a
    /// workspace run - `left: Some("false"), right: Some("1")` - and passed on its own and under
    /// `--test-threads=1`, which is the shape of a flake that gets re-run rather than fixed.
    /// Every test that WRITES an override takes this first.
    fn override_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `NAME=0` must mean OFF.
    ///
    /// This is pinned because the opposite behaviour is invisible when it is wrong: a
    /// boolean knob that reads `0` as ON turns the OFF arm of an A/B into a second copy of
    /// the ON arm, and the run then reports "no difference" - which is exactly what a
    /// correct null result looks like. It cost a full measurement once already.
    #[test]
    fn a_boolean_knob_reads_zero_and_friends_as_off() {
        let _guard = override_lock();
        // `set_override` is the platform-independent way in, and every name it accepts must
        // be in OVERRIDABLE - so this uses one that is.
        const NAME: &str = "VITARS_GXP_LIVE";
        for off in ["0", "false", "no", "off", "OFF", " 0 ", "False"] {
            set_override(NAME, off);
            assert!(!flag(NAME), "{off:?} must read as OFF");
        }
        for on in ["1", "", "yes", "true", "2"] {
            set_override(NAME, on);
            assert!(flag(NAME), "{on:?} must read as ON");
        }
    }

    #[test]
    fn a_default_on_knob_reads_unset_as_on_and_zero_as_off() {
        let _guard = override_lock();
        // A name nothing sets, in this process or the environment: the
        // unset arm is the product default. The set arms below use a
        // real overridable knob, as `set_override` requires.
        const UNSET: &str = "VITARS_FLAG_OR_UNSET_ARM_TEST";
        assert!(flag_or(UNSET, true), "unset must read as the default");
        assert!(!flag(UNSET), "the plain flag keeps its unset-is-off rule");
        const NAME: &str = "VITARS_VULKAN_PRESENT";
        set_override(NAME, "0");
        assert!(!flag_or(NAME, true), "=0 must opt out of the default");
        set_override(NAME, "1");
        assert!(flag_or(NAME, true));
    }

    #[test]
    fn an_override_is_visible_to_every_reader_shape() {
        let _guard = override_lock();
        set_override("VITARS_GXP_LIVE", "1");
        assert_eq!(var("VITARS_GXP_LIVE").as_deref(), Ok("1"));
        assert_eq!(var_os("VITARS_GXP_LIVE").as_deref(), Some("1"));
        assert!(flag("VITARS_GXP_LIVE"));
    }

    /// The empty string is how a shell spells "set but valueless", and the house flag
    /// convention is presence, not truthiness - so it must read as ON.
    #[test]
    fn an_empty_override_still_reads_as_set() {
        let _guard = override_lock();
        set_override("VITARS_GXP_SOLID", "");
        assert!(flag("VITARS_GXP_SOLID"));
    }

    #[test]
    fn present_filter_and_anisotropy_read_the_settings_values() {
        let _guard = override_lock();
        for (value, want) in [
            ("sharp-bilinear", PresentFilter::SharpBilinear),
            ("bilinear", PresentFilter::Bilinear),
            ("nearest", PresentFilter::Nearest),
            ("fxaa", PresentFilter::Fxaa),
            ("fsr", PresentFilter::Fsr),
            // An unlisted value keeps the behaviour presents always had.
            ("cubic", PresentFilter::SharpBilinear),
            ("", PresentFilter::SharpBilinear),
        ] {
            set_override("VITARS_PRESENT_FILTER", value);
            assert_eq!(present_filter(), want, "{value:?}");
        }
        // The shader modes are distinct, sharp at the zero a cleared
        // push/uniform slot already carries.
        assert_eq!(PresentFilter::SharpBilinear.mode(), 0.0);
        assert_eq!(PresentFilter::Bilinear.mode(), 1.0);
        assert_eq!(PresentFilter::Nearest.mode(), 2.0);
        assert_eq!(PresentFilter::Fxaa.mode(), 3.0);
        assert_eq!(PresentFilter::Fsr.mode(), 4.0);
        set_override("VITARS_PRESENT_FILTER", "sharp-bilinear");
        for (value, want) in [("1", 1), ("2", 2), ("4", 4), ("8", 8), ("16", 16), ("3", 1)] {
            set_override("VITARS_TEXTURE_ANISOTROPY", value);
            assert_eq!(texture_anisotropy(), want, "{value:?}");
        }
        set_override("VITARS_TEXTURE_ANISOTROPY", "1");
    }

    #[test]
    fn msaa_mode_reads_the_settings_values_and_decides_counts() {
        let _guard = override_lock();
        set_override("VITARS_GXM_NO_MULTISAMPLE", "0");
        for (value, want) in [
            ("native", MsaaMode::Native),
            ("off", MsaaMode::Off),
            ("2", MsaaMode::Force2),
            ("4", MsaaMode::Force4),
            ("msaa2x", MsaaMode::Force2),
            ("msaa4x", MsaaMode::Force4),
            ("8", MsaaMode::Native),
            ("", MsaaMode::Native),
        ] {
            set_override("VITARS_MSAA", value);
            assert_eq!(msaa_mode(), want, "{value:?}");
        }
        // The diagnostic A/B knob still forces one sample.
        set_override("VITARS_MSAA", "4");
        set_override("VITARS_GXM_NO_MULTISAMPLE", "1");
        assert_eq!(msaa_mode(), MsaaMode::Off);
        set_override("VITARS_GXM_NO_MULTISAMPLE", "0");
        set_override("VITARS_MSAA", "native");
        // Native is the guest count exactly, off is one sample,
        // and a forced count replaces the guest's only where the
        // surface stores the resolve. A raw-sample surface keeps
        // the guest count, and an unknown guest mode stays
        // unspellable under every setting.
        assert_eq!(MsaaMode::Native.samples(0, false), Some(1));
        assert_eq!(MsaaMode::Native.samples(1, true), Some(2));
        assert_eq!(MsaaMode::Native.samples(2, false), Some(4));
        assert_eq!(MsaaMode::Off.samples(2, true), Some(1));
        assert_eq!(MsaaMode::Force2.samples(0, false), Some(2));
        assert_eq!(MsaaMode::Force4.samples(0, false), Some(4));
        assert_eq!(MsaaMode::Force4.samples(1, true), Some(4));
        assert_eq!(MsaaMode::Force2.samples(2, true), Some(2));
        assert_eq!(MsaaMode::Force4.samples(1, false), Some(2));
        assert_eq!(MsaaMode::Force2.samples(2, false), Some(4));
        assert_eq!(MsaaMode::Force4.samples(3, true), None);
        assert_eq!(MsaaMode::Native.samples(3, true), None);
    }

    #[test]
    #[should_panic(expected = "not overridable")]
    fn setting_an_unrouted_knob_panics() {
        set_override("VITARS_NOT_ROUTED_ANYWHERE", "1");
    }
}
