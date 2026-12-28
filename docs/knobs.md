# VITARS_* environment knobs

GENERATED - do not edit by hand. Regenerate with:

```text
VITARS_BLESS_KNOBS=1 cargo test -p vitars-core --lib knobs
```

Every knob the workspace reads, with the file that reads it and the first
line of that code's own documentation. A knob read only when a run starts
(or when its shader or pipeline is built) must be set for the whole run,
not just the frame you care about.

499 knobs.

| knob | read in | what it does |
|---|---|---|
| `VITARS_A` | src/vitars-frontend/src/settings.rs | - |
| `VITARS_AAC_DIR` | src/vitars-aac/tests/oracle.rs | The `AudioSpecificConfig` an ADTS header describes: 5 bits of object type, 4 of sample-rate index, 4 of channel configuration, then zero padding. |
| `VITARS_ALLOW_UNPINNED_DYNARMIC` | src/vitars-dynarmic/build.rs | The experiment is pinned to one Dynarmic commit. |
| `VITARS_AMBIENT_PROBE` | src/vitars-frontend/src/settings.rs | The knobs every run starts from. |
| `VITARS_ANDROID_PLATFORM` | src/vitars-dynarmic/build.rs | NDK API level for the CMake toolchain, from `VITARS_ANDROID_PLATFORM` (`android-29` or bare `29`), defaulting to android-29 (minSdk). |
| `VITARS_ARENA_TRIM` | src/vitars-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITARS_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITARS_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITARS_ARENA_TRIM` (drop idle trailing pass arenas), `VITARS_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITARS_ARENA_UPLOAD_PROBE` | src/vitars-gpu/src/gpu_state.rs | `VITARS_ARENA_UPLOAD_PROBE=1` - time the SAME bytes through the other upload path, a handful of times, and say which is cheaper on THIS engine. |
| `VITARS_ARM_AT_FRAME` | src/vitars-core/src/kernel/sched.rs | The default ignores it; an engine that supports frame-armed diagnostics (`VITARS_ARM_AT_FRAME`) uses it to arm them at the requested frame, which is what lets a first-hit trap fire deep inside a run instead of during boot. |
| `VITARS_ARM_FUNC` | src/vitars-native/tests/homebrew_memcpy.rs | Scratch window well past the code: `[SRC, SRC+WIN)` and `[DST, DST+WIN)`. |
| `VITARS_ASYNC_PIPELINES` | src/vitars-gpu/src/gpu_state.rs | PIPELINES ARE STARTED ASYNC, AHEAD OF THE FRAME THAT DRAWS THEM - see `GxmRenderer::warm_pipelines`. |
| `VITARS_AT9_DIR` | src/vitars-atrac9/tests/oracle.rs | Decode a whole AT9 payload the way a superframe consumer does: for each superframe, decode every packed frame, advancing by each frame's byte count. |
| `VITARS_AUDIO_MUTE` | src/vitars-desktop/src/session.rs | - |
| `VITARS_AUDIO_RAW` | src/vitars-core/src/hle/media/sce_audio.rs | Append one grain of a port's PCM to that port's raw-s16le capture file, if `VITARS_AUDIO_RAW` names a base path. |
| `VITARS_AUDIO_SCHEDULE` | src/vitars-core/src/hle/media/sce_audio.rs | Whether `sceAudioOutOutput` paces by the port's play-out schedule (the default) - see [`out_output`]. |
| `VITARS_AUDIO_WALL` | src/vitars-core/src/hle/media/sce_audio.rs | The host wall clock in microseconds when `sceAudioOutOutput` should pace on it (see [`out_output`]), else `None`: no clock installed, `VITARS_AUDIO_WALL=0`, or the run is still below `VITARS_FAST_FORWARD` (a fast-forward is not real time by definition). |
| `VITARS_B` | src/vitars-frontend/src/settings.rs | - |
| `VITARS_BACKTRACE` | src/vitars-core/src/hle/dispatch.rs | Print the guest call chain the first time a chosen NID is called from each thread (env `VITARS_BACKTRACE=<func-nid-hex>[@LO-HI]`, the frame window optional). |
| `VITARS_BLESS_GXMCONF` | src/vitars-shader/tests/conformance.rs | The checked-in `gxmconf_shaders.h` is exactly what these programs assemble to. |
| `VITARS_BLOCK_HIST` | src/vitars-core/src/host/state_debug.rs | A thread absent from BOTH this list and the runnable set does not exist; a thread that is runnable and getting nowhere is spinning in guest code, which is a different instrument's question (`VITARS_BLOCK_HIST`). |
| `VITARS_BOOST_DIR` | src/vitars-dynarmic/build.rs | - |
| `VITARS_BUILD_FASTPATH` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | `VITARS_BUILD_FASTPATH=0`: the NEGATIVE CONTROL arm for what `build` stopped doing. |
| `VITARS_CALLSITES_WINDOW` | src/vitars-desktop/src/retail.rs | Same reason `VITARS_CALLSITES_WINDOW` exists for the call tally. |
| `VITARS_CALL_TABLE` | src/vitars-core/src/host/env.rs | Whether `VITARS_CALL_TABLE` asked for the call table. |
| `VITARS_CALL_TABLE_REGS` | src/vitars-core/src/hle/call_table.rs | r0..r12 at the FIRST occurrence, printed under `VITARS_CALL_TABLE_REGS=1` - the caller's object pointers, which is what turns "this thread took the other branch" into an address a store watchpoint can be put on. |
| `VITARS_CAPSULE_DUMP_PROGS` | src/vitars-native/examples/capsule-replay.rs | - |
| `VITARS_CAPSULE_DUMP_SA` | src/vitars-native/examples/capsule-replay.rs | `VITARS_CAPSULE_DUMP_SA=1`: print this draw's uniform banks - `frag_sa` with the GUEST ADDRESS it was read from, `vert_sa`, and every vertex memory window - as f32 registers. |
| `VITARS_CAPSULE_DUMP_VERTS` | src/vitars-native/examples/capsule-replay.rs | - |
| `VITARS_CAPSULE_EXTENT` | src/vitars-native/examples/capsule-replay.rs | - |
| `VITARS_CAPSULE_TEX_DIR` | src/vitars-native/examples/capsule-replay.rs | - |
| `VITARS_CHAIN_DRAWS` | src/vitars-gpu/src/gxm/pass.rs | - |
| `VITARS_CHAIN_LIMIT` | src/vitars-native/src/wgpu_render.rs | `VITARS_CHAIN_LIMIT=N` renders only the frame's first N scenes, which makes the Nth one the image. |
| `VITARS_CHAIN_SKIP` | src/vitars-native/src/wgpu_render.rs | - |
| `VITARS_CLOCK_EVERY` | src/vitars-desktop/src/session.rs | `VITARS_CLOCK_EVERY=<frames>`: every that many guest frames, one line of how far the GAME clock, the WALL and the SOUND moved over the window. |
| `VITARS_CLOCK_TRACE` | src/vitars-core/src/kernel/sched.rs | - |
| `VITARS_CLOCK_WALL_STEP_MS` | src/vitars-core/src/kernel/state_clock.rs | `VITARS_CLOCK_WALL_STEP_MS` sets the clamp (default 12). |
| `VITARS_CODE_CACHE_MB` | src/vitars-native/src/threaded.rs | The Dynarmic code cache a backend gets: `VITARS_CODE_CACHE_MB` clamped to the backend's own bounds, else its 32 MiB default. |
| `VITARS_CODE_RANGE` | src/vitars-core/src/hle/dispatch.rs | The guest code range scanned for the game-level caller in [`dispatch`] (env `VITARS_CODE_RANGE=lo-hi`, hex). |
| `VITARS_COMPACT_SPARSE` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_COMPACT_SPARSE=0` is the NEGATIVE CONTROL for the compaction: the `min..=max` window for every draw, which is what this path did before. |
| `VITARS_CONSOLE` | src/vitars-frontend/src/settings.rs | - |
| `VITARS_CPU_SHARE` | src/vitars-desktop/src/retail.rs | - |
| `VITARS_CPU_SHARE_FROM` | src/vitars-core/src/kernel/sched.rs | `VITARS_CPU_SHARE_FROM=<frame>` - see the reset in `SchedCore::on_suspended`. |
| `VITARS_CTRL_READ_NEW` | src/vitars-core/src/hle/input/ctrl.rs | A blocking read returns `count` samples (the default) unless `VITARS_CTRL_READ_NEW=1`. |
| `VITARS_DBG_CALLSITES` | src/vitars-core/src/hle/dispatch.rs | Diagnostic call-site profiler (`VITARS_DBG_CALLSITES`): counts host calls keyed by (function NID, guest return address). |
| `VITARS_DEBUG_CAPTURE` | src/vitars-frontend/src/settings.rs | - |
| `VITARS_DECODE_CACHE_MB` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | `VITARS_DECODE_CACHE_MB` overrides it; `=256` is the arm back to the old default. |
| `VITARS_DEFER_GEOMETRY` | src/vitars-core/src/host/resolve.rs | `VITARS_DEFER_GEOMETRY=0` restores the draw-time read. |
| `VITARS_DEFER_WINDOW_BYTES` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_DEFER_WINDOW_BYTES=1` - the arm BACK to skipping the draw-time snapshot of a guest-memory window and letting the end-of-scene resolve supply its bytes outright. |
| `VITARS_DELAY_CENSUS` | src/vitars-core/src/kernel/threadmgr.rs | Diagnostic (`VITARS_DELAY_CENSUS=1`): every `sceKernelDelayThread` tallied by (call site, requested microseconds), printed by [`dump_delay_census`] at the end of a run. |
| `VITARS_DEVICE_BUDGET` | src/vitars-desktop/src/retail.rs | `VITARS_DEVICE_BUDGET=0` reports without failing. |
| `VITARS_DIALOG_RUNNING_FRAMES` | src/vitars-core/src/hle/system/services/common_dialog.rs | How many display flips an opened dialog reports RUNNING for before FINISHED (`VITARS_DIALOG_RUNNING_FRAMES`, default 2; `0` is the old instant completion). |
| `VITARS_DISPLAY_SNAPSHOT` | src/vitars-gpu/src/gpu_state.rs | `VITARS_DISPLAY_SNAPSHOT=0`: the arm back to a display pass that samples its own buffer reading the guest's bytes there - see `GxmRenderer::snapshot_display`. |
| `VITARS_DRAW_ONLY` | src/vitars-core/src/gpu/software_rasterizer/scene.rs | - |
| `VITARS_DRAW_RANGE` | src/vitars-gpu/src/gpu_state.rs | `VITARS_DRAW_RANGE=<lo>-<hi>`: encode only draws `lo..=hi` of every pass. |
| `VITARS_DRAW_STATS` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | `VITARS_DRAW_STATS` (diagnostic), cached: asked per scene and per draw batch. |
| `VITARS_DRV_KEY` | src/vitars-package/src/pfscrypt.rs | `F00D(klicensee)` for the title, from `VITARS_DRV_KEY` (32 hex chars), or `None` if unset. |
| `VITARS_DUMP_ADDR` | src/vitars-native/tests/dump_segment.rs | - |
| `VITARS_DUMP_DIR` | src/vitars-package/src/pipeline.rs | Diagnostic: write the eboot's decrypted inner ELF to `VITARS_DUMP_DIR/eboot.elf`, so the `disasm` example can read a title's code (it cannot read an encrypted SELF). |
| `VITARS_DUMP_DRAW` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_DRAWS` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_DRAW_GXP` | src/vitars-core/src/host/state_resolve.rs | Whether `VITARS_DUMP_DRAW_GXP` names display frame `disp`: "all", a single frame "N", or an inclusive range "LO-HI". |
| `VITARS_DUMP_DRAW_GXP_CAP` | src/vitars-core/src/host/state_resolve.rs | `vhandle` and `streams` are the DRAW's bindings - the snapshot's, which a precomputed draw overlays - not a fresh read of the context. |
| `VITARS_DUMP_DRAW_GXP_FULL` | src/vitars-core/src/host/state_resolve.rs | - |
| `VITARS_DUMP_EXPORTS` | src/vitars-core/src/kernel/link.rs | - |
| `VITARS_DUMP_FILES` | src/vitars-package/src/pipeline.rs | Comma-separated relative paths come from `VITARS_DUMP_FILES`. |
| `VITARS_DUMP_FPROG` | src/vitars-core/src/host/reflect.rs | Diagnostic (`VITARS_DUMP_FPROG`): dump each fragment program's samplers. |
| `VITARS_DUMP_GXP_BIN` | src/vitars-core/src/hle/gxm/state_shaders.rs | `VITARS_DUMP_GXP_BIN=<dir>`: write the raw `SceGxmProgram` blobs (the whole container - header + parameter table + USSE bytecode) for the bound fragment and vertex programs, named `<type>_<header-addr>.gxp`, deduped by header address. |
| `VITARS_DUMP_IMAGE` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_IMPORTS` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_MAP` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_MEM` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_OUT` | src/vitars-native/tests/dump_segment.rs | - |
| `VITARS_DUMP_PATHS` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_REGION` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_REGION_RANGE` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_RENDERSCENE` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_SCENES` | src/vitars-desktop/src/retail.rs | Step the guest one display frame. |
| `VITARS_DUMP_SLOW_PAIRS` | src/vitars-shader/tests/corpus/profile.rs | Time each pair a run dumped as a SLOW in-frame translation (`VITARS_DUMP_SLOW_PAIRS`: `<key>_vert.gxp` + `<key>_frag.gxp`), one line per pair split by link phase, slowest first. |
| `VITARS_DUMP_STDOUT` | src/vitars-desktop/src/retail.rs | - |
| `VITARS_DUMP_STREAM_BYTES` | src/vitars-core/src/host/resolve.rs | `VITARS_DUMP_STREAM_BYTES[=<n>]`: with the per-draw dump on, print each vertex stream's raw guest bytes from the window the GATHER reads, and watch every such window for a rewrite. |
| `VITARS_DUMP_TEX` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_DUMP_TEX_DIR` | src/vitars-core/src/host/state_resolve.rs | - |
| `VITARS_DUMP_TEX_MAX_TEXELS` | src/vitars-core/src/host/state_resolve.rs | - |
| `VITARS_DUMP_TRIS` | src/vitars-core/src/gpu/software_rasterizer/scene.rs | - |
| `VITARS_DUMP_VPROG` | src/vitars-core/src/host/reflect.rs | Diagnostic (`VITARS_DUMP_VPROG`): dump each vertex program's parameter table. |
| `VITARS_DUMP_VUBUF` | src/vitars-core/src/host/state_resolve.rs | - |
| `VITARS_DYNARMIC` | src/vitars-native/src/threaded.rs | Warn when a knob asks for an engine this build does not carry, so a set knob never silently does nothing. |
| `VITARS_DYNARMIC_DIR` | src/vitars-dynarmic/build.rs | - |
| `VITARS_EAGER_FILES` | src/vitars-desktop/src/retail.rs | Load, decrypt, link, and stand up the title in `dir` for live execution over the shared `input` cell (or a playbook run, which owns the pad). |
| `VITARS_FAST_FORWARD` | src/vitars-core/src/hle/media/sce_audio.rs | The host wall clock in microseconds when `sceAudioOutOutput` should pace on it (see [`out_output`]), else `None`: no clock installed, `VITARS_AUDIO_WALL=0`, or the run is still below `VITARS_FAST_FORWARD` (a fast-forward is not real time by definition). |
| `VITARS_FAST_IMPORTS` | src/vitars-dynarmic/src/engine.rs | Whether trivial imports are answered in the engine, without the host lock (`VITARS_FAST_IMPORTS=0` is the arm back to dispatching every import through the host). |
| `VITARS_FIBER_RUNNER_PRIORITY` | src/vitars-core/src/host/host_calls.rs | OFF by default; `VITARS_FIBER_RUNNER_PRIORITY=1` turns it on. |
| `VITARS_FIND_WORD` | src/vitars-native/tests/retail_boot_probe.rs | The span `VITARS_FIND_WORD` searches: from the image base up through the guest heap. |
| `VITARS_FLIP_SETTLE_OVERLAP` | src/vitars-core/src/host/resolve.rs | `VITARS_FLIP_SETTLE_OVERLAP=0` - the arm back to the settle that waits for the stamp prover first and queues only two scenes to it. |
| `VITARS_FORCE_READY` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_FORCE_READY_V2` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_FRAME_CAPSULE` | src/vitars-core/src/capture/capsule.rs | `VITARS_FRAME_CAPSULE=<dir>`: write every frame a headless run renders for a SHOT to `<dir>/f<frame>.frame`. |
| `VITARS_FRAME_DIGEST` | src/vitars-desktop/src/retail.rs | The running determinism signature at frame `f`, as the browser prints it: `sigtrace` every `VITARS_SIGNATURE_EVERY` frames, and at the one `VITARS_FRAME_DIGEST=<frame>[:<draw>]` frame a digest per scene (and that draw's lane hashes and vertex floats), so a cross-engine difference is located to a frame, then a pass, then a draw. |
| `VITARS_FRAME_TOPUP` | src/vitars-core/src/host/env.rs | `VITARS_FRAME_TOPUP=1`: top the game clock up to a full frame at a display flip. |
| `VITARS_GALLOC_SKEW` | src/vitars-core/src/memory/arena.rs | Whether `VITARS_GALLOC_SKEW` has been applied - see [`GuestArena::galloc`]. |
| `VITARS_GAME_DIR` | src/vitars-package/src/lib.rs | Real game bytes are never committed; tests read them from an extracted dump pointed to by `VITARS_GAME_DIR` and skip when it is unset or a file is absent, so `cargo test --workspace` stays green without the dump. |
| `VITARS_GAME_PKG` | src/vitars-package/src/pipeline.rs | Needs VITARS_GAME_PKG + VITARS_GAME_WORK; nothing is written into the repo. |
| `VITARS_GAME_WORK` | src/vitars-package/src/pipeline.rs | Needs VITARS_GAME_PKG + VITARS_GAME_WORK; nothing is written into the repo. |
| `VITARS_GAME_ZIP` | src/vitars-package/src/lib.rs | - |
| `VITARS_GEOMETRY_WORKER` | src/vitars-android/src/lib.rs | Default on (`VITARS_GEOMETRY_WORKER=0` is the arm back): the flip settle's geometry read was serial guest time inside the heaviest flip cost, and the worker reads it beside the guest's next frame on the flip-queues-the-frame contract - the present head waits and applies before taking the frame, a sync point settles through the guest, a tex-carrying scene or a worker still busy settles inline whole, and a posted job applies at the next flip instead of declining it. |
| `VITARS_GESTURE_DRAG_SLOP` | src/vitars-core/src/hle/input/gesture.rs | [`DRAG_SLOP`], or `VITARS_GESTURE_DRAG_SLOP=<panel units>` to begin a drag only once the primitive has moved that far - the A/B for a title whose taps stop landing while a drag recognizer shares their area. |
| `VITARS_GPU` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_GPU_CHAIN_DIR` | src/vitars-native/src/wgpu_render.rs | `VITARS_GPU_CHAIN_DIR=<dir>`: write every offscreen target of the frame just rendered to `<dir>/rtt_<addr>_<w>x<h>.png`. |
| `VITARS_GPU_TIME_ALL` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GPU_TIME_ALL=1`: the GPU TIME report lists every pass in frame order, not the costliest five. |
| `VITARS_GUEST_CORES` | src/vitars-core/src/host/env.rs | [`GUEST_CORES`], overridable per-run by `VITARS_GUEST_CORES` for an A/B. |
| `VITARS_GXM` | src/vitars-native/examples/capsule-replay.rs | - |
| `VITARS_GXM_ALPHA_SINGLE` | src/vitars-gpu/src/gpu_state.rs | Whether a guest `SceGxmColorFormat` is a SINGLE-CHANNEL surface that stores the fragment's ALPHA (`U8_A`, `S8_A`: the U8/S8 base with `SWIZZLE1_A`, bit 20). |
| `VITARS_GXM_ARENA_FLOOR_KB` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_ARENA_FLOOR_KB=<n>`: the smallest arena buffer the renderer will create. |
| `VITARS_GXM_ARENA_POOL` | src/vitars-gpu/src/gxm/vertex.rs | `VITARS_GXM_ARENA_POOL=1` pools the six per-pass staging arenas. |
| `VITARS_GXM_ARENA_REPEAT` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_ARENA_REPEAT=1` - count how many of the bytes uploaded into the per-pass geometry arenas are BYTE-IDENTICAL to what the same arena was given last frame. |
| `VITARS_GXM_BACKGROUND_DEPTH` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | The depth a scene's pass starts from: its surface's `backgroundDepth` (see `RenderScene::depth_clear`), 1.0 with no surface, and 1.0 under `VITARS_GXM_BACKGROUND_DEPTH=0`. |
| `VITARS_GXM_BUFFER_PREINIT` | src/vitars-gpu/src/gxm/buffers.rs | # AND THE MISS IS ZERO-INITIALISED ON THE GPU BEFORE ANYONE WRITES IT `VITARS_GXM_BUFFER_PREINIT=0` takes this off, which is the A/B. |
| `VITARS_GXM_COLOR_MASK_ORDER` | src/vitars-gpu/src/gxm/pipeline_state.rs | `VITARS_GXM_COLOR_MASK_ORDER=0` restores the old order (the negative control). |
| `VITARS_GXM_DEPTH_ENC` | src/vitars-gpu/src/gxm/mod.rs | Which value a later pass reads out of a render target's depth (`VITARS_GXM_DEPTH_ENC`), matching the `mode` branch in [`GXM_DEPTH_SHADER`]. |
| `VITARS_GXM_DEST_COALESCE` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_DEST_COALESCE=0`: cut the pass and take a WHOLE destination copy in front of every destination reader, as before. |
| `VITARS_GXM_DEST_GEOM` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_DEST_GEOM=0`: bound the destination-copy coalescing by each draw's VIEWPORT only, as before, instead of by where its own vertices project - see `crate::gxm::clip::draw_pixel_bounds`. |
| `VITARS_GXM_DEST_GEOM_GATE` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_DEST_GEOM_GATE=0`: ask for vertex footprints in every pass, every frame, with no CPU budget - the arm back from the per-pass profitability gate (`crate::gxm::DestGeomGate`). |
| `VITARS_GXM_DEST_GEOM_SLICE` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_DEST_GEOM_SLICE=0`: interpret a draw's WHOLE vertex program for its footprint, as before, instead of only the instructions that reach its position (`vitars_shader::module::output_slice`). |
| `VITARS_GXM_DEST_SPLIT_AB` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_DEST_SPLIT_AB=<n>`: alternate the destination-colour pass SPLIT on and off every `n` frames, and report the GPU time each arm measured. |
| `VITARS_GXM_DRAW_COVERAGE` | src/vitars-gpu/src/gxm/coverage.rs | `VITARS_GXM_DRAW_COVERAGE=1`: how many SAMPLES each draw of the frame actually wrote, straight from the GPU's own occlusion counter. |
| `VITARS_GXM_FLOAT_TARGETS` | src/vitars-platform/src/gpu.rs | It is rendered into an `Rgba16Float` attachment ([`FLOAT_TARGET_FORMAT`]) so values above 1.0 survive; `VITARS_GXM_FLOAT_TARGETS=0` is the arm back to the 8-bit UNORM attachment every other 32-bit format uses. |
| `VITARS_GXM_FLOAT_TARGETS_WIDE` | src/vitars-platform/src/gpu.rs | Whether a guest `SceGxmColorFormat` is F11F11F10, the packed FLOATING-POINT format a title renders HDR light and exposure into. |
| `VITARS_GXM_GUEST_STENCIL` | src/vitars-gpu/src/gpu_state.rs | Whether a scene whose depth-stencil surface FORCE_LOADs a separate STENCIL plane that a fragment program's guest-memory stores wrote loads that plane from the renderer's mirror of the memory, and whether a FORCE_STORE of such a plane writes the mirror back (see `GxmRenderer::load_guest_stencil`). |
| `VITARS_GXM_HOLD_FLIP` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_HOLD_FLIP=0` is the old rule. |
| `VITARS_GXM_NO_INPUT_DEST` | src/vitars-gpu/src/vulkan/gxm/dest_input.rs | Whether destination reads take the input-attachment path at all: the opt-out knob restores the split-and-copy serving whole, for a device whose feedback loop misbehaves. |
| `VITARS_GXM_NO_MULTISAMPLE` | src/vitars-frontend/src/settings.rs | The `VITARS_*` map a run of these settings is configured with: the base set, then the checkbox-backed knobs, then the person's own knobs LAST so the advanced box can override anything. |
| `VITARS_GXM_RTT_CLEAR_EVERY_FRAME` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_RTT_CLEAR_EVERY_FRAME=1` - restore the pre-2026-09-12 behaviour, in which the frame's FIRST pass into an offscreen render target cleared it to transparent black even though earlier frames had rendered into it. |
| `VITARS_GXM_RTT_WRITEBACK` | src/vitars-core/src/gpu/rtt_writeback.rs | `VITARS_GXM_RTT_WRITEBACK=<max texels>` - the size cap on a written-back target, in texels. |
| `VITARS_GXM_SHARE_PROGRAMS` | src/vitars-core/src/hle/gxm/handlers/program.rs | int sceGxmShaderPatcherCreateFragmentProgram(patcher, programId, outputFormat, multisampleMode, blendInfo, vertexProgram, fragmentProgram)  -- 7 args. |
| `VITARS_GXM_STAGING` | src/vitars-gpu/src/gpu_state.rs | Whether the arena upload goes through the STAGING BELT (default) rather than `queue.write_buffer`. |
| `VITARS_GXM_STALE_UNIFORMS` | src/vitars-core/src/hle/gxm/state_draw.rs | Is the bound default uniform buffer for `stage` left over from a DIFFERENT program than the one about to draw? |
| `VITARS_GXM_STATE_DEDUP` | src/vitars-gpu/src/gxm/rtt.rs | `VITARS_GXM_STATE_DEDUP=0` sets everything on every draw, as before. |
| `VITARS_GXM_SWEEP_EVERY` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_SWEEP_EVERY=<n>` - how many frames apart the packed-geometry budget check and the promotion-map dead sweep run. |
| `VITARS_GXM_TEX_UNWRITTEN` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | `VITARS_GXM_TEX_UNWRITTEN=0` - the arm back for reading ANY uniform 4-byte fill as "nothing has been written here", not only zeros. |
| `VITARS_GXM_TILE_SHADOW` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXM_TILE_SHADOW=0` is the arm back for the half-precision tile shadow of an 8-bit scene whose programs blend at register precision - see `GxmRenderer::tile_shadow`. |
| `VITARS_GXM_UNIFORM_POISON` | src/vitars-core/src/host/reflect.rs | Diagnostic (`VITARS_GXM_UNIFORM_POISON=1`): fill a freshly reserved default uniform buffer with a recognisable bit pattern instead of leaving it zeroed. |
| `VITARS_GXM_VIEWPORT` | src/vitars-platform/src/gpu.rs | `VITARS_GXM_VIEWPORT=0` - the NEGATIVE CONTROL for the guest viewport reaching the FIXED-FUNCTION GPU arm and the SOFTWARE rasteriser, which is exactly what this project changed when the GXM pipeline-conformance app's viewport scene failed on both. |
| `VITARS_GXM_ZLS` | src/vitars-gpu/src/gpu_state.rs | Whether a depth-stencil surface's FORCE_LOAD / FORCE_STORE bits carry its depth between passes (see `GxmRenderer::depth_saved`). |
| `VITARS_GXP` | src/vitars-native/examples/capsule-replay.rs | - |
| `VITARS_GXP_` | src/vitars-core/src/capture/capsule.rs | - |
| `VITARS_GXP_ALIGN_ROW` | src/vitars-core/src/hle/gxm/vertex_layout.rs | The interleaved row is OURS - the gather tiles the guest's bound streams into it - and `VITARS_GXP_ALIGN_ROW` already 4-aligns each stream's COLUMN so the row can be bound rather than copied. |
| `VITARS_GXP_ALLOW_FIXED_FUNCTION` | src/vitars-gpu/src/gxm/fallback.rs | Whether a shader pair the recompiler cannot translate may be drawn by the fixed-function approximation instead (`VITARS_GXP_ALLOW_FIXED_FUNCTION=1`). |
| `VITARS_GXP_ARENA_RING` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_ARENA_RING=<n>`: how many COPIES of each render pass's recompiled-path vertex/index/uniform arenas are kept and rotated, one per frame. |
| `VITARS_GXP_ATTR_ALL` | src/vitars-shader/tests/corpus/decode.rs | `VITARS_GXP_ATTR_ALL=1` prints every attribute instead, which is what to use when the question is "why is THIS one still 1.0". |
| `VITARS_GXP_ATTR_FILL` | src/vitars-shader/src/module.rs | Kept as an arm for the same reason `VITARS_GXP_ATTR_FILL=api` is: the offset rests on corpus closure over five reads in two programs (see [`MemWindow::base_offset`]), which is strong but is not a specification, and a title whose driver turns out to place the base after all should cost one run to find out rather than a rebuild. |
| `VITARS_GXP_ATTR_ROW` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_GXP_ATTR_ROW=0` - the negative control for laying the interleaved row out per ATTRIBUTE rather than per stream column. |
| `VITARS_GXP_BIND_TRACE` | src/vitars-gpu/src/gpu_state.rs | Diagnostic (`VITARS_GXP_BIND_TRACE=1`): say, once per pair and plan shape, WHICH view each of a draw's sampler units is actually given - a rendered target, a depth buffer, a cube, a decode of the guest's own bytes, or a fallback. |
| `VITARS_GXP_BLOB` | src/vitars-shader/tests/corpus/decode.rs | `VITARS_GXP_BLOB=vert_86473960` selects it. |
| `VITARS_GXP_BOUND_READS` | src/vitars-shader/src/link/emit.rs | `0` keeps a bank read dynamically at the full [`BANK_REGS`] - the A/B arm for [`bound_dynamic_reads`]. |
| `VITARS_GXP_CAPSULE` | src/vitars-core/src/capture/capsule.rs | Diagnostic (`VITARS_GXP_CAPSULE=<vprog-hash>[,<vprog-hash>]:<dir>[:N]`): write the first `N` (default 1) distinct submissions of each named VERTEX PROGRAM out as capsules. |
| `VITARS_GXP_CAPSULE_MIN_INDICES` | src/vitars-core/src/capture/capsule.rs | Diagnostic (`VITARS_GXP_CAPSULE_MIN_INDICES=<n>`): only capture draws with at least this many indices. |
| `VITARS_GXP_CAPSULE_SKIP` | src/vitars-core/src/capture/capsule.rs | Diagnostic (`VITARS_GXP_CAPSULE_SKIP=<n>`): ignore the first `n` matching submissions before capturing anything. |
| `VITARS_GXP_CASES_OUT` | src/vitars-shader/tests/conformance.rs | ```text VITARS_GXP_CASES_OUT=<dir> cargo test -p vitars-shader --test conformance -- --ignored --nocapture ``` |
| `VITARS_GXP_CASE_TEX` | src/vitars-shader/src/wgsl/case_tex.rs | ON by default; `VITARS_GXP_CASE_TEX=const` restores the constant stand-in, which is what every measurement before 2026-09-21c used. |
| `VITARS_GXP_CLAIM_WIDTH` | src/vitars-shader/src/link/interface.rs | Is the claim WIDTH consistency test in force (`VITARS_GXP_CLAIM_WIDTH=0` turns it off)? |
| `VITARS_GXP_CLIP_DUMP_SA` | src/vitars-gpu/src/gxm/clip.rs | - |
| `VITARS_GXP_CLIP_RETRY_EVERY_FRAME` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_CLIP_RETRY_EVERY_FRAME=1` - re-measure a pair whose clip measurement found no geometry on EVERY appearance, as this did before the retry was put on a backoff. |
| `VITARS_GXP_CMOVU8` | src/vitars-shader/src/module.rs | Whether [`crate::wgsl`]'s byte-wise conditional move tests EACH BYTE of its test operand separately (`VITARS_GXP_CMOVU8=byte`) rather than testing one byte and moving the masked bytes on that answer. |
| `VITARS_GXP_CORPUS` | src/vitars-shader/src/link/tests.rs | Every vertex program in the captured corpora (`VITARS_GXP_CORPUS`, `;`-separated directories of `.gxp` blobs) that [`derivation_claims`] RE-LAYS OUT, with both layouts - so the titles a picture A/B has to cover are named by the containers, not guessed. |
| `VITARS_GXP_COVERAGE_LOG` | src/vitars-shader/tests/corpus/decode.rs | This joins the two halves:  * `VITARS_GXP_COVERAGE_LOG` - a run log with `VITARS_GXM_DRAW_COVERAGE=1`, which reports each pass's painted pairs and their sample counts, and with the `gxp pair` lines that name each key's vertex and fragment blob HASHES; * `VITARS_GXP_CORPUS` - that title's blob corpus, so the pair can be linked here. |
| `VITARS_GXP_CULL` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_CULL=0` restores the pre-2026-08-19b "draw both windings". |
| `VITARS_GXP_DEBUG` | src/vitars-gpu/src/gxm/build_pipeline.rs | - |
| `VITARS_GXP_DEFAULT_UNIFORM_OFFSET` | src/vitars-shader/src/module.rs | `VITARS_GXP_DEFAULT_UNIFORM_OFFSET=0` restores the pre-2026-08-25c reading, in which the pointer named the buffer's BASE. |
| `VITARS_GXP_DEPTH24` | src/vitars-gpu/src/gpu_state.rs | Diagnostic knobs that would change the picture the wgpu path draws for this scene. |
| `VITARS_GXP_DEPTH_PROBE` | src/vitars-shader/src/link/emit.rs | * A DIAGNOSTIC PROBE is armed (`VITARS_GXP_DEPTH_PROBE` / `VITARS_GXP_DEST_PROBE`): those replace the returned colour, and a probe must not also change the shape of the module it is probing [[vitars-instrument-failure-imitating-its-subject]]. |
| `VITARS_GXP_DERIVED_CLAIMS` | src/vitars-shader/src/link/interface.rs | Is the DERIVATION reading in force (`VITARS_GXP_DERIVED_CLAIMS=0` turns it off)? |
| `VITARS_GXP_DEST` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_DEST=0` restores the pre-destination-read behaviour: a fragment program that reads its output bank reads ZEROS instead of the framebuffer colour, and no render pass is split. |
| `VITARS_GXP_DEST_BLEND` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_DEST_BLEND=0` stops the recompiler recovering an ALU blend over the destination as PIPELINE state, so every such program keeps its ALU form and pays a render-pass split. |
| `VITARS_GXP_DEST_POISON` | src/vitars-shader/src/module.rs | `VITARS_GXP_DEST_POISON=<r,g,b,a>` - the constant [`dest_color_init`] seeds the output bank with instead of the attachment copy. |
| `VITARS_GXP_DEST_PROBE` | src/vitars-shader/src/link/emit.rs | * A DIAGNOSTIC PROBE is armed (`VITARS_GXP_DEPTH_PROBE` / `VITARS_GXP_DEST_PROBE`): those replace the returned colour, and a probe must not also change the shape of the module it is probing [[vitars-instrument-failure-imitating-its-subject]]. |
| `VITARS_GXP_DEST_SEED_LIVE` | src/vitars-shader/src/module.rs | `VITARS_GXP_DEST_SEED_LIVE=0`: the arm back to [`reads_output_bank`] alone - every program that reads its output bank at all is given the destination copy, as before [`reads_output_bank_seed`] existed. |
| `VITARS_GXP_DISASM` | src/vitars-shader/tests/oracle.rs | Compact disassembly of one blob (named by `VITARS_GXP_DISASM`, matched as a filename substring), printing each instruction's op / destination / sources - the microscope for understanding a specific decode (e.g. where an internal register is written vs read). |
| `VITARS_GXP_DP_B48_BOTH` | src/vitars-shader/src/link/emit.rs | `0` holds a repeating DP's internal op2 when bit 47 is clear and bit 48 is set (the old reading) instead of stepping it with op1 - see the 0x03 arm of `usse::decode::repeat_operands`. |
| `VITARS_GXP_DP_MOE_BIT47` | src/vitars-shader/src/link/emit.rs | `0` sends every repeating DP back to the intrinsic four-register source walk, bit 47 or not - the arm back for the bit-47 rule in `usse::decode::repeat_operands`. |
| `VITARS_GXP_DUAL_SOURCE` | src/vitars-shader/src/module.rs | Set by the renderer from the device's features (`dual-source-blending`) and `VITARS_GXP_DUAL_SOURCE`; off until it says so, because a module using `@blend_src` does not compile on a device without the feature. |
| `VITARS_GXP_DUAL_TRACE` | src/vitars-shader/tests/corpus/profile.rs | Print the DUAL-SOURCE plan (or the reason there is none) for every destination reader in the corpus, with `VITARS_GXP_DUAL_TRACE=1` walking the analysis instruction by instruction. |
| `VITARS_GXP_DUMP` | src/vitars-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITARS_GXP_DUMP`): print each recompiled draw's inputs. |
| `VITARS_GXP_DUMPS` | src/vitars-shader/tests/oracle.rs | Histogram the raw values of named fields across every instruction of a given opcode1 group, over all blobs. |
| `VITARS_GXP_ELIDE_NOOP` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_ELIDE_NOOP=0` - the negative control for dropping the colour work of a draw that provably writes the DESTINATION BACK UNCHANGED. |
| `VITARS_GXP_EXCLUDE` | src/vitars-gpu/src/gxm/gxp_types.rs | Pairs forced down the fixed-function path (`VITARS_GXP_EXCLUDE`). |
| `VITARS_GXP_F16_FCMP` | src/vitars-shader/src/link/emit.rs | `1`/`0`: the f16 SATURATION as a finite test and a `clamp` (`1`) or as a bit-pattern test (`0`) - see [`crate::wgsl::f16_clamp_form`] and the measurement at `HALF_HELPERS_NATIVE`. |
| `VITARS_GXP_F16_RTE` | src/vitars-shader/src/link/emit.rs | `VITARS_GXP_F16_RTE=0` restores the device's own implementation-defined f16 truncation; unset rounds stores to nearest even, like the guest's hardware. |
| `VITARS_GXP_FMEM` | src/vitars-gpu/src/gxm/uniforms.rs | Diagnostic (`VITARS_GXP_FMEM=<lane>=<value>` / `<lane>*<factor>`, comma separated): rewrite F16 lanes of every FRAGMENT memory window before they are uploaded. |
| `VITARS_GXP_FOLD_LITERALS` | src/vitars-shader/src/link/emit.rs | A WORD KNOWN AT TRANSLATION TIME IS UNPACKED AT TRANSLATION TIME. |
| `VITARS_GXP_FORCE` | src/vitars-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITARS_GXP_FORCE`): bind a neutral fallback texture for a sampler unit whose real texture we could not capture/decode (e.g. a 3D/LUT format) or a 3D sampler, so the recompiled GEOMETRY renders and the vertex/clip/depth path can be validated even before the special textures are handled. |
| `VITARS_GXP_FRAG` | src/vitars-shader/tests/corpus/decode.rs | The complete LINKED WGSL for one pair, selected by `VITARS_GXP_VERT` + `VITARS_GXP_FRAG` (file stems or content hashes, the same selector `print_one_blob` takes). |
| `VITARS_GXP_FRC_TWO_SOURCE` | src/vitars-shader/src/wgsl/ops.rs | Whether FRC reads its SECOND source as the value to floor (`src1 - floor(src2)`), the reading the hardware's own RGBM encodes need; otherwise it is `fract(src1)`. |
| `VITARS_GXP_GROUP` | src/vitars-shader/tests/corpus/link.rs | Set `VITARS_GXP_GROUP` to the 5-bit `opcode1` value in hex (e.g. `0f` for VTSTMSK). |
| `VITARS_GXP_HALF_REGS` | src/vitars-shader/src/link/emit.rs | `VITARS_GXP_HALF_REGS=1` turns it ON; it is OFF by default - see [`half_regs_on`]. |
| `VITARS_GXP_IDX_MUL` | src/vitars-shader/src/usse/mod.rs | `VITARS_GXP_IDX_MUL` overrides the whole thing for an A/B. |
| `VITARS_GXP_IDX_PAIRS` | src/vitars-shader/src/ir.rs | How many registers ONE count of the index register spans for this [`Bank::Indexed`] operand: 2 when its field is a six-bit, double-register-scaled number, 1 for a seven-bit direct one. |
| `VITARS_GXP_IDX_REGDEST` | src/vitars-shader/src/link/emit.rs | `0` sends EVERY group-0x14 index load to the index register, which is what this decoder did before the `(b8,b51)` flag was read as naming the destination - see `decode_grp_i16mad`. |
| `VITARS_GXP_IDX_REPEAT` | src/vitars-shader/src/usse/decode/groups.rs | Whether a load-index word's bits 46:44 repeat it (`VITARS_GXP_IDX_REPEAT=0` is the arm back). |
| `VITARS_GXP_IDX_SCALE` | src/vitars-shader/src/module.rs | `VITARS_GXP_IDX_SCALE=1` restores the old single-register reading as the A/B arm. |
| `VITARS_GXP_IEEE_RCP` | src/vitars-shader/src/wgsl/mod.rs | `rcp` AND `rsq` WITH THEIR ZEROES AND INFINITIES DECIDED IN INTEGERS. |
| `VITARS_GXP_IMA32_STEP_SRC0` | src/vitars-shader/src/ir.rs | One STEP of a 32-bit integer multiply-add (group 0x1a, the second 32-bit form): `dest = src0 * half(src1) + src2`, where `high_half` selects which 16-bit half of `src1` feeds the multiplier and whether its product is shifted back up:  ```text high_half = false:  dest = src0 * (src1 & 0xffff) + src2 high_half = true:   dest = (src0 * (src1 >> 16)) << 16 + src2 ```  (`VITARS_GXP_IMA32_STEP_SRC0=1` halves `src0` instead - the old reading.) |
| `VITARS_GXP_IMAD_SRC1_WHOLE` | src/vitars-shader/src/link/emit.rs | `1` reads a 16-bit integer MAD's src1 as the WHOLE register when its half-select bit is clear (the old reading) instead of its LOW half - see `wgsl::emit_int_mad`. |
| `VITARS_GXP_INDEX16` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | `VITARS_GXP_INDEX16=0` restores the OLD behaviour: every index widened to u32 whatever the guest's buffer holds. |
| `VITARS_GXP_INDEXED_REACH` | src/vitars-shader/src/module.rs | `VITARS_GXP_INDEXED_REACH=0`: size an indexed table's window as declared again - see `indexed_reach`. |
| `VITARS_GXP_INPUTS` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | It can be wrong in one direction and it is worth naming: a texture handed over compressed that some DIAGNOSTIC then reads (the vertex-texture clip probe, `VITARS_GXP_INPUTS`) does materialise its texels, and this under-prices it until it is re-inserted. |
| `VITARS_GXP_INPUTS_DIR` | src/vitars-gpu/src/gxm/inputs.rs | Whether the once-per-pair `gxp pair <key>: vprog hash ..., fprog hash ...` INDEX should be printed: explicitly via `VITARS_GXP_PAIRS`, or implicitly because some diagnostic that takes a pair KEY is set and the operator therefore needs to know which keys exist. |
| `VITARS_GXP_INPUTS_ORDER` | src/vitars-gpu/src/gxm/inputs.rs | Diagnostic (`VITARS_GXP_INPUTS_ORDER=<hex-key>[,<hex-key>]`): print ONE compact line per SUBMISSION of that pair, in submission order, never deduped. |
| `VITARS_GXP_INPUTS_SETS` | src/vitars-gpu/src/gxm/inputs.rs | - |
| `VITARS_GXP_INPUTS_VERTS` | src/vitars-gpu/src/gxm/inputs.rs | # Why this exists when `VITARS_GXP_INPUTS_VERTS` already dumps vertices That dump is deduplicated per distinct INPUT SET, which for a UI pair submitted a thousand times a frame means the element under investigation is almost never the one printed - a trap that cost an hour on a smudged text label ("scanning its output for 'which draw covers this box' silently sees a sample"). |
| `VITARS_GXP_INTERP` | src/vitars-gpu/src/gxm/build_pipeline.rs | - |
| `VITARS_GXP_INT_PAIRS` | src/vitars-shader/tests/corpus/varyings.rs | EVERY CORPUS PAIR, RE-LINKED WITH EVERY ATTRIBUTE DECLARED A PLAIN INTEGER, VALIDATES. |
| `VITARS_GXP_KEEP_MODULES` | src/vitars-gpu/src/gxm/build_pipeline.rs | `VITARS_GXP_KEEP_MODULES=1` keeps it, `=0` releases it; unset keeps it: on native, releasing buys nothing (wgpu's pipelines hold their module regardless) and a later pipeline VARIANT of the pair would pay naga's compile again. |
| `VITARS_GXP_KEYCOLOR` | src/vitars-gpu/src/gxm/warm.rs | Diagnostic (`VITARS_GXP_KEYCOLOR`): shade every pair a flat colour derived from its own key, keeping its real geometry, depth and blend. |
| `VITARS_GXP_KEYS` | src/vitars-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITARS_GXP_KEYS=<hex>,<hex>`): recompile ONLY these shader-pair keys (the `gxp draw key` value `VITARS_GXP_DUMP` prints), letting every other draw fall back. |
| `VITARS_GXP_LIVE` | src/vitars-core/src/host/reflect.rs | Whether the GXP->WGSL recompiler capture path is enabled (env `VITARS_GXP_LIVE`). |
| `VITARS_GXP_MAD_MASK16` | src/vitars-shader/src/usse/decode/alu.rs | Does `swz_mask16` select destination lane 2 in a 32-bit mad (`VITARS_GXP_MAD_MASK16=0` turns it off)? |
| `VITARS_GXP_MEM_OFFSET16` | src/vitars-shader/src/module.rs | The offset is 16 bits wide under the default `VITARS_GXP_MEM_OFFSET16` reading, so it is the low half of that sum, and a sum that passes `0xffff` can land anywhere below it. |
| `VITARS_GXP_MEM_PEEK` | src/vitars-core/src/memory/state_mem_windows.rs | Print the guest words at a window's base and at `base + VITARS_GXP_MEM_PEEK` bytes, once per (vertex program, buffer). |
| `VITARS_GXP_MEM_QUAD` | src/vitars-shader/src/module.rs | Rewrite every run of four consecutive word loads from ONE address - `X = {binding}_word(gxp_aN + K)` for K, K+4, K+8, K+12 on consecutive lines - into one `{binding}_quad` read. |
| `VITARS_GXP_MEM_STORE` | src/vitars-shader/src/link/emit.rs | `0` refuses a fragment program that STORES to guest memory (0xF0 in the absolute address mode), which is what every build did before the store windows existed - see `module::resolve_store_windows`. |
| `VITARS_GXP_MEM_WINDOW_PER_DRAW` | src/vitars-shader/src/link/emit.rs | `0` sizes a fragment program's statically unbounded memory windows at their DECLARED extent instead of per draw from the draw's own inputs - see `reach::DrawReach`. |
| `VITARS_GXP_MIPS` | src/vitars-gpu/src/gxm/caches.rs | Whether generated mip chains are on at all (`VITARS_GXP_MIPS=0` is the arm back to level 0 alone). |
| `VITARS_GXP_MIPS_GUEST_LEVELS` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | Whether guest-authored levels are selected (`VITARS_GXP_MIPS_GUEST_LEVELS=0` generates instead). |
| `VITARS_GXP_NAN_SITES` | src/vitars-gpu/src/gxm/clip.rs | Interpret a pair's vertex program over its OWN mesh and measure what it says about the projection: how many vertices land in front of the eye and how many behind, and how clip `z` relates to clip `w`. |
| `VITARS_GXP_NATIVE_F16` | src/vitars-gpu/src/gxm/pass_timestamps.rs | Build both pipelines for a `color_format` render target. |
| `VITARS_GXP_NEGW` | src/vitars-gpu/src/gxm/gxp_types.rs | How to choose the clip-`w` sign correction (`VITARS_GXP_NEGW`). |
| `VITARS_GXP_NOBLEND` | src/vitars-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITARS_GXP_NOBLEND`): force every recompiled pipeline to REPLACE with a full colour write mask, changing NOTHING else. |
| `VITARS_GXP_NODEPTH` | src/vitars-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITARS_GXP_NODEPTH`): every recompiled draw keeps its real shading and blending but stops testing depth. |
| `VITARS_GXP_NO_STENCIL` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_NO_STENCIL=1`: the arm back to a depth-only attachment (`Depth32Float`) with no stencil at all - what every pass had before stencil was modelled. |
| `VITARS_GXP_ONLY` | src/vitars-gpu/src/gxm/gxp_types.rs | Render ONLY recompiled draws, skipping the fixed-function draw for any call that has a working recompiled pipeline (`VITARS_GXP_ONLY`) - isolates the recompiler output for review. |
| `VITARS_GXP_PACK_COMP0` | src/vitars-shader/src/link/emit.rs | `0` restores bit 1 as comp0's high selector bit for a 16-bit PACK source, which is what this decoder read before the corpus said bit 7 - see `decode_grp_pack`. |
| `VITARS_GXP_PACK_DEST_SLOT` | src/vitars-shader/src/usse/decode/groups.rs | The SMLSI slot a repeating 0x40 VPCK's DESTINATION steps under: slot 0, the DEST byte (31:24), as for every other group's destination. |
| `VITARS_GXP_PACK_DEST_X2` | src/vitars-shader/src/usse/decode/groups.rs | - |
| `VITARS_GXP_PACK_INTERNAL` | src/vitars-shader/src/usse/decode/groups.rs | Where each operand of `word` sits for repeat purposes: the destination, then each source in the order [`decode`] puts them in `Instr::srcs`. |
| `VITARS_GXP_PAIR` | src/vitars-shader/tests/corpus/varyings.rs | `VITARS_GXP_PAIR=vert_867062a0,frag_866f5280` selects it. |
| `VITARS_GXP_PAIRS` | src/vitars-gpu/src/gxm/mod.rs | Whether the once-per-pair `gxp pair <key>: vprog hash ..., fprog hash ...` INDEX should be printed: explicitly via `VITARS_GXP_PAIRS`, or implicitly because some diagnostic that takes a pair KEY is set and the operator therefore needs to know which keys exist. |
| `VITARS_GXP_PAIR_CORPUS` | src/vitars-shader/tests/corpus/decode.rs | `VITARS_GXP_PAIR_CORPUS=<dir>` selects the corpus, the same `<key>.vert.gxp` / `<key>.frag.gxp` directory [`link_every_pair_and_rank_the_failures`] reads. |
| `VITARS_GXP_PAIR_DUAL` | src/vitars-shader/tests/corpus/varyings.rs | Link one named (vertex, fragment) pair and print the COMPLETE WGSL module both stages become. |
| `VITARS_GXP_PASS_SPLIT_EVERY` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_PASS_SPLIT_EVERY=<n>` cuts a render pass every `n` draws, with no shader changed and no destination read added. |
| `VITARS_GXP_POSPROBE` | src/vitars-shader/src/link/emit.rs | `1` - WHERE DID THIS DRAW'S VERTICES GO? |
| `VITARS_GXP_POSPROBE_DIV` | src/vitars-shader/src/link/emit.rs | `VITARS_GXP_POSPROBE_DIV=<d>` divides the NDC by `d` before the map, so the first divisor at which a rail comes off names the OVERSHOOT'S ORDER OF MAGNITUDE. |
| `VITARS_GXP_PRECOMPILE` | src/vitars-gpu/src/gpu_state.rs | OFF; `VITARS_GXP_PRECOMPILE=1` arms it. |
| `VITARS_GXP_PRECOMPILE_CROSS` | src/vitars-core/src/hle/gxm/state_shaders.rs | `VITARS_GXP_PRECOMPILE_CROSS`: for a title whose `sceGxmShaderPatcherCreateFragmentProgram` passes `vertexProgram = NULL`, offer the CROSS PRODUCT of the fragment programs it creates with the vertex programs it creates, and let the renderer keep the ones that LINK. |
| `VITARS_GXP_PREFETCH_CLAIM` | src/vitars-shader/src/link/interface.rs | A PREFETCH COORDINATE THAT LANDS ON LANES THE VERTEX NEVER WRITES IS RE-POINTED TO THE LANES A FORWARDING CLAIM NAMES FOR ITS USAGE. |
| `VITARS_GXP_PREFETCH_PROJECTIVE` | src/vitars-shader/src/link/interface.rs | Whether a projective prefetch divides by its `w` - see `container::PrefetchLookup::Projective`. |
| `VITARS_GXP_PREFETCH_U8` | src/vitars-shader/src/link/emit.rs | `0` reads a one-register prefetch as one full-precision component even where the program reads it as four packed 8-bit channels - see the one-register case in `build_linked_module`. |
| `VITARS_GXP_PREFETCH_UNFED` | src/vitars-shader/src/link/interface.rs | `VITARS_GXP_PREFETCH_UNFED=0` - refuse the pair again instead, which drops the draw. |
| `VITARS_GXP_PROBE` | src/vitars-shader/src/module.rs | Diagnostic (`VITARS_GXP_PROBE=<bank><idx>[@<instr>][:f32/:bits=<hex>]`, e.g. `pa2@54`): return that register AS the colour instead of the shader's own result. |
| `VITARS_GXP_PROBE_SCALE` | src/vitars-shader/src/link/emit.rs | Divide a probed value before it is written, so an HDR term reads back under the attachment's [0,1] clamp. |
| `VITARS_GXP_Q2_VEC` | src/vitars-shader/src/link/emit.rs | [`GXP_Q2`] ON THE NATIVE ARM: BOTH HALVES IN ONE CONVERSION, ONE PACK AND ONE UNPACK. |
| `VITARS_GXP_QUADS` | src/vitars-gpu/src/gxm/inputs.rs | `VITARS_GXP_QUADS=<hex-key>:<xmin>,<xmax>,<ymin>,<ymax>` - every SUBMISSION of the named pair whose position lane intersects the box, with every vertex's every lane. |
| `VITARS_GXP_REAL_PAIRS` | src/vitars-shader/tests/corpus/link.rs | `VITARS_GXP_REAL_PAIRS` points at a file of `vprog hash <h>, fprog hash <h>` lines - exactly what a run prints with `VITARS_GXP_PAIRS=1` - and only those pairings are compared. |
| `VITARS_GXP_RECOMPILE` | src/vitars-core/src/host/state_resolve.rs | - |
| `VITARS_GXP_RETURN` | src/vitars-gpu/src/gxm/clip.rs | Diagnostic knobs that would change the picture the wgpu path draws for this scene. |
| `VITARS_GXP_RETURN_KEYS` | src/vitars-gpu/src/vulkan/gxm/state.rs | Diagnostic knobs that would change the picture the wgpu path draws for this scene. |
| `VITARS_GXP_SA` | src/vitars-gpu/src/gxm/inputs.rs | Diagnostic (`VITARS_GXP_SA=<key>:<v/f>:<reg>=<hexword>[,...]`): replace a default-uniform register with a chosen 32-bit word before the draw is submitted. |
| `VITARS_GXP_SA_DIRECT` | src/vitars-shader/src/link/emit.rs | `0` restores the SA copy loop, `unroll` the constant-subscript copy - see [`resolve_sa_init`]. |
| `VITARS_GXP_SA_LITERAL_ALWAYS` | src/vitars-shader/src/link/emit.rs | Is a container literal laid down for EVERY read that names its register (`VITARS_GXP_SA_LITERAL_ALWAYS=0` is the arm back to suppressing it wherever the secondary program writes the register at all)? |
| `VITARS_GXP_SA_UNCLAIMED` | src/vitars-shader/src/link/emit.rs | The `VITARS_GXP_SA_UNCLAIMED` arm's value, as `(text, f32 bits)`, or `None` when it is off. |
| `VITARS_GXP_SIZE_BANKS` | src/vitars-shader/src/link/emit.rs | `VITARS_GXP_SIZE_BANKS=0` restores the pre-2026-08-20b emission - every register bank declared at the full [`BANK_REGS`] - and is the A/B arm for [`size_register_banks`]. |
| `VITARS_GXP_SOLID` | src/vitars-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITARS_GXP_SOLID`): every recompiled draw outputs solid magenta with the depth test disabled, to answer "does the geometry rasterize on-screen at all?" |
| `VITARS_GXP_STATIC_MEM` | src/vitars-shader/src/module.rs | Resolve at EMIT time every memory load whose address is a window's own base register plus a constant: `{binding}_word(gxp_aN + K)` where `gxp_aN = sa[base] + O` becomes the constant element `{binding}[G >> 2][G & 3]`, `G = first_word + ((O + K) >> 2)`, when that word lies inside the window. |
| `VITARS_GXP_STREAM_COLUMN_MAX` | src/vitars-core/src/hle/gxm/state_gxm_programs.rs | - |
| `VITARS_GXP_STRICT` | src/vitars-gpu/src/gxm/fallback.rs | `VITARS_GXP_STRICT=1`: stop the run at the first shader pair the recompiler cannot translate, instead of dropping that pair's draws and carrying on. |
| `VITARS_GXP_TEXCOORD_NUDGE` | src/vitars-gpu/src/gxm/mod.rs | `VITARS_GXP_TEXCOORD_NUDGE=<eps>`: add `eps` (normalised units) to every 2-D `textureSample` coordinate - see [`nudge_texcoords`]. |
| `VITARS_GXP_TSTMSK_DEST` | src/vitars-shader/src/usse/decode/mod.rs | - |
| `VITARS_GXP_UNCLIPPED_DEPTH` | src/vitars-gpu/src/gpu_state.rs | Diagnostic knobs that would change the picture the wgpu path draws for this scene. |
| `VITARS_GXP_UNFED_TEXCOORD_DEFAULT` | src/vitars-shader/src/link/interface.rs | Match the vertex's declared varying outputs to the fragment's declared interpolants BY USAGE and produce the interface between them: the flat list of interpolated components, plus the texture samples the PDS takes from them before the fragment code runs. |
| `VITARS_GXP_VARYING_CODE_ORDER` | src/vitars-shader/src/link/emit.rs | `0` keeps a vertex program's output varyings in the container's order (attribute order or convention) instead of the order its own MOVES state - see `container::order_varyings_by_code`. |
| `VITARS_GXP_VARYING_LAYOUT` | src/vitars-shader/src/link/interface.rs | Diagnostic (`VITARS_GXP_VARYING_LAYOUT=<vhash>:<usage>@<lane>x<comps>,...`): plan ONE vertex program against a lane layout typed by hand. |
| `VITARS_GXP_VARYING_ORDER` | src/vitars-shader/src/link/interface.rs | `VITARS_GXP_VARYING_ORDER=fragment` selects this reading so the two can be compared on that frame. |
| `VITARS_GXP_VARYING_RESOLVE` | src/vitars-shader/tests/corpus/decode.rs | The reservation (`layout_from_forwarding_claims`, and its `VITARS_GXP_VARYING_RESOLVE= noreserve` arm) changes which varying sits in which lane, so it can change any title's picture. |
| `VITARS_GXP_VERT` | src/vitars-shader/tests/corpus/decode.rs | The complete LINKED WGSL for one pair, selected by `VITARS_GXP_VERT` + `VITARS_GXP_FRAG` (file stems or content hashes, the same selector `print_one_blob` takes). |
| `VITARS_GXP_VERTEX_PASSTHROUGH` | src/vitars-gpu/src/gpu_state.rs | `VITARS_GXP_VERTEX_PASSTHROUGH=0` makes every recompiled draw repack its vertex stream into tightly-packed f32, which is what this renderer did unconditionally until 2026-09-10d. |
| `VITARS_GXP_VPROBE` | src/vitars-shader/src/link/emit.rs | `v0` carries it, where `VITARS_GXP_VPROBE=0` already knows how to show it: `x` and `y` are the NDC mapped into [0,1] (0.5 is the centre, a saturated channel is off-screen in that axis), `z` is 1.0 when clip `w` is POSITIVE (0.0 is behind the eye, which no perspective divide brings back) and the alpha lane is 0.0 for a NaN. |
| `VITARS_GXP_VP_TRACE` | src/vitars-gpu/src/gpu_state.rs | Diagnostic (`VITARS_GXP_VP_TRACE`): report the viewport rectangle every recompiled draw is actually given, beside the guest viewport it was derived from. |
| `VITARS_GXP_WGSL_DIR` | src/vitars-shader/tests/corpus/decode.rs | The live renderer can write this with `VITARS_GXP_WGSL_DIR`, but that costs a replay to the frame that binds the pair - minutes for a pair only a menu screen reaches. |
| `VITARS_GXP_WGSL_LOG` | src/vitars-gpu/src/gxm/build_pipeline.rs | - |
| `VITARS_GXP_WGSL_OUT` | src/vitars-shader/tests/corpus/profile.rs | Write ONE linked WGSL module per FRAGMENT blob to `VITARS_GXP_WGSL_OUT` - the first vertex in the corpus that links with it, which is enough for any question about the FRAGMENT entry. |
| `VITARS_GXP_WGSL_OVERRIDE_DIR` | src/vitars-gpu/src/gxm/warm.rs | TRANSLATE AND COMPILE THE PAIRS THE PATCHER NAMED, ON BACKGROUND THREADS, WHILE THE TITLE IS STILL LOADING - so the frame that first draws them finds both. |
| `VITARS_GXP_WGSL_OVERRIDE_TEXT` | src/vitars-gpu/src/gxm/warm.rs | TRANSLATE AND COMPILE THE PAIRS THE PATCHER NAMED, ON BACKGROUND THREADS, WHILE THE TITLE IS STILL LOADING - so the frame that first draws them finds both. |
| `VITARS_GXP_YFLIP` | src/vitars-gpu/src/gxm/gxp_types.rs | Flip clip Y (`VITARS_GXP_YFLIP`, default off). |
| `VITARS_GXP_ZFIX` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | `RenderScene::depth_min`/`depth_scale` are read by exactly two things: the FIXED-FUNCTION MVP pipeline, and the recompiled path under `VITARS_GXP_ZFIX=range`. |
| `VITARS_HB_CMP` | src/vitars-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITARS_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITARS_HB_N=<n>`; every block entry prints the register file. |
| `VITARS_HB_CMP_BIT` | src/vitars-native/tests/homebrew_qsort.rs | - |
| `VITARS_HB_IMAGE` | src/vitars-native/tests/homebrew_qsort.rs | A VM over the whole image (the routines read past string ends in aligned words, so the image, not a slice, is the code), with the routine at `func` as the entry. |
| `VITARS_HB_N` | src/vitars-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITARS_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITARS_HB_N=<n>`; every block entry prints the register file. |
| `VITARS_HB_QSORT` | src/vitars-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITARS_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITARS_HB_N=<n>`; every block entry prints the register file. |
| `VITARS_HB_STRCMP` | src/vitars-native/tests/homebrew_strings.rs | - |
| `VITARS_HB_STRLEN` | src/vitars-native/tests/homebrew_strings.rs | A VM over the whole image (the routines read past string ends in aligned words, so the image, not a slice, is the code), with the routine at `func` as the entry. |
| `VITARS_HEADLESS_FRAMES` | src/vitars-desktop/src/retail.rs | Env knobs (so one entry point serves any title without recompiling): - `VITARS_HEADLESS_FRAMES` - display flips to run to (default 180). |
| `VITARS_HEADLESS_NO_TAPS` | src/vitars-desktop/src/retail.rs | - Input: `--playbook` / `--tape` drive it; with neither, the built-in tap script runs (the historical title navigation), unless `VITARS_HEADLESS_NO_TAPS` is set, which runs input-free to the title screen. |
| `VITARS_HEADLESS_RENDER_FROM` | src/vitars-desktop/src/retail.rs | - `VITARS_HEADLESS_RENDER_FROM` - begin RENDERING at this frame while still WRITING only inside the shot window (default: `SHOT_FROM`, i.e. the two coincide as before). |
| `VITARS_HEADLESS_SHOT_EVERY` | src/vitars-desktop/src/retail.rs | - `VITARS_HEADLESS_SHOT_EVERY` - also write `<shot_dir>/fNNNNNN.png` every N display flips, so one run shows the whole boot SEQUENCE rather than only its last frame. |
| `VITARS_HEADLESS_SHOT_FROM` | src/vitars-desktop/src/retail.rs | - `VITARS_HEADLESS_SHOT_FROM` / `VITARS_HEADLESS_SHOT_TO` - restrict those shots to an inclusive frame window (default: the whole run). |
| `VITARS_HEADLESS_SHOT_TO` | src/vitars-desktop/src/retail.rs | - `VITARS_HEADLESS_SHOT_FROM` / `VITARS_HEADLESS_SHOT_TO` - restrict those shots to an inclusive frame window (default: the whole run). |
| `VITARS_HEADLESS_TIMING` | src/vitars-desktop/src/retail.rs | - `VITARS_HEADLESS_TIMING` - report per-frame GUEST cost (the emulated CPU work behind one display flip) and the GPU cost of rendering the final captured scene. |
| `VITARS_HEAP_OWNERS` | src/vitars-core/src/host/snapshot_cache.rs | On the desktop browser its heap owner ledger (`VITARS_HEAP_OWNERS`) put **232 MB** of the Rust heap in texture snapshots, against a frame that binds ~54-90 MB of texture. |
| `VITARS_HEAP_TRACE` | src/vitars-platform/src/heap.rs | # The large-allocation ledger (`VITARS_HEAP_TRACE=<min MB>`, native only)  The two counters say HOW MUCH is held and never WHO holds it, and a renderer whose named caches add up to 200 MB under a 2,400 MB live figure has 2,200 MB of holders nobody can name from a cache line. |
| `VITARS_HOLD_BUTTONS` | src/vitars-native/tests/retail_boot_probe.rs | A minimal host world: a monotonic clock advancing one 60Hz tick per poll, no input, deterministic zero randomness. |
| `VITARS_HOLD_FROM` | src/vitars-native/tests/retail_boot_probe.rs | A minimal host world: a monotonic clock advancing one 60Hz tick per poll, no input, deterministic zero randomness. |
| `VITARS_HOLD_MEM` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_HOLD_TOUCH` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_HOME` | src/vitars-desktop/src/library.rs | - |
| `VITARS_HOSTCALL_WATCH` | src/vitars-core/src/hle/dispatch.rs | `VITARS_HOSTCALL_WATCH=<hex addr>[,<hex addr>...]` - print every host call that passes one of these guest addresses in any of its first four arguments. |
| `VITARS_HOST_WRITE_WATCH` | src/vitars-core/src/memory/memory.rs | `VITARS_HOST_WRITE_WATCH=<hex addr>[,...]`: report every write a HOST CALL makes to one of those guest addresses, with the bytes and the guest return address that asked for it. |
| `VITARS_INGEST_DEBUG` | src/vitars-package/src/filesdb.rs | Resolve every non-directory node to its full '/'-separated path (no leading slash), e.g. `"sce_module/libc.suprx"`. |
| `VITARS_INLINE_IMPORTS` | src/vitars-dynarmic/src/engine.rs | Whether Continue imports dispatch and redirects jump inside the SVC callback, without a JIT exit per import or redirect (`VITARS_INLINE_IMPORTS=0` is the arm back to exiting on every import and redirect). |
| `VITARS_INPLACE_COMPARE` | src/vitars-core/src/host/resolve.rs | `VITARS_INPLACE_COMPARE=0`: skip the in-place compare of a dirty snapshot range (see `get_or_read_vertices`) - the negative control for its exactness. |
| `VITARS_INSTANCED_MEMO` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_INSTANCED_MEMO=0` - the negative control for the instanced expansion memo, which re-reads and re-expands every frame the way it did before. |
| `VITARS_INTERNAL_RESOLUTION` | src/vitars-gpu/src/vulkan/gxm/tests/host_draw_tests.rs | Internal resolution 2x: the chain's final pass renders at twice the guest extent and box-resolves back, so a diagonal edge gains intermediate texels the native pass cannot spell, at the guest readback size. |
| `VITARS_IO_BANDWIDTH_KIBPS` | src/vitars-core/src/hle/io/iofilemgr.rs | Modelled sequential read bandwidth, in KiB per second (`VITARS_IO_BANDWIDTH_KIBPS`; `0` disables the model entirely). |
| `VITARS_IO_JOURNAL_FULL` | src/vitars-core/src/hle/io/files.rs | `VITARS_IO_JOURNAL_FULL=1`: every read also carries a hash of ALL its bytes. |
| `VITARS_IO_PARK_THRESHOLD_US` | src/vitars-core/src/hle/io/iofilemgr.rs | Every knob below (`VITARS_IO_BANDWIDTH_KIBPS`, `VITARS_IO_REQUEST_US`, `VITARS_IO_PARK_THRESHOLD_US`) used to read `std::env::var` directly, which a host embedder supplying knobs through its own table cannot set - so the whole storage model was UNCONFIGURABLE there, and an A/B against it silently ran a single arm [[vitars-a-verdict-over-a-broken-key-is-void]]. |
| `VITARS_IO_REQUEST_US` | src/vitars-core/src/hle/io/iofilemgr.rs | Fixed per-request cost in microseconds (`VITARS_IO_REQUEST_US`): the command round-trip a read pays whatever its size, so a stream of small reads is not free either. |
| `VITARS_IO_WALL_FLOOR` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_IO_WALL_FLOOR` (default on): the wall-clock floor that advances the game clock advances the storage clock too - see `VitaState::wall_floor_tick`. |
| `VITARS_JPEG_BENCH` | src/vitars-core/src/hle/media/jpeg.rs | `VITARS_JPEG_BENCH=<path to a .jpg>` selects the image. |
| `VITARS_LATE_RETIRE_SUPERSEDED` | src/vitars-core/src/capture/capture.rs | `VITARS_LATE_RETIRE_SUPERSEDED=0`: the arm back for [`Capture::retire_oldest_untaken_frame`] - retire every resolved scene of an old untaken frame and keep every pending one. |
| `VITARS_LINK_NO_BODY_MEMO` | src/vitars-shader/src/link/mod.rs | A stage body's WGSL text, emitted once per distinct program blob and emission epoch: the text is a function of the program and the standing arms, and a title links each program into many pairs (22% of a link was this emission, repeated for every pair). |
| `VITARS_LINK_NO_MEMO` | src/vitars-shader/src/link/mod.rs | - |
| `VITARS_LINK_NO_RC_MEMO` | src/vitars-shader/src/link/mod.rs | A program's recompile, done once per distinct blob and emission epoch. |
| `VITARS_LINK_OLD_F16` | src/vitars-shader/src/link/emit.rs | Whether `expr` can only ever hold a value that is ALREADY exactly a 16-bit float, so the store rounding it would round nothing. |
| `VITARS_LINK_OLD_PARSE` | src/vitars-shader/src/link/emit.rs | Split `line` into the store it performs, if it is one of the recognised shapes, and the right-hand text that store did not account for. |
| `VITARS_LINK_OLD_REWRITE` | src/vitars-shader/src/link/emit.rs | [`rewrite_half_line`] appended to `out` - and a line with nothing to rewrite (no kept store, no half read at all) appended AS IS, with no allocation: most lines of a module. |
| `VITARS_LINK_OLD_STRAY` | src/vitars-shader/src/link/emit.rs | Every bank subscript in `text`: `Ok` names a register, `Err` a bank subscripted by something that is not a literal and therefore reaches anywhere in it. |
| `VITARS_LINK_PROFILE` | src/vitars-shader/src/link/mod.rs | `VITARS_LINK_PROFILE=1`: cumulative microseconds per link phase - `[recompile both, interface+plans, emit bodies, assemble module, post-passes]`. |
| `VITARS_LINK_VAR_ADDEND` | src/vitars-core/src/kernel/link.rs | `VITARS_LINK_VAR_ADDEND=0` drops it, as the linker did before 2026-09-28: an A/B arm. |
| `VITARS_LOG` | src/vitars-desktop/src/log.rs | Not a startup constant: the shell applies a title's knobs when the title starts, so a `VITARS_LOG` typed into the advanced settings box has not been set yet when the subscriber is installed. |
| `VITARS_MAIN_EXEC` | src/vitars-native/tests/dump_segment.rs | - |
| `VITARS_MAX_FRAMES` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_MAX_ROUNDS` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_MEM_CHANGE_WATCH` | src/vitars-core/src/memory/state_mem_windows.rs | `VITARS_MEM_CHANGE_WATCH=<hex addr>:<bytes>[,...]`: at every scene end, report each range whose bytes differ from the last look - the frame and the new head bytes. |
| `VITARS_MEM_DUMP` | src/vitars-core/src/memory/state_mem_windows.rs | `VITARS_MEM_DUMP=<hex addr>:<bytes>[,...]`: write those guest byte ranges to `mem-<addr>.bin` in the working directory, once, at the first END SCENE or window-bearing draw of the display frame named by `VITARS_MEM_DUMP_AT` (or immediately if that is unset). |
| `VITARS_MEM_DUMP_AT` | src/vitars-core/src/memory/state_mem_windows.rs | `VITARS_MEM_DUMP=<hex addr>:<bytes>[,...]`: write those guest byte ranges to `mem-<addr>.bin` in the working directory, once, at the first END SCENE or window-bearing draw of the display frame named by `VITARS_MEM_DUMP_AT` (or immediately if that is unset). |
| `VITARS_MEM_FIND` | src/vitars-core/src/memory/state_mem_windows.rs | The browser has its own (`VITARS_MEM_FIND`); this is the desktop's. |
| `VITARS_MEM_SCAN` | src/vitars-core/src/memory/state_mem_windows.rs | `VITARS_MEM_SCAN=<frame>:<hex word>[,<hex word>...]`: at the first scene end at or after `frame`, list every 4-aligned guest address holding each word (64 at most each). |
| `VITARS_MEM_WINDOW_FROM_TARGET` | src/vitars-platform/src/gpu.rs | `VITARS_MEM_WINDOW_FROM_TARGET=0`: the arm back to a shader memory window that reads the guest's bytes even where this frame rendered a 64-bit target - see `GxmRenderer::fill_windows_from_raw_targets`. |
| `VITARS_MEM_WINDOW_SKIP_COVERED` | src/vitars-platform/src/gpu.rs | `VITARS_MEM_WINDOW_SKIP_COVERED=0`: the arm back to reading, copying and uploading every byte of a memory window the GPU then fills from a raw target (see [`raw_window_fill_cover`]). |
| `VITARS_MOVIE` | src/vitars-core/src/hle/media/video.rs | Where the test puts things in that region. |
| `VITARS_MOVIE_AUDIO_BACKLOG` | src/vitars-core/src/hle/media/video.rs | `VITARS_MOVIE_AUDIO_BACKLOG=<frames>` overrides it; `24` is the old cap, the A/B arm. |
| `VITARS_MOVIE_DUMP_DIR` | src/vitars-core/src/hle/media/avcdec.rs | `VITARS_MOVIE_DUMP_DIR=<dir>` writes every `VITARS_MOVIE_DUMP_EVERY`th picture (default 30) as `movie-<n>.png`, converted out of the surface the guest was just given - so it is the guest's bytes that are looked at, not the decoder's. |
| `VITARS_MOVIE_DUMP_EVERY` | src/vitars-core/src/hle/media/avcdec.rs | `VITARS_MOVIE_DUMP_DIR=<dir>` writes every `VITARS_MOVIE_DUMP_EVERY`th picture (default 30) as `movie-<n>.png`, converted out of the surface the guest was just given - so it is the guest's bytes that are looked at, not the decoder's. |
| `VITARS_MOVIE_PICTURE_HASH` | src/vitars-core/src/hle/media/avcdec.rs | `VITARS_MOVIE_PICTURE_HASH=1` prints one line per picture: which picture it is, its shape, and a hash of the exact bytes the guest's buffer now holds. |
| `VITARS_MOVIE_SUBSTITUTE` | src/vitars-core/src/hle/media/video.rs | OPEN A DIFFERENT MOVIE THAN THE TITLE ASKED FOR (`VITARS_MOVIE_SUBSTITUTE=app0:Data/Movie/SOMETHING.mp4`). |
| `VITARS_MP4_AUDIO` | src/vitars-core/src/hle/media/video.rs | `VITARS_MP4_AUDIO=0` withholds audio, which is the A/B arm for any title whose demux behaves differently once a second stream appears. |
| `VITARS_MP4_AUDIO_READ_AHEAD_MS` | src/vitars-core/src/hle/media/video.rs | `VITARS_MP4_AUDIO_READ_AHEAD_MS` overrides it. |
| `VITARS_MP4_GUEST_IO_KB` | src/vitars-core/src/hle/media/video.rs | `VITARS_MP4_GUEST_IO_KB` overrides it. |
| `VITARS_MP4_GUEST_OPS` | src/vitars-core/src/hle/media/video.rs | The body of [`mp4_open_file`], as a plain function so it can use guard clauses. |
| `VITARS_MP4_READ_AHEAD_MS` | src/vitars-core/src/hle/media/video.rs | [`READ_AHEAD_US`], or `VITARS_MP4_READ_AHEAD_MS` - the arm for a player that keeps its own clock and wants a deeper prebuffer than two frames. |
| `VITARS_MP4_UNITS` | src/vitars-core/src/hle/media/video.rs | `VITARS_MP4_UNITS=none`: never return an access unit. |
| `VITARS_MSAA` | src/vitars-frontend/src/settings.rs | The `VITARS_*` map a run of these settings is configured with: the base set, then the checkbox-backed knobs, then the person's own knobs LAST so the advanced box can override anything. |
| `VITARS_NAME` | src/vitars-desktop/src/shell.rs | - |
| `VITARS_NGS_BLOCK_STATE` | src/vitars-core/src/hle/media/ngs.rs | SceInt32 sceNgsVoiceSetParamsBlock(SceNgsHVoice voice, const SceNgsModuleParamHeader *pParamData, SceUInt32 uSize, SceInt32 *pnErrorCount)  Apply a whole block of module parameters in one call - the batch form of lock / write / [`voice_unlock_params`], and the form this title's music path uses. |
| `VITARS_NGS_CB_SYNC` | src/vitars-core/src/hle/media/sce_audio.rs | Whether `sceAudioOutOutput` runs the NGS callbacks its mix raised on its own thread before returning (the device's order) - see [`out_output`]. |
| `VITARS_NGS_VOICE_HANDLE_MEMO` | src/vitars-core/src/hle/media/ngs.rs | SceInt32 sceNgsSystemRelease(SceNgsHSynSystem system): every rack goes with the system, so every voice stops - see [`rack_release`]. |
| `VITARS_NGS_VOICE_PEAKS` | src/vitars-core/src/hle/media/at9.rs | `VITARS_NGS_VOICE_PEAKS=1`: keep every voice's lifetime source peak and RMS and report the loudest at exit (`mix_report`). |
| `VITARS_NGS_VOICE_RAW` | src/vitars-core/src/hle/media/at9.rs | `VITARS_NGS_VOICE_RAW=<base>`: every voice's decoded grain, BEFORE any gain, appended to `<base>.<handle>.<channels>ch.raw` as s16le at the port rate, plus one line per voice per grain in `<base>.csv` - `grain,voice,rms,gain` - so a voice's loudness can be read against TIME (the raw files hold only the grains it played). |
| `VITARS_NGS_ZERO_LEVEL` | src/vitars-core/src/hle/media/at9.rs | A level of exactly 0.0 is a field the title never wrote, so unity stands (`VITARS_NGS_ZERO_LEVEL=silent` restores taking it literally). |
| `VITARS_NID_DIGEST` | src/vitars-core/src/host/env.rs | Inert (and untouched) unless `VITARS_NID_DIGEST` asked for it. |
| `VITARS_NO_BC` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | It matters most on the device that needs it most: a phone GPU with no BC support decodes every compressed guest texture on the CPU [[vitars-phone-gpu-has-no-bc]], and MEASURED on a retail golf title under that rig (`VITARS_NO_BC=1`) the BC families are **95.9 MB of the run's 270.5 MB of texture decode**. |
| `VITARS_NO_NGS_MIX` | src/vitars-core/src/hle/media/sce_audio.rs | `VITARS_NO_NGS_MIX`: skip the NGS decode-and-mix entirely, leaving the guest's output buffer as it found it (silent). |
| `VITARS_PACKED_CACHE_MB` | src/vitars-gpu/src/gxm/caches.rs | `VITARS_PACKED_CACHE_MB` sets it; `=0` removes the byte bound entirely, which is the arm back to the entry cap alone. |
| `VITARS_PARALLEL_PIPELINES` | src/vitars-gpu/src/gpu_state.rs | A frame's new pipelines are built on several threads ahead of the encode - see `GxmRenderer::prebuild_pipelines`. |
| `VITARS_PATCH_STUBS` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_PAUSE_ON_BLUR` | src/vitars-desktop/src/retail.rs | Run the retail title in `dir` in a live window until the window closes or the guest exits. |
| `VITARS_PEEK` | src/vitars-desktop/src/retail.rs | `VITARS_PEEK=<hex addr>[/<dec off>]*:<len>[,...]`: hex-dump guest memory at the END of a headless run, as words with their addresses. |
| `VITARS_PERF` | src/vitars-core/src/capture/perf.rs | Is phase timing on (`VITARS_PERF`)? |
| `VITARS_PERF_FROM` | src/vitars-desktop/src/retail.rs | `VITARS_PERF_FROM=<frame>`: reset the profilers when the guest reaches this frame, so the exit report covers gameplay and not the boot. |
| `VITARS_PIPELINE_CACHE` | src/vitars-gpu/src/vulkan/gxm/driver_cache.rs | Create the renderer's driver pipeline cache, loading the persisted data in `cache_dir` where one is given and the knob allows it. |
| `VITARS_PIPE_LOG` | src/vitars-gpu/src/gxm/gxp_types.rs | `VITARS_PIPE_LOG=1`: one status line per pipeline built - the frame, the pair, and the baked state it was built under (format, samples, cull, vertex layout, raster = depth, stencil, blend). |
| `VITARS_PIXEL_TRACE` | src/vitars-core/src/gpu/software_rasterizer/scene.rs | Draw one scene onto an EXISTING framebuffer and depth buffer, composing with whatever is already there. |
| `VITARS_PKG` | src/vitars-package/src/stream.rs | A pkg's item table, read over a source that only ever hands out RANGES (`VITARS_PKG=<file>`): every item name resolves, and the names come out of the one batched read the same as they do one at a time. |
| `VITARS_POISON_UNRESOLVED_VARS` | src/vitars-core/src/kernel/link.rs | - |
| `VITARS_POKE` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_POOL_SMALL_BUFFERS` | src/vitars-gpu/src/gxm/buffers.rs | A buffer of exactly this size and usage, if one is waiting. |
| `VITARS_PREPARE_SPLIT` | src/vitars-gpu/src/gxm/prepare.rs | `VITARS_PREPARE_SPLIT=1` asks for them. |
| `VITARS_PREPOKE` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_PRESENT_FILTER` | src/vitars-frontend/src/settings.rs | - |
| `VITARS_PRESENT_PIPELINE` | src/vitars-android/src/lib.rs | `VITARS_PRESENT_PIPELINE=0` presents synchronously on the render thread, exactly as before the pipeline; unset pipelines one eligible-scene Vulkan frame behind the guest, so the build, record, submit and present quad overlap the next guest frame at the cost of one frame of latency. |
| `VITARS_PSARC` | src/vitars-core/src/hle/io/psarc.rs | Read a REAL archive: `VITARS_PSARC=<path to a .psarc>`, optionally `VITARS_PSARC_FILE=<a path inside it>` to dump the head of one entry. |
| `VITARS_PSARC_FILE` | src/vitars-core/src/hle/io/psarc.rs | Read a REAL archive: `VITARS_PSARC=<path to a .psarc>`, optionally `VITARS_PSARC_FILE=<a path inside it>` to dump the head of one entry. |
| `VITARS_PVRTC_DECODE` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | # Why the slow path is kept reachable `VITARS_PVRTC_DECODE=per-texel` forces every PVRTC texture through [`crate::pvrtc::texel`], the oracle the whole-image pass was written against. |
| `VITARS_QUANTUM_CPU_US` | src/vitars-core/src/host/env.rs | [`QUANTUM_CPU_US`], overridable per-run by `VITARS_QUANTUM_CPU_US` (the knob exists to take the calibration measurement and to A/B it; 0 restores the pre-calibration behaviour of a game clock that only moves on a flip or an idle). |
| `VITARS_QUANTUM_FUEL` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_RAW_WORD_VIEW` | src/vitars-gpu/src/gpu_state.rs | Whether a sampler reading one 32-bit word of a raw 64-bit surface as a double-width texture is bound to that word view (see the pass encoder). |
| `VITARS_REACH_MEMO` | src/vitars-shader/src/reach.rs | `VITARS_REACH_MEMO=0` walks the program for every draw, the arm back from the answer memo in [`per_draw_extents`]. |
| `VITARS_REGION_CLIP_SCENE` | src/vitars-core/src/hle/gxm/handlers/scene.rs | - |
| `VITARS_RENDERER` | src/vitars-android/src/gfx.rs | Unset or the exact value `refounded` selects the refounded Vulkan renderer as the Android default where direct Vulkan presentation is on. The exact value `proven`, and any typo, opts out to the old direct-Vulkan renderer. Where the proven renderer runs after the exact `refounded` value, its shadow judge extracts and tallies submitted guest chains and draws nothing. |
| `VITARS_REQUIRE_VULKAN` | src/vitars-gpu/src/vulkan/gxm/tests/mod.rs | Whether `VITARS_REQUIRE_VULKAN` asks the gate to fail rather than skip where no Vulkan device opens: set to anything but an off spelling (`0`, `false`, `no`, `off`), as the knob flags spell it. |
| `VITARS_RESIDENT_COMPACT_EARLY` | src/vitars-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITARS_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITARS_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITARS_ARENA_TRIM` (drop idle trailing pass arenas), `VITARS_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITARS_RESIDENT_GEOM` | src/vitars-gpu/src/gxm/gxp_types.rs | `VITARS_RESIDENT_GEOM=0` is the A/B arm. |
| `VITARS_RESIDENT_GEOM_MB` | src/vitars-gpu/src/gxm/gxp_types.rs | The byte budget for each of the two heaps (`VITARS_RESIDENT_GEOM_MB`, per heap). |
| `VITARS_RESIDENT_IDLE_FRAMES` | src/vitars-gpu/src/gxm/resident.rs | FORGET THE SLICES NO DRAW HAS BOUND FOR `idle` FRAMES - their `Arc`s are RUST MEMORY, and nothing else ever releases it until the GPU heap fills. |
| `VITARS_RESOLVE_CHUNK` | src/vitars-core/src/host/resolve.rs | `VITARS_RESOLVE_CHUNK=<draws>`: how many draws the RESOLVER reads per hold of the snapshot lock (default 16); `0` holds it for the whole job, which is what this did before. |
| `VITARS_ROUNDS_PER_FRAME` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_RTT_BG_CACHE` | src/vitars-gpu/src/gpu_state.rs | `VITARS_RTT_BG_CACHE=0` restores the OLD behaviour: a sampler bind group naming a render target is rebuilt every frame instead of being keyed by `rtt_epoch`. |
| `VITARS_RTT_CLEAR_PROBE` | src/vitars-gpu/src/gxm/chain.rs | - |
| `VITARS_RTT_GAMMA_BY_TEXTURE` | src/vitars-gpu/src/gpu_state.rs | Whether a sampler over a GAMMA-CORRECT render target decodes by the TEXTURE's own gamma mode (the default) rather than always - see the `Bind::RenderedLinear` arm of `make_sampler_bg`. |
| `VITARS_RTT_PROBE_FIND` | src/vitars-core/src/gpu/rtt_writeback.rs | TEMPORARY TELEMETRY (`VITARS_RTT_PROBE_FIND=<rrggbb>[+<rrggbb>...]`): name every written-back target that CONTAINS one of those colours - with the first pixel found, how many match, and the frame. |
| `VITARS_RTT_PROBE_LOG` | src/vitars-core/src/gpu/rtt_writeback.rs | TEMPORARY TELEMETRY (`VITARS_RTT_PROBE_LOG=1`): print every written-back target's texel(24,1) EVERY frame, not once. |
| `VITARS_RTT_SELF_WINDOW` | src/vitars-gpu/src/gpu_state.rs | `VITARS_RTT_SELF_WINDOW=0` is the arm back for a draw sampling a window of the target its own pass is writing - see the self-window block in `encode_chain`. |
| `VITARS_RTT_SELF_WINDOW_SCENE_START` | src/vitars-gpu/src/gpu_state.rs | Whether a self window lying under its reader's own pixels is filled from the attachment as the pass found it (the tile GPU's answer) rather than as the earlier draws left it - see the self-window block in `encode_chain`. |
| `VITARS_RTT_STALE_EXTENT` | src/vitars-gpu/src/gpu_state.rs | Whether a held render target is refused as a sampler source when this frame has written its address at a DIFFERENT extent (see the `live_extents` rule in the pass encoder). |
| `VITARS_RTT_SUBRECT` | src/vitars-gpu/src/gpu_state.rs | Whether a sampler naming a SUB-RECTANGLE of a rendered target (an interior address with the target's own pitch) gets that window rather than the whole target - see `encode_pass`. |
| `VITARS_RTT_SUBRECT_HELD` | src/vitars-gpu/src/gpu_state.rs | Whether the sub-rectangle rule also covers a texture at a target's BASE address that is smaller than the target, and a target held from an EARLIER frame - see `encode_pass`. |
| `VITARS_RTT_SUBRECT_HELD_INTERIOR` | src/vitars-gpu/src/gpu_state.rs | Whether an INTERIOR window of a render target held from an earlier frame is sampled from that target (`VITARS_RTT_SUBRECT_HELD_INTERIOR=1`), rather than left to the guest's bytes. |
| `VITARS_RTT_WRITEBACK_FLOAT` | src/vitars-core/src/gpu/rtt_writeback.rs | The guest's bytes per pixel for a colour format this writeback can produce, or `None` for one it cannot. |
| `VITARS_SAMPLER_NARROW` | src/vitars-core/src/hle/gxm/state_gxm_bind.rs | `VITARS_SAMPLER_NARROW=0` cleared the mask suspect while the draw kept failing, so the remaining question is only answerable by the BYTES. |
| `VITARS_SCAN_WORD` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_SCENE_LIMIT` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_SCHED_CORES` | src/vitars-core/src/kernel/sched.rs | `VITARS_SCHED_CORES=<n>`: cap the baton to the top `n` runnable PRIORITIES, as the console's core count would. |
| `VITARS_SCHED_RR` | src/vitars-core/src/kernel/sched.rs | `VITARS_SCHED_RR=1`: round-robin every runnable thread, ignoring priority. |
| `VITARS_SCHED_TRACE` | src/vitars-core/src/kernel/sched.rs | `VITARS_SCHED_TRACE=<from>-<to>` (display frames, inclusive): print one line per scheduling transition inside that window - every pick, every block WITH WHAT IT IS WAITING ON, every wake, and every idle clock jump, each stamped with the frame and the virtual clock. |
| `VITARS_SEMA_TRAIL` | src/vitars-core/src/kernel/sce_sync.rs | `VITARS_SEMA_TRAIL=<uid>[,<uid>...]` (hex with `0x`, else decimal): when a thread PARKS on one of these semaphores, print the plausible saved return addresses on its stack. |
| `VITARS_SET_EVF` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_SHELL_MENU_AT` | src/vitars-desktop/src/shell.rs | `VITARS_SHELL_SHOT=<png>` (+ `VITARS_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITARS_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITARS_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITARS_SHELL_SCREEN` | src/vitars-desktop/src/shell.rs | `VITARS_SHELL_SHOT=<png>` (+ `VITARS_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITARS_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITARS_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITARS_SHELL_SHOT` | src/vitars-desktop/src/shell.rs | `VITARS_SHELL_SHOT=<png>` (+ `VITARS_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITARS_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITARS_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITARS_SHELL_SHOT_AT` | src/vitars-desktop/src/shell.rs | `VITARS_SHELL_SHOT=<png>` (+ `VITARS_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITARS_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITARS_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITARS_SHOT_DIR` | src/vitars-native/tests/retail_boot_probe.rs | Read and format one watched value from current guest memory. |
| `VITARS_SHOT_LAST` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_SIGNATURE` | src/vitars-android/src/lib.rs | No determinism signature unless asked: folding hashes every retired scene's geometry, and nothing on Android reads it. |
| `VITARS_SIGNATURE_EVERY` | src/vitars-desktop/src/retail.rs | `VITARS_SIGNATURE_EVERY=<n>`: print the RUNNING determinism signature every `n` frames, as `sigtrace f<frame> <hash>` (see [`RetailGuest::trace_signature`]). |
| `VITARS_SLOW_PAIRS` | src/vitars-shader/tests/corpus/profile.rs | ```text VITARS_SLOW_PAIRS=<dir> VITARS_LINK_PROFILE=1 \ cargo test --release -p vitars-shader --test corpus -- --ignored --nocapture profile_slow_pairs ``` |
| `VITARS_SMP` | src/vitars-desktop/src/shell.rs | A caller's own `VITARS_SMP` in the process environment is an explicit opt-in (a rig, a scripted run) and wins over the settings toggle, as it did before the toggle named the knob in both arms; the advanced knobs box, being the person's own record, still wins over both. |
| `VITARS_SMP_ASYNC_RESOLVE` | src/vitars-core/src/host/state_resolve.rs | Called by the presenting worker (`VITARS_SMP_ASYNC_RESOLVE`) with the boundary the guest's flip left (see [`Self::resolve_at_flip`]). |
| `VITARS_SMP_DEFER_TEXTURES` | src/vitars-core/src/host/resolve.rs | ON whenever a resolver or a stamp prover is attached (`VITARS_SMP_DEFER_TEXTURES=0` is the arm back), and only on the recompiled path (the fixed-function material reads the list at the draw). |
| `VITARS_SMP_FORWARD` | src/vitars-core/src/hle/dispatch.rs | `VITARS_SMP_FORWARD` still wins - it is the bisection override. |
| `VITARS_SMP_GUEST_SLOW` | src/vitars-core/src/capture/perf.rs | The SMP guest workers' `VITARS_SMP_GUEST_SLOW` spin scales each guest slice; with this set, the time a slice spent in the GXM capture (`record_draw`, the deferred-geometry resolve) is left out of what is scaled - it runs at desktop speed while the guest runs phone-slow, which is what moving that work OFF the guest thread would buy the chain. |
| `VITARS_SMP_SLOW_EXCLUDE_GXM` | src/vitars-core/src/capture/perf.rs | `VITARS_SMP_SLOW_EXCLUDE_GXM=1` - a MEASUREMENT RIG for the phone proxy only. |
| `VITARS_SNAPSHOT_BUDGET_MB` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_SNAPSHOT_BUDGET_MB` overrides it; `=192` is the arm back to the old default. |
| `VITARS_SOFTWARE` | src/vitars-desktop/src/retail.rs | - |
| `VITARS_SSAA` | src/vitars-gpu/src/gxm/pass_timestamps.rs | This antialiases the geometric aliasing of a heavily-tessellated distant mesh (many sub-pixel triangles per final pixel) and coincident-panel z-fighting - the vehicle-speckle a 1x render shows - and mirrors the software oracle's `VITARS_SSAA` / `Framebuffer::downsampled` so both paths stay in lockstep. |
| `VITARS_STAGING_TRIM` | src/vitars-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITARS_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITARS_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITARS_ARENA_TRIM` (drop idle trailing pass arenas), `VITARS_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITARS_STALL_CHUNK` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_STALL_WAKE` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_STALL_WATCHDOG` | src/vitars-native/src/watchdog.rs | The configured stall budget in seconds, from `VITARS_STALL_WATCHDOG`. |
| `VITARS_STALL_WAVES` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_STAMP_COMPARE` | src/vitars-android/src/lib.rs | `VITARS_STAMP_COMPARE=0` is the compare's own arm back: the prover then proves from stamps alone and every miss is the ladder's, as before the compare. |
| `VITARS_STAMP_PROVER` | src/vitars-android/src/lib.rs | Spawn the stamp prover for a scheduler about to be installed, unless `VITARS_STAMP_PROVER=0`. |
| `VITARS_STAMP_VERIFY` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_STAMP_VERIFY=1` - see the check in `TextureSnapshots::get_or_read`. |
| `VITARS_STRICT_DRAWS` | src/vitars-core/src/gpu/software_rasterizer/builder.rs | `VITARS_STRICT_DRAWS`: turn any dropped draw into a hard failure instead of a report. |
| `VITARS_SUBRECT_POOL` | src/vitars-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITARS_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITARS_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITARS_ARENA_TRIM` (drop idle trailing pass arenas), `VITARS_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITARS_SURFACE_STATS` | src/vitars-gpu/src/vulkan/gxm/mod.rs | Submitted chains so far: with `VITARS_SURFACE_STATS=1` every thirtieth carries the per-scene surface-statistics diagnostic (see `surface_stats`), so a black frame's first zero pass is named in a diagnostic run. |
| `VITARS_SW_CHAIN` | src/vitars-native/src/wgpu_render.rs | The GPU counterpart of the software rasterizer's `VITARS_SW_CHAIN`. |
| `VITARS_SW_CHAIN_DIR` | src/vitars-core/src/gpu/software_rasterizer/scene.rs | - |
| `VITARS_SW_POST` | src/vitars-core/src/gpu/software_rasterizer/scene.rs | - |
| `VITARS_SYNC_RESOLVE_ASYNC` | src/vitars-core/src/host/resolve.rs | `VITARS_SYNC_RESOLVE_ASYNC=0` - the arm back to reading a sync point's geometry inline under the host lock. |
| `VITARS_SYSTEM_FONT` | src/vitars-core/src/font/system.rs | The resolved substitute: its bytes and a human-readable account of where they came from. |
| `VITARS_TEXENC_SHRINK_SCRATCH` | src/vitars-gpu/src/texenc.rs | [[vitars-never-trade-quality]] Whether a texture the kept LARGEST-SEEN scratch cannot fit is given a scratch sized for itself instead of being refused to the CPU (`VITARS_TEXENC_SHRINK_SCRATCH=0` is the arm back). |
| `VITARS_TEXTURE_ANISOTROPY` | src/vitars-frontend/src/settings.rs | The `VITARS_*` map a run of these settings is configured with: the base set, then the checkbox-backed knobs, then the person's own knobs LAST so the advanced box can override anything. |
| `VITARS_TEXTURE_CHECK` | src/vitars-core/src/host/snapshot_cache.rs | How a retained texture snapshot is re-validated (`VITARS_TEXTURE_CHECK`): `scene` (default, exact), `frame` (faster, not exact) or `bytes` (exact, slower, ignores the guest-store stamps - the A/B that falsifies them). |
| `VITARS_TEX_CACHE_MB` | src/vitars-platform/src/gpu.rs | The texture-cache budget in bytes: [`GAME_RESIDENT_CEILING_MB`] unless `VITARS_TEX_CACHE_MB` overrides it. |
| `VITARS_TEX_COMPRESS` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | ON, and the only reason to set `VITARS_TEX_COMPRESS=0` is to A/B against the plain decode. |
| `VITARS_TEX_DIRTY_CENSUS` | src/vitars-core/src/host/snapshot_cache.rs | HOW MUCH OF A TEXTURE THE GUEST ACTUALLY TOUCHED, when the dirty map says it touched SOMETHING (`VITARS_TEX_DIRTY_CENSUS=1`). |
| `VITARS_TEX_ENCODE_BUDGET_MS` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | `VITARS_TEX_ENCODE_BUDGET_MS` (default 2.0; `0` removes the budget and restores the pre-2026-09-12 behaviour, which is the arm to A/B against). |
| `VITARS_TEX_ENCODE_DEFER` | src/vitars-gpu/src/gpu_state.rs | A TEXTURE'S ETC2 ENCODE IS SPREAD OVER LATER FRAMES, AND THE FRAME THAT BINDS IT DRAWS THE EXACT DECODE MEANWHILE - see `texenc::Transcoder::run_deferred`. |
| `VITARS_TEX_ENCODE_DEFER_UNITS` | src/vitars-gpu/src/gpu_state.rs | Block WORK UNITS the deferred encoder spends per frame (`VITARS_TEX_ENCODE_DEFER_UNITS`): an RGB block is one, an RGBA block two. |
| `VITARS_TEX_ENCODE_RESUME` | src/vitars-core/src/gpu/software_rasterizer/texture.rs | `VITARS_TEX_ENCODE_RESUME=0` restores the OLD behaviour: an encode that starts runs to completion however long it takes. |
| `VITARS_TEX_MEMO_PER_SCENE` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_TEX_MEMO_PER_SCENE`: clear the per-binding and per-set texture memos at every scene start (the pre-cross-scene cadence) instead of keeping them and re-proving each entry on first use per scene. |
| `VITARS_TEX_PAGE_READ` | src/vitars-core/src/host/snapshots.rs | Record that this entry's bytes are current as of THIS SCENE, so a later [`GuestMemory::dirty_since`] can prove nothing has touched them. |
| `VITARS_TEX_RECENT_FRAMES` | src/vitars-gpu/src/gpu_state.rs | This returns the number of frames an entry idle-but-live is protected from the 96 MB RETENTION bound: unset = 600 (see below); `VITARS_TEX_RECENT_FRAMES=<n>` = `n` frames, and `18446744073709551615` restores the old "forever" (the rule above); `0` = the oldest rule, where anything this frame did not use was a candidate. |
| `VITARS_TEX_RETAIN_MB` | src/vitars-gpu/src/gpu_state.rs | `VITARS_TEX_RETAIN_MB` overrides it. |
| `VITARS_THREAD_TRAILS_AT` | src/vitars-core/src/host/env.rs | `VITARS_THREAD_TRAILS_AT=<frame>` - see its use in the host-call dispatch. |
| `VITARS_THREAD_TRAILS_NID` | src/vitars-core/src/host/env.rs | `VITARS_THREAD_TRAILS_NID=<hex>` - see its use in the host-call dispatch. |
| `VITARS_TRACE_BLOCKS` | src/vitars-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITARS_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITARS_HB_N=<n>`; every block entry prints the register file. |
| `VITARS_TRACE_EXIT` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_TRACE_FILE` | src/vitars-core/src/kernel/libkernel.rs | Diagnostic (`RUST_LOG=vitars::exit=debug`): when the guest calls `sceKernelExitProcess`, dump the exit code, the immediate caller (LR), and a window of the stack top. |
| `VITARS_TRACE_IO` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_TRACE_ORDER` | src/vitars-core/src/hle/dispatch.rs | Ordered-timeline trace (env `VITARS_TRACE_ORDER`): print every *meaningful* host call live, in global order, with a monotonic index and thread id. |
| `VITARS_TRACE_ORDER_FULL` | src/vitars-core/src/hle/dispatch.rs | - |
| `VITARS_UNIFORM_WATCH` | src/vitars-core/src/hle/gxm/handlers/scene.rs | `VITARS_UNIFORM_WATCH=<hex address>/<parameter name substring>[,...]`: report every `sceGxmSetUniformDataF` that lands on one of those addresses OR writes a parameter whose name matches, with the values the guest passed and the word left behind. |
| `VITARS_UV_DEBUG` | src/vitars-core/src/gpu/software_rasterizer/scene.rs | Draw one scene onto an EXISTING framebuffer and depth buffer, composing with whatever is already there. |
| `VITARS_VERTEX_INTERN` | src/vitars-core/src/host/snapshot_cache.rs | A cheap, allocation-free fingerprint of a vertex stream, for [`TextureSnapshots:: vertex_by_content`]'s lookup ONLY. |
| `VITARS_VERTEX_INTERN_USE` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_VERTEX_INTERN_USE=0` restores the OLD behaviour: a content-index hit taken on the single-stream snapshot path does NOT count as a use, so the entry that answered it is a candidate for the very next eviction. |
| `VITARS_VIDEO_HARDWARE` | src/vitars-platform/src/video.rs | A GUEST MOVIE DECODES IN SOFTWARE ON THE DESKTOP. |
| `VITARS_VIEWPORT_SCENE` | src/vitars-core/src/hle/gxm/handlers/scene.rs | - |
| `VITARS_VPK` | src/vitars-package/src/stream.rs | A homebrew VPK (`VITARS_VPK=<file>`): probed as `vpk`, imported as files + a module the loader accepts. |
| `VITARS_VSYNC` | src/vitars-android/src/gfx.rs | - |
| `VITARS_VULKAN_PRESENT` | src/vitars-android/src/gfx.rs | `VITARS_VULKAN_PRESENT=0` (the Settings toggle, off) keeps the wgpu path; unset is on, matching the Settings default, so a surface created before the run knobs land still gets Vulkan. |
| `VITARS_WARM_BY_FORMAT` | src/vitars-gpu/src/gpu_state.rs | Whether `warm_pipelines` predicts a never-encoded target's pipelines from its guest colour format (`GxmRenderer::pass_shapes_by_format`). |
| `VITARS_WARM_NEW_TARGETS` | src/vitars-gpu/src/gpu_state.rs | Whether `warm_pipelines` guesses the shape of a target with no recorded one from the offscreen arm's rule (`GxmRenderer::offscreen_shape`) instead of leaving its pipelines to a synchronous build in the encode. |
| `VITARS_WATCH_FROM` | src/vitars-native/tests/retail_boot_probe.rs | - |
| `VITARS_WATCH_MEM` | src/vitars-native/tests/retail_boot_probe.rs | Parse `VITARS_WATCH_MEM=addr:type:label,addr:type:label,...` into watches. |
| `VITARS_WATCH_STORE` | src/vitars-core/src/memory/memory.rs | This is the counterpart `VITARS_WATCH_STORE` cannot be. |
| `VITARS_WATCH_STORE_LOG` | src/vitars-core/src/capture/capture.rs | In the second case the address is stable enough to point `VITARS_WATCH_STORE_LOG` at, which is the one tool that names every guest writer of an address in a single run. |
| `VITARS_WATCH_UNIFORM_REWRITES` | src/vitars-core/src/host/resolve.rs | `VITARS_WATCH_UNIFORM_REWRITES=1`: watch every SA uniform buffer a draw read for a guest write between `sceGxmDraw` and `sceGxmEndScene` - see [`UNIFORM_WATCH`]. |
| `VITARS_WHICH_EXPORT` | src/vitars-core/src/kernel/link.rs | - |
| `VITARS_WINDOW_CENSUS` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_WINDOW_CENSUS=1`: measure the census's `slot-blank` count exactly even under the default `blank` rule, which otherwise skips the per-slot scan it needs. |
| `VITARS_WINDOW_FRAMES` | src/vitars-desktop/src/retail.rs | Run the retail title in `dir` in a live window until the window closes or the guest exits. |
| `VITARS_WINDOW_REREAD` | src/vitars-core/src/host/snapshot_cache.rs | Which windows the guest's GPU wait re-reads - see [`window_wants_reread`]. |
| `VITARS_WINDOW_SHOT` | src/vitars-desktop/src/retail.rs | `VITARS_WINDOW_SHOT_EVERY=<n>`: also save the frame every `n` guest frames, through the window's own renderer, as `f<frame>.png` in the directory of `VITARS_WINDOW_SHOT` - a scripted window run's picture sequence, for runs nobody watches. |
| `VITARS_WINDOW_SHOT_EVERY` | src/vitars-desktop/src/retail.rs | `VITARS_WINDOW_SHOT_EVERY=<n>`: also save the frame every `n` guest frames, through the window's own renderer, as `f<frame>.png` in the directory of `VITARS_WINDOW_SHOT` - a scripted window run's picture sequence, for runs nobody watches. |
| `VITARS_WINDOW_SHOT_FROM` | src/vitars-desktop/src/retail.rs | `VITARS_WINDOW_SHOT_FROM=<frame>`: the periodic shots start at this frame - a dense sequence around one moment without paying a surface readback on every frame before it. |
| `VITARS_WINDOW_SIZE` | src/vitars-desktop/src/retail.rs | `VITARS_WINDOW_SIZE=<w>x<h>`: open a window (the `--game` window or the library shell) at another size - a run sees the SCALED present a resized window does rather than the 1:1 one, and a shot rig sees a whole page. |
| `VITARS_WINDOW_WAIT` | src/vitars-core/src/host/snapshot_cache.rs | `VITARS_WINDOW_WAIT=1`: the draw-time window capture waits for a busy snapshot lock instead of reading the window uncached - see `capture_mem_windows`. |
| `VITARS_X` | src/vitars-frontend/src/settings.rs | Parse a `NAME=VALUE` per line knobs box into a map. |
| `VITARS_XML_DUMP` | src/vitars-core/src/hle/system/sce_xml.rs | `VITARS_XML_DUMP=<dir>`: write every document handed to `parse` into `<dir>` as `doc-<n>.xml`, numbered in parse order. |
| `VITARS_Y` | src/vitars-frontend/src/settings.rs | Parse a `NAME=VALUE` per line knobs box into a map. |
| `VITARS_YIELD_ELIDE` | src/vitars-core/src/host/host_calls.rs | DEFAULT ON, so `VITARS_YIELD_ELIDE=0` is the arm back to always suspending, which is what an A/B needs from ONE build. |
| `VITARS_ZLS_PROBE` | src/vitars-gpu/src/gxm/chain.rs | `VITARS_ZLS_PROBE=<hex depth address>[@<guest frame>]`: one line per pass into that depth surface - its colour target, draw count, zls bits, and what the depth hand-off did (load served, nothing saved, saved) - for the first 48 passes from that frame. |
