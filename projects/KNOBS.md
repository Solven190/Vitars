# VITASLOP_* environment knobs

GENERATED - do not edit by hand. Regenerate with:

```text
VITASLOP_BLESS_KNOBS=1 cargo test -p vitaslop-runtime --lib knobs
```

Every knob the workspace reads, with the file that reads it and the first
line of that code's own documentation. A knob read at TRANSPILE time only
takes effect when the module is built, so it must be set for the whole run,
not just the frame you care about. Trapping diagnostics can be held inert
until a chosen display frame with `VITASLOP_ARM_AT_FRAME`, which is what
makes a first-hit watchpoint usable deep inside a game instead of firing
during boot.

609 knobs.

| knob | read in | what it does |
|---|---|---|
| `VITASLOP_A` | vitaslop-frontend/src/settings.rs | - |
| `VITASLOP_AAC_DIR` | vitaslop-aac/tests/oracle.rs | The `AudioSpecificConfig` an ADTS header describes: 5 bits of object type, 4 of sample-rate index, 4 of channel configuration, then zero padding. |
| `VITASLOP_ALLOW_SOFTWARE_GPU` | vitaslop-web/src/lib.rs | Whether a run may proceed on a software rasteriser (`VITASLOP_ALLOW_SOFTWARE_GPU`). |
| `VITASLOP_AMBIENT_PROBE` | vitaslop-frontend/src/settings.rs | The knobs every run starts from. |
| `VITASLOP_ARENA_TRIM` | vitaslop-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITASLOP_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITASLOP_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITASLOP_ARENA_TRIM` (drop idle trailing pass arenas), `VITASLOP_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITASLOP_ARENA_UPLOAD_PROBE` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_ARENA_UPLOAD_PROBE=1` - time the SAME bytes through the other upload path, a handful of times, and say which is cheaper on THIS engine. |
| `VITASLOP_ARM_AT_FRAME` | vitaslop-native/src/threaded.rs | Linear-memory offset of the "diagnostics armed" word, when this build was transpiled with `VITASLOP_ARM_AT_FRAME` (see [`vitaslop_transpiler::arm_at_frame`]). |
| `VITASLOP_ARM_FUNC` | vitaslop-native/tests/homebrew_memcpy.rs | Scratch window well past the code: `[SRC, SRC+WIN)` and `[DST, DST+WIN)`. |
| `VITASLOP_ASYNC_PIPELINES` | vitaslop-gpu/src/gpu_state.rs | >>> PIPELINES ARE STARTED ASYNC, AHEAD OF THE FRAME THAT DRAWS THEM - see >>> `GxmRenderer::warm_pipelines`. |
| `VITASLOP_AT9_DIR` | vitaslop-atrac9/tests/oracle.rs | Decode a whole AT9 payload the way a superframe consumer does: for each superframe, decode every packed frame, advancing by each frame's byte count. |
| `VITASLOP_AUDIO_MUTE` | vitaslop-desktop/src/session.rs | - |
| `VITASLOP_AUDIO_RAW` | vitaslop-runtime/src/vita/audio.rs | Append one grain of a port's PCM to that port's raw-s16le capture file, if `VITASLOP_AUDIO_RAW` names a base path. |
| `VITASLOP_AUDIO_SCHEDULE` | vitaslop-runtime/src/vita/audio.rs | Whether `sceAudioOutOutput` paces by the port's play-out schedule (the default) - see [`out_output`]. |
| `VITASLOP_AUDIO_WALL` | vitaslop-runtime/src/vita/audio.rs | The host wall clock in microseconds when `sceAudioOutOutput` should pace on it (see [`out_output`]), else `None`: no clock installed, `VITASLOP_AUDIO_WALL=0`, or the run is still below `VITASLOP_BROWSER_FASTFORWARD` (a fast-forward is not real time by definition). |
| `VITASLOP_AVCDEC_CATCH_UP_MS` | vitaslop-web/src/smp.rs | `VITASLOP_AVCDEC_CATCH_UP_MS`: how long a forwarded movie decode may wait for its decoder before it is dispatched anyway (default 200; `0` = never wait). |
| `VITASLOP_B` | vitaslop-frontend/src/settings.rs | - |
| `VITASLOP_BACKTRACE` | vitaslop-runtime/src/vita/mod.rs | Print the guest call chain the first time a chosen NID is called from each thread (env `VITASLOP_BACKTRACE=<func-nid-hex>[@LO-HI]`, the frame window optional). |
| `VITASLOP_BLESS_GXMCONF` | vitaslop-gxp-shader/tests/conformance.rs | The checked-in `gxmconf_shaders.h` is exactly what these programs assemble to. |
| `VITASLOP_BLOCK_HIST` | vitaslop-native/src/threaded.rs | Print the block-visit histogram gathered under `VITASLOP_BLOCK_HIST`: the `top` most-entered block PCs with their counts, the recorded entry-sequence prefix, and the shortest exact repeating period detected in that prefix (the loop's cycle length, if it settled into one). |
| `VITASLOP_BLOCK_HIST_FIRST` | vitaslop-native/src/threaded.rs | `VITASLOP_BLOCK_HIST_FIRST=<path>` writes them per block, ordered by first frame, so two runs can be diffed by which code an input reached (see `dump_block_hist`). |
| `VITASLOP_BLOCK_HIST_SEQ` | vitaslop-native/src/threaded.rs | Print the block-visit histogram gathered under `VITASLOP_BLOCK_HIST`: the `top` most-entered block PCs with their counts, the recorded entry-sequence prefix, and the shortest exact repeating period detected in that prefix (the loop's cycle length, if it settled into one). |
| `VITASLOP_BROWSER_EXIT_UNWIND` | vitaslop-web/src/browser_sched.rs | Whether a guest thread that EXITS through a host call (`sceKernelExitThread`, `sceKernelExitDeleteThread`) has its JSPI stack UNWOUND - resumed into a rejection that runs no guest code and propagates out of the entry - instead of parked forever on a promise that never settles. |
| `VITASLOP_BROWSER_FASTFORWARD` | vitaslop-runtime/src/vita/audio.rs | The host wall clock in microseconds when `sceAudioOutOutput` should pace on it (see [`out_output`]), else `None`: no clock installed, `VITASLOP_AUDIO_WALL=0`, or the run is still below `VITASLOP_BROWSER_FASTFORWARD` (a fast-forward is not real time by definition). |
| `VITASLOP_BROWSER_FUEL` | vitaslop-web/src/browser_sched.rs | Guest work a thread may execute before the browser preempts it, in WASMTIME FUEL UNITS (`VITASLOP_BROWSER_FUEL`, 0 disables software fuel entirely). |
| `VITASLOP_BROWSER_HEARTBEAT_MS` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_BROWSER_INSTANCE_POOL` | vitaslop-web/src/browser_sched.rs | Whether a finished thread's module instance may be REUSED by the next thread (`VITASLOP_BROWSER_INSTANCE_POOL=0` to disable). |
| `VITASLOP_BROWSER_INSTANCE_RESERVE` | vitaslop-web/src/smp.rs | `VITASLOP_BROWSER_INSTANCE_RESERVE`, default 2. |
| `VITASLOP_BROWSER_QUANTUM_CALLS` | vitaslop-web/src/browser_sched.rs | Host calls one guest thread may make before the browser preempts it (`VITASLOP_BROWSER_QUANTUM_CALLS`, 0 disables preemption entirely). |
| `VITASLOP_BROWSER_RENDER_FROM` | vitaslop-web/src/lib.rs | Frame from which a FAST-FORWARD still RENDERS (`VITASLOP_BROWSER_RENDER_FROM`), even though it is still unpaced and nobody is watching. |
| `VITASLOP_BROWSER_SPLIT_MEMORY` | vitaslop-web/src/lib.rs | Returns 0 under `VITASLOP_BROWSER_SPLIT_MEMORY=1`, which keeps the separate, exactly-sized guest memory of before (a guest pointer past its region then TRAPS instead of reaching the emulator's heap - the diagnostic arm for a wild pointer). |
| `VITASLOP_BROWSER_SUPERSAMPLE` | vitaslop-web/src/lib.rs | Supersample factor for the live browser render (`VITASLOP_BROWSER_SUPERSAMPLE`). |
| `VITASLOP_BROWSER_UNPACED` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_BUILD_FASTPATH` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_BUILD_FASTPATH=0`: the NEGATIVE CONTROL arm for what `build` stopped doing. |
| `VITASLOP_CALLSITES_WINDOW` | vitaslop-desktop/src/retail.rs | Same reason `VITASLOP_CALLSITES_WINDOW` exists for the call tally. |
| `VITASLOP_CALL_TABLE` | vitaslop-runtime/src/call_table.rs | The frame window, or `None` when the table is off. |
| `VITASLOP_CALL_TABLE_REGS` | vitaslop-runtime/src/call_table.rs | r0..r12 at the FIRST occurrence, printed under `VITASLOP_CALL_TABLE_REGS=1` - the caller's object pointers, which is what turns "this thread took the other branch" into an address a store watchpoint can be put on. |
| `VITASLOP_CAPSULE_DUMP_PROGS` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_CAPSULE_DUMP_SA` | vitaslop-native/examples/capsule-replay.rs | `VITASLOP_CAPSULE_DUMP_SA=1`: print this draw's uniform banks - `frag_sa` with the GUEST ADDRESS it was read from, `vert_sa`, and every vertex memory window - as f32 registers. |
| `VITASLOP_CAPSULE_DUMP_VERTS` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_CAPSULE_EXTENT` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_CAPSULE_TEX_DIR` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_CARRY_UNPRESENTED` | vitaslop-web/src/lib.rs | `VITASLOP_CARRY_UNPRESENTED=0`: the arm back - drop an unpresented frame's scenes whole. |
| `VITASLOP_CHAIN_DRAWS` | vitaslop-gpu/src/gxm/renderer_pass.rs | - |
| `VITASLOP_CHAIN_LIMIT` | vitaslop-native/src/wgpu_render.rs | `VITASLOP_CHAIN_LIMIT=N` renders only the frame's first N scenes, which makes the Nth one the image. |
| `VITASLOP_CHAIN_SKIP` | vitaslop-native/src/wgpu_render.rs | - |
| `VITASLOP_CHECK_ADDRS` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_CLOCK_EVERY` | vitaslop-desktop/src/session.rs | `VITASLOP_CLOCK_EVERY=<frames>`: every that many guest frames, one line of how far the GAME clock, the WALL and the SOUND moved over the window. |
| `VITASLOP_CLOCK_TRACE` | vitaslop-runtime/src/sched.rs | - |
| `VITASLOP_CLOCK_WALL_FLOOR` | vitaslop-native/src/smp.rs | ON by default under SMP, as in the browser; `VITASLOP_CLOCK_WALL_FLOOR=0` is the arm back. |
| `VITASLOP_CLOCK_WALL_STEP_MS` | vitaslop-runtime/src/host_calls/state_clock.rs | `VITASLOP_CLOCK_WALL_STEP_MS` sets the clamp (default 12). |
| `VITASLOP_CODE_RANGE` | vitaslop-runtime/src/vita/mod.rs | The guest code range scanned for the game-level caller in [`dispatch`] (env `VITASLOP_CODE_RANGE=lo-hi`, hex). |
| `VITASLOP_COMPACT_SPARSE` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_COMPACT_SPARSE=0` is the NEGATIVE CONTROL for the compaction: the `min..=max` window for every draw, which is what this path did before. |
| `VITASLOP_COMPILE_CACHE` | vitaslop-desktop/src/retail.rs | - |
| `VITASLOP_CONSOLE` | vitaslop-web/src/logging.rs | `VITASLOP_CONSOLE=1`: mirror the run's status notes - the setup summary, the adapter and surface lines, the live heartbeat and the tracing status channel - to the browser console. |
| `VITASLOP_CPU_SHARE` | vitaslop-desktop/src/retail.rs | - |
| `VITASLOP_CPU_SHARE_FROM` | vitaslop-runtime/src/sched.rs | `VITASLOP_CPU_SHARE_FROM=<frame>` - see the reset in `SchedCore::on_suspended`. |
| `VITASLOP_CTRL_READ_NEW` | vitaslop-runtime/src/vita/ctrl.rs | A blocking read returns `count` samples (the default) unless `VITASLOP_CTRL_READ_NEW=1`. |
| `VITASLOP_DBG_CALLSITES` | vitaslop-runtime/src/vita/mod.rs | Diagnostic call-site profiler (`VITASLOP_DBG_CALLSITES`): counts host calls keyed by (function NID, guest return address). |
| `VITASLOP_DEBUG_CAPTURE` | vitaslop-web/src/lib.rs | The `VITASLOP_*` map a run of these settings is configured with: the base set, then the checkbox-backed knobs, then the person's own knobs LAST so the advanced box can override anything. |
| `VITASLOP_DECODE_CACHE_MB` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_DECODE_CACHE_MB` overrides it; `=256` is the arm back to the old default. |
| `VITASLOP_DEFER_GEOMETRY` | vitaslop-runtime/src/host_calls/resolve.rs | `VITASLOP_DEFER_GEOMETRY=0` restores the draw-time read. |
| `VITASLOP_DEFER_WINDOW_BYTES` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_DEFER_WINDOW_BYTES=1` - the arm BACK to skipping the draw-time snapshot of a guest-memory window and letting the end-of-scene resolve supply its bytes outright. |
| `VITASLOP_DELAY_CENSUS` | vitaslop-runtime/src/vita/threadmgr.rs | Diagnostic (`VITASLOP_DELAY_CENSUS=1`): every `sceKernelDelayThread` tallied by (call site, requested microseconds), printed by [`dump_delay_census`] at the end of a run. |
| `VITASLOP_DEVICE_BUDGET` | vitaslop-desktop/src/retail.rs | `VITASLOP_DEVICE_BUDGET=0` reports without failing. |
| `VITASLOP_DIALOG_RUNNING_FRAMES` | vitaslop-runtime/src/vita/services/common_dialog.rs | How many display flips an opened dialog reports RUNNING for before FINISHED (`VITASLOP_DIALOG_RUNNING_FRAMES`, default 2; `0` is the old instant completion). |
| `VITASLOP_DIRTY_MARK_TEST` | vitaslop-transpiler/src/emit.rs | ON for SMP builds; `VITASLOP_DIRTY_MARK_TEST=0` is the arm back to the unconditional store. |
| `VITASLOP_DIRTY_PAGES` | vitaslop-transpiler/src/emit.rs | ON unless `VITASLOP_DIRTY_PAGES=0` says otherwise - see the block comment above for what it is worth and why it is the default. |
| `VITASLOP_DIRTY_RUN_MARK` | vitaslop-transpiler/src/emit.rs | Turn the coalesced run-mark on or off for modules emitted on this thread after this call, overriding both the default and `VITASLOP_DIRTY_RUN_MARK`. |
| `VITASLOP_DIRTY_SP_MARKS` | vitaslop-transpiler/src/emit.rs | `VITASLOP_DIRTY_SP_MARKS=1`: mark SP-relative stores like any other - the arm back from leaving them to the host's stack stamping (see `plan_dirty_run`). |
| `VITASLOP_DISASM_ARM` | vitaslop-transpiler/tests/disasm_dump.rs | - |
| `VITASLOP_DISASM_FILE` | vitaslop-transpiler/tests/disasm_dump.rs | - |
| `VITASLOP_DISASM_RANGE` | vitaslop-transpiler/tests/disasm_dump.rs | - |
| `VITASLOP_DISPATCH_ALL` | vitaslop-transpiler/src/emit.rs | The ablation arm that prices a dispatch re-entry: `VITASLOP_DISPATCH_ALL=1` sends even a FALLTHROUGH through the function's `br_table` dispatch loop. |
| `VITASLOP_DISPLAY_SNAPSHOT` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_DISPLAY_SNAPSHOT=0`: the arm back to a display pass that samples its own buffer reading the guest's bytes there - see `GxmRenderer::snapshot_display`. |
| `VITASLOP_DRAW_NOTE_AT` | vitaslop-web/src/lib.rs | Render one freshly-executed FRAME - every scene the guest submitted between flips, in order - to the canvas through the general renderer. |
| `VITASLOP_DRAW_NOTE_TARGET` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_DRAW_NOTE_TEX` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_DRAW_ONLY` | vitaslop-runtime/src/software_rasterizer.rs | - |
| `VITASLOP_DRAW_RANGE` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_DRAW_RANGE=<lo>-<hi>`: encode only draws `lo..=hi` of every pass. |
| `VITASLOP_DRAW_STATS` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_DRAW_STATS` (diagnostic), cached: asked per scene and per draw batch. |
| `VITASLOP_DRV_KEY` | vitaslop-ingest/src/pfscrypt.rs | `F00D(klicensee)` for the title, from `VITASLOP_DRV_KEY` (32 hex chars), or `None` if unset. |
| `VITASLOP_DUMP_ADDR` | vitaslop-native/tests/dump_segment.rs | - |
| `VITASLOP_DUMP_DIR` | vitaslop-ingest/src/pipeline.rs | Diagnostic: write the eboot's decrypted inner ELF to `VITASLOP_DUMP_DIR/eboot.elf`, so the `disasm` example can read a title's code (it cannot read an encrypted SELF). |
| `VITASLOP_DUMP_DRAW` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_DRAWS` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_DRAW_GXP` | vitaslop-runtime/src/host_calls/state_resolve.rs | Whether `VITASLOP_DUMP_DRAW_GXP` names display frame `disp`: "all", a single frame "N", or an inclusive range "LO-HI". |
| `VITASLOP_DUMP_DRAW_GXP_CAP` | vitaslop-runtime/src/host_calls/state_resolve.rs | `vhandle` and `streams` are the DRAW's bindings - the snapshot's, which a precomputed draw overlays - not a fresh read of the context. |
| `VITASLOP_DUMP_DRAW_GXP_FULL` | vitaslop-runtime/src/host_calls/state_resolve.rs | - |
| `VITASLOP_DUMP_EXPORTS` | vitaslop-runtime/src/link.rs | - |
| `VITASLOP_DUMP_FILES` | vitaslop-ingest/src/pipeline.rs | Comma-separated relative paths come from `VITASLOP_DUMP_FILES`. |
| `VITASLOP_DUMP_FPROG` | vitaslop-runtime/src/host_calls/reflect.rs | Diagnostic (`VITASLOP_DUMP_FPROG`): dump each fragment program's samplers. |
| `VITASLOP_DUMP_FUNC` | vitaslop-native/tests/dump_function.rs | - |
| `VITASLOP_DUMP_GXP_BIN` | vitaslop-runtime/src/host_calls/state_shaders.rs | `VITASLOP_DUMP_GXP_BIN=<dir>`: write the raw `SceGxmProgram` blobs (the whole container - header + parameter table + USSE bytecode) for the bound fragment and vertex programs, named `<type>_<header-addr>.gxp`, deduped by header address. |
| `VITASLOP_DUMP_IMAGE` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_IMPORTS` | vitaslop-native/tests/dump_function.rs | - |
| `VITASLOP_DUMP_IR` | vitaslop-native/tests/homebrew_memcpy.rs | Scratch window well past the code: `[SRC, SRC+WIN)` and `[DST, DST+WIN)`. |
| `VITASLOP_DUMP_MAP` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_MEM` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_OUT` | vitaslop-native/tests/dump_segment.rs | - |
| `VITASLOP_DUMP_PATHS` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_REGION` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_REGION_RANGE` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_RENDERSCENE` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_SCENES` | vitaslop-desktop/src/retail.rs | Step the guest one display frame. |
| `VITASLOP_DUMP_SLOW_PAIRS` | vitaslop-gxp-shader/tests/corpus.rs | Time each pair a run dumped as a SLOW in-frame translation (`VITASLOP_DUMP_SLOW_PAIRS`: `<key>_vert.gxp` + `<key>_frag.gxp`), one line per pair split by link phase, slowest first. |
| `VITASLOP_DUMP_STDOUT` | vitaslop-desktop/src/retail.rs | - |
| `VITASLOP_DUMP_STREAM_BYTES` | vitaslop-runtime/src/host_calls/resolve.rs | `VITASLOP_DUMP_STREAM_BYTES[=<n>]`: with the per-draw dump on, print each vertex stream's raw guest bytes from the window the GATHER reads, and watch every such window for a rewrite. |
| `VITASLOP_DUMP_STUBS` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_TEX` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_DUMP_TEX_DIR` | vitaslop-runtime/src/host_calls/state_resolve.rs | - |
| `VITASLOP_DUMP_TEX_MAX_TEXELS` | vitaslop-runtime/src/host_calls/state_resolve.rs | - |
| `VITASLOP_DUMP_TRIS` | vitaslop-runtime/src/software_rasterizer.rs | - |
| `VITASLOP_DUMP_VPROG` | vitaslop-runtime/src/host_calls/reflect.rs | Diagnostic (`VITASLOP_DUMP_VPROG`): dump each vertex program's parameter table. |
| `VITASLOP_DUMP_VUBUF` | vitaslop-runtime/src/host_calls/state_resolve.rs | - |
| `VITASLOP_DUMP_WASM` | vitaslop-native/tests/transpile_peak.rs | - |
| `VITASLOP_DYNARMIC` | vitaslop-native/src/threaded.rs | It is the retail default in builds that compile it; `VITASLOP_DYNARMIC=0` (or another off spelling) forces the Wasm engine where the build carries one, and is warned about and ignored where it does not (the shipped Android build). |
| `VITASLOP_EAGER_FILES` | vitaslop-desktop/src/retail.rs | Load, decrypt, link, transpile, and instantiate the title in `dir` for live execution over the shared `input` cell (or a playbook run, which owns the pad). |
| `VITASLOP_EARLY_GRACE_MS` | vitaslop-web/src/lib.rs | `VITASLOP_EARLY_GRACE_MS=<ms>` also waits that long for one to arrive; `-1` is the arm back (served after the present, as before). |
| `VITASLOP_EARLY_WAIT_ANY` | vitaslop-web/src/lib.rs | `VITASLOP_EARLY_WAIT_ANY=1`: an early completion waits for EVERY in-flight readback of its targets before submitting (the old rule) instead of only for a full slot ring. |
| `VITASLOP_EXPLICIT_BOUNDS` | vitaslop-native/src/threaded.rs | Off by default on the retail path; `VITASLOP_EXPLICIT_BOUNDS=1` enables explicit bounds. |
| `VITASLOP_FAST_IMPORT_CURATED` | vitaslop-runtime/src/vita/mod.rs | **DERIVED IS THE DEFAULT**; `VITASLOP_FAST_IMPORT_CURATED=1` is the falsifier that restores the hand-written list. |
| `VITASLOP_FIBER_RUNNER_PRIORITY` | vitaslop-runtime/src/host_calls.rs | OFF by default; `VITASLOP_FIBER_RUNNER_PRIORITY=1` turns it on. |
| `VITASLOP_FIND_WORD` | vitaslop-native/tests/retail_boot_probe.rs | The span `VITASLOP_FIND_WORD` searches: from the image base up through the guest heap. |
| `VITASLOP_FLAGS_WIDE_C` | vitaslop-transpiler/src/emit.rs | The A/B arm for [`emit_flags_add`]'s carry and overflow forms: `VITASLOP_FLAGS_WIDE_C=1` emits the 64-bit carry, the complement overflow, and the unconditional carry-in add that were there before, so the two lowerings can be interleaved within one build. |
| `VITASLOP_FLAG_POISON` | vitaslop-transpiler/src/emit.rs | `VITASLOP_FLAG_POISON=0/1` - the FALSIFIER for the flag-liveness pass ([`crate::flags`]). |
| `VITASLOP_FORCE_READY` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_FORCE_READY_V2` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_FORCE_RET` | vitaslop-transpiler/src/emit.rs | `VITASLOP_FORCE_RET=<hex addr>:<dec value>[,...]` makes each listed guest function immediately `return value` (value left in the r0 global) as its first action, skipping its body. |
| `VITASLOP_FRAME_CAPSULE` | vitaslop-runtime/src/capsule.rs | `VITASLOP_FRAME_CAPSULE=<dir>`: write every frame a headless run renders for a SHOT to `<dir>/f<frame>.frame`. |
| `VITASLOP_FRAME_DIGEST` | vitaslop-desktop/src/retail.rs | The running determinism signature at frame `f`, as the browser prints it: `sigtrace` every `VITASLOP_SIGNATURE_EVERY` frames, and at the one `VITASLOP_FRAME_DIGEST=<frame>[:<draw>]` frame a digest per scene (and that draw's lane hashes and vertex floats), so a cross-engine difference is located to a frame, then a pass, then a draw. |
| `VITASLOP_FRAME_TOPUP` | vitaslop-runtime/src/host_calls/env.rs | `VITASLOP_FRAME_TOPUP=1`: top the game clock up to a full frame at a display flip. |
| `VITASLOP_FUEL` | vitaslop-transpiler/src/emit.rs | The fuel interval this build emits with: an explicit [`set_fuel_interval`] if one was made on this thread, else `VITASLOP_FUEL`, else 0 (no fuel). |
| `VITASLOP_GALLOC_SKEW` | vitaslop-runtime/src/host_calls/arena.rs | Whether `VITASLOP_GALLOC_SKEW` has been applied - see [`GuestArena::galloc`]. |
| `VITASLOP_GAME_DIR` | vitaslop-ingest/src/lib.rs | Real game bytes are never committed; tests read them from an extracted dump pointed to by `VITASLOP_GAME_DIR` and skip when it is unset or a file is absent, so `cargo test --workspace` stays green without the dump. |
| `VITASLOP_GAME_PKG` | vitaslop-ingest/src/pipeline.rs | Needs VITASLOP_GAME_PKG + VITASLOP_GAME_WORK; nothing is written into the repo. |
| `VITASLOP_GAME_WORK` | vitaslop-ingest/src/pipeline.rs | Needs VITASLOP_GAME_PKG + VITASLOP_GAME_WORK; nothing is written into the repo. |
| `VITASLOP_GAME_ZIP` | vitaslop-ingest/src/lib.rs | - |
| `VITASLOP_GAP_CAP` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_GESTURE_DRAG_SLOP` | vitaslop-runtime/src/vita/gesture.rs | [`DRAG_SLOP`], or `VITASLOP_GESTURE_DRAG_SLOP=<panel units>` to begin a drag only once the primitive has moved that far - the A/B for a title whose taps stop landing while a drag recognizer shares their area. |
| `VITASLOP_GPU` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_GPU_BUDGET` | vitaslop-web/src/lib.rs | >>> THE GPU BUDGET: a present costs the GPU milliseconds the newest timestamp query >>> measured for a frame, and is made only when that much wall time has accrued. |
| `VITASLOP_GPU_BURN` | vitaslop-gpu/src/gxm/mod.rs | `VITASLOP_GPU_BURN`'s compute work, built on first use - see [`Self::gpu_burn`]. |
| `VITASLOP_GPU_CHAIN_DIR` | vitaslop-native/src/wgpu_render.rs | `VITASLOP_GPU_CHAIN_DIR=<dir>`: write every offscreen target of the frame just rendered to `<dir>/rtt_<addr>_<w>x<h>.png`. |
| `VITASLOP_GPU_QUEUE_DEPTH` | vitaslop-web/src/lib.rs | `0` disables the bound entirely (`VITASLOP_GPU_QUEUE_DEPTH=0`), which is the arm that restores the old unbounded behaviour for an A/B. |
| `VITASLOP_GPU_STALE_OLD` | vitaslop-web/src/lib.rs | `VITASLOP_GPU_STALE_OLD=1`: the stale rule as it was - see the check in `present`. |
| `VITASLOP_GPU_TIME_ALL` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GPU_TIME_ALL=1`: the GPU TIME report lists every pass in frame order, not the costliest five. |
| `VITASLOP_GUARD_REG` | vitaslop-transpiler/src/emit.rs | When `VITASLOP_GUARD_REG=<n>` (a single ARM register number, e.g. `7`) is set at transpile time, the value of that register is snapshotted into a scratch local immediately before every direct `Call` and indirect `blx`/`bx`, and compared against the register right after the call returns; a mismatch traps (`unreachable`) so the first callee that fails to preserve a callee-saved register (a mislifted push/pop or LDM/STM, or a wrong indirect dispatch) is pinpointed. |
| `VITASLOP_GUEST_CORES` | vitaslop-runtime/src/host_calls/env.rs | [`GUEST_CORES`], overridable per-run by `VITASLOP_GUEST_CORES` for an A/B. |
| `VITASLOP_GUEST_PROF` | vitaslop-web/src/smp.rs | `VITASLOP_GUEST_PROF=<from frame>:<frames>` (SMP only): WHICH GUEST CODE each worker runs, measured on the device. |
| `VITASLOP_GXM` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_GXM_ALPHA_SINGLE` | vitaslop-gpu/src/gpu_state.rs | Whether a guest `SceGxmColorFormat` is a SINGLE-CHANNEL surface that stores the fragment's ALPHA (`U8_A`, `S8_A`: the U8/S8 base with `SWIZZLE1_A`, bit 20). |
| `VITASLOP_GXM_ARENA_FLOOR_KB` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_ARENA_FLOOR_KB=<n>`: the smallest arena buffer the renderer will create. |
| `VITASLOP_GXM_ARENA_POOL` | vitaslop-gpu/src/gxm/vertex.rs | `VITASLOP_GXM_ARENA_POOL=1` pools the six per-pass staging arenas. |
| `VITASLOP_GXM_ARENA_REPEAT` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_ARENA_REPEAT=1` - count how many of the bytes uploaded into the per-pass geometry arenas are BYTE-IDENTICAL to what the same arena was given last frame. |
| `VITASLOP_GXM_BACKGROUND_DEPTH` | vitaslop-runtime/src/software_rasterizer.rs | The depth a scene's pass starts from: its surface's `backgroundDepth` (see `RenderScene::depth_clear`), 1.0 with no surface, and 1.0 under `VITASLOP_GXM_BACKGROUND_DEPTH=0`. |
| `VITASLOP_GXM_BUFFER_PREINIT` | vitaslop-gpu/src/gxm/buffers.rs | # >>> AND THE MISS IS ZERO-INITIALISED ON THE GPU BEFORE ANYONE WRITES IT `VITASLOP_GXM_BUFFER_PREINIT=0` takes this off, which is the A/B. |
| `VITASLOP_GXM_COLOR_MASK_ORDER` | vitaslop-gpu/src/gxm/pipeline_state.rs | `VITASLOP_GXM_COLOR_MASK_ORDER=0` restores the old order (the negative control). |
| `VITASLOP_GXM_DEPTH_ENC` | vitaslop-gpu/src/gxm/mod.rs | Which value a later pass reads out of a render target's depth (`VITASLOP_GXM_DEPTH_ENC`), matching the `mode` branch in [`GXM_DEPTH_SHADER`]. |
| `VITASLOP_GXM_DEST_COALESCE` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_DEST_COALESCE=0`: cut the pass and take a WHOLE destination copy in front of every destination reader, as before. |
| `VITASLOP_GXM_DEST_GEOM` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_DEST_GEOM=0`: bound the destination-copy coalescing by each draw's VIEWPORT only, as before, instead of by where its own vertices project - see `crate::gxm::clip::draw_pixel_bounds`. |
| `VITASLOP_GXM_DEST_GEOM_GATE` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_DEST_GEOM_GATE=0`: ask for vertex footprints in every pass, every frame, with no CPU budget - the arm back from the per-pass profitability gate (`crate::gxm::DestGeomGate`). |
| `VITASLOP_GXM_DEST_GEOM_SLICE` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_DEST_GEOM_SLICE=0`: interpret a draw's WHOLE vertex program for its footprint, as before, instead of only the instructions that reach its position (`vitaslop_gxp_shader::module::output_slice`). |
| `VITASLOP_GXM_DEST_SPLIT_AB` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_DEST_SPLIT_AB=<n>`: alternate the destination-colour pass SPLIT on and off every `n` frames, and report the GPU time each arm measured. |
| `VITASLOP_GXM_DRAW_COVERAGE` | vitaslop-gpu/src/gxm/coverage.rs | `VITASLOP_GXM_DRAW_COVERAGE=1`: how many SAMPLES each draw of the frame actually wrote, straight from the GPU's own occlusion counter. |
| `VITASLOP_GXM_FLOAT_TARGETS` | vitaslop-platform/src/gpu.rs | It is rendered into an `Rgba16Float` attachment ([`FLOAT_TARGET_FORMAT`]) so values above 1.0 survive; `VITASLOP_GXM_FLOAT_TARGETS=0` is the arm back to the 8-bit UNORM attachment every other 32-bit format uses. |
| `VITASLOP_GXM_FLOAT_TARGETS_WIDE` | vitaslop-platform/src/gpu.rs | Whether a guest `SceGxmColorFormat` is F11F11F10, the packed FLOATING-POINT format a title renders HDR light and exposure into. |
| `VITASLOP_GXM_GUEST_STENCIL` | vitaslop-gpu/src/gpu_state.rs | Whether a scene whose depth-stencil surface FORCE_LOADs a separate STENCIL plane that a fragment program's guest-memory stores wrote loads that plane from the renderer's mirror of the memory, and whether a FORCE_STORE of such a plane writes the mirror back (see `GxmRenderer::load_guest_stencil`). |
| `VITASLOP_GXM_HOLD_FLIP` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_HOLD_FLIP=0` is the old rule. |
| `VITASLOP_GXM_NO_MULTISAMPLE` | vitaslop-gpu/src/gxm/rtt.rs | A/B instrument: force every pass to ONE sample, whatever the guest asked for. |
| `VITASLOP_GXM_PVS_BULK_TABLE` | vitaslop-runtime/src/vita/gxm.rs | `VITASLOP_GXM_PVS_BULK_TABLE=1` - restore the VERTEX bind's old WHOLESALE table copy, zeros and all. |
| `VITASLOP_GXM_RTT_CLEAR_EVERY_FRAME` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_RTT_CLEAR_EVERY_FRAME=1` - restore the pre-2026-09-12 behaviour, in which the frame's FIRST pass into an offscreen render target cleared it to transparent black even though earlier frames had rendered into it. |
| `VITASLOP_GXM_RTT_WRITEBACK` | vitaslop-desktop/src/retail.rs | Empty when the frame drew none (or `VITASLOP_GXM_RTT_WRITEBACK=0`), and when `fresh` is false: a repeat of a frame already presented only re-scales its stage, and its targets were read back the first time. |
| `VITASLOP_GXM_SHARE_PROGRAMS` | vitaslop-runtime/src/vita/gxm.rs | int sceGxmShaderPatcherCreateFragmentProgram(patcher, programId, outputFormat, multisampleMode, blendInfo, vertexProgram, fragmentProgram)  -- 7 args. |
| `VITASLOP_GXM_STAGING` | vitaslop-gpu/src/gpu_state.rs | Whether the arena upload goes through the STAGING BELT (default) rather than `queue.write_buffer`. |
| `VITASLOP_GXM_STALE_UNIFORMS` | vitaslop-runtime/src/host_calls/state_draw.rs | Is the bound default uniform buffer for `stage` left over from a DIFFERENT program than the one about to draw? |
| `VITASLOP_GXM_STATE_DEDUP` | vitaslop-gpu/src/gxm/rtt.rs | `VITASLOP_GXM_STATE_DEDUP=0` sets everything on every draw, as before. |
| `VITASLOP_GXM_SWEEP_EVERY` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_SWEEP_EVERY=<n>` - how many frames apart the packed-geometry budget check and the promotion-map dead sweep run. |
| `VITASLOP_GXM_TEX_UNWRITTEN` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_GXM_TEX_UNWRITTEN=0` - the arm back for reading ANY uniform 4-byte fill as "nothing has been written here", not only zeros. |
| `VITASLOP_GXM_TILE_SHADOW` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXM_TILE_SHADOW=0` is the arm back for the half-precision tile shadow of an 8-bit scene whose programs blend at register precision - see `GxmRenderer::tile_shadow`. |
| `VITASLOP_GXM_UNIFORM_POISON` | vitaslop-runtime/src/host_calls/reflect.rs | Diagnostic (`VITASLOP_GXM_UNIFORM_POISON=1`): fill a freshly reserved default uniform buffer with a recognisable bit pattern instead of leaving it zeroed. |
| `VITASLOP_GXM_VIEWPORT` | vitaslop-platform/src/gpu.rs | `VITASLOP_GXM_VIEWPORT=0` - the NEGATIVE CONTROL for the guest viewport reaching the FIXED-FUNCTION GPU arm and the SOFTWARE rasteriser, which is exactly what this project changed when the GXM pipeline-conformance app's viewport scene failed on both. |
| `VITASLOP_GXM_ZLS` | vitaslop-gpu/src/gpu_state.rs | Whether a depth-stencil surface's FORCE_LOAD / FORCE_STORE bits carry its depth between passes (see `GxmRenderer::depth_saved`). |
| `VITASLOP_GXP` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_GXP_` | vitaslop-native/examples/capsule-replay.rs | - |
| `VITASLOP_GXP_ALIGN_ROW` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_GXP_ALIGN_ROW=0` is the tight row it replaces. |
| `VITASLOP_GXP_ALLOW_FIXED_FUNCTION` | vitaslop-gpu/src/gxm/fallback.rs | Whether a shader pair the recompiler cannot translate may be drawn by the fixed-function approximation instead (`VITASLOP_GXP_ALLOW_FIXED_FUNCTION=1`). |
| `VITASLOP_GXP_ARENA_RING` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_ARENA_RING=<n>`: how many COPIES of each render pass's recompiled-path vertex/index/uniform arenas are kept and rotated, one per frame. |
| `VITASLOP_GXP_ATTR_ALL` | vitaslop-gxp-shader/tests/corpus.rs | `VITASLOP_GXP_ATTR_ALL=1` prints every attribute instead, which is what to use when the question is "why is THIS one still 1.0". |
| `VITASLOP_GXP_ATTR_FILL` | vitaslop-gxp-shader/src/module.rs | Kept as an arm for the same reason `VITASLOP_GXP_ATTR_FILL=api` is: the offset rests on corpus closure over five reads in two programs (see [`MemWindow::base_offset`]), which is strong but is not a specification, and a title whose driver turns out to place the base after all should cost one run to find out rather than a rebuild. |
| `VITASLOP_GXP_ATTR_ROW` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_GXP_ATTR_ROW=0` - the negative control for laying the interleaved row out per ATTRIBUTE rather than per stream column. |
| `VITASLOP_GXP_BIND_TRACE` | vitaslop-gpu/src/gpu_state.rs | Diagnostic (`VITASLOP_GXP_BIND_TRACE=1`): say, once per pair and plan shape, WHICH view each of a draw's sampler units is actually given - a rendered target, a depth buffer, a cube, a decode of the guest's own bytes, or a fallback. |
| `VITASLOP_GXP_BLOB` | vitaslop-gxp-shader/tests/corpus.rs | `VITASLOP_GXP_BLOB=frag_866f5280` selects it. |
| `VITASLOP_GXP_BOUND_READS` | vitaslop-gxp-shader/src/link.rs | `0` keeps a bank read dynamically at the full [`BANK_REGS`] - the A/B arm for [`bound_dynamic_reads`]. |
| `VITASLOP_GXP_CAPSULE` | vitaslop-runtime/src/capsule.rs | Diagnostic (`VITASLOP_GXP_CAPSULE=<vprog-hash>[,<vprog-hash>]:<dir>[:N]`): write the first `N` (default 1) distinct submissions of each named VERTEX PROGRAM out as capsules. |
| `VITASLOP_GXP_CAPSULE_MIN_INDICES` | vitaslop-runtime/src/capsule.rs | Diagnostic (`VITASLOP_GXP_CAPSULE_MIN_INDICES=<n>`): only capture draws with at least this many indices. |
| `VITASLOP_GXP_CAPSULE_SKIP` | vitaslop-runtime/src/capsule.rs | Diagnostic (`VITASLOP_GXP_CAPSULE_SKIP=<n>`): ignore the first `n` matching submissions before capturing anything. |
| `VITASLOP_GXP_CASES_OUT` | vitaslop-gxp-shader/tests/conformance.rs | ```text VITASLOP_GXP_CASES_OUT=<dir> cargo test -p vitaslop-gxp-shader --test conformance -- --ignored --nocapture node vitaslop-web/e2e/gxpexec.mjs <dir> ``` |
| `VITASLOP_GXP_CASE_TEX` | vitaslop-gxp-shader/src/wgsl.rs | ON by default; `VITASLOP_GXP_CASE_TEX=const` restores the constant stand-in, which is what every measurement before 2026-09-21c used. |
| `VITASLOP_GXP_CLAIM_WIDTH` | vitaslop-gxp-shader/src/link.rs | Is the claim WIDTH consistency test in force (`VITASLOP_GXP_CLAIM_WIDTH=0` turns it off)? |
| `VITASLOP_GXP_CLIP_DUMP_SA` | vitaslop-gpu/src/gxm/clip.rs | - |
| `VITASLOP_GXP_CLIP_RETRY_EVERY_FRAME` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_CLIP_RETRY_EVERY_FRAME=1` - re-measure a pair whose clip measurement found no geometry on EVERY appearance, as this did before the retry was put on a backoff. |
| `VITASLOP_GXP_CMOVU8` | vitaslop-gxp-shader/src/module.rs | Whether [`crate::wgsl`]'s byte-wise conditional move tests EACH BYTE of its test operand separately (`VITASLOP_GXP_CMOVU8=byte`) rather than testing one byte and moving the masked bytes on that answer. |
| `VITASLOP_GXP_CORPUS` | vitaslop-gxp-shader/src/link.rs | Every vertex program in the captured corpora (`VITASLOP_GXP_CORPUS`, `;`-separated directories of `.gxp` blobs) that [`derivation_claims`] RE-LAYS OUT, with both layouts - so the titles a picture A/B has to cover are named by the containers, not guessed. |
| `VITASLOP_GXP_COVERAGE_LOG` | vitaslop-gxp-shader/tests/corpus.rs | This joins the two halves:  * `VITASLOP_GXP_COVERAGE_LOG` - a run log with `VITASLOP_GXM_DRAW_COVERAGE=1`, which reports each pass's painted pairs and their sample counts, and with the `gxp pair` lines that name each key's vertex and fragment blob HASHES; * `VITASLOP_GXP_CORPUS` - that title's blob corpus, so the pair can be linked here. |
| `VITASLOP_GXP_CULL` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_CULL=0` restores the pre-2026-08-19b "draw both windings". |
| `VITASLOP_GXP_DEBUG` | vitaslop-gpu/src/gxm/build_pipeline.rs | - |
| `VITASLOP_GXP_DEFAULT_UNIFORM_OFFSET` | vitaslop-gxp-shader/src/module.rs | `VITASLOP_GXP_DEFAULT_UNIFORM_OFFSET=0` restores the pre-2026-08-25c reading, in which the pointer named the buffer's BASE. |
| `VITASLOP_GXP_DEPTH24` | vitaslop-gpu/src/gpu_state.rs | - |
| `VITASLOP_GXP_DEPTH_PROBE` | vitaslop-gxp-shader/src/link.rs | * A DIAGNOSTIC PROBE is armed (`VITASLOP_GXP_DEPTH_PROBE` / `VITASLOP_GXP_DEST_PROBE`): those replace the returned colour, and a probe must not also change the shape of the module it is probing [[vitaslop-instrument-failure-imitating-its-subject]]. |
| `VITASLOP_GXP_DERIVED_CLAIMS` | vitaslop-gxp-shader/src/link.rs | Is the DERIVATION reading in force (`VITASLOP_GXP_DERIVED_CLAIMS=0` turns it off)? |
| `VITASLOP_GXP_DEST` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_DEST=0` restores the pre-destination-read behaviour: a fragment program that reads its output bank reads ZEROS instead of the framebuffer colour, and no render pass is split. |
| `VITASLOP_GXP_DEST_BLEND` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_DEST_BLEND=0` stops the recompiler recovering an ALU blend over the destination as PIPELINE state, so every such program keeps its ALU form and pays a render-pass split. |
| `VITASLOP_GXP_DEST_POISON` | vitaslop-gxp-shader/src/module.rs | `VITASLOP_GXP_DEST_POISON=<r,g,b,a>` - the constant [`dest_color_init`] seeds the output bank with instead of the attachment copy. |
| `VITASLOP_GXP_DEST_PROBE` | vitaslop-gxp-shader/src/link.rs | * A DIAGNOSTIC PROBE is armed (`VITASLOP_GXP_DEPTH_PROBE` / `VITASLOP_GXP_DEST_PROBE`): those replace the returned colour, and a probe must not also change the shape of the module it is probing [[vitaslop-instrument-failure-imitating-its-subject]]. |
| `VITASLOP_GXP_DEST_SEED_LIVE` | vitaslop-gxp-shader/src/module.rs | `VITASLOP_GXP_DEST_SEED_LIVE=0`: the arm back to [`reads_output_bank`] alone - every program that reads its output bank at all is given the destination copy, as before [`reads_output_bank_seed`] existed. |
| `VITASLOP_GXP_DISASM` | vitaslop-gxp-shader/tests/oracle.rs | Compact disassembly of one blob (named by `VITASLOP_GXP_DISASM`, matched as a filename substring), printing each instruction's op / destination / sources - the microscope for understanding a specific decode (e.g. where an internal register is written vs read). |
| `VITASLOP_GXP_DP_B48_BOTH` | vitaslop-gxp-shader/src/link.rs | `0` holds a repeating DP's internal op2 when bit 47 is clear and bit 48 is set (the old reading) instead of stepping it with op1 - see the 0x03 arm of `usse::decode::repeat_operands`. |
| `VITASLOP_GXP_DP_MOE_BIT47` | vitaslop-gxp-shader/src/link.rs | `0` sends every repeating DP back to the intrinsic four-register source walk, bit 47 or not - the arm back for the bit-47 rule in `usse::decode::repeat_operands`. |
| `VITASLOP_GXP_DUAL_SOURCE` | vitaslop-gxp-shader/src/module.rs | Set by the renderer from the device's features (`dual-source-blending`) and `VITASLOP_GXP_DUAL_SOURCE`; off until it says so, because a module using `@blend_src` does not compile on a device without the feature. |
| `VITASLOP_GXP_DUAL_TRACE` | vitaslop-gxp-shader/tests/corpus.rs | Print the DUAL-SOURCE plan (or the reason there is none) for every destination reader in the corpus, with `VITASLOP_GXP_DUAL_TRACE=1` walking the analysis instruction by instruction. |
| `VITASLOP_GXP_DUMP` | vitaslop-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITASLOP_GXP_DUMP`): print each recompiled draw's inputs. |
| `VITASLOP_GXP_DUMPS` | vitaslop-gxp-shader/tests/oracle.rs | Histogram the raw values of named fields across every instruction of a given opcode1 group, over all blobs. |
| `VITASLOP_GXP_ELIDE_NOOP` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_ELIDE_NOOP=0` - the negative control for dropping the colour work of a draw that provably writes the DESTINATION BACK UNCHANGED. |
| `VITASLOP_GXP_EXCLUDE` | vitaslop-gpu/src/gxm/gxp_types.rs | Pairs forced down the fixed-function path (`VITASLOP_GXP_EXCLUDE`). |
| `VITASLOP_GXP_F16_FCMP` | vitaslop-gxp-shader/src/link.rs | `1`/`0`: the f16 SATURATION as a finite test and a `clamp` (`1`) or as a bit-pattern test (`0`) - see [`crate::wgsl::f16_clamp_form`] and the measurement at `HALF_HELPERS_NATIVE`. |
| `VITASLOP_GXP_F16_RTE` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_GXP_F16_RTE=0` restores the device's own implementation-defined f16 truncation; unset rounds stores to nearest even, like the guest's hardware. |
| `VITASLOP_GXP_FMEM` | vitaslop-gpu/src/gxm/uniforms.rs | Diagnostic (`VITASLOP_GXP_FMEM=<lane>=<value>` / `<lane>*<factor>`, comma separated): rewrite F16 lanes of every FRAGMENT memory window before they are uploaded. |
| `VITASLOP_GXP_FOLD_LITERALS` | vitaslop-gxp-shader/src/link.rs | >>> A WORD KNOWN AT TRANSLATION TIME IS UNPACKED AT TRANSLATION TIME. |
| `VITASLOP_GXP_FORCE` | vitaslop-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITASLOP_GXP_FORCE`): bind a neutral fallback texture for a sampler unit whose real texture we could not capture/decode (e.g. a 3D/LUT format) or a 3D sampler, so the recompiled GEOMETRY renders and the vertex/clip/depth path can be validated even before the special textures are handled. |
| `VITASLOP_GXP_FRAG` | vitaslop-gxp-shader/tests/corpus.rs | The complete LINKED WGSL for one pair, selected by `VITASLOP_GXP_VERT` + `VITASLOP_GXP_FRAG` (file stems or content hashes, the same selector `print_one_blob` takes). |
| `VITASLOP_GXP_FRC_TWO_SOURCE` | vitaslop-gxp-shader/src/wgsl.rs | Whether FRC reads its SECOND source as the value to floor (`src1 - floor(src2)`), the reading the hardware's own RGBM encodes need; otherwise it is `fract(src1)`. |
| `VITASLOP_GXP_GROUP` | vitaslop-gxp-shader/tests/corpus.rs | Set `VITASLOP_GXP_GROUP` to the 5-bit `opcode1` value in hex (e.g. `0f` for VTSTMSK). |
| `VITASLOP_GXP_HALF_REGS` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_GXP_HALF_REGS=1` turns it ON; it is OFF by default - see [`half_regs_on`]. |
| `VITASLOP_GXP_IDX_MUL` | vitaslop-gxp-shader/src/usse/mod.rs | `VITASLOP_GXP_IDX_MUL` overrides the whole thing for an A/B. |
| `VITASLOP_GXP_IDX_PAIRS` | vitaslop-gxp-shader/src/ir.rs | How many registers ONE count of the index register spans for this [`Bank::Indexed`] operand: 2 when its field is a six-bit, double-register-scaled number, 1 for a seven-bit direct one. |
| `VITASLOP_GXP_IDX_REGDEST` | vitaslop-gxp-shader/src/link.rs | `0` sends EVERY group-0x14 index load to the index register, which is what this decoder did before the `(b8,b51)` flag was read as naming the destination - see `decode_grp_i16mad`. |
| `VITASLOP_GXP_IDX_REPEAT` | vitaslop-gxp-shader/src/usse/decode.rs | Whether a load-index word's bits 46:44 repeat it (`VITASLOP_GXP_IDX_REPEAT=0` is the arm back). |
| `VITASLOP_GXP_IDX_SCALE` | vitaslop-gxp-shader/src/module.rs | `VITASLOP_GXP_IDX_SCALE=1` restores the old single-register reading as the A/B arm. |
| `VITASLOP_GXP_IEEE_RCP` | vitaslop-gxp-shader/src/wgsl.rs | >>> `rcp` AND `rsq` WITH THEIR ZEROES AND INFINITIES DECIDED IN INTEGERS. |
| `VITASLOP_GXP_IMA32_STEP_SRC0` | vitaslop-gxp-shader/src/ir.rs | One STEP of a 32-bit integer multiply-add (group 0x1a, the second 32-bit form): `dest = src0 * half(src1) + src2`, where `high_half` selects which 16-bit half of `src1` feeds the multiplier and whether its product is shifted back up:  ```text high_half = false:  dest = src0 * (src1 & 0xffff) + src2 high_half = true:   dest = (src0 * (src1 >> 16)) << 16 + src2 ```  (`VITASLOP_GXP_IMA32_STEP_SRC0=1` halves `src0` instead - the old reading.) |
| `VITASLOP_GXP_IMAD_SRC1_WHOLE` | vitaslop-gxp-shader/src/link.rs | `1` reads a 16-bit integer MAD's src1 as the WHOLE register when its half-select bit is clear (the old reading) instead of its LOW half - see `wgsl::emit_int_mad`. |
| `VITASLOP_GXP_INDEX16` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_GXP_INDEX16=0` restores the OLD behaviour: every index widened to u32 whatever the guest's buffer holds. |
| `VITASLOP_GXP_INDEXED_REACH` | vitaslop-gxp-shader/src/module.rs | `VITASLOP_GXP_INDEXED_REACH=0`: size an indexed table's window as declared again - see `indexed_reach`. |
| `VITASLOP_GXP_INPUTS` | vitaslop-gpu/src/gxm/inputs.rs | Diagnostic (`VITASLOP_GXP_INPUTS=<hex-key>[,<hex-key>]` or `=all`): print, ONCE per shader pair, every value the guest actually fed that draw - each declared uniform decoded through its own declared type, and the observed range of every vertex attribute component over the draw's whole stream. |
| `VITASLOP_GXP_INPUTS_DIR` | vitaslop-gpu/src/gxm/inputs.rs | Whether the once-per-pair `gxp pair <key>: vprog hash ..., fprog hash ...` INDEX should be printed: explicitly via `VITASLOP_GXP_PAIRS`, or implicitly because some diagnostic that takes a pair KEY is set and the operator therefore needs to know which keys exist. |
| `VITASLOP_GXP_INPUTS_ORDER` | vitaslop-gpu/src/gxm/inputs.rs | Diagnostic (`VITASLOP_GXP_INPUTS_ORDER=<hex-key>[,<hex-key>]`): print ONE compact line per SUBMISSION of that pair, in submission order, never deduped. |
| `VITASLOP_GXP_INPUTS_SETS` | vitaslop-gpu/src/gxm/inputs.rs | - |
| `VITASLOP_GXP_INPUTS_VERTS` | vitaslop-gpu/src/gxm/inputs.rs | # Why this exists when `VITASLOP_GXP_INPUTS_VERTS` already dumps vertices That dump is deduplicated per distinct INPUT SET, which for a UI pair submitted a thousand times a frame means the element under investigation is almost never the one printed - a trap that cost an hour on a smudged text label ("scanning its output for 'which draw covers this box' silently sees a sample"). |
| `VITASLOP_GXP_INTERP` | vitaslop-gpu/src/gxm/build_pipeline.rs | - |
| `VITASLOP_GXP_INT_PAIRS` | vitaslop-gxp-shader/tests/corpus.rs | >>> EVERY CORPUS PAIR, RE-LINKED WITH EVERY ATTRIBUTE DECLARED A PLAIN INTEGER, VALIDATES. |
| `VITASLOP_GXP_KEEP_MODULES` | vitaslop-gpu/src/gxm/build_pipeline.rs | `VITASLOP_GXP_KEEP_MODULES=1` keeps it, `=0` releases it; unset releases on the browser and keeps on native. |
| `VITASLOP_GXP_KEYCOLOR` | vitaslop-gpu/src/gxm/renderer_warm.rs | Diagnostic (`VITASLOP_GXP_KEYCOLOR`): shade every pair a flat colour derived from its own key, keeping its real geometry, depth and blend. |
| `VITASLOP_GXP_KEYS` | vitaslop-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITASLOP_GXP_KEYS=<hex>,<hex>`): recompile ONLY these shader-pair keys (the `gxp draw key` value `VITASLOP_GXP_DUMP` prints), letting every other draw fall back. |
| `VITASLOP_GXP_LIVE` | vitaslop-runtime/src/host_calls/reflect.rs | Whether the GXP->WGSL recompiler capture path is enabled (env `VITASLOP_GXP_LIVE`). |
| `VITASLOP_GXP_MAD_MASK16` | vitaslop-gxp-shader/src/usse/decode.rs | Does `swz_mask16` select destination lane 2 in a 32-bit mad (`VITASLOP_GXP_MAD_MASK16=0` turns it off)? |
| `VITASLOP_GXP_MEM_OFFSET16` | vitaslop-gxp-shader/src/module.rs | The offset is 16 bits wide under the default `VITASLOP_GXP_MEM_OFFSET16` reading, so it is the low half of that sum, and a sum that passes `0xffff` can land anywhere below it. |
| `VITASLOP_GXP_MEM_PEEK` | vitaslop-runtime/src/host_calls/state_mem_windows.rs | Print the guest words at a window's base and at `base + VITASLOP_GXP_MEM_PEEK` bytes, once per (vertex program, buffer). |
| `VITASLOP_GXP_MEM_QUAD` | vitaslop-gxp-shader/src/module.rs | Rewrite every run of four consecutive word loads from ONE address - `X = {binding}_word(gxp_aN + K)` for K, K+4, K+8, K+12 on consecutive lines - into one `{binding}_quad` read. |
| `VITASLOP_GXP_MEM_STORE` | vitaslop-gxp-shader/src/link.rs | `0` refuses a fragment program that STORES to guest memory (0xF0 in the absolute address mode), which is what every build did before the store windows existed - see `module::resolve_store_windows`. |
| `VITASLOP_GXP_MEM_WINDOW_PER_DRAW` | vitaslop-gxp-shader/src/link.rs | `0` sizes a fragment program's statically unbounded memory windows at their DECLARED extent instead of per draw from the draw's own inputs - see `reach::DrawReach`. |
| `VITASLOP_GXP_MIPS` | vitaslop-gpu/src/gxm/caches.rs | Whether a chain is built for a seam, ignoring the per-texture exception above. |
| `VITASLOP_GXP_MIPS_GUEST_LEVELS` | vitaslop-runtime/src/software_rasterizer.rs | The same rule the CPU upload applies (`mips_for_texture` in the platform's GXM caches, whose comment carries the measurement); `VITASLOP_GXP_MIPS_GUEST_LEVELS=0` is the arm back for both. |
| `VITASLOP_GXP_NAN_SITES` | vitaslop-gpu/src/gxm/clip.rs | Interpret a pair's vertex program over its OWN mesh and measure what it says about the projection: how many vertices land in front of the eye and how many behind, and how clip `z` relates to clip `w`. |
| `VITASLOP_GXP_NATIVE_F16` | vitaslop-gpu/src/gxm/renderer_timestamps.rs | Build both pipelines for a `color_format` render target. |
| `VITASLOP_GXP_NEGW` | vitaslop-gpu/src/gxm/gxp_types.rs | How to choose the clip-`w` sign correction (`VITASLOP_GXP_NEGW`). |
| `VITASLOP_GXP_NOBLEND` | vitaslop-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITASLOP_GXP_NOBLEND`): force every recompiled pipeline to REPLACE with a full colour write mask, changing NOTHING else. |
| `VITASLOP_GXP_NODEPTH` | vitaslop-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITASLOP_GXP_NODEPTH`): every recompiled draw keeps its real shading and blending but stops testing depth. |
| `VITASLOP_GXP_NO_STENCIL` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_NO_STENCIL=1`: the arm back to a depth-only attachment (`Depth32Float`) with no stencil at all - what every pass had before stencil was modelled. |
| `VITASLOP_GXP_ONLY` | vitaslop-gpu/src/gxm/gxp_types.rs | Render ONLY recompiled draws, skipping the fixed-function draw for any call that has a working recompiled pipeline (`VITASLOP_GXP_ONLY`) - isolates the recompiler output for review. |
| `VITASLOP_GXP_PACK_COMP0` | vitaslop-gxp-shader/src/link.rs | `0` restores bit 1 as comp0's high selector bit for a 16-bit PACK source, which is what this decoder read before the corpus said bit 7 - see `decode_grp_pack`. |
| `VITASLOP_GXP_PACK_DEST_SLOT` | vitaslop-gxp-shader/src/usse/decode.rs | The SMLSI slot a repeating 0x40 VPCK's DESTINATION steps under: slot 0, the DEST byte (31:24), as for every other group's destination. |
| `VITASLOP_GXP_PACK_DEST_X2` | vitaslop-gxp-shader/src/usse/decode.rs | - |
| `VITASLOP_GXP_PACK_INTERNAL` | vitaslop-gxp-shader/src/usse/decode.rs | Where each operand of `word` sits for repeat purposes: the destination, then each source in the order [`decode`] puts them in `Instr::srcs`. |
| `VITASLOP_GXP_PAIR` | vitaslop-gxp-shader/tests/corpus.rs | `VITASLOP_GXP_PAIR=vert_867062a0,frag_866f5280` selects it. |
| `VITASLOP_GXP_PAIRS` | vitaslop-gpu/src/gxm/mod.rs | Whether the once-per-pair `gxp pair <key>: vprog hash ..., fprog hash ...` INDEX should be printed: explicitly via `VITASLOP_GXP_PAIRS`, or implicitly because some diagnostic that takes a pair KEY is set and the operator therefore needs to know which keys exist. |
| `VITASLOP_GXP_PAIR_CORPUS` | vitaslop-gxp-shader/tests/corpus.rs | `VITASLOP_GXP_PAIR_CORPUS=<dir>` selects the corpus, the same `<key>.vert.gxp` / `<key>.frag.gxp` directory [`link_every_pair_and_rank_the_failures`] reads. |
| `VITASLOP_GXP_PAIR_DUAL` | vitaslop-gxp-shader/tests/corpus.rs | Link one named (vertex, fragment) pair and print the COMPLETE WGSL module both stages become. |
| `VITASLOP_GXP_PASS_SPLIT_EVERY` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_PASS_SPLIT_EVERY=<n>` cuts a render pass every `n` draws, with no shader changed and no destination read added. |
| `VITASLOP_GXP_POSPROBE` | vitaslop-gxp-shader/src/link.rs | `1` - WHERE DID THIS DRAW'S VERTICES GO? |
| `VITASLOP_GXP_POSPROBE_DIV` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_GXP_POSPROBE_DIV=<d>` divides the NDC by `d` before the map, so the first divisor at which a rail comes off names the OVERSHOOT'S ORDER OF MAGNITUDE. |
| `VITASLOP_GXP_PRECOMPILE` | vitaslop-gpu/src/gpu_state.rs | OFF; `VITASLOP_GXP_PRECOMPILE=1` arms it. |
| `VITASLOP_GXP_PRECOMPILE_CROSS` | vitaslop-runtime/src/host_calls/state_shaders.rs | `VITASLOP_GXP_PRECOMPILE_CROSS`: for a title whose `sceGxmShaderPatcherCreateFragmentProgram` passes `vertexProgram = NULL`, offer the CROSS PRODUCT of the fragment programs it creates with the vertex programs it creates, and let the renderer keep the ones that LINK. |
| `VITASLOP_GXP_PREFETCH_CLAIM` | vitaslop-gxp-shader/src/link.rs | >>> A PREFETCH COORDINATE THAT LANDS ON LANES THE VERTEX NEVER WRITES IS RE-POINTED TO THE >>> LANES A FORWARDING CLAIM NAMES FOR ITS USAGE. |
| `VITASLOP_GXP_PREFETCH_PROJECTIVE` | vitaslop-gxp-shader/src/link.rs | Whether a projective prefetch divides by its `w` - see `container::PrefetchLookup::Projective`. |
| `VITASLOP_GXP_PREFETCH_U8` | vitaslop-gxp-shader/src/link.rs | `0` reads a one-register prefetch as one full-precision component even where the program reads it as four packed 8-bit channels - see the one-register case in `build_linked_module`. |
| `VITASLOP_GXP_PREFETCH_UNFED` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_GXP_PREFETCH_UNFED=0` - refuse the pair again instead, which drops the draw. |
| `VITASLOP_GXP_PROBE` | vitaslop-gxp-shader/src/module.rs | Diagnostic (`VITASLOP_GXP_PROBE=<bank><idx>[@<instr>][:f32/:bits=<hex>]`, e.g. `pa2@54`): return that register AS the colour instead of the shader's own result. |
| `VITASLOP_GXP_PROBE_SCALE` | vitaslop-gxp-shader/src/link.rs | Divide a probed value before it is written, so an HDR term reads back under the attachment's [0,1] clamp. |
| `VITASLOP_GXP_Q2_VEC` | vitaslop-gxp-shader/src/link.rs | >>> [`GXP_Q2`] ON THE NATIVE ARM: BOTH HALVES IN ONE CONVERSION, ONE PACK AND ONE UNPACK. |
| `VITASLOP_GXP_QUADS` | vitaslop-gpu/src/gxm/inputs.rs | `VITASLOP_GXP_QUADS=<hex-key>:<xmin>,<xmax>,<ymin>,<ymax>` - every SUBMISSION of the named pair whose position lane intersects the box, with every vertex's every lane. |
| `VITASLOP_GXP_REAL_PAIRS` | vitaslop-gxp-shader/tests/corpus.rs | This takes the run's own list (`VITASLOP_GXP_REAL_PAIRS`, the `vprog hash <h>, fprog hash <h>` lines a run prints with `VITASLOP_GXP_PAIRS=1`) and links only those - so every row is a draw the title issues and the engine drops. |
| `VITASLOP_GXP_RECOMPILE` | vitaslop-runtime/src/host_calls/state_resolve.rs | - |
| `VITASLOP_GXP_RETURN` | vitaslop-gpu/src/gxm/clip.rs | - |
| `VITASLOP_GXP_RETURN_KEYS` | vitaslop-gpu/src/gxm/build_pipeline.rs | - |
| `VITASLOP_GXP_SA` | vitaslop-gpu/src/gxm/inputs.rs | Diagnostic (`VITASLOP_GXP_SA=<key>:<v/f>:<reg>=<hexword>[,...]`): replace a default-uniform register with a chosen 32-bit word before the draw is submitted. |
| `VITASLOP_GXP_SA_DIRECT` | vitaslop-gxp-shader/src/link.rs | `0` restores the SA copy loop, `unroll` the constant-subscript copy - see [`resolve_sa_init`]. |
| `VITASLOP_GXP_SA_LITERAL_ALWAYS` | vitaslop-gxp-shader/src/link.rs | Is a container literal laid down for EVERY read that names its register (`VITASLOP_GXP_SA_LITERAL_ALWAYS=0` is the arm back to suppressing it wherever the secondary program writes the register at all)? |
| `VITASLOP_GXP_SA_UNCLAIMED` | vitaslop-gxp-shader/src/link.rs | The `VITASLOP_GXP_SA_UNCLAIMED` arm's value, as `(text, f32 bits)`, or `None` when it is off. |
| `VITASLOP_GXP_SIZE_BANKS` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_GXP_SIZE_BANKS=0` restores the pre-2026-08-20b emission - every register bank declared at the full [`BANK_REGS`] - and is the A/B arm for [`size_register_banks`]. |
| `VITASLOP_GXP_SOLID` | vitaslop-gpu/src/gxm/gxp_types.rs | Diagnostic (`VITASLOP_GXP_SOLID`): every recompiled draw outputs solid magenta with the depth test disabled, to answer "does the geometry rasterize on-screen at all?" |
| `VITASLOP_GXP_STATIC_MEM` | vitaslop-gxp-shader/src/module.rs | Resolve at EMIT time every memory load whose address is a window's own base register plus a constant: `{binding}_word(gxp_aN + K)` where `gxp_aN = sa[base] + O` becomes the constant element `{binding}[G >> 2][G & 3]`, `G = first_word + ((O + K) >> 2)`, when that word lies inside the window. |
| `VITASLOP_GXP_STREAM_COLUMN_MAX` | vitaslop-runtime/src/host_calls/state_gxm_programs.rs | - |
| `VITASLOP_GXP_STRICT` | vitaslop-gpu/src/gxm/fallback.rs | `VITASLOP_GXP_STRICT=1`: stop the run at the first shader pair the recompiler cannot translate, instead of dropping that pair's draws and carrying on. |
| `VITASLOP_GXP_TEXCOORD_NUDGE` | vitaslop-gpu/src/gxm/mod.rs | `VITASLOP_GXP_TEXCOORD_NUDGE=<eps>`: add `eps` (normalised units) to every 2-D `textureSample` coordinate - see [`nudge_texcoords`]. |
| `VITASLOP_GXP_TSTMSK_DEST` | vitaslop-gxp-shader/src/usse/decode.rs | - |
| `VITASLOP_GXP_UNCLIPPED_DEPTH` | vitaslop-gpu/src/gpu_state.rs | - |
| `VITASLOP_GXP_UNFED_TEXCOORD_DEFAULT` | vitaslop-gxp-shader/src/link.rs | Match the vertex's declared varying outputs to the fragment's declared interpolants BY USAGE and produce the interface between them: the flat list of interpolated components, plus the texture samples the PDS takes from them before the fragment code runs. |
| `VITASLOP_GXP_VARYING_CODE_ORDER` | vitaslop-gxp-shader/src/link.rs | `0` keeps a vertex program's output varyings in the container's order (attribute order or convention) instead of the order its own MOVES state - see `container::order_varyings_by_code`. |
| `VITASLOP_GXP_VARYING_LAYOUT` | vitaslop-gxp-shader/src/link.rs | Diagnostic (`VITASLOP_GXP_VARYING_LAYOUT=<vhash>:<usage>@<lane>x<comps>,...`): plan ONE vertex program against a lane layout typed by hand. |
| `VITASLOP_GXP_VARYING_ORDER` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_GXP_VARYING_ORDER=fragment` selects this reading so the two can be compared on that frame. |
| `VITASLOP_GXP_VARYING_RESOLVE` | vitaslop-gxp-shader/tests/corpus.rs | The reservation (`layout_from_forwarding_claims`, and its `VITASLOP_GXP_VARYING_RESOLVE= noreserve` arm) changes which varying sits in which lane, so it can change any title's picture. |
| `VITASLOP_GXP_VERT` | vitaslop-gxp-shader/tests/corpus.rs | The complete LINKED WGSL for one pair, selected by `VITASLOP_GXP_VERT` + `VITASLOP_GXP_FRAG` (file stems or content hashes, the same selector `print_one_blob` takes). |
| `VITASLOP_GXP_VERTEX_PASSTHROUGH` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_GXP_VERTEX_PASSTHROUGH=0` makes every recompiled draw repack its vertex stream into tightly-packed f32, which is what this renderer did unconditionally until 2026-09-10d. |
| `VITASLOP_GXP_VPROBE` | vitaslop-gxp-shader/src/link.rs | `v0` carries it, where `VITASLOP_GXP_VPROBE=0` already knows how to show it: `x` and `y` are the NDC mapped into [0,1] (0.5 is the centre, a saturated channel is off-screen in that axis), `z` is 1.0 when clip `w` is POSITIVE (0.0 is behind the eye, which no perspective divide brings back) and the alpha lane is 0.0 for a NaN. |
| `VITASLOP_GXP_VP_TRACE` | vitaslop-gpu/src/gpu_state.rs | Diagnostic (`VITASLOP_GXP_VP_TRACE`): report the viewport rectangle every recompiled draw is actually given, beside the guest viewport it was derived from. |
| `VITASLOP_GXP_WGSL_DIR` | vitaslop-gxp-shader/tests/corpus.rs | The live renderer can write this with `VITASLOP_GXP_WGSL_DIR`, but that costs a replay to the frame that binds the pair - minutes for a pair only a menu screen reaches. |
| `VITASLOP_GXP_WGSL_LOG` | vitaslop-gpu/src/gxm/build_pipeline.rs | - |
| `VITASLOP_GXP_WGSL_OUT` | vitaslop-gxp-shader/tests/corpus.rs | Write ONE linked WGSL module per FRAGMENT blob to `VITASLOP_GXP_WGSL_OUT` - the first vertex in the corpus that links with it, which is enough for any question about the FRAGMENT entry. |
| `VITASLOP_GXP_WGSL_OVERRIDE_DIR` | vitaslop-gpu/src/gxm/renderer_warm.rs | >>> NATIVE: TRANSLATE AND COMPILE THE PAIRS THE PATCHER NAMED, ON BACKGROUND THREADS, >>> WHILE THE TITLE IS STILL LOADING - so the frame that first draws them finds both. |
| `VITASLOP_GXP_WGSL_OVERRIDE_TEXT` | vitaslop-gpu/src/gxm/renderer_warm.rs | >>> NATIVE: TRANSLATE AND COMPILE THE PAIRS THE PATCHER NAMED, ON BACKGROUND THREADS, >>> WHILE THE TITLE IS STILL LOADING - so the frame that first draws them finds both. |
| `VITASLOP_GXP_YFLIP` | vitaslop-gpu/src/gxm/gxp_types.rs | Flip clip Y (`VITASLOP_GXP_YFLIP`, default off). |
| `VITASLOP_GXP_ZFIX` | vitaslop-runtime/src/software_rasterizer.rs | `RenderScene::depth_min`/`depth_scale` are read by exactly two things: the FIXED-FUNCTION MVP pipeline, and the recompiled path under `VITASLOP_GXP_ZFIX=range`. |
| `VITASLOP_HB_CMP` | vitaslop-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITASLOP_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITASLOP_HB_N=<n>`; every block entry prints the register file. |
| `VITASLOP_HB_CMP_BIT` | vitaslop-native/tests/homebrew_qsort.rs | - |
| `VITASLOP_HB_DUMP` | vitaslop-native/tests/homebrew_qsort.rs | - |
| `VITASLOP_HB_IMAGE` | vitaslop-native/tests/homebrew_qsort.rs | A VM over the whole image (the routines read past string ends in aligned words, so the image, not a slice, is the code), with the routine at `func` as the entry. |
| `VITASLOP_HB_N` | vitaslop-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITASLOP_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITASLOP_HB_N=<n>`; every block entry prints the register file. |
| `VITASLOP_HB_QSORT` | vitaslop-native/tests/homebrew_qsort.rs | Block trace for one run: set `VITASLOP_TRACE_BLOCKS=<lo>-<hi>` (emit-time) and `VITASLOP_HB_N=<n>`; every block entry prints the register file. |
| `VITASLOP_HB_STRCMP` | vitaslop-native/tests/homebrew_strings.rs | - |
| `VITASLOP_HB_STRLEN` | vitaslop-native/tests/homebrew_strings.rs | A VM over the whole image (the routines read past string ends in aligned words, so the image, not a slice, is the code), with the routine at `func` as the entry. |
| `VITASLOP_HEADLESS_FRAMES` | vitaslop-desktop/src/retail.rs | Env knobs (so one entry point serves any title without recompiling): - `VITASLOP_HEADLESS_FRAMES` - display flips to run to (default 180). |
| `VITASLOP_HEADLESS_NO_TAPS` | vitaslop-desktop/src/retail.rs | - Input: `--playbook` / `--tape` drive it; with neither, the built-in tap script runs (the historical title navigation), unless `VITASLOP_HEADLESS_NO_TAPS` is set, which runs input-free to the title screen. |
| `VITASLOP_HEADLESS_RENDER_FROM` | vitaslop-desktop/src/retail.rs | - `VITASLOP_HEADLESS_RENDER_FROM` - begin RENDERING at this frame while still WRITING only inside the shot window (default: `SHOT_FROM`, i.e. the two coincide as before). |
| `VITASLOP_HEADLESS_SHOT_EVERY` | vitaslop-desktop/src/retail.rs | - `VITASLOP_HEADLESS_SHOT_EVERY` - also write `<shot_dir>/fNNNNNN.png` every N display flips, so one run shows the whole boot SEQUENCE rather than only its last frame. |
| `VITASLOP_HEADLESS_SHOT_FROM` | vitaslop-desktop/src/retail.rs | - `VITASLOP_HEADLESS_SHOT_FROM` / `VITASLOP_HEADLESS_SHOT_TO` - restrict those shots to an inclusive frame window (default: the whole run). |
| `VITASLOP_HEADLESS_SHOT_TO` | vitaslop-desktop/src/retail.rs | - `VITASLOP_HEADLESS_SHOT_FROM` / `VITASLOP_HEADLESS_SHOT_TO` - restrict those shots to an inclusive frame window (default: the whole run). |
| `VITASLOP_HEADLESS_TIMING` | vitaslop-desktop/src/retail.rs | - `VITASLOP_HEADLESS_TIMING` - report per-frame GUEST cost (the emulated CPU work behind one display flip) and the GPU cost of rendering the final captured scene. |
| `VITASLOP_HEAP_BIG_GROW` | vitaslop-platform/src/heap.rs | New blocks come from this heap from the first allocation ([`route_all_allocations`]; `VITASLOP_HEAP_BIG_GROW=0` is the arm back to std's). |
| `VITASLOP_HEAP_OWNERS` | vitaslop-platform/src/heap.rs | # The OWNER ledger (`VITASLOP_HEAP_OWNERS=<min KB>`, both engines)  The backtrace ledger above cannot run in the browser - there is no backtrace there - and the browser is where the heap decides whether a title runs at all. |
| `VITASLOP_HEAP_TRACE` | vitaslop-platform/src/heap.rs | # The large-allocation ledger (`VITASLOP_HEAP_TRACE=<min MB>`, native only)  The two counters say HOW MUCH is held and never WHO holds it, and a renderer whose named caches add up to 200 MB under a 2,400 MB live figure has 2,200 MB of holders nobody can name from a cache line. |
| `VITASLOP_HITCH_AT` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_HOLD_BUTTONS` | vitaslop-native/tests/retail_boot_probe.rs | A minimal host world: a monotonic clock advancing one 60Hz tick per poll, no input, deterministic zero randomness. |
| `VITASLOP_HOLD_FROM` | vitaslop-native/tests/retail_boot_probe.rs | A minimal host world: a monotonic clock advancing one 60Hz tick per poll, no input, deterministic zero randomness. |
| `VITASLOP_HOLD_MEM` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_HOLD_TOUCH` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_HOME` | vitaslop-desktop/src/library.rs | - |
| `VITASLOP_HOSTCALL_WATCH` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_HOSTCALL_WATCH=<hex addr>[,<hex addr>...]` - print every host call that passes one of these guest addresses in any of its first four arguments. |
| `VITASLOP_HOST_WRITE_WATCH` | vitaslop-runtime/src/host_calls/memory.rs | `VITASLOP_HOST_WRITE_WATCH=<hex addr>[,...]`: report every write a HOST CALL makes to one of those guest addresses, with the bytes and the guest return address that asked for it. |
| `VITASLOP_INGEST_DEBUG` | vitaslop-ingest/src/filesdb.rs | Resolve every non-directory node to its full '/'-separated path (no leading slash), e.g. `"sce_module/libc.suprx"`. |
| `VITASLOP_INPLACE_COMPARE` | vitaslop-runtime/src/host_calls/resolve.rs | `VITASLOP_INPLACE_COMPARE=0`: skip the in-place compare of a dirty snapshot range (see `get_or_read_vertices`) - the negative control for its exactness. |
| `VITASLOP_INSTANCED_MEMO` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_INSTANCED_MEMO=0` - the negative control for the instanced expansion memo, which re-reads and re-expands every frame the way it did before. |
| `VITASLOP_IO_BANDWIDTH_KIBPS` | vitaslop-runtime/src/vita/iofilemgr.rs | Modelled sequential read bandwidth, in KiB per second (`VITASLOP_IO_BANDWIDTH_KIBPS`; `0` disables the model entirely). |
| `VITASLOP_IO_JOURNAL_FULL` | vitaslop-runtime/src/host_calls/files.rs | `VITASLOP_IO_JOURNAL_FULL=1`: every read also carries a hash of ALL its bytes. |
| `VITASLOP_IO_PARK_THRESHOLD_US` | vitaslop-runtime/src/vita/iofilemgr.rs | Every knob below (`VITASLOP_IO_BANDWIDTH_KIBPS`, `VITASLOP_IO_REQUEST_US`, `VITASLOP_IO_PARK_THRESHOLD_US`) used to read `std::env::var` directly, which on wasm32 always returns nothing - so the whole storage model was UNCONFIGURABLE on the one engine where its cost was ever observed, and an A/B against it silently ran a single arm [[vitaslop-a-verdict-over-a-broken-key-is-void]]. |
| `VITASLOP_IO_REQUEST_US` | vitaslop-runtime/src/vita/iofilemgr.rs | Fixed per-request cost in microseconds (`VITASLOP_IO_REQUEST_US`): the command round-trip a read pays whatever its size, so a stream of small reads is not free either. |
| `VITASLOP_IO_WALL_FLOOR` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_IO_WALL_FLOOR` (default on): the wall-clock floor that advances the game clock advances the storage clock too - see `VitaState::wall_floor_tick`. |
| `VITASLOP_JPEG_BENCH` | vitaslop-runtime/src/vita/jpeg.rs | `VITASLOP_JPEG_BENCH=<path to a .jpg>` selects the image. |
| `VITASLOP_JS_PROFILE` | vitaslop-web/src/lib.rs | See `VITASLOP_JS_PROFILE`. |
| `VITASLOP_LATE_RETIRE_SUPERSEDED` | vitaslop-runtime/src/capture.rs | `VITASLOP_LATE_RETIRE_SUPERSEDED=0`: the arm back for [`Capture::retire_oldest_untaken_frame`] - retire every resolved scene of an old untaken frame and keep every pending one. |
| `VITASLOP_LINK_NO_BODY_MEMO` | vitaslop-gxp-shader/src/link.rs | A stage body's WGSL text, emitted once per distinct program blob: the text is a function of the program alone, and a title links each program into many pairs (22% of a link was this emission, repeated for every pair). |
| `VITASLOP_LINK_NO_MEMO` | vitaslop-gxp-shader/src/link.rs | >>> A TRANSLATION IS A FUNCTION OF ITS INPUTS, SO IT IS DONE ONCE AND AHEAD WHEN IT CAN BE. |
| `VITASLOP_LINK_NO_RC_MEMO` | vitaslop-gxp-shader/src/link.rs | A program's decode, done once per distinct blob. |
| `VITASLOP_LINK_OLD_F16` | vitaslop-gxp-shader/src/link.rs | Whether `expr` can only ever hold a value that is ALREADY exactly a 16-bit float, so the store rounding it would round nothing. |
| `VITASLOP_LINK_OLD_PARSE` | vitaslop-gxp-shader/src/link.rs | Split `line` into the store it performs, if it is one of the recognised shapes, and the right-hand text that store did not account for. |
| `VITASLOP_LINK_OLD_REWRITE` | vitaslop-gxp-shader/src/link.rs | [`rewrite_half_line`] appended to `out` - and a line with nothing to rewrite (no kept store, no half read at all) appended AS IS, with no allocation: most lines of a module. |
| `VITASLOP_LINK_OLD_STRAY` | vitaslop-gxp-shader/src/link.rs | Every bank subscript in `text`: `Ok` names a register, `Err` a bank subscripted by something that is not a literal and therefore reaches anywhere in it. |
| `VITASLOP_LINK_PROFILE` | vitaslop-gxp-shader/src/link.rs | `VITASLOP_LINK_PROFILE=1` (native only): cumulative microseconds per link phase - `[recompile both, interface+plans, emit bodies, assemble module, post-passes]`. |
| `VITASLOP_LINK_VAR_ADDEND` | vitaslop-runtime/src/link.rs | `VITASLOP_LINK_VAR_ADDEND=0` drops it, as the linker did before 2026-09-28: an A/B arm. |
| `VITASLOP_LOG` | vitaslop-web/src/logging.rs | Call AFTER the page's knobs are applied, so `VITASLOP_LOG` is visible. |
| `VITASLOP_MAIN_EXEC` | vitaslop-web/src/lib.rs | The title's modules with the executable a `sceAppMgrLoadExec` named in the main executable's place, when this run is that exec's process (`VITASLOP_MAIN_EXEC`, set by the page that rebooted the emulator for it). |
| `VITASLOP_MAX_FRAMES` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_MAX_ROUNDS` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_MEM_CHANGE_WATCH` | vitaslop-runtime/src/host_calls/state_mem_windows.rs | `VITASLOP_MEM_CHANGE_WATCH=<hex addr>:<bytes>[,...]`: at every scene end, report each range whose bytes differ from the last look - the frame and the new head bytes. |
| `VITASLOP_MEM_DUMP` | vitaslop-runtime/src/host_calls/state_mem_windows.rs | `VITASLOP_MEM_DUMP=<hex addr>:<bytes>[,...]`: write those guest byte ranges to `mem-<addr>.bin` in the working directory, once, at the first END SCENE or window-bearing draw of the display frame named by `VITASLOP_MEM_DUMP_AT` (or immediately if that is unset). |
| `VITASLOP_MEM_DUMP_AT` | vitaslop-runtime/src/host_calls/state_mem_windows.rs | `VITASLOP_MEM_DUMP=<hex addr>:<bytes>[,...]`: write those guest byte ranges to `mem-<addr>.bin` in the working directory, once, at the first END SCENE or window-bearing draw of the display frame named by `VITASLOP_MEM_DUMP_AT` (or immediately if that is unset). |
| `VITASLOP_MEM_FIND` | vitaslop-web/src/lib.rs | TEMPORARY TELEMETRY (`VITASLOP_MEM_FIND=<frame>:<hex bytes>[,<hex bytes>...]`): at the first guest frame at or after `<frame>`, scan the whole guest memory for each byte pattern and name up to 24 addresses holding it, with the 16 bytes around each. |
| `VITASLOP_MEM_SCAN` | vitaslop-runtime/src/host_calls/state_mem_windows.rs | `VITASLOP_MEM_SCAN=<frame>:<hex word>[,<hex word>...]`: at the first scene end at or after `frame`, list every 4-aligned guest address holding each word (64 at most each). |
| `VITASLOP_MEM_WINDOW_FROM_TARGET` | vitaslop-platform/src/gpu.rs | `VITASLOP_MEM_WINDOW_FROM_TARGET=0`: the arm back to a shader memory window that reads the guest's bytes even where this frame rendered a 64-bit target - see `GxmRenderer::fill_windows_from_raw_targets`. |
| `VITASLOP_MEM_WINDOW_SKIP_COVERED` | vitaslop-platform/src/gpu.rs | `VITASLOP_MEM_WINDOW_SKIP_COVERED=0`: the arm back to reading, copying and uploading every byte of a memory window the GPU then fills from a raw target (see [`raw_window_fill_cover`]). |
| `VITASLOP_MOVIE` | vitaslop-runtime/src/vita/video.rs | Where the test puts things in that region. |
| `VITASLOP_MOVIE_AUDIO_BACKLOG` | vitaslop-runtime/src/vita/video.rs | `VITASLOP_MOVIE_AUDIO_BACKLOG=<frames>` overrides it; `24` is the old cap, the A/B arm. |
| `VITASLOP_MOVIE_DUMP_DIR` | vitaslop-runtime/src/vita/avcdec.rs | `VITASLOP_MOVIE_DUMP_DIR=<dir>` writes every `VITASLOP_MOVIE_DUMP_EVERY`th picture (default 30) as `movie-<n>.png`, converted out of the surface the guest was just given - so it is the guest's bytes that are looked at, not the decoder's. |
| `VITASLOP_MOVIE_DUMP_EVERY` | vitaslop-runtime/src/vita/avcdec.rs | `VITASLOP_MOVIE_DUMP_DIR=<dir>` writes every `VITASLOP_MOVIE_DUMP_EVERY`th picture (default 30) as `movie-<n>.png`, converted out of the surface the guest was just given - so it is the guest's bytes that are looked at, not the decoder's. |
| `VITASLOP_MOVIE_PICTURE_HASH` | vitaslop-runtime/src/vita/avcdec.rs | `VITASLOP_MOVIE_PICTURE_HASH=1` prints one line per picture: which picture it is, its shape, and a hash of the exact bytes the guest's buffer now holds. |
| `VITASLOP_MOVIE_SUBSTITUTE` | vitaslop-runtime/src/vita/video.rs | >>> OPEN A DIFFERENT MOVIE THAN THE TITLE ASKED FOR > > > (`VITASLOP_MOVIE_SUBSTITUTE=app0:Data/Movie/SOMETHING.mp4`). |
| `VITASLOP_MP4_AUDIO` | vitaslop-runtime/src/vita/video.rs | `VITASLOP_MP4_AUDIO=0` withholds audio, which is the A/B arm for any title whose demux behaves differently once a second stream appears. |
| `VITASLOP_MP4_AUDIO_READ_AHEAD_MS` | vitaslop-runtime/src/vita/video.rs | `VITASLOP_MP4_AUDIO_READ_AHEAD_MS` overrides it. |
| `VITASLOP_MP4_GUEST_IO_KB` | vitaslop-runtime/src/vita/video.rs | `VITASLOP_MP4_GUEST_IO_KB` overrides it. |
| `VITASLOP_MP4_GUEST_OPS` | vitaslop-runtime/src/vita/video.rs | The body of [`mp4_open_file`], as a plain function so it can use guard clauses. |
| `VITASLOP_MP4_READ_AHEAD_MS` | vitaslop-runtime/src/vita/video.rs | [`READ_AHEAD_US`], or `VITASLOP_MP4_READ_AHEAD_MS` - the arm for a player that keeps its own clock and wants a deeper prebuffer than two frames. |
| `VITASLOP_MP4_UNITS` | vitaslop-runtime/src/vita/video.rs | `VITASLOP_MP4_UNITS=none`: never return an access unit. |
| `VITASLOP_NAME` | vitaslop-desktop/src/shell.rs | - |
| `VITASLOP_NEON_CACHE` | vitaslop-transpiler/src/emit.rs | ON by default; `VITASLOP_NEON_CACHE=0` is the A/B arm that restores the per-operand gather and scatter, and the arm the execution test compares against. |
| `VITASLOP_NGS_BLOCK_STATE` | vitaslop-runtime/src/vita/ngs.rs | SceInt32 sceNgsVoiceSetParamsBlock(SceNgsHVoice voice, const SceNgsModuleParamHeader *pParamData, SceUInt32 uSize, SceInt32 *pnErrorCount)  Apply a whole block of module parameters in one call - the batch form of lock / write / [`voice_unlock_params`], and the form this title's music path uses. |
| `VITASLOP_NGS_CB_SYNC` | vitaslop-runtime/src/vita/audio.rs | Whether `sceAudioOutOutput` runs the NGS callbacks its mix raised on its own thread before returning (the device's order) - see [`out_output`]. |
| `VITASLOP_NGS_VOICE_HANDLE_MEMO` | vitaslop-runtime/src/vita/ngs.rs | SceInt32 sceNgsSystemRelease(SceNgsHSynSystem system): every rack goes with the system, so every voice stops - see [`rack_release`]. |
| `VITASLOP_NGS_VOICE_PEAKS` | vitaslop-runtime/src/vita/at9.rs | `VITASLOP_NGS_VOICE_PEAKS=1`: keep every voice's lifetime source peak and RMS and report the loudest at exit (`mix_report`). |
| `VITASLOP_NGS_VOICE_RAW` | vitaslop-runtime/src/vita/at9.rs | `VITASLOP_NGS_VOICE_RAW=<base>`: every voice's decoded grain, BEFORE any gain, appended to `<base>.<handle>.<channels>ch.raw` as s16le at the port rate, plus one line per voice per grain in `<base>.csv` - `grain,voice,rms,gain` - so a voice's loudness can be read against TIME (the raw files hold only the grains it played). |
| `VITASLOP_NGS_ZERO_LEVEL` | vitaslop-runtime/src/vita/at9.rs | A level of exactly 0.0 is a field the title never wrote, so unity stands (`VITASLOP_NGS_ZERO_LEVEL=silent` restores taking it literally). |
| `VITASLOP_NID_DIGEST` | vitaslop-runtime/src/host_calls/env.rs | Inert (and untouched) unless `VITASLOP_NID_DIGEST` asked for it. |
| `VITASLOP_NONLOCAL_RETURNS` | vitaslop-transpiler/src/emit.rs | A few operators per call; `VITASLOP_NONLOCAL_RETURNS=0` is the arm without them. |
| `VITASLOP_NO_BC` | vitaslop-runtime/src/software_rasterizer.rs | It matters most on the device that needs it most: a phone GPU with no BC support decodes every compressed guest texture on the CPU [[vitaslop-phone-gpu-has-no-bc]], and MEASURED on a retail golf title under that rig (`VITASLOP_NO_BC=1`) the BC families are **95.9 MB of the run's 270.5 MB of texture decode**. |
| `VITASLOP_NO_FAST_IMPORT` | vitaslop-runtime/src/vita/mod.rs | # The A/B arms, and why the DEFAULT is still the old list Three points from ONE build, chosen at run time: - `VITASLOP_NO_FAST_IMPORT=1` - nothing is fast, every call takes the suspending trap; - the default - the hand-written 22 ([`CURATED_FAST_NIDS`]), i.e. today's behaviour; - `VITASLOP_FAST_IMPORT_CURATED=1` - the old hand-written 22 (the falsifier; derived is now the default). |
| `VITASLOP_NO_INLINE_CLIB` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_CLIB`: route `sceClibMemcpy`, `sceClibMemset` and `sceClibMemcmp` through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_DELAY` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_DELAY`: route every `sceKernelDelayThread` through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_IMPORTS` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_IMPORTS`: route every host call through the host, even the ones the transpiler could emit inline. |
| `VITASLOP_NO_INLINE_LWMUTEX` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_LWMUTEX`: route the lightweight-mutex lock and unlock through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_MUTEX` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_MUTEX`: route `sceKernelLockMutex`/`sceKernelUnlockMutex` through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_RESERVE` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_RESERVE`: route `sceGxmReserve{Vertex,Fragment}DefaultUniformBuffer` through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_STUBS` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_STUBS`: route the constant-return stubs through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_TEXTURE` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_TEXTURE`: route `sceGxmSetFragmentTexture` through the host, leaving every other inline form on. |
| `VITASLOP_NO_INLINE_UNIFORM_DATA` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_NO_INLINE_UNIFORM_DATA`: route `sceGxmSetUniformDataF` through the host, leaving every other inline form on. |
| `VITASLOP_NO_NGS_MIX` | vitaslop-runtime/src/vita/audio.rs | `VITASLOP_NO_NGS_MIX`: skip the NGS decode-and-mix entirely, leaving the guest's output buffer as it found it (silent). |
| `VITASLOP_OUTPUT_SIZE` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_PACE_FLOOR_FREE` | vitaslop-web/src/lib.rs | Whether the live loop leaves the wall floor's clock gain out of a frame's charge - see the charge in `run_live`. |
| `VITASLOP_PACE_REFUND` | vitaslop-web/src/lib.rs | Whether the pacing loop refunds the one-period floor it charged short frames out of later long ones - see the charge in `run_live`. |
| `VITASLOP_PACKED_CACHE_MB` | vitaslop-gpu/src/gxm/caches.rs | `VITASLOP_PACKED_CACHE_MB` sets it; `=0` removes the byte bound entirely, which is the arm back to the entry cap alone. |
| `VITASLOP_PARALLEL_PIPELINES` | vitaslop-gpu/src/gpu_state.rs | Native: a frame's new pipelines are built on several threads ahead of the encode - see `GxmRenderer::prebuild_pipelines`. |
| `VITASLOP_PATCH_STUBS` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_PAUSE_ON_BLUR` | vitaslop-desktop/src/retail.rs | Run the retail title in `dir` in a live window until the window closes or the guest exits. |
| `VITASLOP_PEEK` | vitaslop-desktop/src/retail.rs | `VITASLOP_PEEK=<hex addr>[/<dec off>]*:<len>[,...]`: hex-dump guest memory at the END of a headless run, as words with their addresses. |
| `VITASLOP_PERF` | vitaslop-native/src/perf.rs | Is perf accounting on (`VITASLOP_PERF` set)? |
| `VITASLOP_PERF_CONSOLE` | vitaslop-web/src/lib.rs | Whether the per-window performance report is also written to the browser CONSOLE (`VITASLOP_PERF_CONSOLE`). |
| `VITASLOP_PERF_FROM` | vitaslop-desktop/src/retail.rs | `VITASLOP_PERF_FROM=<frame>`: reset the profilers when the guest reaches this frame, so the exit report covers gameplay and not the boot. |
| `VITASLOP_PIPELINE_DEFER` | vitaslop-web/src/lib.rs | `VITASLOP_PIPELINE_DEFER=0`: the arm back - a present waits for every pipeline still compiling instead of being declined. |
| `VITASLOP_PIPELINE_DEFER_MAX_MS` | vitaslop-web/src/lib.rs | `VITASLOP_PIPELINE_DEFER_MAX_MS`: overrides [`PIPE_DEFER_MAX_MS_DEFAULT`]. |
| `VITASLOP_PIPE_LOG` | vitaslop-gpu/src/gxm/gxp_types.rs | `VITASLOP_PIPE_LOG=1`: one status line per pipeline built - the frame, the pair, and the baked state it was built under (format, samples, cull, vertex layout, raster = depth, stencil, blend). |
| `VITASLOP_PIXEL_TRACE` | vitaslop-runtime/src/software_rasterizer.rs | Draw one scene onto an EXISTING framebuffer and depth buffer, composing with whatever is already there. |
| `VITASLOP_PKG` | vitaslop-ingest/src/stream.rs | A pkg's item table, read over a source that only ever hands out RANGES (`VITASLOP_PKG=<file>`): every item name resolves, and the names come out of the one batched read the same as they do one at a time. |
| `VITASLOP_POISON_UNRESOLVED_VARS` | vitaslop-runtime/src/link.rs | - |
| `VITASLOP_POKE` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_POLL_ADDR` | vitaslop-native/src/threaded.rs | Guest address to sample after each host call, from `VITASLOP_POLL_ADDR` (hex). |
| `VITASLOP_POOL_SMALL_BUFFERS` | vitaslop-gpu/src/gxm/buffers.rs | A buffer of exactly this size and usage, if one is waiting. |
| `VITASLOP_PREPARE_SPLIT` | vitaslop-gpu/src/gxm/prepare.rs | `VITASLOP_PREPARE_SPLIT=1` asks for them. |
| `VITASLOP_PREPOKE` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_PRESENT_LOG` | vitaslop-web/src/lib.rs | Render one freshly-executed FRAME - every scene the guest submitted between flips, in order - to the canvas through the general renderer. |
| `VITASLOP_PRESENT_PROBE` | vitaslop-web/src/lib.rs | Reads back WHAT WE PRESENTED, when `VITASLOP_PRESENT_PROBE` asks for it. |
| `VITASLOP_PRESENT_SHOT` | vitaslop-web/src/lib.rs | If a mapped read is ready, describe it and release the buffer. |
| `VITASLOP_PROMOTE_POISON` | vitaslop-transpiler/src/emit.rs | `VITASLOP_PROMOTE_POISON=<n>` - the FALSIFIER for register promotion. |
| `VITASLOP_PROMOTE_REGS` | vitaslop-transpiler/src/emit.rs | `VITASLOP_PROMOTE_REGS=1` - hold the ARM register file in wasm LOCALS along each straight-line run instead of reading and writing its globals every time. |
| `VITASLOP_PSARC` | vitaslop-runtime/src/psarc.rs | Read a REAL archive: `VITASLOP_PSARC=<path to a .psarc>`, optionally `VITASLOP_PSARC_FILE=<a path inside it>` to dump the head of one entry. |
| `VITASLOP_PSARC_FILE` | vitaslop-runtime/src/psarc.rs | Read a REAL archive: `VITASLOP_PSARC=<path to a .psarc>`, optionally `VITASLOP_PSARC_FILE=<a path inside it>` to dump the head of one entry. |
| `VITASLOP_PVRTC_DECODE` | vitaslop-runtime/src/software_rasterizer.rs | # Why the slow path is kept reachable `VITASLOP_PVRTC_DECODE=per-texel` forces every PVRTC texture through [`crate::pvrtc::texel`], the oracle the whole-image pass was written against. |
| `VITASLOP_QUANTUM_CPU_US` | vitaslop-runtime/src/host_calls/env.rs | [`QUANTUM_CPU_US`], overridable per-run by `VITASLOP_QUANTUM_CPU_US` (the knob exists to take the calibration measurement and to A/B it; 0 restores the pre-calibration behaviour of a game clock that only moves on a flip or an idle). |
| `VITASLOP_QUANTUM_FUEL` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_RAW_WORD_VIEW` | vitaslop-gpu/src/gpu_state.rs | Whether a sampler reading one 32-bit word of a raw 64-bit surface as a double-width texture is bound to that word view (see the pass encoder). |
| `VITASLOP_REACH_MEMO` | vitaslop-gxp-shader/src/reach.rs | `VITASLOP_REACH_MEMO=0` walks the program for every draw, the arm back from the answer memo in [`per_draw_extents`]. |
| `VITASLOP_REGION_CLIP_SCENE` | vitaslop-runtime/src/vita/gxm.rs | - |
| `VITASLOP_REGTRACE` | vitaslop-native/src/threaded.rs | `VITASLOP_REGTRACE=<lo>-<hi>:<path>` - append the reg+flag file per block entry in `[lo,hi]` (starting once the snapshot has fired, or immediately if none is configured). |
| `VITASLOP_REGTRACE_MAX` | vitaslop-native/src/threaded.rs | `VITASLOP_REGTRACE_MAX=<n>` caps the register trace at `n` lines (0 = unbounded). |
| `VITASLOP_REGTRACE_VFP` | vitaslop-native/src/threaded.rs | Append one `pc r0..r15 n z c v [mADDR=VAL...] tTHID` line (all hex, flags 0/1) to the register trace. |
| `VITASLOP_REGTRACE_WATCH` | vitaslop-native/src/threaded.rs | `VITASLOP_REGTRACE_WATCH=<hex guest addr>[,<hex guest addr>...]` - append the WORD AT each address to every register-trace line, as extra `mNNNNNNNN=VVVVVVVV` fields. |
| `VITASLOP_REPLAY_BGRA` | vitaslop-web/src/frame_replay.rs | - |
| `VITASLOP_REPLAY_EARLY` | vitaslop-web/src/frame_replay.rs | - |
| `VITASLOP_REPLAY_TARGET` | vitaslop-web/src/frame_replay.rs | - |
| `VITASLOP_RESIDENT_COMPACT_EARLY` | vitaslop-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITASLOP_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITASLOP_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITASLOP_ARENA_TRIM` (drop idle trailing pass arenas), `VITASLOP_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITASLOP_RESIDENT_GEOM` | vitaslop-gpu/src/gxm/gxp_types.rs | `VITASLOP_RESIDENT_GEOM=0` is the A/B arm. |
| `VITASLOP_RESIDENT_GEOM_MB` | vitaslop-gpu/src/gxm/gxp_types.rs | The byte budget for each of the two heaps (`VITASLOP_RESIDENT_GEOM_MB`, per heap). |
| `VITASLOP_RESIDENT_IDLE_FRAMES` | vitaslop-gpu/src/gxm/resident.rs | >>> FORGET THE SLICES NO DRAW HAS BOUND FOR `idle` FRAMES - their `Arc`s are RUST >>> MEMORY, and nothing else ever releases it until the GPU heap fills. |
| `VITASLOP_RESOLVE_CHUNK` | vitaslop-runtime/src/host_calls/resolve.rs | `VITASLOP_RESOLVE_CHUNK=<draws>`: how many draws the RESOLVER reads per hold of the snapshot lock (default 16); `0` holds it for the whole job, which is what this did before. |
| `VITASLOP_ROUNDS_PER_FRAME` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_RTT_BG_CACHE` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_RTT_BG_CACHE=0` restores the OLD behaviour: a sampler bind group naming a render target is rebuilt every frame instead of being keyed by `rtt_epoch`. |
| `VITASLOP_RTT_CLEAR_PROBE` | vitaslop-gpu/src/gxm/renderer_chain.rs | - |
| `VITASLOP_RTT_GAMMA_BY_TEXTURE` | vitaslop-gpu/src/gpu_state.rs | Whether a sampler over a GAMMA-CORRECT render target decodes by the TEXTURE's own gamma mode (the default) rather than always - see the `Bind::RenderedLinear` arm of `make_sampler_bg`. |
| `VITASLOP_RTT_GRID_FRAMES` | vitaslop-web/src/browser_sched.rs | - |
| `VITASLOP_RTT_PROBE_FIND` | vitaslop-runtime/src/rtt_writeback.rs | TEMPORARY TELEMETRY (`VITASLOP_RTT_PROBE_FIND=<rrggbb>[+<rrggbb>...]`): name every written-back target that CONTAINS one of those colours - with the first pixel found, how many match, and the frame. |
| `VITASLOP_RTT_PROBE_LOG` | vitaslop-runtime/src/rtt_writeback.rs | TEMPORARY TELEMETRY (`VITASLOP_RTT_PROBE_LOG=1`): print every written-back target's texel(24,1) EVERY frame, not once. |
| `VITASLOP_RTT_SELF_WINDOW` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_RTT_SELF_WINDOW=0` is the arm back for a draw sampling a window of the target its own pass is writing - see the self-window block in `encode_chain`. |
| `VITASLOP_RTT_SELF_WINDOW_SCENE_START` | vitaslop-gpu/src/gpu_state.rs | Whether a self window lying under its reader's own pixels is filled from the attachment as the pass found it (the tile GPU's answer) rather than as the earlier draws left it - see the self-window block in `encode_chain`. |
| `VITASLOP_RTT_STALE_EXTENT` | vitaslop-gpu/src/gpu_state.rs | Whether a held render target is refused as a sampler source when this frame has written its address at a DIFFERENT extent (see the `live_extents` rule in the pass encoder). |
| `VITASLOP_RTT_SUBRECT` | vitaslop-gpu/src/gpu_state.rs | Whether a sampler naming a SUB-RECTANGLE of a rendered target (an interior address with the target's own pitch) gets that window rather than the whole target - see `encode_pass`. |
| `VITASLOP_RTT_SUBRECT_HELD` | vitaslop-gpu/src/gpu_state.rs | Whether the sub-rectangle rule also covers a texture at a target's BASE address that is smaller than the target, and a target held from an EARLIER frame - see `encode_pass`. |
| `VITASLOP_RTT_SUBRECT_HELD_INTERIOR` | vitaslop-conformance-harness/tests/vita_gxmconf_real.rs | The INTERIOR window of a held target is checked only with `VITASLOP_RTT_SUBRECT_HELD_INTERIOR=1` - off by default, see `subrect_held_interior`. |
| `VITASLOP_RTT_WRITEBACK_DELAY_MS` | vitaslop-web/src/lib.rs | `VITASLOP_RTT_WRITEBACK_DELAY_MS`: a copy is not handed over, and its slot stays mapped, until this long after it was CAPTURED - the desktop rig for a device whose GPU runs hundreds of milliseconds behind (the phone's baseball title read ~400 ms), so the ring's pressure and the probe's staleness can be measured here. |
| `VITASLOP_RTT_WRITEBACK_FLOAT` | vitaslop-runtime/src/rtt_writeback.rs | The guest's bytes per pixel for a colour format this writeback can produce, or `None` for one it cannot. |
| `VITASLOP_RTT_WRITEBACK_MAX_AGE_MS` | vitaslop-web/src/lib.rs | >>> THE WRITEBACK AGE BOUND: a present DECLINES while the oldest render-target copy still in flight is older than this many ms (`VITASLOP_RTT_WRITEBACK_MAX_AGE_MS`, DEFAULT 0 = OFF - an arm for the phone, see the last paragraph). |
| `VITASLOP_RTT_WRITEBACK_SYNC_MS` | vitaslop-web/src/lib.rs | - |
| `VITASLOP_SAMPLER_NARROW` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | Whether a draw decodes only the texture units its fragment program DECLARES - see [`ProgramReflection::sampler_units`]. |
| `VITASLOP_SCAN_WORD` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_SCENE_LIMIT` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_SCHED_CORES` | vitaslop-runtime/src/sched.rs | `VITASLOP_SCHED_CORES=<n>`: cap the baton to the top `n` runnable PRIORITIES, as the console's core count would. |
| `VITASLOP_SCHED_RR` | vitaslop-runtime/src/sched.rs | `VITASLOP_SCHED_RR=1`: round-robin every runnable thread, ignoring priority. |
| `VITASLOP_SCHED_TRACE` | vitaslop-runtime/src/sched.rs | `VITASLOP_SCHED_TRACE=<from>-<to>` (display frames, inclusive): print one line per scheduling transition inside that window - every pick, every block WITH WHAT IT IS WAITING ON, every wake, and every idle clock jump, each stamped with the frame and the virtual clock. |
| `VITASLOP_SEMA_TRAIL` | vitaslop-runtime/src/vita/sync.rs | `VITASLOP_SEMA_TRAIL=<uid>[,<uid>...]` (hex with `0x`, else decimal): when a thread PARKS on one of these semaphores, print the plausible saved return addresses on its stack. |
| `VITASLOP_SET_EVF` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_SHELL_MENU_AT` | vitaslop-desktop/src/shell.rs | `VITASLOP_SHELL_SHOT=<png>` (+ `VITASLOP_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITASLOP_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITASLOP_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITASLOP_SHELL_SCREEN` | vitaslop-desktop/src/shell.rs | `VITASLOP_SHELL_SHOT=<png>` (+ `VITASLOP_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITASLOP_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITASLOP_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITASLOP_SHELL_SHOT` | vitaslop-desktop/src/shell.rs | `VITASLOP_SHELL_SHOT=<png>` (+ `VITASLOP_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITASLOP_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITASLOP_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITASLOP_SHELL_SHOT_AT` | vitaslop-desktop/src/shell.rs | `VITASLOP_SHELL_SHOT=<png>` (+ `VITASLOP_SHELL_SCREEN=library/settings/settings:<ID>/import/ import:<tab>/import-pick:<pkg>/<work.bin>/import-go:<pkg>/<licence> (the package tab's Import) or import-go:<path>[/<path>...] (a drop)/diagnostics/about/capture/ title:<ID>/play:<ID>/menu:<ID>`): open that screen - or PLAY that title through the library's own Play path, loading screen and LoadExec included (`menu:` also opens the in-game menu once the title has run `VITASLOP_SHELL_MENU_AT` frames, default 120) - write the window as it SHOWS it after `VITASLOP_SHELL_SHOT_AT` redraws (default 40: egui lays out over a couple of passes, an icon loads in one; for `play:` the count starts when the title runs, for `menu:` when the menu opens), and exit. |
| `VITASLOP_SHOT_DIR` | vitaslop-native/tests/retail_boot_probe.rs | Read and format one watched value from current guest memory. |
| `VITASLOP_SHOT_FRAMES` | vitaslop-web/src/lib.rs | `VITASLOP_SHOT_FRAMES=<f>,<f>,...`: GUEST frames to photograph, oldest first - the first present at or past each one is copied (full size) and posted as a `presentshot` line. |
| `VITASLOP_SHOT_LAST` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_SIGNATURE` | vitaslop-desktop/src/retail.rs | - |
| `VITASLOP_SIGNATURE_EVERY` | vitaslop-desktop/src/retail.rs | `VITASLOP_SIGNATURE_EVERY=<n>`: print the RUNNING determinism signature every `n` frames, as `sigtrace f<frame> <hash>` (see [`RetailGuest::trace_signature`]). |
| `VITASLOP_SLOW_FRAME_US` | vitaslop-web/src/lib.rs | A healthy run never reaches it: desktop ~7 ms, and a phone-cost CPU (`VITASLOP_SLOW_FRAME_US=25000`) ~120-130 ms. |
| `VITASLOP_SLOW_PAIRS` | vitaslop-gxp-shader/tests/corpus.rs | ```text VITASLOP_SLOW_PAIRS=<dir> VITASLOP_LINK_PROFILE=1 \ cargo test --release -p vitaslop-gxp-shader --test corpus -- --ignored --nocapture profile_slow_pairs ``` |
| `VITASLOP_SMP` | vitaslop-conformance-harness/src/lib.rs | The SAME corpus, transpiled as an SMP build (`VITASLOP_SMP`'s codegen: atomic exclusives over a per-instance monitor, real fences, no dirty-mark coalescing). |
| `VITASLOP_SMP_ASYNC_RESOLVE` | vitaslop-native/src/smp.rs | The flip's geometry and texture-set reads on a RESOLVER thread of their own, applied by the presenter before it takes the frame - the browser's `VITASLOP_SMP_ASYNC_RESOLVE`, same knob, same default (on whenever [`overlap`] is). |
| `VITASLOP_SMP_DEFER_TEXTURES` | vitaslop-runtime/src/host_calls/resolve.rs | ON whenever a resolver is attached (`VITASLOP_SMP_DEFER_TEXTURES=0` is the arm back), and only on the recompiled path (the fixed-function material reads the list at the draw). |
| `VITASLOP_SMP_EARLY_PAUSE_ALL` | vitaslop-web/src/smp.rs | Pause every guest worker for a small-target completion's whole render + readback (`VITASLOP_SMP_EARLY_PAUSE_ALL=1`), or - the DEFAULT since 27c - only for its write into guest memory. |
| `VITASLOP_SMP_FIBER_NEAR` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_FIBER_NEAR=1`: a fiber's backing thread is placed on its runner's worker. |
| `VITASLOP_SMP_FORWARD` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_SMP_FORWARD` still wins - it is the bisection override. |
| `VITASLOP_SMP_GUEST_SLOW` | vitaslop-web/src/smp.rs | `VITASLOP_SMP_GUEST_SLOW`: the extra multiple of each guest slice to spin - see its use in `helper_loop`. |
| `VITASLOP_SMP_LATE_PRESENT` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_LATE_PRESENT=0` is the arm. |
| `VITASLOP_SMP_LOCKSTEP` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_LOCKSTEP=<guest instructions>`, default [`LOCKSTEP_DEFAULT`] (one scheduling quantum, ~1.1 ms of Vita time); `0` is the arm back (cores run free). |
| `VITASLOP_SMP_LWMUTEX_INLINE` | vitaslop-runtime/src/vita/mod.rs | `VITASLOP_SMP_LWMUTEX_INLINE` (default on): whether a parallel link inlines the lightweight mutex as compare-and-swaps (`InlineOp::LwMutexSmp`) rather than refusing it. |
| `VITASLOP_SMP_OVERLAP` | vitaslop-native/src/smp.rs | ON by default, as in the browser - whose measurement is the reason (the run worker's frame cost went to ~0 there); `VITASLOP_SMP_OVERLAP=0` makes every present wait for every worker to reach a switch point (stop-the-world). |
| `VITASLOP_SMP_PLACE` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_PLACE` - the browser's placement modes, `apart` the default. |
| `VITASLOP_SMP_RT_THROUGH_GATE` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_RT_THROUGH_GATE=0`. |
| `VITASLOP_SMP_SLOW_EXCLUDE_GXM` | vitaslop-runtime/src/perf.rs | `VITASLOP_SMP_SLOW_EXCLUDE_GXM=1` - a MEASUREMENT RIG for the phone proxy only. |
| `VITASLOP_SMP_SPIN_CAP_US` | vitaslop-web/src/smp.rs | >>> ADAPTIVE SPIN: the ceiling, in microseconds, on how long a guest worker polls its doorbell before sleeping WHEN ITS RECENT MID-FRAME WAITS SAY A HAND-OFF IS COMING (`VITASLOP_SMP_SPIN_CAP_US`, default 400; 0 turns adaptive spinning off). |
| `VITASLOP_SMP_SPIN_US` | vitaslop-web/src/smp.rs | `VITASLOP_SMP_SPIN_US`: how long a guest worker with nothing to run polls its doorbell before sleeping on it. |
| `VITASLOP_SMP_TIMEOUT_YIELDS` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_TIMEOUT_YIELDS=0`. |
| `VITASLOP_SMP_TRACE` | vitaslop-web/src/smp.rs | Whether `VITASLOP_SMP_TRACE` is armed at all - for a caller that would otherwise take clock readings only the trace consumes. |
| `VITASLOP_SMP_UNPIN_STARVED` | vitaslop-native/src/smp.rs | `VITASLOP_SMP_UNPIN_STARVED=1`: the browser's opt-in starvation unpin. |
| `VITASLOP_SMP_WORKERS` | vitaslop-native/src/smp.rs | Guest workers: `VITASLOP_SMP_WORKERS`, default 3 - the Vita gives a title three cores, and its threads' affinity masks name them. |
| `VITASLOP_SNAPSHOT` | vitaslop-native/src/threaded.rs | `VITASLOP_SNAPSHOT=<hexpc>:<path>` - dump full state on first entry to block `hexpc`. |
| `VITASLOP_SNAPSHOT_BUDGET_MB` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_SNAPSHOT_BUDGET_MB` overrides it; `=192` is the arm back to the old default. |
| `VITASLOP_SNAPSHOT_DENSE` | vitaslop-native/src/threaded.rs | Dump the full guest state (all non-zero pages + r0..r15 + NZCV) to `path`, in the simple `VSNP` container the qdiff host tool reads. |
| `VITASLOP_SNAPSHOT_SKIP` | vitaslop-native/src/threaded.rs | `VITASLOP_SNAPSHOT_SKIP=<n>` - skip the first `n` entries to the snapshot block before firing (default 0 = first entry). |
| `VITASLOP_SOFTWARE` | vitaslop-desktop/src/retail.rs | - |
| `VITASLOP_SSAA` | vitaslop-gpu/src/gxm/renderer_timestamps.rs | This antialiases the geometric aliasing of a heavily-tessellated distant mesh (many sub-pixel triangles per final pixel) and coincident-panel z-fighting - the vehicle-speckle a 1x render shows - and mirrors the software oracle's `VITASLOP_SSAA` / `Framebuffer::downsampled` so both paths stay in lockstep. |
| `VITASLOP_STAGING_TRIM` | vitaslop-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITASLOP_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITASLOP_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITASLOP_ARENA_TRIM` (drop idle trailing pass arenas), `VITASLOP_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITASLOP_STALL_CHUNK` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_STALL_WAKE` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_STALL_WATCHDOG` | vitaslop-native/src/watchdog.rs | The configured stall budget in seconds, from `VITASLOP_STALL_WATCHDOG`. |
| `VITASLOP_STALL_WAVES` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_STAMP_VERIFY` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_STAMP_VERIFY=1` - see the check in `TextureSnapshots::get_or_read`. |
| `VITASLOP_STRICT_DRAWS` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_STRICT_DRAWS`: turn any dropped draw into a hard failure instead of a report. |
| `VITASLOP_STRUCTURED_CF` | vitaslop-transpiler/src/emit.rs | Multi-block functions emitted as structured control flow (`structured`), and those that kept the dispatch loop (an irreducible graph, a very deep dominator tree, or `VITASLOP_STRUCTURED_CF=0`). |
| `VITASLOP_SUBRECT_POOL` | vitaslop-gpu/src/gpu_state.rs | The 2026-09-28 memory bounds, each with its arm back (`=0`): `VITASLOP_SUBRECT_POOL` (reuse sub-rectangle copy textures), `VITASLOP_RESIDENT_COMPACT_EARLY` (compact a resident heap below its budget instead of doubling), `VITASLOP_ARENA_TRIM` (drop idle trailing pass arenas), `VITASLOP_STAGING_TRIM` (destroy surplus free staging chunks). |
| `VITASLOP_SWITCH_WHY` | vitaslop-transpiler/src/lower.rs | Whether the table-branch diagnostic is on for this address (`VITASLOP_SWITCH_WHY=<hex address>` or `all`). |
| `VITASLOP_SW_CHAIN` | vitaslop-native/src/wgpu_render.rs | The GPU counterpart of the software rasterizer's `VITASLOP_SW_CHAIN`. |
| `VITASLOP_SW_CHAIN_DIR` | vitaslop-runtime/src/software_rasterizer.rs | - |
| `VITASLOP_SW_POST` | vitaslop-runtime/src/software_rasterizer.rs | - |
| `VITASLOP_SYNC_RESOLVE_ASYNC` | vitaslop-runtime/src/host_calls/resolve.rs | `VITASLOP_SYNC_RESOLVE_ASYNC=0` - the arm back to reading a sync point's geometry inline under the host lock. |
| `VITASLOP_SYNC_RESOLVE_ON_WORKER` | vitaslop-web/src/browser_sched.rs | >>> A SYNC POINT'S RESOLVE-ONLY PARK, SETTLED ON THE GUEST'S OWN WORKER. |
| `VITASLOP_SYSTEM_FONT` | vitaslop-runtime/src/font/system.rs | The resolved substitute: its bytes and a human-readable account of where they came from. |
| `VITASLOP_TAIL_CALLS` | vitaslop-transpiler/src/emit.rs | ON by default; `VITASLOP_TAIL_CALLS=0` is the arm that restores call-then-return. |
| `VITASLOP_TEXENC_SHRINK_SCRATCH` | vitaslop-gpu/src/texenc.rs | [[vitaslop-never-trade-quality]] Whether a texture the kept LARGEST-SEEN scratch cannot fit is given a scratch sized for itself instead of being refused to the CPU (`VITASLOP_TEXENC_SHRINK_SCRATCH=0` is the arm back). |
| `VITASLOP_TEXTURE_CHECK` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | How a retained texture snapshot is re-validated (`VITASLOP_TEXTURE_CHECK`): `scene` (default, exact), `frame` (faster, not exact) or `bytes` (exact, slower, ignores the guest-store stamps - the A/B that falsifies them). |
| `VITASLOP_TEX_CACHE_MB` | vitaslop-platform/src/gpu.rs | The texture-cache budget in bytes: [`GAME_RESIDENT_CEILING_MB`] unless `VITASLOP_TEX_CACHE_MB` overrides it. |
| `VITASLOP_TEX_COMPRESS` | vitaslop-runtime/src/software_rasterizer.rs | ON, and the only reason to set `VITASLOP_TEX_COMPRESS=0` is to A/B against the plain decode. |
| `VITASLOP_TEX_DIRTY_CENSUS` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | >>> HOW MUCH OF A TEXTURE THE GUEST ACTUALLY TOUCHED, when the dirty map says it touched > > > SOMETHING (`VITASLOP_TEX_DIRTY_CENSUS=1`). |
| `VITASLOP_TEX_ENCODE_BUDGET_MS` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_TEX_ENCODE_BUDGET_MS` (default 2.0; `0` removes the budget and restores the pre-2026-09-12 behaviour, which is the arm to A/B against). |
| `VITASLOP_TEX_ENCODE_DEFER` | vitaslop-gpu/src/gpu_state.rs | >>> A TEXTURE'S ETC2 ENCODE IS SPREAD OVER LATER FRAMES, AND THE FRAME THAT BINDS IT DRAWS >>> THE EXACT DECODE MEANWHILE - see `texenc::Transcoder::run_deferred`. |
| `VITASLOP_TEX_ENCODE_DEFER_UNITS` | vitaslop-gpu/src/gpu_state.rs | Block WORK UNITS the deferred encoder spends per frame (`VITASLOP_TEX_ENCODE_DEFER_UNITS`): an RGB block is one, an RGBA block two. |
| `VITASLOP_TEX_ENCODE_RESUME` | vitaslop-runtime/src/software_rasterizer.rs | `VITASLOP_TEX_ENCODE_RESUME=0` restores the OLD behaviour: an encode that starts runs to completion however long it takes. |
| `VITASLOP_TEX_MEMO_PER_SCENE` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_TEX_MEMO_PER_SCENE`: clear the per-binding and per-set texture memos at every scene start (the pre-cross-scene cadence) instead of keeping them and re-proving each entry on first use per scene. |
| `VITASLOP_TEX_PAGE_READ` | vitaslop-runtime/src/host_calls/snapshots.rs | Record that this entry's bytes are current as of THIS SCENE, so a later [`GuestMemory::dirty_since`] can prove nothing has touched them. |
| `VITASLOP_TEX_RECENT_FRAMES` | vitaslop-gpu/src/gpu_state.rs | This returns the number of frames an entry idle-but-live is protected from the 96 MB RETENTION bound: unset = 600 (see below); `VITASLOP_TEX_RECENT_FRAMES=<n>` = `n` frames, and `18446744073709551615` restores the old "forever" (the rule above); `0` = the oldest rule, where anything this frame did not use was a candidate. |
| `VITASLOP_TEX_RETAIN_MB` | vitaslop-gpu/src/gpu_state.rs | `VITASLOP_TEX_RETAIN_MB` overrides it. |
| `VITASLOP_THREAD_TRAILS_AT` | vitaslop-runtime/src/host_calls/env.rs | `VITASLOP_THREAD_TRAILS_AT=<frame>` - see its use in the host-call dispatch. |
| `VITASLOP_THREAD_TRAILS_NID` | vitaslop-runtime/src/host_calls/env.rs | `VITASLOP_THREAD_TRAILS_NID=<hex>` - see its use in the host-call dispatch. |
| `VITASLOP_TRACE_BLOCKS` | vitaslop-transpiler/src/emit.rs | `VITASLOP_TRACE_BLOCKS=<lo>-<hi>` (hex, inclusive) makes every basic block whose guest start address lands in `[lo, hi]` emit `svc #<block address>` as its first instruction, so the host `svc` handler logs the block entry (address + live registers r0..r3, r8, lr) in execution order. |
| `VITASLOP_TRACE_EXIT` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_TRACE_FILE` | vitaslop-runtime/src/vita/libkernel.rs | Diagnostic (`RUST_LOG=vitaslop::exit=debug`): when the guest calls `sceKernelExitProcess`, dump the exit code, the immediate caller (LR), and a window of the stack top. |
| `VITASLOP_TRACE_FRAMES` | vitaslop-native/src/threaded.rs | `VITASLOP_TRACE_FRAMES=<from>-<to>` (decimal display frames, inclusive) - print the per-block `[trace]` lines only inside that frame window. |
| `VITASLOP_TRACE_FUNCS` | vitaslop-transpiler/src/emit.rs | When `VITASLOP_TRACE_FUNCS=<hex>[,<hex>...]` is set at transpile time, each listed guest function emits `svc #<its own address>` as its first instruction, so the host `svc` handler logs the entry (address + the incoming argument registers) before the body runs. |
| `VITASLOP_TRACE_INDIRECT` | vitaslop-transpiler/src/emit.rs | `VITASLOP_TRACE_INDIRECT=<lo>-<hi>` (hex, inclusive) makes the module dispatcher log every indirect (`blx`/`bx`) call whose resolved target lands in `[lo, hi]`, by routing the target through the `svc` handler (which prints the target address plus the live argument registers r0..r3 and lr = the caller's return). |
| `VITASLOP_TRACE_IO` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_TRACE_ORDER` | vitaslop-runtime/src/vita/mod.rs | Ordered-timeline trace (env `VITASLOP_TRACE_ORDER`): print every *meaningful* host call live, in global order, with a monotonic index and thread id. |
| `VITASLOP_TRACE_ORDER_FULL` | vitaslop-runtime/src/vita/mod.rs | - |
| `VITASLOP_TRACK_PC` | vitaslop-transpiler/src/emit.rs | When `VITASLOP_TRACK_PC` is set, each basic block writes its own guest start address into [`GUEST_PC_GLOBAL`] before executing, so a trap's register dump can report exactly which guest instruction faulted (block granularity - the block is short enough that the fault site is unambiguous once disassembled). |
| `VITASLOP_TRANSPILE_REPORT` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_TRAP_HALT` | vitaslop-transpiler/src/emit.rs | When `VITASLOP_TRAP_HALT` is set, a walk-off halt (a block that ran off the end of decoded code, i.e. an undecoded-op cutoff) traps instead of returning, so the first such cutoff actually reached at runtime faults loudly instead of silently returning an incomplete function. |
| `VITASLOP_TS_DELAY_MS` | vitaslop-web/src/lib.rs | `VITASLOP_TS_DELAY_MS`: a test rig - see where it holds the poll in `present`. |
| `VITASLOP_UNIFORM_WATCH` | vitaslop-runtime/src/vita/gxm.rs | `VITASLOP_UNIFORM_WATCH=<hex address>/<parameter name substring>[,...]`: report every `sceGxmSetUniformDataF` that lands on one of those addresses OR writes a parameter whose name matches, with the values the guest passed and the word left behind. |
| `VITASLOP_UV_DEBUG` | vitaslop-runtime/src/software_rasterizer.rs | Draw one scene onto an EXISTING framebuffer and depth buffer, composing with whatever is already there. |
| `VITASLOP_VBLANK_PARK` | vitaslop-runtime/src/vita/display.rs | Whether an inlined `sceDisplayGetVcount` carries the spin guard (`VITASLOP_VBLANK_PARK`, default ON; `=0` is the A/B arm that restores the bare mirror read). |
| `VITASLOP_VERTEX_INTERN` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | A cheap, allocation-free fingerprint of a vertex stream, for [`TextureSnapshots:: vertex_by_content`]'s lookup ONLY. |
| `VITASLOP_VERTEX_INTERN_USE` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_VERTEX_INTERN_USE=0` restores the OLD behaviour: a content-index hit taken on the single-stream snapshot path does NOT count as a use, so the entry that answered it is a candidate for the very next eviction. |
| `VITASLOP_VIDEO_HARDWARE` | vitaslop-platform/src/video.rs | >>> A GUEST MOVIE DECODES IN SOFTWARE ON THE DESKTOP. |
| `VITASLOP_VIEWPORT_SCENE` | vitaslop-runtime/src/vita/gxm.rs | - |
| `VITASLOP_VPK` | vitaslop-ingest/src/stream.rs | A homebrew VPK (`VITASLOP_VPK=<file>`): probed as `vpk`, imported as files + a module the loader accepts. |
| `VITASLOP_WARM_BY_FORMAT` | vitaslop-gpu/src/gpu_state.rs | Whether `warm_pipelines` predicts a never-encoded target's pipelines from its guest colour format (`GxmRenderer::pass_shapes_by_format`). |
| `VITASLOP_WARM_NEW_TARGETS` | vitaslop-gpu/src/gpu_state.rs | Whether `warm_pipelines` guesses the shape of a target with no recorded one from the offscreen arm's rule (`GxmRenderer::offscreen_shape`) instead of leaving its pipelines to a synchronous build in the encode. |
| `VITASLOP_WASM_INDICES` | vitaslop-native/src/threaded.rs | The mapping is `funcs[N - IMPORT_FUNC_COUNT]` (the imports occupy the low indices), which is the same arithmetic the retail probe's `VITASLOP_WASM_INDICES` does by hand, applied where the trap is actually printed. |
| `VITASLOP_WASM_NAMES` | vitaslop-transpiler/src/emit.rs | When `VITASLOP_WASM_NAMES` is set, emit a wasm `name` custom section labelling every function with its guest address (`g_<addr>`), so a wasmtime trap backtrace prints the guest function directly instead of a bare module index that has to be hand-mapped. |
| `VITASLOP_WATCH_` | vitaslop-transpiler/src/emit.rs | Number of matching store-watchpoint hits to skip before trapping (`VITASLOP_WATCH_ STORE_SKIP`, default 0 = trap on the first). |
| `VITASLOP_WATCH_FROM` | vitaslop-native/tests/retail_boot_probe.rs | - |
| `VITASLOP_WATCH_MEM` | vitaslop-native/tests/retail_boot_probe.rs | Parse `VITASLOP_WATCH_MEM=addr:type:label,addr:type:label,...` into watches. |
| `VITASLOP_WATCH_READ` | vitaslop-transpiler/src/emit.rs | When `VITASLOP_WATCH_READ=<hex guest addr>` is set at transpile time, every load whose address equals that exact guest address AND whose loaded value is non-zero is preceded by an `unreachable`, so the first non-zero reader traps with a full backtrace. |
| `VITASLOP_WATCH_READ_` | vitaslop-transpiler/src/emit.rs | Optional guest-PC EXCLUDE window for the read watchpoint (`VITASLOP_WATCH_READ_ PC_EXCL=<lo>-<hi>` hex): when set, a match only traps if the currently-executing block's guest address (from `VITASLOP_TRACK_PC`) is OUTSIDE `[lo, hi)`. |
| `VITASLOP_WATCH_READ_NZ` | vitaslop-transpiler/src/emit.rs | Consumes the value into `L_T1`, traps (`unreachable`) when the offset matches the watched address (and, with `VITASLOP_WATCH_READ_NZ`, the value is non-zero) once more than `VITASLOP_WATCH_READ_SKIP` earlier matches have passed, then leaves the value on the stack. |
| `VITASLOP_WATCH_READ_PC_EXCL` | vitaslop-transpiler/src/emit.rs | Optional guest-PC EXCLUDE window for the read watchpoint (`VITASLOP_WATCH_READ_ PC_EXCL=<lo>-<hi>` hex): when set, a match only traps if the currently-executing block's guest address (from `VITASLOP_TRACK_PC`) is OUTSIDE `[lo, hi)`. |
| `VITASLOP_WATCH_READ_SKIP` | vitaslop-transpiler/src/emit.rs | Counts matching loads so `VITASLOP_WATCH_READ_SKIP` can skip the first N (init/idle) hits and trap on a later one - the way to see a consumer that runs every frame without the trap always landing on the first (startup) read. |
| `VITASLOP_WATCH_STORE` | vitaslop-native/src/threaded.rs | It is deliberately not a watchpoint: `VITASLOP_WATCH_STORE` traps on the first (or Nth) GUEST store to an address, which is useless for a heavily-reused stack slot and blind to host-side writes - a host call writes guest memory straight from Rust and never goes through a lifted store at all. |
| `VITASLOP_WATCH_STORE_ARM` | vitaslop-transpiler/src/emit.rs | The emit-time knobs [`set_emit_knob`] accepts, so a caller that forwards a whole table can ask for exactly the ones that mean something here - and so a typo in a run script becomes a refusal instead of a silently-off instrument. |
| `VITASLOP_WATCH_STORE_LOG` | vitaslop-runtime/src/capture.rs | In the second case the address is stable enough to point `VITASLOP_WATCH_STORE_LOG` at, which is the one tool that names every guest writer of an address in a single run. |
| `VITASLOP_WATCH_STORE_MODE` | vitaslop-transpiler/src/emit.rs | Store-watchpoint mode, from `VITASLOP_WATCH_STORE_MODE` (default `any`): `any` traps on any store to the address, `nz` only on a non-zero store, `arm` arms on a non-zero store and traps on a later zero store (catches a field that is set correctly then wrongly cleared). |
| `VITASLOP_WATCH_STORE_NZ` | vitaslop-transpiler/src/emit.rs | Pairs with [`arm_at_frame`] (the address of a heap object only exists late) and with `VITASLOP_WATCH_STORE_NZ`. |
| `VITASLOP_WATCH_STORE_SKIP` | vitaslop-transpiler/src/emit.rs | With the counter in a global, `VITASLOP_WATCH_STORE_SKIP` counted separately per thread and a skip that spans threads could never fire: measured on a container bug whose four writes were three from one thread and one from another, where `SKIP=3` never trapped at all because the fourth write was hit number ONE in its own instance. |
| `VITASLOP_WATCH_UNIFORM_REWRITES` | vitaslop-runtime/src/host_calls/resolve.rs | `VITASLOP_WATCH_UNIFORM_REWRITES=1`: watch every SA uniform buffer a draw read for a guest write between `sceGxmDraw` and `sceGxmEndScene` - see [`UNIFORM_WATCH`]. |
| `VITASLOP_WHICH_EXPORT` | vitaslop-runtime/src/link.rs | - |
| `VITASLOP_WINDOW_CENSUS` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_WINDOW_CENSUS=1`: measure the census's `slot-blank` count exactly even under the default `blank` rule, which otherwise skips the per-slot scan it needs. |
| `VITASLOP_WINDOW_FRAMES` | vitaslop-desktop/src/retail.rs | Run the retail title in `dir` in a live window until the window closes or the guest exits. |
| `VITASLOP_WINDOW_REREAD` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | Which windows the guest's GPU wait re-reads - see [`window_wants_reread`]. |
| `VITASLOP_WINDOW_SHOT` | vitaslop-desktop/src/retail.rs | `VITASLOP_WINDOW_SHOT_EVERY=<n>`: also save the frame every `n` guest frames, through the window's own renderer, as `f<frame>.png` in the directory of `VITASLOP_WINDOW_SHOT` - a scripted window run's picture sequence, for runs nobody watches. |
| `VITASLOP_WINDOW_SHOT_EVERY` | vitaslop-desktop/src/retail.rs | `VITASLOP_WINDOW_SHOT_EVERY=<n>`: also save the frame every `n` guest frames, through the window's own renderer, as `f<frame>.png` in the directory of `VITASLOP_WINDOW_SHOT` - a scripted window run's picture sequence, for runs nobody watches. |
| `VITASLOP_WINDOW_SHOT_FROM` | vitaslop-desktop/src/retail.rs | `VITASLOP_WINDOW_SHOT_FROM=<frame>`: the periodic shots start at this frame - a dense sequence around one moment without paying a surface readback on every frame before it. |
| `VITASLOP_WINDOW_SIZE` | vitaslop-desktop/src/retail.rs | `VITASLOP_WINDOW_SIZE=<w>x<h>`: open a window (the `--game` window or the library shell) at another size - a run sees the SCALED present a resized window does rather than the 1:1 one, and a shot rig sees a whole page. |
| `VITASLOP_WINDOW_WAIT` | vitaslop-runtime/src/host_calls/snapshot_cache.rs | `VITASLOP_WINDOW_WAIT=1`: the draw-time window capture waits for a busy snapshot lock instead of reading the window uncached - see `capture_mem_windows`. |
| `VITASLOP_WRITEBACK_AT_FLIP` | vitaslop-web/src/lib.rs | >>> RENDER-TARGET WRITE-BACKS GO INTO GUEST MEMORY AT THE FLIP, NOT AFTER THE PRESENT. |
| `VITASLOP_X` | vitaslop-frontend/src/settings.rs | Parse a `NAME=VALUE` per line knobs box into a map. |
| `VITASLOP_XML_DUMP` | vitaslop-runtime/src/vita/sce_xml.rs | `VITASLOP_XML_DUMP=<dir>`: write every document handed to `parse` into `<dir>` as `doc-<n>.xml`, numbered in parse order. |
| `VITASLOP_Y` | vitaslop-frontend/src/settings.rs | Parse a `NAME=VALUE` per line knobs box into a map. |
| `VITASLOP_YIELD_ELIDE` | vitaslop-runtime/src/host_calls/state_clock.rs | >>> WHETHER A `sceKernelDelayThread(0)` HAS ANYONE TO GIVE THE CPU TO. |
| `VITASLOP_ZLS_PROBE` | vitaslop-gpu/src/gxm/renderer_chain.rs | `VITASLOP_ZLS_PROBE=<hex depth address>[@<guest frame>]`: one line per pass into that depth surface - its colour target, draw count, zls bits, and what the depth hand-off did (load served, nothing saved, saved) - for the first 48 passes from that frame. |
