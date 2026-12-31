# Vulkan renderer restructure

Design and gates for rebuilding the GXM on Vulkan renderer from zero.
This document is the binding plan for that work. Code follows it; where
code and this document disagree, one of them is fixed in the same commit
that notices.

Superseded in part, 2026-12-27: the gate narrative below the
restart section describes the rejected move-based restructure
and the entry path as it was then understood. Where it says
the old renderer is the default, it is stale: direct Vulkan
is the Android default today, wgpu is the first fallback tier
and the software path serves refused chains. The restart
section at the end of this document is binding where the two
disagree; the earlier sections stand as the record of how the
work got here, and as the refusal, surface, texture, pipeline
and SPIR-V contracts the refoundation must preserve.

## Decision

The direct Vulkan renderer is rebuilt from zero, in one big commit,
with the same current progress: every scene shape that renders today
renders the same, every refusal that fires today still fires with the
same name and count, and nothing the phone has proven is lost.

Vita3K is the reference for organisation, shape and performance only:
how its renderer is divided, what it caches, and where its per-frame
cost sits. It is GPL and Vitars is MIT, so no code, tables or assets
are copied from it. Behaviour is re-derived from GXM semantics and
from Vitars own tests and phone logs.

## Honest scope

A from-zero renderer that preserves current progress is a programme,
not one session. The current renderer is 49,559 non-test lines in 153
files (170 files and 82,294 lines including 26,434 test lines), and
its correctness is spread across refusal families, retained surfaces,
MSAA grid handling and sampled-surface rules that took many phone
cycles to prove. Rewriting that blind, in one sitting, would trade
known behaviour for unknown behaviour.

So the work is staged, and this document is stage zero:

1. This design, with the target tree, the contracts that must not
   change, and the gates each later step must pass.
2. Oracle tests ported first: the existing test suite is the
   specification of current progress (see Migration).
3. The new renderer built beside the old one, dual-run against it on
   lavapipe with pixel comparison.
4. One big commit that swaps the new renderer in and deletes the old
   tree, only after the gates below pass.
5. Phone proof on the Samsung A15 before anything else is removed,
   in particular before the wgpu twin is deleted.

The one big commit is the swap, not the whole programme. Landing it
safely is what the gates are for. No speed gain is claimed for this
document or for the swap itself; gains are claimed only from measured
frame times, old against new, on the same workload.

## Why the current shape cannot stay

Measured facts from the audit of the current tree:

- 49,559 non-test lines in 153 files, median file 239 lines. The
  division is by accident of growth, not by lifetime or responsibility.
- 103 glob imports flatten the namespace, so ownership of a type or
  function is not visible at its use site.
- The same ladder shape repeats under different names: `chain_*`
  (13 files, 3,088 lines), the convert ladder (16 files, 5,389 lines),
  `depth_*` (12 files, 3,254 lines), the CPU reconstruction ladder
  (25 files, 6,475 lines), a plan/record split spread over 13 + 15
  files, and about 1,711 lines of diagnostics.
- The wgpu twin is another 27,796 non-test lines. Its deletion is
  gated (see Migration) and is not part of the swap commit.

The reference shape is about 11 Vulkan files of 200 to 1,100 lines
each, divided by lifetime: device and present, scene lifecycle,
per-draw recording, three caches, translation tables, and the screen
renderer. That division, not any of its code, is what Vitars adopts.

## Target tree

One module, `src/vitars-gpu/src/vulkan/`, 11 to 14 files. Each file
owns one lifetime. Line budgets are non-test lines; most files land
at 300 to 600, none above about 1,000. A file that wants to grow past
its budget is split by responsibility, never by ladder step.

| File | Budget | Owns |
|---|---|---|
| `mod.rs` | 150 | Public seam: renderer construction, scene entry, present entry, refusal reporting. Re-exports only. |
| `device.rs` | 500 | Instance, device, queues, memory allocator, capability probing, persisted driver pipeline cache file. |
| `frame.rs` | 500 | Frame slots, fences, semaphores, command pools, ring buffers for per-frame uploads. |
| `scene.rs` | 600 | Scene lifecycle: prerender and render command pair, pass begin and end, draw submission order. |
| `draw.rs` | 600 | Per-draw recording: state binding, vertex and index setup, draw and dispatch calls. |
| `surface_cache.rs` | 700 | Colour and depth surfaces keyed by guest address range, framebuffer cache, casted texture views of surfaces. |
| `texture_cache.rs` | 700 | Guest textures: identity proof, upload, format conversion, sampled views. |
| `pipeline_cache.rs` | 600 | Pipeline key hash, dynamic state, async compile, disk cache. |
| `translate.rs` | 800 | GXM to Vulkan translation tables: formats, blend, depth and stencil, raster, sampler state. |
| `descriptors.rs` | 400 | Fixed descriptor set layouts, pooled frame-scoped sets, rewind after fences. |
| `screen.rs` | 500 | Present: swapchain, scaling and filtering of the final surface. |
| `refusal.rs` | 300 | The refusal contract: reason enum, counting, structured log records. |
| `shader.rs` | 500 | SPIR-V module creation and the fixed SPIR-V rules below. |

Tests live beside the file they test, in a `tests` submodule or a
sibling `*_tests.rs`, and do not count against the budgets. There are
no glob imports between these files; every use names its module.

Total target: roughly 6,500 to 7,500 non-test lines, against 49,559
today. That is a consequence of removing duplicated ladders, not a
goal in itself. If a responsibility genuinely needs more, the budget
is raised in this document with the reason, in the open.

## Module responsibilities

One renderer state owns everything with a lifetime longer than a
scene: the device, the frame slots, the three caches (surface,
texture, pipeline), the descriptor pools and the screen renderer.
Nothing else owns Vulkan objects. Scenes and draws borrow from that
state; they never create device-level objects of their own.

- `device.rs` is the only file that talks to instance and device
  creation. Capability decisions (features, limits, driver quirks for
  Mali-G57 class hardware) are made here once and read elsewhere as
  plain values.
- `frame.rs` owns everything that rotates per frame in flight.
- `scene.rs` owns one GXM scene from begin to end. It decides
  eligibility as a whole (see Refusal contract) before recording
  anything.
- `draw.rs` records one draw at a time into the scene command buffer.
  It allocates nothing per draw (see Descriptor discipline).
- The three caches are the only places that create images, views,
  framebuffers and pipelines. A cache hit is the normal path; a miss
  is logged with its key.
- `translate.rs` is pure: GXM state in, Vulkan state out, no device
  handles, fully unit-testable without a GPU.
- `refusal.rs` is the single definition of why a scene does not run
  on Vulkan. No other file invents a reason.

## Frame flow

1. The guest submits a scene. `scene.rs` judges the whole scene
   against the refusal contract first. An ineligible scene is refused
   whole, named and counted, and falls back exactly as today. No
   partial scene is ever recorded.
2. An eligible scene records into a prerender and render command pair
   in the current frame slot: prerender handles uploads, surface
   transitions and casted views; render handles the passes and draws.
3. Surfaces are acquired from the surface cache by guest address
   range. Retained colour and depth contents are loaded, not cleared,
   where the guest semantics say so; depth and stencil use
   FORCE_LOAD and FORCE_STORE behaviour as today.
4. Draws bind pipeline (pipeline cache), descriptors (pooled sets)
   and vertex data (ring buffer), then record. State that Vulkan
   allows as dynamic state stays dynamic and is not baked into the
   pipeline key.
5. Scene end stores surfaces back, schedules any materialisation the
   guest will read, and submits. The frame slot fence marks when its
   pools and ring space may be rewound.
6. Present goes through `screen.rs`: the final surface is scaled and
   filtered to the swapchain. Present never waits on scene work
   beyond the frame slot fences.

## Surface cache

- Keyed by guest address range, separately for colour and depth,
  matching how the guest names its render targets.
- Retained surfaces: colour and depth contents survive between scenes
  exactly as today. A surface is invalidated only by guest writes the
  emulator observes, never by age alone.
- Depth and stencil keep FORCE_LOAD and FORCE_STORE semantics.
- MSAA surfaces keep the stored-grid expand and contract behaviour:
  the guest-visible grid and the device grid are reconciled in this
  cache, in one place, not per draw.
- Casted textures: a surface sampled as a texture gets a casted view
  from this cache. Sampled earlier surfaces keep all current cases:
  direct, overlay, mixed, self-window and dest-input. Each case is a
  named branch here with its own oracle test.
- Framebuffers are cached by their attachment set and render pass,
  and die with their surfaces.
- The materialisation escape hatch stays: when the guest must read a
  surface on the CPU, the cache materialises it and says so in the
  log. It is a correctness path, not an error.

## Texture cache

- Identity is proven, not assumed: a cached texture is reused only
  when the guest bytes and descriptor prove it is the same texture,
  as today. A failed proof is an upload, not a guess.
- Uploads go through the frame ring buffer where size allows, and
  through a staged path otherwise. No per-draw allocation.
- Format conversion lives here and in `translate.rs` only. The
  convert ladder of the old tree (16 files) becomes one table-driven
  conversion with per-format tests.

## Pipeline cache

- The key is a hash of the truncated pipeline record: only the state
  Vulkan bakes into a pipeline. Dynamic state is excluded from the
  key and set at record time.
- Compilation is async where the driver allows, with the synchronous
  path as the correctness fallback. A draw never waits on a compile
  that could have started at scene begin; scene begin pre-warms the
  pipelines its draws will need.
- The persisted driver pipeline cache file keeps its current format
  discipline: header validation and atomic saves, so a clean install
  or a corrupt file costs a recompile, never a crash.
- Binding layout is fixed and shared with `descriptors.rs`; a layout
  change is a cache version change.

## Descriptor discipline

- Fixed set roles, defined once: one set for per-draw uniforms and
  textures, one for storage and image bindings, as the binding layout
  requires. Layouts are pre-created at device init.
- Sets come from pools scoped to a frame slot and are rewound only
  after that slot fence signals. No set is freed individually, and no
  draw allocates a set outside the pool.
- Descriptor writes are batched per draw into the pooled set. The
  per-draw cost target is a handful of writes and one bind.

## Frame slots

- A fixed number of frames in flight (the reference shape uses a
  MAX_FRAMES_RENDERING style constant; Vitars picks its count from
  phone measurement, starting at 2).
- Each slot owns its command pools, descriptor pool, ring buffer
  segment and fence. Reuse waits on the fence, never on the whole
  device.
- Ring buffers and memory mapping are the only per-frame upload
  mechanisms. Per-draw allocation of buffers, sets or command buffers
  is a defect, and a test counts allocations on the recording path.

## Refusal contract

This contract does not change in the restructure. It is the progress
the swap must preserve.

- The 21 `IneligibleReason` refusal families stay, with the same
  names, the same whole-scene judgement, and the same counting and
  structured log records naming the condition and its values.
- A refused scene falls back exactly as today. The new renderer does
  not get to refuse more, or less, than the old one on the same
  workload. Dual-run comparison checks refusal counts scene by scene,
  not just pixels.
- Removing a refusal family is separate work, done one family at a
  time with its own tests, after the swap. It is never bundled into
  the restructure.

## SPIR-V rules

Preserved exactly:

- No ADJUST_COORDINATE_SPACE.
- `force_loop_bounding` stays false.
- SPIR-V 1.3 with f16 where the current path uses it.
- The binding layout the pipeline and descriptor code share.

These live in `shader.rs` as named constants with the reason beside
each, so a future reader does not have to rediscover them from a
black screen.

## Migration sequence and gates

Each step is a commit or a small series. A step does not start until
the previous gate passes, and the swap does not land until every gate
before it passes.

1. **Design (this document).** Gate: reviewed against the audit facts
   and the refusal contract.
2. **Oracle tests ported first.** The current suite is the
   specification: `vitars-gpu` has 510 `#[test]` functions, 55
   ignored benches, 455 running by default. Before new renderer code,
   the tests that pin refusal reasons, surface retention, MSAA grid
   behaviour, sampled-surface cases, texture identity and SPIR-V
   rules are identified and made runnable against either renderer.
   Gate: the oracle set passes on the old renderer, unchanged.
3. **New renderer beside the old.** Built file by file to the target
   tree, behind the existing seam, selected by a knob that defaults
   to the old renderer. Gate: workspace Clippy clean, oracle tests
   pass against the new renderer.
4. **Dual-run pixel comparison on lavapipe.** The same scenes render
   through both renderers on the local software Vulkan and compare
   pixel for pixel, with refusal counts compared scene by scene.
   Gate: zero pixel differences on the oracle scenes, zero refusal
   count differences, and the full `vitars-gpu` suite green under
   lavapipe with `VITARS_REQUIRE_VULKAN=1`.
5. **Speed measurement.** The ignored benches run old against new on
   the same host, and the per-frame cost ledger (plan, compare,
   substitute scan, submit) is compared. Gate: no measured regression
   on the recording path; any regression is explained or fixed before
   the swap, not after.
6. **The swap: one big commit.** New renderer becomes the default,
   old tree deleted in the same commit. Gate: gates 2 to 5 green on
   the exact tree being committed, CI green after push.
7. **Phone proof.** A build from the swap commit is tested on the
   Samsung A15 in Uncharted and the other titles already used for
   graphics proof. Gate: correct graphics and frame times at least
   as good as the pre-swap build, judged from the phone log.
8. **wgpu deletion, separately.** Only after refusal counts are zero
   on the phone workload, graphics are phone-proven correct, shared
   helpers are extracted, and Ali gives fresh say-so. The wgpu twin
   (27,796 non-test lines) is never deleted as part of the swap.

If a gate fails, work stops at that gate and the failure is reported
with its evidence. The old renderer stays the default until gate 6,
so a failed attempt costs nothing on the phone.

## Performance ledger and arithmetic

Current phone measurement (Samsung A15, Helio G99, Mali-G57,
Uncharted heavy scene, about 14 FPS):

| Cost | Time |
|---|---|
| Guest frame | 53.6 to 56.0 ms |
| Vulkan compare | 12.9 to 13.6 ms |
| Substitute scan | 6.8 to 8.4 ms |
| Plan | 5.2 to 6.5 ms |
| Submit | 4.1 to 4.9 ms |
| 30 FPS budget | 33.3 ms |

The arithmetic is the honest part: the guest frame alone, 53.6 to
56.0 ms, already exceeds the whole 33.3 ms budget for 30 FPS. A
Vulkan rewrite alone cannot reach 30 FPS in this scene, and this
document does not claim it can.

What the rewrite can buy:

- The compare, substitute scan and plan costs (together roughly
  25 to 28 ms of CPU work in the log) exist because the old shape
  re-judges and re-plans what a cache keyed by address range and a
  hash of truncated state would answer directly. The target shape
  attacks exactly those: surface and texture identity by cache
  lookup, pipeline identity by hash, eligibility judged once per
  scene, no per-draw allocation. How much of the 25 to 28 ms that
  removes is measured at gate 5 and on the phone at gate 7, not
  promised here.
- Submit cost falls if command recording is one pass with pooled
  descriptors instead of plan then record.
- Compile stalls fall if pipelines pre-warm at scene begin and the
  persisted cache is hit.

What it cannot buy:

- Guest CPU time. The 53.6 to 56.0 ms guest frame needs its own
  work (engine, HLE, threading) and is untouched by this design.
- Mali-G57 GPU time for the scene itself. Correct graphics at native
  resolution cost what they cost; the rewrite removes CPU overhead
  around the GPU work, not the GPU work.
- 30 FPS by itself. Reaching 30 needs the guest frame under budget
  as well. The rewrite is necessary for the Vulkan side of that, and
  not sufficient.

Every speed claim after this document names its workload, its old
and new numbers, and whether it was measured on the host, on
lavapipe, or on the phone. Host and lavapipe numbers never stand in
for phone FPS.

## Test plan

Exact commands, run from the repository root. Cargo is in
`~/.cargo/bin`.

Vulkan suite on lavapipe (the local software Vulkan; it proves
correctness, never Mali behaviour or phone FPS):

```sh
VK_ICD_FILENAMES=$HOME/workspace/vitars-local-vulkan/lvp_icd.json \
VITARS_REQUIRE_VULKAN=1 cargo test -p vitars-gpu --locked
```

Workspace Clippy, all targets, warnings denied:

```sh
VITARS_BOOST_DIR=$HOME/workspace/vitars-local-vulkan/boost-1.83.0 \
cargo clippy --workspace --all-targets --locked -- -D warnings
```

Benches (55 ignored tests) run explicitly, old against new, at
gate 5:

```sh
VK_ICD_FILENAMES=$HOME/workspace/vitars-local-vulkan/lvp_icd.json \
VITARS_REQUIRE_VULKAN=1 cargo test -p vitars-gpu --locked -- --ignored
```

CI (`android.yml`) runs workspace Clippy and the Android arm64 build.
It runs no `cargo test`, so a green CI never proves the renderer; the
lavapipe suite and the phone do. Each gate report states which of
these actually ran.

Fail-before, pass-after is the standard for any test added during the
migration: a new oracle test must fail against the behaviour it pins
down before it passes against the fix or the new renderer.

## Risks

- **Silent behaviour drift.** The old tree encodes phone-proven
  behaviour that no test pins down yet. Mitigation: oracle tests
  first (gate 2), dual-run pixel and refusal comparison (gate 4),
  phone proof before deletions (gates 7 and 8).
- **Refusal count changes.** A new renderer that quietly refuses
  more scenes looks correct and runs slower through the fallback.
  Mitigation: refusal counts are compared scene by scene at gate 4
  and read from the phone log at gate 7.
- **Mali driver differences.** Lavapipe passing proves nothing about
  Mali-G57. Mitigation: capability decisions isolated in
  `device.rs`, SPIR-V rules preserved as constants, phone proof as a
  hard gate.
- **Cache invalidation bugs.** Address-range surface keys and texture
  identity proof are where stale graphics come from. Mitigation:
  identity proof kept, invalidation only from observed guest writes,
  sampled-surface cases each with an oracle test.
- **Scope creep into guest performance.** The guest frame is the
  bigger cost and the temptation is to chase it inside this work.
  Mitigation: this programme is the Vulkan renderer only; guest work
  is separate, and the ledger above keeps the two apart.
- **The big commit hiding breakage.** One swap commit is what was
  ordered, and it is also where review is hardest. Mitigation: the
  commit contains no behaviour change that dual-run has not already
  compared, and its message lists the gate evidence.
- **Deleting the fallback early.** Without wgpu there is no safety
  net for refused scenes. Mitigation: gate 8 conditions, in order,
  with fresh say-so.

## Next step

Gate 3, file by file beside the old renderer. `translate.rs` landed
first: the pure GXM to Vulkan tables, called by the old renderer
through its re-export so no spelling changed, with oracle tests
pinning every arm including the refusal arms. `refusal.rs` landed
second: the single definition of the 21 refusal families, their
count order and log names, the counting and the refusal log
records, plus the diagnostic-knob judgement; the old renderer
re-exports and calls it, so no name, slot or log spelling changed,
and oracle tests pin every family once, the count format and the
log record whole. Recorded as staying in the old tree for now:
the shape details a refusal log spells, which name old-renderer
surface and descriptor types and move with the caches that will
own those types, and the clip fixup judgement, which is shader
work and moves with `shader.rs`. `device.rs` landed third:
instance and physical-device selection, the logical device
with its one graphics queue, and the feature gates
(dual-source blending, native shader float16, depth clamp,
sample-rate shading, sampler anisotropy) as pure judgements,
called through the `mod.rs` re-exports so the chosen device,
the enabled features, the probe report and the
`VITARS_REQUIRE_VULKAN` skip discipline are unchanged, with
oracle tests pinning the candidate ranking, every gate
spelling and the skip verdicts. Recorded splits so
`device.rs` stays inside its budget: instance creation and
enumeration in `device_instance.rs`, the cached format
answers in `device_formats.rs`; `VulkanError` stays in
`mod.rs`, the public seam, and the persisted driver pipeline
cache file still lives with its old-tree caller until
`pipeline_cache.rs`. `frame.rs` landed fourth: the present
cycle's frame slot (command pool and buffer, acquire
semaphore, signaled fence, broken recovery state) whole,
and the synchronisation every submit shares spelled once
(command pool and primary buffer creation, fence and
semaphore creation, fence wait and reset, command reset
and begin, submit under the caller's queue lock), called
by the swapchain, scene submit and finish, the resource
pool recycle, readback, depth expansion and the draw
tests, so lock scopes, flags and error paths are unchanged.
The upload ring's placement arithmetic is the single
definition the scene arena reserves through at its cap,
with the segment type (reserve, refuse past capacity,
rewind after the fence, reservation count) pinned by
oracle tests; the GPU ring buffer itself still lives with
its old-tree owners (arena staging, readback) and segment
ownership lands with `scene.rs`. How many frame slots
rotate is a later slice's measurement; the present path
still runs one. `scene.rs` landed fifth: the scene
lifecycle whole where it was one spelling - the prerender
and render command pair with its pool and fence, the phase
that replaces the submitted flag (idle, prerender, render,
recorded, submitted, finished), recording begin and end,
the one submit spelling a single-scene finish and a chain
batch share (pass order, fenced by the last, marked
submitted before the submit so an error still idles on
drop), finish with its fence wait, and recycle reset - and
the upload ring segment ownership the frame slice
promised: the arena, staging and readback segments with
their buffers, persistent mappings and usage spellings,
claimed whole a scene against the pool-judged fit and
rewound at recycle after the fence. The old renderer calls
it from scene submit, record, tail, finish and the
resource pool, so submit order, lock scope, destroy order
and error paths are unchanged, with oracle tests pinning
the phase walk, the batch fence rule and segment claim,
refusal and rewind. Recorded as staying in the old tree:
the pair still records both halves into one command
buffer, because splitting it into two submitted buffers
changes which barrier edges are cross-submission and that
split waits for the dual-run gate to prove it; planning
and judging a scene, the record sequencing inside each
half, surface registration at submission and the chain
entry loop stay with the caches and draw recording that
own their types. `draw.rs` landed sixth under the staging
name `draw_sync.rs`, because the old `draw.rs` still
carries the present quad under the target draw name and
push tooling cannot delete it in the same commit: the
per-draw recording whole where it was one spelling - the
bound pipeline, descriptor sets with the texture-only
rebind, viewport by float bits, scissor, stencil
references, vertex and index binds with their placement
spellings, the indexed draw, the bind ledger, and the
convert cut dropping only what the conversion bound -
with the stencil references, dynamic offsets and bind
counts it names, called by the old draw record so bind
order, counts and the draw call are unchanged, and oracle
tests pinning the sets decision, the convert cut and the
viewport key. `shader.rs` landed with it, its target
name free: WGSL to SPIR-V translation with the SPIR-V
rules as named constants (no coordinate adjustment,
`force_loop_bounding` false, SPIR-V 1.3 with f16 and the
1.0 floor otherwise) and shader module creation, called
by the present quad, the pipeline cache and the seed
pipeline, so the words and modules are unchanged.
Recorded as staying in the old tree: the present quad,
its filter shaders and push spelling, the generic
buffer and image helpers, and the swapchain stay in the
old `draw.rs` and `swapchain.rs` until `screen.rs`, when
`draw_sync.rs` takes the draw name; planning a draw, the
destination-read copy and self-window refill that split
the pass, and the seed, conversion and expansion records
stay with the caches that own their types; the clip
fixup judgement stays until the planned-draw types it
names move. `surface_cache.rs` landed seventh: the
retained store colour and depth share, one spelling
of the byte cap and its wholesale clear, the age
horizon, the record sequence an overlay and a commit
replay in, staging without the cap, and overlap
retirement by guest address range, with the range
overlap judgement itself. Retained colour and the
three depth stores (committed, pending, sampled) are
its instantiations under their old names, keyed as
they were: colour by stored extent, the raw
multisample sample grid included, overlapping colour
identities kept for the overlay; depth by address,
extent, format and sample count, a store retiring
what either plane overlaps. The old renderer calls
it through those names, so retention, the scan
ledger and every destroy callback are unchanged, and
oracle tests pin the range overlap, the cap, staging
past it, ageing and touch, spared overlap retirement,
record order and byte accounting. Recorded as
staying in the old tree: the FORCE_LOAD and
FORCE_STORE intent, load resolution and the
cross-surface retirement between colour and depth
stay in `depth_store.rs` calling the store, because
they judge scenes and both kinds together; the
casted views a sampled surface binds through (the
present and sample views on the retained colour
image, and its pool) stay in `retained_colour.rs`;
the framebuffer cache stays in `pass_cache.rs` with
the pass shapes it keys; sampled-surface cases and
materialisation stay with the substitution and
readback code that owns their types.
`texture_cache.rs` landed eighth: the retained
texture store whole where it was four spellings -
the cache key, the uploaded image it owns, how an
entry names the decode it uploaded (identity and a
weak handle, or pinned bytes where no identity
proves a later hit), the identity-first lookup that
never forces a lazy decode the identity answers,
the byte cap priced on the GPU image alone with
its ceiling half again, least-recently-used
eviction sparing the current chain under that
ceiling, and the miss reasons with the evicted
ring a miss charges once. The old renderer calls
it through the texture folder's re-exports, so
what hits, what uploads, what evicts and what a
miss is charged to are unchanged, and oracle tests
pin the cap and ring bound, every key field, the
miss-reason difference and drain accounting, with
the retention behaviour itself still pinned by the
old renderer's texture cache tests. The same
commit completes the half-landed fast-hash sync
layer the remote head carried: the sampler index
initialises as the fast-hash map its declaration
names, and the texture indexes spell the same
hasher, so the tree compiles whole again; the
unused shared-SPIR-V index declaration that layer
left behind is dropped rather than initialised
dead, and wiring it is pipeline-cache work.
Recorded as staying in the old tree: planning a
texture, staging and recording its upload, the
images it binds through and the texel spelling its
formats need stay in the texture folder with the
types they name; the four emptied old files stay
as re-export shells until the swap deletes the
old tree, because push tooling cannot delete them
in the same commit. `pipeline_cache.rs` landed
ninth: the guest pipeline cache whole under one
owner - pipelines by canonical key with the index
bucket and exact equality, the shared set and
pipeline layouts, the trivial fragment, lookup
statistics, the soft and hard caps with coldest
eviction at a chain begin, and creation spelling
every baked state with viewport, scissor and
stencil reference dynamic and excluded from the
key. Recorded splits so each file stays inside
its budget: the key, its canonicalisation and its
index hash in `pipeline_key.rs`; the shared SPIR-V
translations in `pipeline_spirv.rs`, now indexed
by program spelling beside the entry list, the
index rebuilt wherever eviction renumbers it, a
hit still proving identity by pointer; the
persisted driver pipeline cache file in
`driver_cache.rs`, header validation and atomic
saves unchanged, so the device slice's recorded
debt is paid. The pure spellings creation reads
moved to the files that own them: the colour
surface kind, the blend-need judgement and the
packed vertex row pricing to `translate.rs`, the
destination input-attachment SPIR-V rewrite to
`shader.rs` with its tests. The old renderer calls
it through one wrapper that returns an unkept key
to the plan spares exactly where it was absorbed
before, so what hits, what compiles, what evicts
and what refuses by name are unchanged, and oracle
tests pin the dynamic-state exclusion, every
baked field splitting the key, canonical
spellings sharing one pipeline, lookup by bucket
then equality, the caps and the destination-input
spelling. Compilation stays synchronous on a
miss, as it was; async compile and scene-begin
pre-warming remain later measured work, not
claimed here. Recorded as staying in the old
tree: the auxiliary pipelines' shared objects,
whose set layouts are descriptor work and move
with `descriptors.rs`; the plan spares with the
planned-draw types they recycle; the emptied
driver-cache file stays as a shell until the swap
deletes the old tree, because push tooling cannot
delete it in the same commit. `descriptors.rs`
landed tenth: the fixed set layouts whole - the
four guest set roles with their dynamic
judgement, and the shared layout cache by
binding shape the guest pipeline cache and the
auxiliary pipelines each held their own spelling
of, now one - the pooled scene pool with its
held sets, reuse, rewind on a different spelling
after the fence, and empty spelling leaving the
held sets standing, and the pool sizing,
allocation, update and destroy spellings every
caller shares. Recorded splits so each file
stays inside its budget: grouping, pad and set
planning in `descriptor_plan.rs`, with the
texture binding a planned draw spells; the
pooled pool, the set lists and the write batch
in `descriptor_scene.rs`, the writes spelled
whole in bind order and updated in one call.
The spare list and map recycling the descriptor
plan and the plan spares share is spelled once
in `descriptors.rs`. The old renderer calls it
through its re-exports and one layout-gathering
wrapper, so layout roles, bind order, grouping,
pad, set and write counts, fallback and refusal
names are unchanged, and oracle tests pin the
layout roles and plain fallback, layout sharing
by shape, pool reuse, hold and rewind on a real
device, the write order and count, and the set
lists, beside the planning tests moved whole.
Recorded as staying in the old tree: gathering
a scene's layouts in bind order and building
its descriptor infos, which name the planned
scene and the auxiliary families; the auxiliary
pipelines' pipeline layouts, render passes and
shader modules, which are not descriptor work;
the present quad's own layout and pool, which
move with `screen.rs`; the three emptied
descriptor files stay as shells until the swap
deletes the old tree, because push tooling
cannot delete them in the same commit.
`screen.rs` landed eleventh: present whole where it was one
spelling - the swapchain and its terms (format, present mode,
transform, extents, image count, alpha), the orientation
transform with its flag spelling, axis swap and clip inverse, the
presented pass and clear, acquire recovery and the present
outcomes, the present quad with its filter shaders, push constant
and seam scale, its layout, pool, sampler and cached pipeline,
the retained present scene, and presenting a CPU picture or a
final image through the one acquire, record, submit and present
cycle. Recorded splits so each file stays inside its budget:
opening a presentation in `screen_open.rs`, presenting a scene or
final image in `screen_present.rs`, swapchain creation and its
terms in `screen_swapchain.rs`, the quad and its pipeline in
`screen_quad.rs`, the retained scene in `screen_scene.rs`, and
recording it with the push spelling in `screen_record.rs`. The
generic buffer and image helpers that shared the old `draw.rs`
moved to `device_resources.rs`, a recorded split of `device.rs` by
responsibility, so `draw_sync.rs` took the draw name whole in the
same commit, as recorded when it landed under its staging name.
The old renderer calls it through the `mod.rs` re-exports, so
present outcomes, the swapchain log spelling, refusals by name,
filter selection and scaling are unchanged, and the orientation
transform is still inverted exactly once, by the caller spelling
the quad vertices against the display extent; screen itself
transforms nothing. Oracle tests pin every transform flag round-
tripping with inherit refused, the transform fallback order,
mirror extents, the three filter variants sharing one quad
spelling, a zero-source push staying finite, and a degenerate or
downscaled quad's seam scale, beside the swapchain, quad, filter
and present tests moved whole and the shader tests returned to
`shader.rs`. Recorded as staying where they were: spelling the quad
vertices and inverting the orientation, which is the Android
frame loop's; the present-filter knob and the shared filter
shader bodies, which the wgpu present scaler also spells; the
emptied `swapchain.rs` and `draw_sync.rs` stay as shells until the
swap deletes the old tree, because push tooling cannot delete
them in the same commit. Every target-tree file now stands beside
the old renderer, which is still the default.

Gate 4's dual-run harness landed next, with its coverage
stated exactly because the honest shape matters: there is
still one renderer, the target-tree modules called through
the old tree's re-exports, so no scene can yet run through
an old renderer and a new renderer, and comparing a path
against itself would prove nothing. What the harness
(`gxm/tests/dual_run_tests.rs`) compares, pixel for pixel
and refusal for refusal with the refusal counts tallied
scene by scene in the contract's own slots, is every
genuinely independent spelling of the same guest work the
tree carries: 25 drawn oracle scenes (solid, blend, cull,
stencil, viewport, region clip, SA uniforms, texture
address modes and border, cube, gamma, float and raw64
targets, MSAA 2x, depth order, colour mask, the three
destination-read spellings, guest-memory windows in both
stages, a vertex sampler, generated mips, a line list)
each cold against warm on one renderer, so cache hits
answer where misses answered, and single-scene entry
against one-pass chain on a fresh renderer, so chain
judgement, substitution, retained registration and commit
answer where the direct plan answered; 12 refused scenes
single against chain plus NoTarget and DestinationBlend
cold against warm (a chain skips or reclassifies those
passes before planning) and an empty scene cold against
warm, naming 14 of the 21 refusal families; and 4
multi-pass chains against their single-scene spelling
(sampling an earlier target against uploading its bytes,
composing onto a retained target and over a backdrop
against in-pass draws, a depth hand-off against in-pass
depth). 69 comparisons, zero pixel byte differences, zero
refusal differences, refusal counts identical slot by
slot on lavapipe, with fail-before proof that the harness
catches an injected pixel, length and refusal difference
and a real red-against-green scene difference at its exact
byte count. Not covered, named plainly: the DepthLoad,
StoreWindow, ClipFixup, Texture, StencilState,
DiagnosticKnob and ChainShape families have no scene in
the harness (device-dependent, process-cached, chain-only
or not yet spelled as an oracle fixture), and planning
and judging a scene, the record sequencing inside each
command half, and the overlay, mixed, self-window and
dest-input sampled-surface cases still have exactly one
spelling, in the old tree, so they cannot be dual-run
until those responsibilities move into the target modules
or the swap deletes their old spelling. Gate 4 is
therefore evidence and harness, not yet the old-against-
new comparison its gate text describes; that comparison
becomes possible only when a second spelling exists, and
the harness scene list is what it will be held to.
Scene judging landed next, as recorded splits of
`scene.rs` so each file stays inside its budget:
`scene_gates.rs` holds the pass-shape gates whole -
depth unused, internal-resolution scale, destination
input, adopted colour, self window, the colour
format features required - with the plan refusal
plumbing every judgement answers through (the plan
error spelling a bare refusal, a pipeline refusal
and a Vulkan failure once, and the refuse spellings
that log their site or detail), and
`scene_surface_gates.rs` holds the gates that refuse
by name - raw grid expand and seed, sampled depth
retention, depth hand-off transfer, framebuffer
sample counts, the scene sample count with its
diagnostic-knob and target-MSAA arms, and the static
limits. The scale facts now spell depth load and
store as the two booleans every other gate already
took, instead of naming the depth store's intent
type, so the judging names no old-tree type; the
hand-off derivation itself stays in the gate. The
old renderer calls both through its imports, so
refusal precedence against the device queries and
draw scans behind the gates, refusal names and
counts, log spellings and bind order are unchanged,
and the fifteen gate oracle tests moved whole,
beside one pinning each plan-refusal source. No
refusal family became dual-runnable: the gates are
still one spelling, now in the target modules, and
the DiagnosticKnob and DepthLoad arms they decide
stay process-cached and device-dependent in the
harness. Recorded as staying in the old tree:
planning a scene whole - `plan_scene` sequencing its
draws, textures, seed, depth and stores, the
sub-plans it calls (draw, state, depth, seed,
convert, sample) and the planned types they fill -
the record sequencing inside each command half, and
the overlay, mixed, self-window and dest-input
sampled-surface cases, which move with the planned
and sampled types they name. The planned types
landed next, as recorded splits of `scene.rs` so
each file stays inside its budget: `scene_plan.rs`
holds the planned draw, colour start and seed, pass
intent, window fills, the render-pass set and the
plan and submit timing splits; `scene_plan_scene.rs`
the planned scene whole, its tail assembly, texture
staging placements and arena reservations;
`scene_plan_surface.rs` the surface spellings it
names - a retained colour image by handle, the
conversion, decode and encode specs, the binds an
earlier surface answers, depth identity and plane
spec, and the self-window source;
`scene_plan_plane.rs` the plane writer and patch
spelling a mixed descriptor crosses;
`scene_plan_texture.rs` the planned textures,
sampler state, colour and depth sample plans and
the dedup indexes; and `scene_plan_spares.rs` the
plan spares, arena accounting, geometry and window
dedup keys and linked attribute spellings. The old
renderer calls all of it through its imports and
the five emptied old files stay as shells, so
planning decisions, assembly derivations, staging
and arena offsets, dedup identity, refusal names
and counts, log spellings and bind order are
unchanged, with the moved oracle tests beside eight
new ones pinning the colour-start and seed arms,
alpha and spec spellings, depth identity and
adoption, staging placement, sampler arms and
placement and geometry key identity. No family
became dual-runnable: the types are still one
spelling, now in the target modules. Recorded as
staying in the old tree then: sequencing a scene
whole, the record sequencing inside each command
half, and planning the sampled-surface cases.
`plan_scene` sequencing landed next, as recorded
splits of `scene.rs` so each file stays inside its
budget: `scene_plan_sequence.rs` holds the
sequencing whole - every gate in its order, every
refusal at its precedence, the assembly, dedup,
draw-state and clip steps at their points - driving
the renderer state through the one host seam in
`scene_plan_host.rs`, whose methods are exactly the
steps whose owners still stand in the old tree, each
called where sequencing always called it;
`scene_plan_shape.rs` the shape judgements it reads
(what rasterises, the depth-only synth target, the
raw stored grid, one earlier surface in the guest
byte space and its range, the destination-input and
internal-resolution judgements), `scene_plan_depth.rs`
the depth format and sampled-count judgements, and
`scene_plan_state.rs` the scene-constant half of
every draw-state key with its bucket hash. The old
renderer is the host, in its emptied `scene_plan.rs`
shell, and calls the rest through its imports, so
gate order, refusal precedence, names and counts,
log spellings, cache contents and bind order are
unchanged; the sequencing body is the old body with
only the host steps renamed. Eight new oracle tests
pin what the dual-run harness cannot see, because
both its spellings run the same sequence: the host
call order whole, a draw refusal restoring the
draw-state cache and running neither the clip patch
nor the dedup return, the early refusals and the
depth mismatch firing before any host step, and the
shape and draw-state judgements beside them, with
fail-before proof that swapping two host steps
fails the order pin at the swapped pair. No family
became dual-runnable: sequencing is still one
spelling, now in the target modules, and the
harness compares the same scenes through it.
Recorded as staying in the old tree, behind the
host seam: the sub-plans sequencing calls (draw,
state, depth, seed, convert, sample), the
self-window conversion spelling behind its
judgement, the retained depth stores, the auxiliary
expansion and render-pass caches, the plan spares,
the draw-state cache and the clip verdict; and
beside them the record sequencing inside each
command half and planning the overlay, mixed,
self-window and dest-input sampled-surface cases.
Each host method leaves the seam as its owner
moves, and the seam itself goes at the swap. The
draw and state sub-plans landed next, the largest
coherent group behind the seam, as recorded splits
of `scene.rs` so each file stays inside its budget:
`scene_draw_loop.rs` the draw loop, the drawn rects
and the draw-state cache lookup; `scene_draw_plan.rs`
one draw's plan whole, past the usual band and under
the thousand-line cap, because splitting it
mid-function would spell its refusal order across
files; `scene_draw_vertices.rs` its vertex plan;
`scene_draw_gate.rs` the draw gate, the store-window
detail, the dummy-bind counter and the dummy texture;
`scene_draw_state.rs` the draw-state key, cache and
planned state; `scene_draw_state_plan.rs` one state's
plan with the viewport and LOD judgements;
`scene_draw_vertex_pack.rs` the packed row and its
repack; `scene_draw_window.rs` the guest memory
window plan; and `scene_draw_shape.rs` the elision,
cull, depth-range, index-clamp, vertex-format and
encode-identity judgements they read. The state they
drive crosses the one draw host seam in
`scene_draw_host.rs` - the vertex cache probes, the
texture sub-plan, the sampler and pipeline caches,
the spares and timing split, the clip pair key and
the draw-state hit and miss counts - each called
where planning always called it, so refusal
precedence, names and counts, log spellings, cache
contents and bind order are unchanged; the bodies
are the old bodies with only the host steps renamed.
The scene host seam shrank by the move: sequencing
calls the target draw loop whole, so `plan_draws`
and the draw-state associated type left
`ScenePlanHost`, which now extends the draw host
seam, and the cache crosses by its target type.
Five new oracle tests pin the gate's three answers,
the drawn rects' edge, the zero-bias mask and the
depth-store and encode-identity judgements, with
fail-before proof that widening the rect edge fails
its pin; the sequencing oracle now refuses through
a real draw at the moved gate, with every draw host
step panicking by name if an empty or gate-refused
scene ever reaches one. No family became
dual-runnable: the sub-plans are still one spelling,
now in the target modules, and the harness compares
the same scenes through them. Recorded as staying
in the old tree, behind the two seams: the texture,
depth, seed, convert and sample sub-plans behind
`plan_texture`, the self-window conversion spelling
behind its judgement, the retained depth stores,
the auxiliary expansion and render-pass caches, the
plan spares, the vertex cache, the sampler cache
and the clip verdict; and beside them the record
sequencing inside each command half and planning
the overlay, mixed, self-window and dest-input
sampled-surface cases. Each host method leaves its
seam as its owner moves, and the seams themselves
go at the swap. The texture, depth, seed, convert
and sample sub-plans landed next, the largest
coherent group behind the draw seam, as recorded
splits of `scene.rs`, `texture_cache.rs`,
`surface_cache.rs`, `translate.rs`, `refusal.rs`
and `descriptors.rs` so each file stays inside its
budget, the seed and depth-store files past the
usual band and under the thousand-line cap because
splitting their judgements mid-function would spell
their refusal order across files:
`scene_texture_plan.rs` one binding's plan whole
with its shape, format and mip gates;
`scene_texture_hit.rs` the dedup hit, retained-cache
hit and miss; `scene_direct_plan.rs` the direct
retained binding; `scene_convert_plan.rs` the
converted binding with its selector normalisation,
`scene_convert_chain.rs` its chain levels and the
linear proof, `scene_convert_bind.rs`,
`scene_byte_view_plan.rs` and
`scene_convert_support.rs` the bind, byte-view and
readiness judgements they read;
`scene_depth_plan.rs` the depth and stencil plane
sample with its conversion pipeline and shader,
`scene_depth_store.rs` the retained depth intent,
load, staging, commit and guest encode, and
`scene_sample_plan.rs` the cached conversion
pipelines with the depth sample shape and lookup;
`scene_seed_plan.rs` the overlap seed judgement,
`scene_overlay_cover.rs` and `scene_overlay_seed.rs`
the overlay covers verdict and seed bytes, and
`scene_mixed_overlay.rs` the mixed plan; and the
spellings they read - `scene_texture_shape.rs`,
`scene_texture_stage.rs`, `scene_texel_spelling.rs`,
`scene_target_spelling.rs`, `scene_target_encode.rs`,
`scene_target_texel_decode.rs`,
`scene_retained_colour.rs`,
`scene_retained_targets.rs`, `scene_shape_detail.rs`,
`scene_plane_patch.rs` and `scene_aux.rs`, the
auxiliary pipelines' shared objects. The state they
drive crosses the one texture host seam in
`scene_texture_host.rs` - the self-window spelling,
the retained colour and depth stores, the texture
cache and its counters, the depth conversion cache,
the auxiliary objects and driver cache, the convert
support and the colour, decode, encode and patch
pipeline caches - each called where planning always
called it, so refusal precedence, names and counts,
log spellings, cache contents and bind order are
unchanged; the bodies are the old bodies with only
the host steps renamed, and the emptied old files
stay as shells until the swap deletes the old tree,
because push tooling cannot delete them in the same
commit. Four new oracle tests pin the seed need's
three answers with the composed-over writer, the
selector normalisation, the descriptor byte pricing
and the overlay verdict's exact and gap answers,
with fail-before proof that shifting the exempt
reformat's address fails its pin. No family became
dual-runnable: the sub-plans are still one spelling,
now in the target modules, and the harness compares
the same scenes through them. Recorded as staying
in the old tree, behind the three seams: the
self-window, overlay, mixed and dest-input
sampled-surface planning and records, the auxiliary
conversion pipeline families and their caches, the
retained stores' ownership, the vertex and sampler
caches, the plan spares, the clip verdict, the
expansion and render-pass caches; and beside them
the record sequencing inside each command half.
Each host method leaves its seam as its owner
moves, and the seams themselves go at the swap.
The record sequencing inside both command halves
and the sampled-surface planning and records landed
next, the largest coherent group behind the three
seams, as recorded splits of `scene.rs` so each
file stays inside its budget: `scene_record.rs` the
sequencing whole - window fills, conversions, seed,
texture uploads, depth load, alpha fix and self
start in the prerender half, the pass, seed draw
and draws in the render half, then direct returns,
expansion and the colour and depth stores - with
every record spelling it calls (`scene_draw_record`,
`scene_convert_record` with its push spelling and
`scene_convert_finish` split out so each stays
inside its budget, `scene_seed_record`,
`scene_scratch_record` with the encode dispatch,
`scene_window_fill_record`,
`scene_texture_upload_record`,
`scene_depth_load_record`, `scene_alpha_fix_record`,
`scene_self_start_record` and `scene_self_convert`,
`scene_seed_draw_record`,
`scene_direct_return_record`, `scene_expand_record`,
`scene_colour_store_record`,
`scene_depth_store_record` and the barriers in
`scene_record_barriers`); the scene resources
recording names (`scene_resources` with the staged
guards, flight, submit spares, statistics, upload
writes, converted image and scaled seed and
readback spellings, `scene_resource_shape` the
pooled shape and needs, `scene_depth_image` the
retained depth image and its pool); and the
sampled-surface planning whole - the substitution
scan with its touches, clone, windows, memo,
retained and overlay answers and chain entry
(`scene_substitute_scan`, `scene_substitute_touch`,
`scene_substitute_clone`, `scene_substitute_windows`,
`scene_substitute_memo`, `scene_substitute_retained`,
`scene_substitute_overlay`, `scene_chain_substitute`,
`scene_chain_shape`), the direct and mixed sample
judgements, earlier planes and plane geometry
(`scene_direct_sample`, `scene_mixed_sample`,
`scene_earlier_pass`, `scene_plane_geometry`), and
the self-window judgement, spec cache and planning
(`scene_self_window`, `scene_self_window_plan`).
The cached pipelines recording binds cross the one
record host seam in `scene_record_host.rs`, with
the seed, alpha-fix, expansion and guest-encode
entry types recording names; their creation and
ownership stay with the auxiliary families. The
planning seams shrank by the move: sequencing calls
the self-window reader whole, so
`self_window_reader` left `ScenePlanHost`, and
texture planning calls the self-window plan whole,
so `plan_texture_self_window` left
`TexturePlanHost`, replaced by the one retained
store query behind it,
`retained_overlaps_except`. The old renderer calls
all of it through its imports and the emptied old
files stay as shells, so record order, barrier
scopes, bind order and counts, substitution
verdicts and their memoisation, refusal names and
counts and log spellings are unchanged; the bodies
are the old bodies with only the host steps
renamed. The dual-run harness grew with the move:
self-window live and start scenes joined the drawn
list (27 scenes, cold against warm and single
against chain), and sampling an earlier window and
a self window an earlier pass answers joined the
chain comparisons against their uploaded-bytes
spelling (6 chain comparisons), zero pixel and
refusal differences on lavapipe; four new oracle
tests pin the encode dispatch grouping, the
discarded colour store, the depth store judgement
and the scaled seed and readback round trip, with
fail-before proof that shifting the dispatch
grouping or dropping the readback arm fails its
pin. No family became dual-runnable: recording and
substitution are still one spelling, now in the
target modules, and the harness compares the same
scenes through them. Recorded as staying in the
old tree, behind the seams: the auxiliary
conversion pipeline families' creation and cache
ownership (colour and depth conversion, guest
decode and encode, plane patch, seed, alpha fix
and expansion), the retained stores' ownership,
the vertex and sampler caches, the plan spares,
the clip verdict, the expansion and render-pass
caches; and beside them the chain entry, submit,
tail and finish sequencing, creating and recycling
the pooled scene and converted resources, the pass
cache, readback and materialisation, the live
state and graveyard, the dry run and the surface
diagnostics. Each host method leaves its seam as
its owner moves, and the seams themselves go at
the swap. Gate 5's speed measurement ran next,
old against new on the same host: the 55 ignored
benches at the pre-restructure tree and at the
record-and-sampled-surface tree, lavapipe, debug
profile as the test plan spells, one test thread
so the benches do not contend. All 55 passed on
both. The 268 comparable millisecond points the
benches print have a median change of +1.6
percent new against old; 225 land within ten
percent, 29 above and 14 below, and the largest
outliers did not repeat: arena geometry fill and
replicated cube upload, +36 and +55 percent in
the full runs, measured equal on a reversed-order
repeat of the ledger benches. The per-frame
ledger on the measured chain, full run then
repeat: plan 3.828 then 3.947ms old against
4.105 then 4.120ms new, substitute scan 0.589
then 0.580 against 0.620 then 0.628, descriptor
reuse submit 1.957 then 1.625 against 1.710 then
1.984 (the sign flips between runs), scene-sets
wall 17.062 then 16.404 against 18.646 then
17.248, and the 561-draw record 89.163 then
90.952 against 95.562 then 98.844. Read honestly:
no measured gain, and no large regression; plan,
substitute, wall and record sit a consistent few
percent above old in this debug lavapipe setup,
inside a host noise band that moves other points
by ten percent and more between runs, so gate 5
records no regression claim in either direction
and no speed claim at all. These are host
numbers; they say nothing about Mali-G57 or
phone frame times, and the swap's speed verdict
still belongs to the phone at gate 7. The
remaining ownership and the chain work landed
next, the largest coherent group left, as recorded
splits of `scene.rs` so each file stays inside its
budget: the renderer and its outcomes and chain
timing in `scene_renderer.rs`, the state it owns
across scenes in `scene_state.rs`, the live state
and graveyard in `scene_live_state.rs`, the vertex
and sampler ownership in `scene_vertex_cache.rs`
and `scene_seed_pipeline.rs`, the clip verdict in
`scene_clip_verdict.rs`, the pass cache and shape
in `scene_pass_cache.rs` and `scene_pass_shape.rs`,
the pooled scene and converted resources and the
retained images in `scene_resource_pool.rs`,
`scene_converted_pool.rs` and
`scene_retained_images.rs`, the descriptor set
infos and sets in `scene_set_infos.rs` and
`scene_sets.rs`, the auxiliary pipeline families'
creation and cache ownership - colour conversion,
guest decode and encode, depth expansion, seed and
alpha fix, plane patch, the raw-MSAA expansion and
the conversion counting - in
`scene_colour_convert.rs`, `scene_guest_decode.rs`,
`scene_guest_encode.rs`, `scene_depth_expand.rs`,
`scene_seed_pipeline.rs`, `scene_seed_setup.rs`,
`scene_mixed_patch.rs`, `scene_msaa_raw.rs` and
`scene_conversion_count.rs`, readback and
materialisation in `scene_readback.rs`,
`scene_depth_readback.rs` and
`scene_depth_handoff.rs`, the dry run and surface
diagnostics in `scene_dry_run.rs`,
`scene_surface_diag.rs` and
`scene_surface_stats.rs`, the texture images and
resident blob in `scene_texture_images.rs` and
`scene_resident_blob.rs`, the guest pipeline entry
in `scene_pipeline_entry.rs`, and the chain whole:
entry, draw, start, commit, register, pending and
deferral, retention, materialise, probe and timing
in the `scene_chain_*` files, with scene submit,
tail and finish in `scene_submit.rs`,
`scene_tail.rs` and `scene_finish.rs`, and the
plan entry with the host implementations in
`scene_plan_entry.rs`. The seams shrank by the
move: the record host trait is gone, recording
reads the auxiliary caches from the renderer state
directly and submit calls it whole, and the three
planning host traits now stand between target-tree
owners only, kept so the sequencing oracle can
drive a recording host and pin the call order; they
go at the swap. The bodies are the old bodies with
only imports, visibility and formatting changed, so
refusal precedence, names and counts, log
spellings, cache contents, bind order, submit and
finish order and destroy order are unchanged; three
new oracle tests pin the deferral gate's precedence
and cap edge, the plan-time rest saturating and
conversion counting deduping one spelling, with
fail-before proof that shifting the cap edge fails
its pin, and the dual-run harness compares the same
scenes through the moved chain, zero pixel and
refusal differences on lavapipe. Recorded as
staying in the old tree: the emptied shells push
tooling cannot delete in the same commit, the oracle
test tree and the import hub it spells through, and
the test-only texel codec and state test files; no
renderer behaviour stands there any more. Next: the
swap itself, gated on gates 2 to 5 green on the
exact tree being committed - the oracle suite and
dual-run on lavapipe, workspace Clippy clean, and
the gate 5 measurement re-run on that tree - then
one big commit deleting the old tree and the three
planning host traits with it, CI green after push,
and phone proof at gate 7 before anything else is
removed; wgpu deletion stays gate 8, separately,
with fresh say-so.

## Refoundation restart, 2026-12-27

The gate 3 work above was reviewed by Ali and rejected as
what it was: the old scene modules moved beside the old
renderer, bodies unchanged, growing `vulkan/` to 351 files
and about 62,000 lines. Moving is not refounding, and the
dual-run harness comparing the same spelling through itself
proved nothing about a new renderer. That approach stops.

The refoundation restarts from zero in
`src/vitars-gpu/src/renderer/`, under these rules:

- No old renderer body is moved or copied into the new tree.
  Behaviour is re-derived from GXM semantics, the refusal
  contract above and the oracle tests. The old tree is a
  specification and a fallback, not a source of parts.
- Vita3K remains the reference for organisation, shape and
  performance in everything: division by lifetime, caches
  keyed by identity, eligibility judged once per scene, no
  per-draw allocation, files of a few hundred lines. GPL
  against MIT: nothing is copied.
- Same progress or better is the bar. The 21 refusal
  families, retained-surface semantics, MSAA grid behaviour
  and SPIR-V rules above are preserved exactly, proven by
  dual-run pixel and refusal comparison, not asserted.
- Real tests at every step: lavapipe Vulkan tests with exact
  pixels where drawing is involved, speed measured old
  against new on the same workload, workspace Clippy at CI
  scope, review more than once before pushing. A build that
  fails CI is not pushed past; the failure is fixed first.
- The proven direct-Vulkan renderer stays the Android
  default (wgpu the first fallback tier, the software path
  serving refused chains) until the gates pass. The swap is
  one big commit deleting the old tree and its excess files:
  the `vulkan/` and `gxm` shell tree, 168 files of which 149
  are shells, is the largest deletion at the swap, after its
  tests are re-homed. Phone proof on the Samsung A15 follows
  before anything else is removed.
- Ready work that is not part of the refoundation is pushed
  to another branch, not deleted.

First foundation landed with this restart, all written
fresh and none of it wired into the Android loop yet, so
the shipped default is unchanged and speed gain is zero:
`frame_ring.rs`, `surface_index.rs`, `pipeline_key.rs` and
`eligibility.rs`. An independent review then corrected that
foundation before anything was built on it, and the device
and caches slice landed with the corrections: the surface
index bounds bucketing (a huge or saturating extent stands
in an overflow list instead of looping over its pages),
zero-byte ranges overlap and invalidate nothing, emptied
buckets are deleted, same-range surfaces at another format
or sample count stay distinguishable by identity, insertion
never replaces and replacement is said explicitly, and
retired identities are graveyard work for the owner after
its fence; frame slot handles carry their acquire
generation so a stale handle acts on nothing, a recording
slot can be abandoned, allocations count only while
recording, and held and in-flight are different numbers;
the pipeline key carries the full baked field list
re-derived from the proven renderer (patched program,
attribute interface, sampler units, memory-window bindings,
SA lanes, colour masked off, fragment elided, depth clamp,
two-sided stencil, destination and dual-source blend, the
depthless shape, per-attribute location and offset, the
full stencil words), blend constants are baked as in the
proven renderer (dynamic state is viewport, scissor and
stencil reference only), and the key buckets a cache lookup;
eligibility facts carry their log detail, the three facts
planning itself decides are named late facts judged only at
final judgement, and precedence in contract order is an
explicit decision of the foundation, not a claim about the
proven renderer's distributed order, which the dual-run gate
compares scene by scene. The surface bench is a synthetic
best case (the probe shares a page with one entry, the flat
vector is not the old walk), not old-against-new evidence.
On that corrected foundation the same slice landed `core.rs`
(the ownership spine: device generation and chain phase as
a state machine replacing the pending boolean), `device.rs`
(candidate, queue and feature-gate judgement as pure
decisions, capability values read elsewhere), and
`surface_cache.rs` and `texture_cache.rs` (identity proof
verdicts, byte cap, ageing, record order and miss accounting
over the index and descriptor keys), all written fresh, none
wired into the Android loop, speed gain zero.

Recording landed next on that foundation, written fresh:
`scene.rs` (the prerender/render command pair as a lifecycle
state machine: prerender finishes before render opens,
passes do not nest, draws record only inside an open pass
in submission order, the pair submits prerender first, and
abandon before submission leaves nothing half-submitted),
proven against a real device in `scene_device_test.rs`
(prerender transitions an offscreen image, render clears
and draws one triangle through ash on lavapipe, exact
pixel readback), and `draw.rs` (per-draw binding judgement
against remembered bound state, so only changed binds
record; descriptor sets only from the frame slot's pool,
no individual free, exhaustion refuses by name, rewind
whole after the fence with pre-rewind handles stale; zero
per-draw allocation counted by the frame ring over a
thousand draws). The recording bench is synthetic (re-keying
from full baked state plus a fresh writes vector per draw
against bound-state judgement, same host only), not
old-renderer or phone evidence. Pool capacity per slot is
provisional until dual-run measures real scenes, and the
one recorder in the foundation becomes one per frame slot
when recording wires to the loop. None of it is wired into
the Android loop yet, speed gain zero.

Dual-run harness foundation landed next, written fresh:
`dual_run.rs` compares refusal name and count scene by
scene (precedence differences, both sides refusing under
different families, tallied apart from eligibility
differences, one side drawing where the other refuses)
and pixels exactly, with the first differing pixel named.
Recording is not wired to guest scenes yet, so the first
comparable shapes are the ones both sides can spell now:
verdict shapes for fourteen refusal families plus two
eligible shapes (the proven renderer judges the guest
descriptor, the foundation judges the same shape's facts
spelled by hand in the fixture, so names, counting and
precedence are proven and fact extraction is not), twenty
two-family precedence shapes, and clear/fullscreen/
centred triangle pixel shapes recorded through the new
scene lifecycle on lavapipe against the proven picture,
byte for byte. Measured on lavapipe: 36 verdict shapes,
25 agree, 0 eligibility differences, 11 precedence
differences pinned by shape (ResourceLimit fires in the
proven renderer before every family probed against it;
BlendState before MemoryWindow, Attribute, Index and
SamplerState, after Primitive and LinkFailed). That is a
partial order over 21 families, so `eligibility` is not
reordered on partial evidence; the differences stand
reported until the pair matrix supports one correct
reordering. The centred triangle also measured the
orientation gap: guest Y-up positions flip into
framebuffer rows in the proven picture, and the refounded
spelling flips Y by hand until the orientation transform
lands with recording wiring. `dual_run::REMAINING` names
exactly what cannot be compared yet (fact extraction,
detail-word spelling, guest shader/attribute/texture/
state/MSAA/retained-surface recording, seven families
without fixture spellings, the full precedence matrix,
old-against-new speed). No raw logged-descriptor files
live in the repository, so fixtures reuse the oracle
scene spellings. The harness bench is synthetic (exact
pixel scan and verdict recording on this host), not
renderer speed evidence. None of it is wired into the
Android loop yet, speed gain zero, download no. Next:
wire recording to guest scenes, growing the dual-run
shapes slice by slice.

Fact extraction and the precedence matrix landed next,
written fresh: `facts.rs` derives the eligibility facts
and their detail words from a guest scene descriptor
alone, accumulating every family the descriptor proves
and naming the families it cannot decide (link, clip
fixup, declared sampler units, linked attribute
locations, device limits and features, retained surfaces,
chain composition unstated) undecided beside the facts,
so an absent fact never reads as eligibility. Settings
the descriptor does not carry arrive stated in an
extraction context, never read from globals. The dual-run
verdict shapes no longer spell facts by hand: sixteen
families stand alone and in every pair one descriptor can
spell together (117 shapes with the two eligible, 21
pairs named incompatible with their reasons, the five
families a single scene on lavapipe cannot spell named in
`dual_run::REMAINING`). Measured on lavapipe: 89 agree, 0
eligibility differences, 27 undecided by extraction
named by shape, and 1 precedence difference after
`eligibility` reordered once to first-firing-site order
(chain, no target, resource limit, diagnostic knob,
target MSAA, depth load, draw without gxp, primitive,
store window, blend state, stencil state, link failed,
destination blend, memory window, attribute, texture,
vertex sampler, clip fixup, index, sampler state,
viewport). The residual is the multi-site limit no family
order removes: blend state fires at cull judgement
before the link and at the blend equation after it, so
the equation-spelled link-and-blend shape names the
other site; resource limit, store window, attribute and
memory window interleave the same way at their later
sites, and multi-draw scenes name the first refusing
draw where whole-scene facts name the first family. The
difference changes refusal name and count only, never
whether a scene draws. Extracted detail words are pinned
by the extraction tests; the proven outcome carries only
the family, so detail spelling against its log stays
unproven. The extraction bench is synthetic (one clean
descriptor, blob window scans included), not renderer
speed evidence. None of it is wired into the Android
loop yet, speed gain zero, download no. Next: wire
recording to guest scenes (orientation transform,
shaders, attributes, textures, state, MSAA, retained
surfaces), growing the dual-run shapes slice by slice.

Orientation and viewport transform landed next, written
fresh: `transform.rs` judges every geometric sense once
as plain values (the guest viewport rectangle from offset
and half-extent scale, positive height always, whole
target for disabled, all-zero, non-finite and zero-scale
registers, refusal only past the 16384 Vulkan floor; the
region-clip scissor, both enabled modes keeping the
inside of the inclusive rectangle, a foreign rectangle
not honoured and flagged, a wrapped bound clamped; the
clip correction, y negated once against the
positive-height viewport and scaled by the yScale sense,
window pixels mapped projectively where the viewport
stands disabled, depth the guest's own zScale and
zOffset applied projectively with the identity named
assumed where it stands; and the eight presentation
orientations with flag spelling, axis swap and clip
inverse, `INHERIT` refusing to spell). Fact extraction
now reads the viewport refusal rule from `transform`
instead of spelling it a second time. Wiring: the scene
lifecycle fixes the transform context (orientation,
guest extent, scale) at begin and refuses a draw judged
under another context by name; the draw judgement spells
viewport and scissor into dynamic state from the judged
transform alone and binds the clip factors as their own
plan entry, so a changed sense rebinds exactly there.
Dual-run pixel shapes on lavapipe, exact bytes against
the proven renderer: mirrored positive-yScale viewport,
negative-xScale viewport, region clip inside and
outside, a foreign region clip, and window pixels, plus
all eight orientations (flag, inverse and axis swap
against the proven present transform, and an asymmetric
rectangle drawn through the inverse orientation once
into the image extent, portrait under the quarter turns,
placed back byte-identical). The centred triangle now
takes its flip from the judged transform; the hand flip
and the `dual_run::REMAINING` orientation entry are
gone. The transform bench is synthetic (judging once
against re-deriving at three sites, same host, debug
build, no gain claimed), not renderer speed evidence.
Residuals, named: guest draws still do not record
through the foundation (shaders, attributes, textures,
depth/stencil/blend state, MSAA, retained surfaces), the
clip-w sign correction and per-fragment depth clamp
stand with the shader slice, and five verdict families
still have no single-scene shape. None of it is wired
into the Android loop yet, speed gain zero, download
no. Next: shader recording wiring.

Shader recording foundation landed next, written fresh:
`shader.rs` spells the SPIR-V rules as named constants
(no `ADJUST_COORDINATE_SPACE`, `force_loop_bounding`
false, SPIR-V 1.3 exactly where f16 is enabled and the
1.0 floor otherwise, each with its reason), the four-set
binding layout as values (vertex and fragment SA and
memory windows, sampler pairs with vertex pairs after
fragment pairs, the clip block and destination in set 3,
the refused store bindings named), and the clip fixup
judgement whole: the clip-w sign correction as a
per-draw uniform word judged from the mode and the
measured verdict (1 uncorrected, -1 negate the whole
vector, 2 flip `w` alone, the two corrections pinned as
different renders), patched into the transform's clip
factors so a changed sign rebinds exactly there; the
guest depth mapping projectively; the depth clamp in
the rasteriser per fragment where the device offers it
and in the vertex stage per vertex only where it does
not, never both; fragment elision cutting at the
fragment interface and translating the vertex entry
alone; and a clip assignment missing or repeated
refusing under the clip-fixup family. Translated words
cache by program identity (vertex and fragment program
hashes, module spelling, source hash as bucket) with
the linked source compared on a hit, so the same blobs
linked under different options or a hash collision
translate their own words; the f16 and destination
gates judge before the lookup, a refusal caches
nothing, and the coldest quarter evicts at the cap.
Dual-run against the proven renderer: plain, f16, loop,
dual-source and trivial-fragment module words exact;
guest module words exact under both depth-clamp arms,
elided and not; the binding layout exact against the
proven guest set bindings over four shapes; and pixel
shapes on lavapipe, exact bytes, for ordinary clip,
flip-`w`, negate-whole (a different picture, pinned),
window pixels, and depth past the far plane under both
clamp arms landing on one picture. The module-cache
bench is synthetic (a hit by program identity against
retranslating one guest module, same host, debug build,
no gain claimed), not renderer speed evidence.
Residuals, named: guest draws still do not record
through the foundation (attributes, textures,
depth/stencil/blend state, MSAA, retained surfaces), SA
uniform binding and pipeline creation are not wired,
the destination input-attachment rewrite refuses by
name until its slice, the clip-w verdict measurement
stays with the measurement code feeding the mode, and
five verdict families still have no single-scene shape.
None of it is wired into the Android loop yet, speed
gain zero, download no. Next: vertex attributes and
index buffers through the new recording.

Swap gate audit and first guest wiring landed next, written
fresh in `renderer/swap_gate.rs` (new file: the gate
checklist and the shadow judge are one audit responsibility
beside `dual_run`, and no existing foundation file owns
either). The audit against the proven entry path (Android
frame loop holding a `Presentation` and a
`GxmSceneRenderer`: `submit_chain`, a deferrable chain held
across the next guest frame presenting its predicted final
image, `finish_chain` draining fences then committing,
held and owed colour and depth writebacks landing in guest
memory, present through the swapchain quad with
`wait_presented`, renderer dropped before the presentation
after an idle) is blunt: this tree's non-test code (24
files, 21,616 lines at audit) names no `ash` handle and
records no command buffer, so it is judgement, not yet a
renderer. `SWAP_GATES` pins the standing with counts, and
tests pin the checklist so it cannot read greener: verdict
dual-run partial (117 spelled shapes, 89 agree, 27
undecided by extraction, 1 precedence difference, 0
eligibility differences, five families with no
single-scene shape), pixel dual-run partial (exact bytes
on spelled lavapipe shapes, 0 guest scenes recorded), and
guest submission and recording, present, chain finish and
deferral, readback and writeback, graveyard and pools,
guest speed old against new, phone proof, and wgpu
deletion blocked on wiring or proof that does not exist
yet. `swap_ready()` is false and stays false until every
gate passes whole; a partial gate is not a pass.

The smallest honest wiring executed: behind
`VITARS_RENDERER=refounded` (exact value only, default the
proven renderer alone, constructing nothing), the Android
frame loop now hands every submitted guest chain to the
refounded shadow judge, which extracts and judges it
beside the proven outcome and tallies agreement, logging
the structured summary every 30 chains and at once on an
eligibility difference. It draws nothing, owns no device
and cannot change the picture; a drawn chain extraction
cannot settle counts undecided, never agreement, and
recording stops at a named cap so a long run cannot grow
without bound. This wires guest scenes into the verdict
only. Remaining wiring, in order: a device-owning recorder
spelling the judged plans into command buffers, present,
chain finish and deferral, readback and writeback, the
graveyard and pools, guest speed measurement, phone
proof, then the one swap commit deleting the old tree;
wgpu deletion stays separate after that. Speed gain zero,
download no.

Recorder and guest recording landed next, written fresh:
`renderer/recorder.rs` (the first ash-owning file: device
chosen by the `device` judgement, prerender and render
command pools, governed clear, solid-triangle and
textured-quad plans under the `scene` lifecycle, fence
submission, exact readback, pixel-exact against the proven
renderer on lavapipe, behind the knob only), then
`renderer/guest.rs` with `renderer/guest_record.rs` as the
recorder's child (new files: guest planning is one
responsibility beside the shadow judge, and guest recording
stays inside the recorder's ownership). One eligible guest
scene shape records end to end behind
`VITARS_RENDERER=refounded`: a tight RGBA8 target, up to 64
guest-shader triangle-list draws with no depth test or
write, default stencil, judged blend and cull, two
vec4-float attributes, no memory or store windows, no
destination read, and at most one single-level RGBA8
fragment sampler. Eligibility judges first, then the
governed shader (link, binding shape, clip fixup, module
cache), vertex (layout, geometry, clamped indices, ring),
texture (descriptor, sampler, staging), state, transform,
clip (measured sign and depth fit) and uniform (SA and clip
block placement) plans judge the whole scene before a frame
slot is taken; outside the shape the scene refuses whole by
name and records nothing. Guest SPIR-V pipelines cache by
words identity beside every baked state word. Clear, solid,
textured, blended and multi-draw guest scenes compare byte
for byte against the proven renderer on lavapipe, and the
same shape benches old against new there only. Swap gate:
0 pass, 3 partial, 7 blocked. Remaining, named: depth and
stencil attachments, MSAA, retained colour and depth,
destination input, memory and store windows, vertex
samplers, more attribute formats and sampler units, scene
chains, present, chain finish and deferral, readback and
writeback, graveyard and pools, Android frame-loop wiring,
guest speed on a workload and the phone, phone proof, then
the one swap commit; wgpu deletion separate after that.
Speed gain zero on a phone, download no.

Guest depth, stencil and MSAA recording landed next, over
the recorder, with `renderer/guest_pass.rs` as its child
(new file: the guest plan and its pass and attachment
spellings are one responsibility, split from
`guest_record` so neither file grows past its budget):
the eligible guest shape widened to judged
depth test, write and bias and stencil on either face
over a depth-stencil attachment cleared to the guest
depth and stencil values where any draw needs one (no
attachment where none does, exactly as before), the
format chosen by the `state` judgement among the formats
the device offers at the scene's sample count, and
multisample colour at the count the anti-aliasing
setting judges resolving in-pass into its single-sample
image, the pass operations read from the `msaa` and
`state` judgements and the framebuffer count gate
refusing by name where the device stops short. A target
storing raw multisample samples and a scene naming a
retained depth surface still refuse whole by name; their
grid, hand-off and guest-memory load and store are later
slices. Dual-run pixel-exact against the proven renderer
on lavapipe for depth order, colour-masked depth write,
reversed depth clear, depth bias, stencil mark and
paint, two-sided stencil, and 4x resolve plain, with
depth and textured; lavapipe carries no 2x framebuffer
count, so the 2x guest count refuses as `TargetMsaa` on
both renderers and the verdicts agree, stated plainly
rather than skipped. The guest bench now also prices a
depth-writing 4x scene old against new on lavapipe only.
Swap gate: 0 pass, 3 partial, 7 blocked. Remaining,
named: retained colour and depth with the raw grid,
destination input, memory and store windows, vertex
samplers, more attribute formats and sampler units,
scene chains, present, chain finish and deferral,
readback and writeback, graveyard and pools, Android
frame-loop wiring, guest speed on a workload and the
phone, phone proof, then the one swap commit; wgpu
deletion separate after that. Speed gain zero on a
phone, download no.

Retained guest surfaces landed next, over the recorder,
with `renderer/guest_surface.rs` and
`renderer/guest_surface_aux.rs` as its children (new
files: retained image ownership with record order,
overlap invalidation and the cap and frame TTL is one
responsibility, and the seed and expansion pass and
pipeline spellings another, split from `guest_record` so
no file grows past its budget): the colour picture is
retained at its stored extent and a later scene composes
onto the exact surface where the `retained` judgement
says it stands latest, seeding every sample from the
retained resolve or raw grid where multisampled; a raw
target stores its sample grid by per-sample expansion
and returns the grid whole; depth FORCE_LOAD and
FORCE_STORE hand the retained depth-stencil surface
between scenes, in place where load and store name one
surface and by copy where they differ, split load and
store addresses included, another spelling alone
refusing as `TargetMsaa`; an empty scene returns its
clear and disturbs nothing, and a refused or failed
scene retires what it named. Pixel-exact on lavapipe
for single-sample, resolved-MSAA and raw-grid
composition, depth and stencil hand-off against the
proven renderer's own sequence, split load and store,
mismatch refusal, and refusal and overlap invalidation.
Swap gate: 0 pass, 3 partial, 7 blocked. Remaining,
named: destination input, memory and store windows,
vertex samplers, more attribute formats and sampler
units, scene chains, present, chain finish and
deferral, readback and writeback to guest memory,
graveyard and pools, Android frame-loop wiring, guest
speed on a workload and the phone, phone proof, then
the one swap commit; wgpu deletion separate after
that. Speed gain zero on a phone, download no.
Destination input landed next, over the recorder, with
`renderer/guest_dest_test.rs` beside the guest tests
(new file: the destination shapes are one responsibility
and neither guest test file grows past its budget): a
fragment reading the destination colour stands in place
as the colour attachment's own input attachment where
the `input` gate allows whole (single-sample, the
opt-out knob, the format carrying input usage beside
every retained use, the per-stage and per-set limits,
and a reader the dual-source lowering does not take,
scanned last in seam order), both references in the
general layout under the by-region self-dependency,
the descriptor naming the colour view in that layout,
and the reader barrier before each reader draw alone.
The dual-source and recovered-blend lowerings blend in
the unit and read nothing, at any sample count; the
link names the spelling before state judges, so only
an equation the pipeline blends with can refuse, and
the destination verdicts refuse by name ahead of this
slice's boundary. A reader the gate denies (a
multisampled reader, the opt-out knob, a format or
limit short of the in-place spelling) is served by
the proven split-and-copy pass and refuses whole named
here rather than reading a guessed surface; that copy
split is the named remainder of this slice. The blob
answers planning asks per draw (reads the destination,
the dual-source gates) memoise per blob allocation
under the emission epoch, so a repeated program is
not decoded per draw. Pixel-exact on lavapipe for the
read in place, dual source, recovered modulate, two
readers in one scene, a reader with depth, a reader
after a textured draw, both lowerings at 4x, and a
reader composing onto the retained picture; the
multisampled reader refuses whole named where the
proven copy draws. Swap gate: 0 pass, 3 partial, 7
blocked. Remaining, named: memory and store windows,
vertex samplers, more
attribute formats and sampler units, scene chains,
present, chain finish and deferral, readback and
writeback to guest memory, graveyard and pools,
Android frame-loop wiring, guest speed on a workload
and the phone, phone proof, then the one swap commit;
wgpu deletion separate after that. Speed gain zero on
a phone, download no.

Destination copy split landed next, over the recorder,
no new file (the split is recording work in
`guest_record` beside the reader barrier it replaces,
the continuation pass spelling in `guest_pass` beside
the pass it continues, and the copy image in
`guest_surface` beside the attachments it copies): a
reader the input gate denies (multisampled, the
opt-out knob, a format or limit short of the in-place
spelling) no longer refuses whole. Recording ends the
segment before that draw, copies the colour attachment
whole at its sample count into a sampled image the
fragment binds at the destination binding, and resumes
in a continuation pass loading colour and depth where
the segment left them; every segment of a split scene
stores colour and depth whole, the resolve is
overwritten per segment with the last standing, and a
reader first in the scene copies the clear or loaded
picture. Where the device cannot copy the format whole
at the scene's count, the destination family refuses
by name. Pixel-exact on lavapipe against the proven
renderer for the multisampled copy, two multisampled
readers, a multisampled reader with depth and after a
textured draw, composing onto the retained resolve
through the copy, and the raw grid standing yellow at
its grid extent (the proven single-scene entry returns
the raster extent, asserted apart); the denied
single-sample serving, forced as the opt-out knob
forces it, pixel-exact against the proven in-place
picture for the copy, two readers, a reader first, a
textured reader, depth surviving the split under an
equal test, stencil surviving under an equal test, and
composing onto the retained picture through the copy.
Swap gate: 0 pass, 3 partial, 7 blocked. Remaining,
named: memory and store windows, vertex samplers, more
attribute formats and sampler units, scene chains,
present, chain finish and deferral, readback and
writeback to guest memory, graveyard and pools,
Android frame-loop wiring, guest speed on a workload
and the phone, phone proof, then the one swap commit;
wgpu deletion separate after that. Speed gain zero on
a phone, download no.

Memory and store windows landed next, over the recorder,
with `renderer/guest_window.rs` written fresh and
`renderer/guest_window_test.rs` beside the guest tests
(new files: judging and packing one stage's window block
whole is one responsibility beside `uniforms`, whose
budget is spent, and the window shapes are one
responsibility in the tests): a program loading guest
memory binds its window block beside each SA bank at
binding 1 of sets 0 and 1, fixed blocks packed header
vec4 per window then bytes at the placements the shader
crate spells, per-draw fragment sets sized from this
draw's reach with overlapping windows sharing one union
copy and headers naming extent and placement, uniform
where the block fits the uniform range and storage where
the module declared it, judged against the device's
binding ranges and storage descriptor counts read at
opening. A window over the scene's own colour or depth
surface refuses whole as `MemoryWindow`, a declared
window the capture did not carry refuses under the same
family, and a captured store window refuses whole as
`StoreWindow`, each family for family against the proven
renderer; no mirror is faked on either path. A window
over an earlier retained surface still refuses as this
slice's named boundary, where the proven fill draws:
binding the stale captured bytes would read what the
surface overwrote, so the fill from the retained image
is the named remainder of this slice, pinned by a test
stating exactly that divergence. Pixel-exact on lavapipe
for vertex, fragment, both-stage and two-draw windows;
the guest bench now also prices a both-stage window
scene old against new on lavapipe only. Swap gate: 0
pass, 3 partial, 7 blocked. Remaining, named: the window
fill from an earlier retained surface, vertex samplers,
more attribute formats and sampler units, scene chains,
present, chain finish and deferral, readback and
writeback to guest memory, graveyard and pools, Android
frame-loop wiring, guest speed on a workload and the
phone, phone proof, then the one swap commit; wgpu
deletion separate after that. Speed gain zero on a
phone, download no.

Window fill from an earlier retained surface landed
next, over the recorder, no new file (the fill
judgement in `guest_window` beside the block it fills,
the copies in `guest_record`'s prerender half beside
the uploads, the source lookup in `guest_surface`
beside the store it reads): a window naming an earlier
retained colour surface no longer refuses as the named
boundary. Its tight rows copy from the retained image
into the packed window block over the stale captured
bytes, in record order with a barrier between
overlapping destinations, so the latest writer wins
where it covers, pitch padding keeps the captured
bytes, and a multisampled writer's resolve and a raw
grid fill at their stored extents; each fill clips to
the bytes packing landed, per-draw spans included. A
window over an earlier retained depth or stencil
plane, one splitting a texel of a surface it meets or
sitting off the texel grid, and a set naming a window
off the word grid over a surface refuse whole as
`MemoryWindow`, family for family against the proven
chain. Pixel-exact on lavapipe against the proven
chain for vertex and fragment fills, a composite
latest writer, and a multisampled writer read twice;
the guest bench now also prices a writer-and-reader
fill pair old against new on lavapipe only. Swap
gate: 0 pass, 3 partial, 7 blocked. Remaining, named:
vertex samplers, more attribute formats and sampler
units, scene chains, present, chain finish and
deferral, readback and writeback to guest memory,
graveyard and pools, Android frame-loop wiring, guest
speed on a workload and the phone, phone proof, then
the one swap commit; wgpu deletion separate after
that. Speed gain zero on a phone, download no.

Vertex samplers landed next, over the recorder, with
`renderer/guest_sampler_test.rs` beside the guest tests
(new file: the sampler shapes are one responsibility and
neither guest test file grows past its budget): one
sampler a stage binds a single-level tight RGBA8
texture judged whole by the same texture plan, the
vertex pair standing after the fragment pair in the
sampler set where both stand and at pair 0 alone, the
upload barrier naming the vertex stage beside the
fragment, and the descriptor pool sized for both pairs
beside a copied destination. The vertex fetch reads
level 0 whole, so no bias lane stands for it; the
fragment bias still rides the clip block. A second
vertex sampler, a mipmapped vertex texture and a
declared sampler with nothing bound refuse whole
named. Pixel-exact on lavapipe against the proven
renderer for the vertex fetch deciding per vertex,
linear filtering with repeat addressing, both stages
sampling with the vertex texel encoding the fragment
coordinate crossed so a swapped pair order paints
differently, and a vertex-sampled draw beside a plain
textured draw; the guest bench now also prices a
vertex-sampler and both-stages scene old against new
on lavapipe only. Swap gate: 0 pass, 3 partial, 7
blocked. Remaining, named: more attribute formats and
sampler units, scene chains, present, chain finish and
deferral, readback and writeback to guest memory,
graveyard and pools, Android frame-loop wiring, guest
speed on a workload and the phone, phone proof, then
the one swap commit; wgpu deletion separate after
that. Speed gain zero on a phone, download no.

More attribute formats and sampler units landed next,
over the recorder, with `renderer/guest_attribute_test.rs`
beside the guest tests (new file: the attribute shapes
are one responsibility and neither guest test file grows
past its budget): every linked attribute fetches in the
guest's own format and component count where the device
fetches it whole, judged against the device's vertex
limits and format features read at opening, and keeps
the repacked lane where it cannot or where a surplus
lane's fill is not the fetch's, the fill and its
observation the linker's under the fill knob; an
unbound attribute stands at its fill whole and a format
outside the eleven established ones refuses under the
attribute family. Plain 2D samplers in either stage
bind a single-level tight RGBA8 texture at any unit
the device's descriptor limits carry, each declared
sampler taking the first texture bound at its unit as
the proven path binds it, the pairs standing fragment
first in ascending unit order and vertex after them
whole, the descriptor pool sized from the pairs a draw
binds, and each bound fragment unit's LOD bias in its
own clip-block lane, a unit bound twice standing at
its last bias. A declared unit nothing binds, a cube,
raw or three-coordinate sampler and a fragment unit
past the bias lanes refuse whole named; counts past
the descriptor limits refuse under the resource-limit
family. Pixel-exact on lavapipe against the proven
renderer for unorm, snorm, scaled, half and float
colours, two-component position and colour, three
attributes in two formats and an unbound colour; two
fragment units bound in reverse order with the second
fetch depending on the first, two vertex units beside
a fragment sampler with every fetch crossed, a
one-coordinate sampler, and extra and duplicate bound
textures standing unfetched. Swap gate: 0 pass, 3
partial, 7 blocked. Remaining, named: scene chains,
present, chain finish and deferral, readback and
writeback to guest memory, graveyard and pools,
Android frame-loop wiring, guest speed on a workload
and the phone, phone proof, then the one swap commit;
wgpu deletion separate after that. Speed gain zero on
a phone, download no.

Scene chains landed next, over the recorder, with
`renderer/guest_chain_test.rs` beside the guest tests
(new file: the chain shapes are one responsibility and
neither guest test file grows past its budget): a whole
chain records in submission order strict as the proven
chain, passes fencing one at a time under the frame
slot. A target's first pass loads the retained picture
standing at it, clearing a new intermediate image
transparent black and the final drawn pass to the chain
clear; a later pass into the same target composes onto
the image already there and depth hands off between
passes as its bits name. A pass sampling an earlier
target exact - address, extent, tight pitch, the plain
RGBA8 spelling, no swizzle - binds its retained image
in place and never uploads the stale captured bytes;
one meeting a retained surface inexactly, a retained
depth plane or the scene's own target refuses whole
named, the overlay, mixed, plane-conversion and
self-window servings still owed. A pass with no
effective draw and no depth side effect skips exactly
where it names no surface or a surface a drawn pass
writes; any other empty pass, a drawn pass naming no
address, and a chain drawing nothing refuse whole as
`ChainShape`. One entry returns a drawn pass, bytes
named for the final pass and the latest small-writeback
target and empty elsewhere; until present lands the
final bytes stand named where the proven chain drops
that readback for its final GPU image, and a raw
target's bytes are its stored grid, the resolved final
picture and depth writeback planes still owed. A
refused chain hands nothing back and invalidates every
surface it named, passes already recorded included.
Pixel-exact on lavapipe against the proven chain for
composition, sampling an earlier target, the
intermediate transparent clear, small-writeback naming,
exact empty skips in every position, inexact skips
refusing under the chain family on both, a refused
chain leaving nothing standing for the next blend, and
depth hand-off inside the chain; the guest bench now
also prices a write-and-sample chain old against new on
lavapipe only. Swap gate: 0 pass, 3 partial, 7 blocked.
Remaining, named: present, chain finish and deferral,
readback and writeback to guest memory, graveyard and
pools, Android frame-loop wiring, guest speed on a
workload and the phone, phone proof, then the one swap
commit; wgpu deletion separate after that. Speed gain
zero on a phone, download no.

Present landed next, with `renderer/present.rs` for the
judgement, `renderer/present_quad.rs`,
`renderer/present_offscreen.rs` and
`renderer/present_swapchain.rs` as recorder child
modules by lifetime, and `renderer/present_test.rs`
beside them (new files: terms, quad, offscreen target,
surface cycle and their shapes are separate
responsibilities and no file grows past its budget).
Swapchain terms judge whole as plain values: UNORM in
the sRGB colour space before sRGB formats, FIFO under
vsync and mailbox then immediate without it, the
surface's current transform preferred so pre-rotation
stands, scaling against the display extent never the
stored image extent, the quad inverting the orientation
exactly once, filter words carrying the seam scale's
inverse, a retained picture uploading only where its
identity changes and counting as held only where the
cycle presented, and acquire and present verdicts
folding into presented, suboptimal or out-of-date. The
recorder opens an Android surface only behind the exact
knob, on a device whose one queue both draws and
presents with the swapchain extension, and owns the
surface, swapchain, per-image finished semaphores and
the present fence; resize recreates retiring the old
swapchain, a failed recording or submission after
acquire presents the acquired image undrawn to release
it, and recovery failure marks the frame broken by
name. The quad records through a colour-only pass with
dynamic viewport and scissor, pipelines cached by
target format and filter variant, the simple filters
sharing one module and FXAA and FSR splicing the shared
tap and body spelling; the offscreen pass carries its
exit dependency so the copy out cannot race a heavy
filter's writes. Pixel-exact on lavapipe against the
proven colour-only present for 26 shapes (eight
orientations under fit and sharp bilinear, five
filters under fit, stretch and integer, a turned
downscale under the simple filters), a BGRA target, a
clear, malformed-picture refusal with counts unmoved,
headless refusal by name, and retained identity
uploading three times across four presents. The first
dual-run compared against the proven scene fixture and
FSR differed by whole texel values; the shader words
proved identical and the cause was the oracle: that
fixture carries a depth attachment the present pass
never does, and its interpolation rounding moves FSR,
so the comparison now records the proven present in
its colour-only swapchain spelling. Removing the
orientation inverse fails its judgement test before
the fix stands. The bench prices a retained 960x544
picture scaled to 1920x1200 under sharp bilinear old
against new on lavapipe, twenty rounds with readback:
refounded retained 460.8 ms, proven fixture 833.2 ms,
the old number carrying scene and target recreation
and upload the proven present cycle itself retains
away, so it bounds host recording cost and says
nothing about phone frame time. Swap gate: 0 pass, 4
partial, 6 blocked; present is partial because no
Android frame loop calls it, the guest final GPU image
does not present in place yet, and headless lavapipe
cannot exercise a real surface cycle. Remaining,
named: Android frame-loop wiring with the guest final
image, chain finish and deferral, readback and
writeback to guest memory, graveyard and pools, guest
speed on a workload and the phone, phone proof, then
the one swap commit; wgpu deletion separate after
that. Speed gain zero on a phone, download no.

Android frame-loop wiring landed next, behind the exact
`VITARS_RENDERER=refounded` knob alone, with
`vitars-android/src/refounded_gfx.rs` owning the window
synchronously (new file: the backend is one lifetime and
`gfx.rs` does not grow a third backend body) and
`renderer/present_final.rs` recording the final-image
present beside the quad (new file: final-image identity,
generation and layout transitions are one responsibility,
and `present_quad.rs` and `guest_surface.rs` stay inside
budget). The proven direct-Vulkan renderer stays the
default and wgpu stays the fallback tier: the refounded
backend attempts the window only where the knob value is
exact and the Vulkan presentation setting is on, an open
failure logs and builds wgpu on the same window, and a
device failure presenting rebuilds wgpu and presents the
same frame there. It never enters the proven present
pipe. A fresh guest frame draws whole or not at all: an
eligible chain's plain final image presents in place
from its retained GPU image at the generation its commit
recorded, with no CPU roundtrip and no upload, its small
colour targets writing back under the proven selection;
a small final a writeback names keeps its readback bytes
and no final image, as the proven chain hands back; a
raw final grid, a refused chain and every CPU or
software picture present through the same swapchain
quad, the raw and refused shapes invalidating the
surfaces the software writer redraws over. Bytes are
named before a pass records, so an unnamed intermediate
and a presentable final pay no readback buffer, copy or
map at all. A later scene writing or sampling the final
surface, or retention retiring it, moves its generation
or removes it, and presenting the stale identity refuses
as `FinalImageGone` before anything is acquired; the
next chain, a refused plan's invalidation and a raw
fallback all wait the previous present's fence first, so
nothing it sampled dies or changes under it. The
retained CPU picture identity in the quad stands
untouched across final presents. Pixel-exact on lavapipe:
the final image in place against the same picture
uploaded across fit with sharp bilinear, stretch with
nearest, a quarter turn with bilinear and integer with
FXAA, the CPU identity surviving final presents, a stale
generation refusing with counts unmoved, the fresh image
presenting, and a raw final handing back grid bytes and
no final image target for target with the proven chain;
the chain targets now compare final image against final
image where both drop the readback. The bench prices a
write-and-sample chain old against new on lavapipe only,
debug profile, a hundred rounds: refounded 913.9 us a
chain, its final image presented offscreen with readback
460.2 us a present (an upper bound on the swapchain
quad's host cost, which records the same quad without
that readback), proven 1014.9 us a chain; host numbers,
never a phone frame time. Swap gate: 0 pass, 5 partial,
5 blocked; present and readback stay partial because no
phone has run the wired loop, the raw final resolved
picture and depth writeback planes are still owed, and
headless lavapipe cannot exercise a real surface cycle.
Remaining, named: chain finish and deferral, depth
readback and writeback planes, the raw final resolved
picture, graveyard and pools, guest speed on a workload
and the phone, phone proof, then the one swap commit;
wgpu deletion separate after that. Speed gain zero on a
phone, download no.

Chain finish and deferral landed next, with
`renderer/chain_finish.rs` for the gate and the
pending chain (new file: the hold's judgement,
identity and timing are one responsibility, and
`guest.rs` keeps submission and finish). Intermediate
passes record and fence one at a time, as before; a
deferrable final pass submits behind its fence
without waiting and commits its retained surfaces at
submission, retirements held in the graveyard until
the finish fence instead of dying under the
submission, so its predicted final image presents in
place at its committed generation queued behind it on
the same queue. The gate judges whole before the
final pass records, in precedence order: a final that
does not present directly (a raw grid, a small final
or small painted region a writeback names), a depth
writeback owed, or a commit that could clear the
retained store past its cap each refuse the hold by
family and finish synchronously at submission; a
small colour readback does not refuse, its copy
queued in the pass that painted it and its bytes
harvesting at the finish. One unfinished chain at a
time: a second chain, a scene, an invalidation, a CPU
picture or clear present and a swapchain resize each
refuse by name while the hold stands, at the guest
recorder and the recorder alike; presenting the
predicted final image is the one present allowed
beside it, through its own offscreen command and
fence where no surface stands. The Android loop holds
the chain across the guest's next frame, finishes it
at the next head after building that frame's scenes
with its colour writebacks landing a frame late under
the fingerprint guard the proven path plans with, and
finishes quiet - writebacks stashing owed - at
resize, swapchain recreation, release and fallback;
a retained skip may strand the finish only while the
hold is young and nothing is owed. Pixel-exact on
lavapipe: the predicted image presenting before any
drain, the deferred targets target for target with
the proven chain including the small writeback bytes,
the exclusion refusals leaving the hold standing, the
next chain painting over the held surface, and a
small final and a depth writeback refusing the hold
synchronously under their families; the gate's
precedence and cap edge judge as plain values. The
bench prices the write-and-sample chain old against
new on lavapipe only, debug profile, a hundred
rounds a run, four runs: refounded synchronous
862.8-1325.4 us a chain, deferred 890.9-1262.9 us a
chain with 700.5-943.6 us of it the record segment
the present head pays before the drain moves to the
next head, its final image presented offscreen with
readback 186.4-260.0 us a present, proven
872.4-1090.2 us a chain; the ranges overlap, so the
bench proves no host speed order between them, and
the deferred loop finishes at the next iteration
with no guest frame between, so it prices the moved
drain, never a phone frame time or an overlapped
guest frame. Swap gate: 0
pass, 6 partial, 4 blocked; chain finish is partial
because no phone has run the hold, the present
worker pipeline does not carry it, and depth
writeback planes still refuse the gate instead of
harvesting at the finish. Remaining, named: depth
readback and writeback planes, the raw final resolved
picture, graveyard and pools beyond the deferred
retirements, guest speed on a workload and the
phone, phone proof, then the one swap commit; wgpu
deletion separate after that. Speed gain zero on a
phone, download no.

Depth planes harvested at the finish landed next,
behind the same knob. The chain's depth writebacks
judge whole before any pass records (`guest_depth`,
new: a FORCE_STOREd linear known-format surface
within the caller's texel cap at the guest count or
one sample, a forced count held back by name, a plan
a later colour or depth store overwrites dropped
whole), and each standing plan's copies queue in the
submission of the pass that painted it
(`guest_depth_record`, new: aspect copies at one
sample, a per-sample expansion through the governed
spelling at the stored grid, the attachment returning
to its layout for the hand-off after it), so the
planes harvest at the finish the chain already owes
and owing one no longer refuses the deferral gate -
the gate's depth family is gone, a small final and
the commit cap its only refusals. What the device
cannot spell exact - a stencil plane its depth format
does not carry, an expansion it cannot sample or
attach - holds back whole and counts, never
half-written. The Android loop plans and fingerprints
the held chain's depth planes at the head beside its
colour, lands them held and owed under the same
guard, and lands a synchronous chain's planes direct.
Pixel-exact on lavapipe against the proven chain:
DF32, DF32_S8, packed S8D24, D16 and S8 alone, 4x
downscale and raw at the stored grid, superseded by
a later depth store and by a later colour overwrite,
over-cap, no-store, unknown-format and tiled owing
nothing, a final depth store harvesting at its
synchronous finish, and a chain owing depth in an
intermediate pass holding across the frame with its
predicted final presenting and the plane exact at
the finish; dropping the stencil harvest fails the
format test, as it must. The bench prices a chain
owing depth in its first pass old against new on
lavapipe only, debug profile, two hundred rounds:
refounded deferred 1.298 ms a chain, refounded
synchronous 1.010 ms, proven 1.008 ms; the deferred
loop finishes with no guest frame between, so it
prices the moved drain, never an overlapped frame or
a phone frame time. Swap gate: 0 pass, 6 partial, 4
blocked; chain finish and readback stay partial
because no phone has run the hold and the present
worker does not carry it. Remaining, named: the raw
final resolved picture, graveyard and pools beyond
the deferred retirements, guest speed on a workload
and the phone, phone proof, then the one swap
commit; wgpu deletion separate after that. Speed
gain zero on a phone, download no.

The raw final resolved picture landed next, behind
the same knob. A tight plain raw final now hands
back its final image naming both extents - the
stored sample grid it stands under and the resolved
picture a presenter reads - and no bytes, a raw
target never writing back so a small raw final
presents in place all the same; only a raw final
whose format, gamma or stride the resolved present
does not spell keeps its grid bytes and the Android
loop software-renders that frame whole as before.
Presenting resolves the grid on the GPU first: a
fullscreen pass averages each sample block whole
texel by texel into one retained resolved image at
the picture extent, recreated only where that
extent or the sample count changes after the
present fence, and the quad samples it; the grid
returns to its resting layout, so the next chain
finds it as it stood. A linear blit was tried first
and differed from the proven resolve by a texel
value on a diagonal edge, so the average is spelled
explicitly. Pixel-exact on lavapipe against the
proven chain's resolved bytes on that edge, whose
samples disagree; lavapipe carries no 2x
framebuffer count, so the 2-sample raw grid cannot
dual-run here. Full vitars-gpu suite 837 passed, 86
ignored; Clippy for vitars-gpu and vitars-android
--all-targets clean with -D warnings, the local
Dynarmic pin waived by its reviewed-tree knob for
the host check only. Swap gate: 0 pass, 6 partial,
4 blocked. Remaining, named: graveyard and pools
beyond the deferred retirements, the rest of the
guest shape with the overlay, mixed and self-window
sampled servings, the verdict families, guest speed
on a workload and the phone, phone proof, then the
one swap commit; wgpu deletion separate after
that. Speed gain zero on a phone, download no.

Image pools by shape landed next, behind the same
knob. Every guest image now carries its exact shape
- format, extent, sample count, usage and aspect -
and a retired or transient image recycles into one
pool capped by count and priced bytes instead of
destroying, taken whole by a later scene whose
shape agrees in every field and counted created
against reused in the summary line. Recycling
stands only where nothing submitted names the image
any more: a synchronous commit after its fence, a
deferred commit's retirements through the graveyard
at the finish fence, transient attachments at their
finish, and a half-prepared scene that never
submitted; the one-unfinished-chain exclusion keeps
both recycling and pool takes out of a flying
chain, and drop idles the device before destroying
pool, graveyard, surfaces, presentation and device
in that order. A pooled image's contents and layout
are whatever its last scene left, so every caller
spells its start whole - load, seed, clear or an
undefined transition - exactly as for a created
image. Pixel-exact on lavapipe against the proven
chain across a multisample chain repeated into the
pool and back out of it. Swap gate: 0 pass, 7
partial, 3 blocked. Remaining, named: the rest of
the guest shape with the overlay, mixed and
self-window sampled servings, the verdict families,
guest speed on a workload and the phone, phone
proof, then the one swap commit; wgpu deletion
separate after that. Speed gain zero on a phone,
download no.

The channel-selector overlay landed next, behind
the same knob. An exact retained source under a
four-lane selector now samples through a
component-routed view of its own image, created for
the scene and destroyed with it, the surface's own
view standing untouched; the stale captured bytes
still never paint. The routed values stand asserted
explicit on lavapipe for every selector, because
the proven chain binds that surface plain and
returns the unrouted colour - a difference named
here rather than matched, the guest decode routing
its lanes whole. Another base format over a
retained surface, a window into one, a retained
depth plane and the scene's own target still refuse
whole named: the rest of the overlay, mixed and
self-window servings remain owed. Swap gate: 0
pass, 7 partial, 3 blocked. Speed gain zero on a
phone, download no.

A guest workload bench landed next: one six-pass
synthetic chain - solid, blended compose, retained
sample, multisample downscale, depth store, final
sample - through both renderers whole on lavapipe,
debug profile, a hundred rounds. Refounded
synchronous 3.27ms a chain, deferred 2.97ms, proven
2.80ms: the new path is slower on this host shape,
named plainly, and no phone frame cost reads from
host software Vulkan. Swap gate: 0 pass, 8 partial,
2 blocked; phone proof and wgpu deletion are the
blocked pair. Speed gain zero on a phone, download
no.

A window into a retained surface landed next, behind
the same knob. A texture naming a rectangle inside
one earlier retained colour surface at that surface's
own row pitch, plain format both sides, copies the
rectangle out of the retained image into its own
image in the prerender and samples that, the source
returning to the shader-read layout commit records
and the stale captured bytes never painting; the
meeting judgement prices the pitched guest span, not
the tight texel count. Several surfaces meeting the
window, another base format over a retained surface,
a retained depth plane and the scene's own target
still refuse whole named: the rest of the overlay,
mixed and self-window servings remain owed.
Pixel-exact on lavapipe against the proven chain for
a 4x2 window four texels in and one row down a
red/green surface, which refused as untight rows
before this slice while the proven chain drew it; a
window crossing the surface's edge refuses whole.
Swap gate: 0 pass, 8 partial, 2 blocked. Speed gain
zero on a phone, download no.

Guest host buffers pool by exact shape landed next,
behind the same knob, from the workload ledger: the
deferred record segment stood at 1.19ms a chain of a
1.31ms deferred total on lavapipe release, the fence
wait only about 0.1ms, and every draw created and
destroyed its uniform, geometry, window and staging
buffers whole - four host buffer allocations a draw
the proven path's rings never pay. Those buffers now
retire into one pool keyed by exact size and usage,
capped by count and bytes, taken whole by a later
scene and counted created against reused in the
summary; recycling stands only past the fence that
named the buffer, and drop destroys the pool after
idling. The same six-pass workload, lavapipe
release, a hundred rounds a run: refounded deferred
1.10-1.13ms a chain with a 0.99-1.03ms record
segment, proven 1.12-1.21ms in the same runs, host
buffers 5 created and 4819 reused; synchronous
1.24-1.45ms. Host software Vulkan only: no phone
frame cost reads from it, and the per-pass submit
and fence the proven batch avoids remain the named
structural difference. Swap gate: 0 pass, 8 partial,
2 blocked. Speed gain zero on a phone, download no.

Organisation, stated plainly: renderer/ stands at 64
files and about 61.3k lines including tests, zero
empty; the old vulkan/ tree stands at 351 files and
92.8k lines, 141 of them emptied shells the snapshot
push route cannot delete, beside gxm/ at 33 files and
28.8k lines. The stale honesty lists now name what
actually remains - guest shapes outside the recorded
shape, the five verdict families no single scene
spells, precedence pairs, a real workload's speed and
phone proof - instead of the wiring that has since
landed, and the swap gate header states the wired
loop as it stands. Pure organisation: speed gain
zero, download no, and no old file deleted before
the swap gates pass.

Chain passes batch into one submission landed next,
behind the same knob, closing the structural gap the
workload bench named. Every pass records into its own
pooled command pair beside its siblings and commits
its retained surfaces at record with retirements in
the graveyard, so the next pass plans against the
store the pass before it left standing exactly as
when every pass fenced alone; the whole chain then
submits once behind one fence under one frame slot,
the rings rewinding only at its finish, and a pass
refusing or failing anywhere aborts the recorded
chain unsubmitted and invalidates every surface it
named. The pipeline cache clears only where no
recorded work names it, at a chain's open or a single
scene's build, standing past its cap for one chain
alone. A texture upload's failures past its image's
creation destroy the image, its memory, view and
staging whole, where a sampler failure leaked the
image before. Pixel-exact on lavapipe against the
proven chain across the chain tests, four passes
composing and sampling submitting once by the summary
count, and a refused second pass submitting nothing
with the next chain blending on the clear alone. The
same six-pass workload, lavapipe release, a hundred
rounds: the deferred record segment the present head
pays fell from 0.90ms a chain to 0.29-0.35ms, the
per-pass fence waits gone from the serial path, while
the deferred total in this bench - which finishes
with no guest frame between, so the finish pays the
whole chain's GPU work the record segment used to
wait out pass by pass - read 1.13-1.29ms against
proven 1.17-1.51ms in the same noisy runs and 1.00ms
deferred before; host software Vulkan only, no phone
frame cost reads from it, and the gain that matters
is the serial head and the overlap the hold already
had. Swap gate: 0 pass, 8 partial, 2 blocked. Speed
gain zero on a phone until it runs there, download
no.

A window over several retained surfaces landed next,
behind the same knob, generalising the single-surface
window copy into the overlay reconstruction. A plain
descriptor at the retained surfaces' own row pitch now
judges every surface whose tight rows touch its tight
rows - a surface meeting only pitch padding claims no
sampled texel and stands aside - and copies each one's
rectangle into the texture's own image in record order
at a barrier between overlapping destinations, so the
later surface overwrites the earlier exactly where it
wrote the guest bytes; an exact surface standing under
a later neighbour copies the overlay instead of binding
its stale whole, and the exact spelling now also names
the descriptor's row pitch, as the proven direct
judgement does. The crops stand capped at 64, cover the
descriptor whole or the scene refuses inexact, and a
tight neighbour in another base format, at a differing
pitch, wrapping past the pitch, or naming the scene's
own target refuses whole named: that rest of the
overlay, a retained depth plane, mixed plane injection
and self-window servings remain owed. Pixel-exact on
lavapipe against the proven chain for a 4x4 window over
two surfaces - green above from the first, blue below
from the second, the stale captured yellow never
painting - for the exact first surface under the second,
and refusing whole two rows past both; the window test
refused inexact before this slice. Full vitars-gpu
suite 843 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings. The same six-pass
workload, lavapipe release, a hundred rounds: deferred
0.95ms a chain with a 0.29ms record segment, proven
1.38ms in the same run, host software Vulkan only.
Organisation: renderer/ stands at 64 files and about
62.2k lines including tests, zero empty, no file added
or deleted by this slice; the old tree stands untouched
until the swap, whose deletion the snapshot route
cannot carry and phone proof still gates. Swap gate:
0 pass, 8 partial, 2 blocked. Speed gain zero on a
phone until it runs there, download no.

Organisation cleanup landed next, with no behaviour change.
The unused `Foundation` aggregate and its test are deleted:
the Android loop owns the live recorder and present state,
so a second state bundle that nothing constructed was
scaffolding, not architecture. `renderer/mod.rs` now states
the lifetime organisation and activation gate in 94 lines
instead of a 300-line module inventory, and groups the
module list as entry points, guest judgement, then recording
and retained resources. The renderer still stands at 64
files and about 62.0k lines including tests; the old tree
still stands untouched until the swap, and no file was
emptied to fake a deletion. Full vitars-gpu suite on
lavapipe: 842 passed, 87 ignored, one fewer than before
because the deleted aggregate's own test is gone. Swap gate:
0 pass, 8 partial, 2 blocked. Speed gain zero on a phone,
download no.

A differing-pitch window over retained surfaces landed
next, behind the same knob, generalising the overlay
judgement from one rectangle per surface to the row
segments where each descriptor row meets a surface's
tight rows in the guest byte space. A descriptor
walking the surface diagonally, or crossing a row
edge into the next tight row, copies each segment out
in record order; consecutive rows meeting at the same
offset merge, so the same-pitch window stays one copy
and the crop cap still bounds the overlay whole. A
window whose rows stand past the surfaces still
refuses inexact whole. Pixel-exact on lavapipe against
the proven chain for a 4x2 descriptor at a forty-byte
pitch over an eight-wide surface, which refused
inexact before this slice while the proven chain drew
it. Organisation: no file added or deleted, the
judgement staying in `guest.rs` beside the exact and
same-pitch servings it generalises. Swap gate: 0 pass,
8 partial, 2 blocked. Speed gain zero on a phone until
it runs there, download no.

The proven overlay's zero grace landed next, behind
the same knob. A plain descriptor anchored within the
4096-byte alias slack past a retained surface's base
now reads transparent zero where its tight rows stand
in a surface's pitch padding or the one guest row
past its end, judged whole by the retained overlay
judgement over every standing surface that could
anchor or cover it, since a grace row stands past its
surface's span and the meeting set alone never names
it. The plan carries a transparent-zero base under
the partial crops, uploaded first at record with the
crops copied over it in record order at the same
overlapping-destination barrier, and a descriptor the
grace covers whole stands on that base alone; a tight
neighbour nothing here spells, the crop cap, another
base format, a retained depth plane and the scene's
own tight target still refuse whole named, and two
rows past a surface refuse inexact as before.
Pixel-exact on lavapipe against the proven chain for
an 8x5 descriptor over an 8x4 retained surface, the
covered row red and green and the grace row
transparent zero, the stale blue never painting,
where the refounded chain refused inexact before this
slice while the proven chain drew; the older inexact
shape now stands past the grace row it previously
ran into. Full vitars-gpu suite 843 passed, 87
ignored; Clippy vitars-gpu --all-targets clean with
-D warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Organisation: no file
added or deleted, the judgement staying in `guest.rs`
beside the exact and window servings it completes.
Swap gate: 0 pass, 8 partial, 2 blocked. Speed gain
zero on a phone until it runs there, download no.

Another base format over a retained surface landed
next, behind the same knob, at the surface's own
texel width. A descriptor whose texel stands four
bytes wide reads the retained bytes whole: the
four-byte spellings (0x0c and its 0x14/0x16
siblings) bind or copy the texels with the selector
routing the view's components, and the packed
spellings - U2U10U10U10, U16U16, X8U24 and U32 -
copy the overlay reconstruction into a raw image
and decode it per texel in an auxiliary pass in the
prerender half, exact, window, overlay,
differing-pitch and zero-grace shapes alike, the
selector normalised as each format's routing reads
it. The selector now stands in the descriptor's
selector bits as the capture carries it; the routed
serving before read it unshifted, so a real
selector refused inexact while the proven chain
drew, and the swizzle test spells it shifted now.
A descriptor at another texel width - one, two,
three or eight bytes over the four-byte surface -
a half-seam spelling, gamma and a mip chain still
refuse whole named, as do a retained depth plane,
mixed plane injection and self-window servings.
Pixel-exact on lavapipe against the proven chain
for every packed spelling at its routing selectors
over an exact surface, a U16U16 window, a U32
overlay of two surfaces and a U16U16 grace row
decoding zero bytes opaque, where the refounded
chain refused inexact before this slice while the
proven chain drew. Full vitars-gpu suite 844
passed, 87 ignored; Clippy vitars-gpu --all-targets
clean with -D warnings, workspace Clippy blocked
locally by the Dynarmic pin and Boost setup.
Organisation: no file added or deleted, the spelling
judgement and conversion shader staying in
`texture.rs` beside the format table, the pass in
the auxiliary spellings beside seed and expansion.
Swap gate: 0 pass, 8 partial, 2 blocked. Speed gain
zero on a phone until it runs there, download no.

A retained depth plane sampled as a texture landed
next, behind the same knob. A descriptor naming a
retained depth or stencil plane exact - plane
address, the raster extent or the stored sample
grid, pitch at or past the tight row - converts
that plane whole in the prerender half: F32 and
F32M through the half seam, X8U24 with its stencil
byte over the 24-bit depth at either routing, and
U16 over the depth plane, the lane whole in float
so linear filtering interpolates what the guest
named, and U8 over a separate stencil plane into
the byte format. A writer a later pass samples the
plane of retains its surface for the chain even
where the guest never stores it, standing beside
any committed surface at its key and ending with
the chain; a surface this chain wrote answers
whatever guest memory holds, one only an earlier
chain stored needs the unwritten witness, and
without it the captured bytes stand as a recycled
allocation's own. Multisampled planes sample
sample zero at the raster extent and expand per
sample at the stored grid, split load and store
addresses each answer at their own plane, and a
reader loading, testing and storing the plane it
samples converts the snapshot the pass found. A
window into a plane, an extent it does not stand
at, a selector no plane spelling routes, a colour
descriptor over a plane, writing colour over the
plane sampled and naming the scene's other plane
still refuse whole named, as do mixed plane
injection, self-window servings, the verdict
families and another texel width. Pixel-exact on
lavapipe against the proven chain for every plane
spelling at its selectors, stored and retained
for the sample alone, wide pitch, both
multisample extents, both split addresses, the
reader's own plane, linear filtering at the step
midpoint, the committed witness standing and
falling, and the named refusals, where the
refounded chain refused the plane whole before
this slice while the proven chain drew. Full
vitars-gpu suite 845 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic
pin and Boost setup. Organisation: no file added
or deleted, the spelling and conversion shader in
`texture.rs`, the conversion in the auxiliary
spellings beside seed and expansion, the sampled
surface's life in the retained store it stands in.
Swap gate: 0 pass, 8 partial, 2 blocked. Speed
gain zero on a phone until it runs there,
download no.

Mixed plane injection landed next, behind the same
knob, at the retained surface's own texel width. A
descriptor crossing from retained colour into an
earlier depth or stencil plane is judged against the
mixed byte space whole: every standing writer in the
order it wrote last, colour before plane within one
pass, the latest write of each byte answering. Where
the plane wrote last, its guest bytes inject over
the colour reconstruction - the crops and the zero
grace under them - patched byte for byte into the
reconstructed tight rows in the prerender half
before any packed decode, the sample word encoded
as its guest form spells it: DF32 the window depth's
bits, D16 and S8D24 quantised half away, the stencil
byte plain. A linear writer injects its tight rows
whole and a tiled writer its origin segment alone,
the rest of its span blocking; a writer a later
mixed reader crosses retains its surface for the
chain even where the guest never stores it, where an
earlier colour target stands under the descriptor,
and a stored surface from an earlier chain needs the
unwritten witness an exact plane sample names. The
four-byte spellings route or decode the patched rows
as they do the plain reconstruction, a differing
pitch walks diagonally into the plane, and colour
written last over the plane stands whole with
nothing injected. A multisampled or unknown-format
writer, a crossing past the 64 KiB or segment cap, a
tiled byte past the origin segment, no colour touch,
a plane-shaped descriptor away from every colour
base and a crossing with no witness still refuse
whole named, as do another texel width over the
mixed bytes, an unspellable colour neighbour or the
crop cap standing inexact, the depth-window overlay,
self-window servings and the verdict families.
Pixel-exact on lavapipe against the proven chain for
a depth tail stored, retained for the reader alone
and tiled, a stencil tail packing its bytes, a plane
over the colour rows with the exact descriptor
copying out under it, colour written last standing
whole, an X8U24 spelling decoding the injected word,
a differing pitch landing in the plane, and the
multisampled crossing refusing named, where the
refounded chain refused the plane whole before this
slice while the proven chain drew; the mixed plan
itself dual-runs against the proven plan over every
guest plane format, both tails, both precedences,
the pitch, stride padding, the tiled block, no
colour touch and both caps. Full vitars-gpu suite
847 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: no file added or deleted, the
writer judgement beside the retain flags it feeds,
the patch pipeline in the auxiliary spellings beside
seed, expansion and conversion, its shader in
`texture.rs` beside the plane conversion. The patch
crosses the descriptor's rows through a host scratch
whole, so a large descriptor with a small tail pays
the copy; speed gain zero on a phone until it runs
there, download no. Swap gate: 0 pass, 8 partial, 2
blocked.

A window of a pass's own colour target now samples
as the proven chain samples it: an exact translated
rectangle at the target's own pitch, single-sample,
in a four-byte spelling, judged before any earlier
answer. Where the earlier draws wrote the window and
the reader stands beside it, the rectangle copies
live out of the colour attachment in the segment
split before the reader, refilled for every reader
so a second reader samples what its own predecessors
left; where the reader reads under its own pixels,
the attachment as the pass found it answers, the
loaded picture copied in the prerender half or the
clear whole quantised as its texels; and where the
pass neither wrote the window nor reads under it, an
earlier retained or mixed answer stands whole, the
attachment as found answering where nothing earlier
spells it. The routed spellings route the copied
lanes through the view and the packed spellings
decode them in the conversion pass, in the split for
a live window and the prerender half otherwise, and
a destination reader beside the live reader stands
in either order, the in-place read and the refill in
one pass. A differing pitch, another texel width, a
multisampled target, a rectangle crossing the
target's edge, standing past it in the grace row or
splitting a texel still refuse whole named, as the
proven chain refuses them; a descriptor naming the
pass's own depth plane stands no self window, the
captured bytes painting where no retained plane
answers. Pixel-exact on lavapipe against the proven
chain for the exact and offset windows, the start
clear fractional and packed, the live window in
every four-byte spelling and routed selector, the
start under a written window, two refills with the
colour changing between readers, the earlier answer
standing and losing to the written and under reads,
the mixed plane standing and losing likewise, the
destination reader in both orders, the vertex stage
fetching the live window, linear filtering, the
single-scene entry live and at the start, and the
six refusal shapes refusing on both, where the
refounded chain refused the window or painted the
stale captured bytes before this slice while the
proven chain drew; the window rectangle and its
cover judgement dual-run against the proven spelling
over every base format and edge shape. Full
vitars-gpu suite 849 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no file added or
deleted, 64 renderer files, the window judgement in
`retained.rs` beside the classification it feeds,
the refill in the record path beside the destination
copy it splits with. The remaining sampled servings
are the differing-pitch and multisampled own target,
another texel width and the wide float and gamma
spellings over it, a mip or cube self window, the
depth-window overlay and the five verdict families;
speed gain zero on a phone until it runs there,
download no. Swap gate: 0 pass, 8 partial, 2
blocked.

The five verdict families no single scene spells now
stand at the entries that spell them, behind the same
knob. DepthLoad, ClipFixup, StencilState,
DiagnosticKnob and ChainShape cannot stand in the
single-scene matrix: lavapipe's depth formats transfer
both ways and carry stencil, the linker always spells
exactly one clip assignment, the diagnostic judgement
is process-cached, and chain shape is composition
state. Each family therefore dual-runs where its
judgement lives: the depth hand-off gate against the
proven gate over every arm and transfer answer, the
stencil gate against the proven expression over every
depth format and both faces, the sample-count gate
and extraction's stated knob against the proven gate
with the knob ahead of target MSAA and a clear
drawing under it, the linked module against the
proven clip fixup word for word with a missing
assignment refusing ClipFixup on both, and chains
against the proven chain. Probing the proven chain
found two namings this chain did not spell: a
descriptor meeting a retained depth plane inexactly
- a selector no plane spelling routes, a colour
descriptor over a plane, a window into it, a stencil
descriptor at the depth plane and the reverse, an
extent the surface does not stand at, and a
multisampled mixed crossing - refused as an unnamed
unsupported shape where the proven chain names
Texture, and a blended composition over an
overlapping retained target its exact identity does
not name - offset into the surface, smaller at its
address, wider in stride - blended over the clear
where the proven chain seeds the overlay or refuses
ChainShape. The plane refusals now name their
families whole, Texture for the inexact meeting,
DepthLoad where a mixed plane cannot sample
per-sample and StencilState where its stencil byte
stands on no surface, and the blended overlapping
composition refuses whole under ChainShape rather
than painting bytes neither renderer spells; a
replacing pass reads no destination colour and still
draws, where its geometry leaves the seed standing
named as the seed slice's residual. Pixel-exact on
lavapipe against the proven chain for the drawn
counterparts - the split depth hand-off, the
non-default stencil state a stencil format serves,
the exact composition, and the ordinary scene under
no diagnostic knob - and refusal-exact for the six
plane shapes, where this chain refused unnamed or
painted the clear blend before this slice. A repeated
clip assignment still refuses here where the proven
fixup wraps the first, extraction still leaves depth
load, clip fixup and chain shape undecided from a
descriptor alone, and the overlay seed itself, the
differing-pitch and multisampled own target, another
texel width and the wide float and gamma spellings
over a self window, a mip or cube self window and
the depth-window overlay remain. Full vitars-gpu
suite 855 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: one new test file,
`guest_verdict_test.rs`, beside the guest chain tests
it spells the families through, no file deleted.
Speed gain zero on a phone until it runs there,
download no. Swap gate: 0 pass, 8 partial, 2 blocked.

The overlay seed now stands where the verdict slice
named it. A chain pass composing over a surface an
earlier pass in its chain wrote into its tight rows,
past the exact image - offset into the retained
surface, smaller at its address, the exact surface
under a later smaller writer, two adjacent surfaces
under one taller target - starts from the earlier
surfaces' overlay: their crops, the sampled window's
own rectangle judgement extracted whole and shared,
copy into the retained picture in record order over
the transparent-zero base where the grace answers
the rest, and the pass loads that picture, blended,
destination-reading and replacing alike, the seed
standing where a replacing pass's geometry does not
paint. Multisampled and raw-grid compositions
contract the seeded picture per sample through the
seed auxiliary pass that already stood, and a smaller
pass over a raw grid writer seeds from its stored
texels as guest bytes lie. Only a surface this chain
wrote seeds: a retained overlap from an earlier chain
blends over the clear, as the proven chain answers
it, the exact load and the sample answering instead.
A required seed covering short - wider in stride,
half past the surface, before it, a raw grid the
overlay covers short - refuses whole under ChainShape
on both chains, blended and replacing alike, where
the replacing wider stride refused unnamed before.
Probing the proven chain first pinned the shapes it
seeds and refuses, and the divergences that remain
named: a texel-unaligned offset seeds byte-shifted
there and refuses ChainShape here, where the crops
spell texel-aligned rectangles alone; an empty pass
at an inexact address draws there and refuses whole
here; a wider-stride target the overlay covers
refuses unnamed here where it seeds there; a raw
grid blending over transparent texels lands at half
alpha here where the proven chain lands opaque, a
divergence the exact raw load already carried; and
an overlay past the crop cap refuses where the
proven CPU seed spells it. Pixel-exact on lavapipe
against the proven chain for the offset, smaller,
exact-after-writer, two-surface, destination-reader,
transparent-alpha, multisampled, raw-writer and
raw-covered compositions, the replacing strip and
clipped shapes with the seed standing, and the
cross-chain clear blend, where this chain refused
ChainShape or painted the clear before this slice.
Full vitars-gpu suite 857 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: one new test file,
`guest_seed_test.rs`, beside the guest chain tests
it spells the seed through, no file deleted, the
overlay crop judgement extracted from the sampled
window into one shared spelling. Speed gain zero on
a phone until it runs there, download no. Swap gate:
0 pass, 8 partial, 2 blocked.

Two named residuals from the seed slice now stand
where it left them, the chain-shape judgement they
share spelled whole. A wider-stride target the
overlay covers seeds at its guest pitch: the picture
stands tight at the stored width whatever pitch the
key spells, the pitch - the stride, or the stored
width where the stride names less than a row -
pricing the guest byte space alone, so the seed
descriptor's rows walk diagonally through the
surfaces under it and the crops copy where the guest
bytes lie, blended, replacing and multisampled
alike, a narrower stride pricing its pitch at the
width and a raw grid at the raster stride seeding
under a later writer, its stored grid beside the
proven resolved picture texel for texel. A raw grid
wider than its stored extent refuses ChainShape on
both chains, the grid's pitch standing at its stored
width whole or not at all, and a wider final no
writeback names presents its tight picture in place.
An empty pass at an inexact address draws: a pass
with no draws produces no pass whatever surface or
depth bits it names, offset into a retained surface,
another surface whole, before the drawn passes or
between them, skipping exact as the proven chain
skips it, where a trailing pass naming another
surface whole than the presented pass - offset from
it, wider in stride or smaller at its address -
refuses whole under ChainShape on both chains, the
same pass between drawn passes skipping. Probing the
proven chain first pinned each shape it draws and
refuses, and the divergences that remain named: a
texel-unaligned offset still seeds byte-shifted
there and refuses ChainShape here, where the crops
spell texel-aligned rectangles alone; a pass whose
draws all skip at an inexact address a later pass
composes over draws its clear there and refuses
whole here, where only the truly empty pass skips
exact; a narrower-stride surface standing as a seed
writer refuses here where the proven chain seeds
over it, the crops spelling a source at its pitch
whole; an overlay past the crop cap refuses where
the proven CPU seed spells it; and a raw grid
blending over transparent texels still lands at half
alpha here where the proven chain lands opaque.
Pixel-exact on lavapipe against the proven chain for
the wider covered blended, replacing and
multisampled compositions, the narrower covered
composition, the wider surface alone, its exact load
chain after chain and its final presenting in place,
and the empty offset, other, storing, depth-extent
and targetless passes between drawn passes, where
this chain refused unnamed or whole before this
slice, and refusal-exact for the trailing empty
shapes and the raw grid wider than its stored
extent. Full vitars-gpu suite 857 passed, 87
ignored; Clippy vitars-gpu --all-targets clean with
-D warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Organisation: no file
added or deleted, the pitch judgement standing where
the tight-rows gate stood and the trailing judgement
beside the skip judgement it completes. Speed gain
zero on a phone until it runs there, download no.
Swap gate: 0 pass, 8 partial, 2 blocked.

The depth-window overlay now stands where the seed
slices named it. Probing the proven chain first pinned
the semantics whole: it does not draw a window into a
retained depth plane. A descriptor meeting a plane an
earlier pass in its chain wrote inexactly - a window
inside the plane at its own pitch or a differing one,
a smaller extent, the grace row past its end or its
pitch padding, several planes meeting, a colour
descriptor or a selector no plane spelling routes, a
writer that never stored, wrote multisampled or tiled,
the other guest plane formats, a depthless pass merely
naming the plane, gamma or a mip chain over it -
refuses whole under Texture, and the chain now claims
each recorded pass's priced plane ranges for exactly
that judgement, stored or not, an empty pass naming a
plane claiming nothing. The exact shape converts at
any pitch at or past its tight row, the pitch spelling
nothing but the guest layout the converted image
replaces, and under the tight row refuses the same.
A plane-shaped descriptor is a colour sample only at
a standing colour base: there the overlay and mixed
reconstruction spell it in every plane spelling -
X8U24 smaller than the surface and over its grace
row, U16 and U8 decoding the reconstructed byte rows
at their own texel width in four-byte word space,
selectors routing the lane, the float lane whole -
crossing into a plane tail injecting its bytes stored
or retained for the reader alone, several planes
meeting at the base at their own pitch injecting in
pass order, the stencil tail under a packed spelling
drawing and the depth and stencil tails one descriptor
cannot cover refusing whole. Away from that base, a
plane spelling whose tight rows touch standing colour
refuses whole whatever wrote last and whether a plane
still stands in the store. A plane only an earlier
chain stored claims nothing inexact: a window over it
samples the captured bytes, witness or none, a
committed plane tail injects nothing into a later
chain's crossing so its grace row stands transparent
zero, and an ordinary pitched descriptor uploads its
captured texels at whatever pitch it spells. Retained
colour claims only where this chain wrote it or the
guest bytes stand unwritten, so a committed surface
answers the exact and windowed samples unwritten and
the captured bytes stand written, colour and plane
committed together answering by which wrote last.
Pixel-exact on lavapipe against the proven chain for
the exact pitch variants, every at-base spelling,
grace row, crossing tail and several-plane meeting,
and the committed-plane, witness and pitched-upload
counterparts, and refusal-exact for the inexact
windows, away-from-base spellings and uncovered
tails, where this chain refused unnamed, drew the
decoded colour away from the base, injected a
committed tail or painted retained bytes without the
witness before this slice. The divergences that
remain named: a captured float upload over a
committed plane and ordinary float textures, gamma
and mip-chained overlay or upload, a narrow
descriptor row or crop segment splitting a word, an
overlay past the crop cap, the texel-unaligned seed,
a pass whose draws all skip at an inexact address, a
narrower-stride seed writer, and a raw grid blending
over transparent texels landing at half alpha where
the proven chain lands opaque. Full vitars-gpu suite
860 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: one new test file,
`guest_depth_window_test.rs`, beside the seed and
verdict tests it spells the family through, because
the depth-window cases stand as their own family and
no existing file held them; no file deleted, the
claim judgement standing in the surface store, the
raw word width on the texture plan, and the narrow
and float decode in the conversion spelling beside
the packed lanes it completes. Speed gain zero on a
phone until it runs there, download no. Swap gate:
0 pass, 8 partial, 2 blocked.

Upload-shaped textures now stand whole where the
depth-window slice named them. Probing the proven
chain first pinned the semantics: gamma byte texels
upload through the sRGB spelling, a declared mip
chain uploads the guest's own levels as written
where the snapshot held them and generates stopping
at the guest's count where it did not, the float
seams upload exact with the RG32F half respelling
where a linear ask needs it, an exact retained
surface under gamma binds through the sRGB view of
its own image, a gamma window copies the overlay
into the sRGB spelling, and a mip window or exact
surface stands only under the guest's own levels
below the reconstruction - a declared chain nobody
authored over retained colour refuses whole under
Texture, exact surface and window alike, rather
than generating over the reconstruction. A captured
float upload over a plane an earlier chain
committed stands whole, the committed plane
claiming nothing inexact, while the same descriptor
at a window into a plane its own chain wrote
refuses Texture on both. The texture plan now
carries its upload format, levels, generation and
staging copies whole, the recorder spelling the
image at those levels and blitting a generated
chain down in the format's own space, and the
sampler spelling the anisotropy the Settings cap
and device ceiling judge. Pixel-exact on lavapipe
against the proven chain for gamma point and
linear, guest and generated chains under gamma and
not, an unfiltered declared chain, both float seams
point and linear, a generated float chain, gamma
exact and window, mip exact and window under guest
levels, and the committed-plane float upload, and
refusal-exact for generated chains over retained
colour and the float window into a written plane,
where this chain refused every one unnamed before
this slice. The divergences that remain named:
gamma or a mip chain over a packed conversion
spelling, a narrow descriptor row or crop segment
splitting a word, an overlay past the crop cap, the
texel-unaligned seed, a pass whose draws all skip
at an inexact address, a narrower-stride seed
writer, and a raw grid blending over transparent
texels landing at half alpha where the proven chain
lands opaque. Full vitars-gpu suite 863 passed, 87
ignored; Clippy vitars-gpu --all-targets clean with
-D warnings, workspace Clippy blocked locally by
the Dynarmic pin and Boost setup. Organisation: one
new test file, `guest_upload_test.rs`, beside the
sampler and retained tests it spells the family
through, because the upload shapes stand as their
own family and no existing file held them; no file
deleted, the format and level judgement standing in
the texture plan and the blit generation in the
recorder beside the copies it completes. Speed gain
zero on a phone until it runs there, download no.
Swap gate: 0 pass, 8 partial, 2 blocked.

Cube textures now upload whole where the upload
slice named them outside the recorded shape.
Probing the proven chain first pinned the
semantics: a cube sampler takes the six captured
square faces by direction, one flat square face
replicates over all six rather than refusing the
scene whole, a plain sampler takes face 0 of a
cube square or not, and gamma, a declared mip
chain guest-authored as written or generated
stopping at the guest count, and the float seams
spell over the faces by the same upload judgement
as a flat texture, in either stage. A non-square
cube, a flat non-square face over a cube sampler
and a face count no sampler names refuse whole
under Texture, and no retained, plane or
self-window spelling serves six faces: a cube
over retained colour an earlier pass in its chain
wrote and a cube naming its own pass's target
refuse Texture on both chains, while a cube
naming no claimed bytes uploads its captured
texels inside a chain beside earlier passes. The
texture plan now carries its layers and cube
spelling whole, the recorder creating the image
cube compatible at six layers and viewing it as
a cube, the upload copies and generated chain
blitting every layer, and the descriptor
judgement reading the device's own cube extent
and array-layer limits where a plain extent and a
stated layer count stood before. Pixel-exact on
lavapipe against the proven chain for every face
by direction, the replicated flat face, face 0
square and not, gamma, guest and generated mip
chains pinned to the last level, both float
seams, the vertex-stage cube and the chain
upload, and refusal-exact for the non-square,
three-face, retained and own-target cubes, where
this chain refused every cube unnamed before this
slice. The divergences that remain named: a cube
claim standing past its first face's priced span,
gamma or a mip chain over a packed conversion
spelling, a narrow descriptor row or crop segment
splitting a word, an overlay past the crop cap,
the texel-unaligned seed, a pass whose draws all
skip at an inexact address, a narrower-stride seed
writer, and a raw grid blending over transparent
texels landing at half alpha where the proven
chain lands opaque. Full vitars-gpu suite 865
passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and
Boost setup. Organisation: one new test file,
`guest_cube_test.rs`, beside the sampler and
upload tests it spells the family through,
because the cube cases stand as their own family
and no existing file held them; no file deleted,
the layers and cube spelling standing on the
texture plan and the cube image in the recorder
beside the upload it completes. Speed gain zero
on a phone until it runs there, download no.
Swap gate: 0 pass, 8 partial, 2 blocked.

Conversion spellings now stand whole under gamma and
mip chains where the cube slice named them outside
the recorded shape. Probing the proven chain first
pinned the semantics: a self window under gamma
reads the attachment through the sRGB spelling,
routed and packed alike, live, at the scene start
and beside an earlier answer; every wide four-byte
spelling decodes the attachment words whole into
the float image on either seam its descriptor
carries, gamma naming no float spelling beside it;
a mip-chained byte descriptor over its own target
refuses whole under Texture, the guest's own levels
or none, because its attachment window generates no
chain, while an earlier pass's chain stands whole
where one answers the descriptor and a float seam's
declared chain stands at the one level the window
converts. Over retained colour, gamma reads a
packed decode through the sRGB spelling, the
guest's own levels stand below the decode where it
authored them, a chain nobody authored generates
from the decoded image gamma or not, window and
exact surface alike, and every wide spelling
decodes into the float image with its chain
generating whether the guest authored levels below
it or not. The conversion shader now spells the
wide lanes whole - signed bytes and halfwords, half
lanes, the float lane by magnitude under F32M, the
shared-exponent and small-float packings saturating
at their top exponent - the decode rendering level
0 through its own view, the plain spelling under a
gamma image and one level whole under a chain, and
the guest levels or the generated chain standing
below it in the prerender half, the zero grace
under both included. Pixel-exact on lavapipe
against the proven chain for gamma self windows
point and linear, every wide spelling live, at the
start, under its selectors and beside an earlier
answer, gamma and mip chains over every packed
spelling of a window and the exact surface, guest
and generated, a generated gamma chain over a
gradient, the grace under gamma and a chain, and
every wide spelling over retained colour under
gamma and a chain, and refusal-exact for the
mip-chained self window where no earlier answer
stands, where this chain refused every one unnamed
before this slice. The divergences that remain
named: a cube claim standing past its first face's
priced span, a narrow descriptor row or crop
segment splitting a word, an overlay past the crop
cap, the texel-unaligned seed, a pass whose draws
all skip at an inexact address, a narrower-stride
seed writer, and a raw grid blending over
transparent texels landing at half alpha where the
proven chain lands opaque. Full vitars-gpu suite
869 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and
Boost setup. Organisation: one new test file,
`guest_convert_test.rs`, beside the upload and cube
tests it spells the family through, because the
conversion shapes stand as their own family and no
existing file held them; no file deleted, the wide
spelling and its decode standing in the texture
judgement and the chain below the decode in the
recorder beside the copies it completes. Speed
gain zero on a phone until it runs there, download
no. Swap gate: 0 pass, 8 partial, 2 blocked.

The overlay seed now stands whole in guest bytes
where texel crops cannot spell it. Probing the
proven chain first pinned the semantics: a
texel-unaligned composition seeds byte-shifted
exactly as guest memory lies, the shift carrying
across texels, at every byte offset, blended,
replacing and destination-reading alike; a
narrower-stride writer seeds over at its
stored-width pitch, the pitch the chain prices its
range at whole; and a diagonal overlay past the
crop cap seeds whole where the proven CPU seed
spells it, its last row standing in the grace past
the surface's end. The crops keep the shapes they
spell, and where they cannot - an unaligned
address, a segment splitting a word, more
rectangles than the cap - the same overlay paints
as byte segments through the scratch the plane
patch already crosses: the picture's tight rows
copy out over the transparent-zero base where the
grace answers the rest, each earlier surface paints
its meeting segments in record order under a
compute patch reading its plain view byte for byte,
and the rows copy back before the pass loads the
seeded picture, multisampled and raw grids
contracting it per sample as the crop seed stands.
A narrower-stride surface prices its pitch at its
stored width in the crop judgement too, so it seeds
and samples like any tight writer. Pixel-exact on
lavapipe against the proven chain for unaligned
compositions at every byte offset, the two-tone
carry across texels, the destination reader, the
grace padding, a smaller writer under the
composition, multisampled and raw unaligned
targets, the narrower-stride writer blended and
replacing, and the diagonal overlay past the crop
cap, and refusal-exact for an unaligned writer, an
unaligned composition past the grace and a
narrower-stride composition running past the
surface under it, where this chain refused every
one named before this slice. The divergences that
remain named: a pass whose draws all skip at an
inexact address, a narrow descriptor row or crop
segment splitting a word, a sampled overlay past
the crop cap, a cube claim standing past its first
face's priced span, and a raw grid blending over
transparent texels landing at half alpha where the
proven chain lands opaque. Full vitars-gpu suite
869 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and
Boost setup. Organisation: no new file, the byte
seed standing in the seed judgement and recording
beside the crops it completes and its patch beside
the plane patch it shares the scratch with; no
file deleted. Speed gain zero on a phone until it
runs there, download no. Swap gate: 0 pass, 8
partial, 2 blocked.

The sampled overlay now stands whole in guest bytes
where texel crops cannot spell it, the same byte
segments the seed paints through the same scratch.
Probing the proven chain first pinned the semantics:
a diagonal descriptor past the crop cap samples
whole, routed and under a narrow conversion alike,
its last row standing in the grace past the
surface's end, and four rows taller refuses whole
under Texture; a narrow descriptor row, a pitch or
a descriptor splitting a word, and a conversion two
bytes into a word all sample byte-shifted exactly
as guest memory lies; gamma, a linear filter, the
guest's own mip levels below the reconstruction
and a generated chain below a packed decode stand
over it as over the crops; and a plane tail
crossing under a word-splitting pitch refuses
whole under Texture, where no crop spells the
colour part its mixed plan crosses from. The crops
keep the shapes they spell, and where they cannot
the overlay paints as byte segments over the
transparent-zero base in record order before any
decode, a narrow row standing closer than its word
row meeting the tight rows it overlaps whole.
Pixel-exact on lavapipe against the proven chain
for the diagonal past the crop cap routed, narrow,
gamma and linear, under guest and generated mip
chains, the narrow U16 and U8 rows, the splitting
pitch and descriptor, the conversion splitting a
word, two surfaces and an exact surface under a
neighbour in record order, and refusal-exact for
the plane tail over a splitting pitch and the
diagonal past the grace, where this chain refused
every one named before this slice. The divergences
that remain named: a pass whose draws all skip at
an inexact address, a cube claim standing past its
first face's priced span, and a raw grid blending
over transparent texels landing at half alpha
where the proven chain lands opaque. Full
vitars-gpu suite 870 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic
pin and Boost setup. Organisation: no new file,
the byte overlay standing in the texture judgement
and plan beside the crops it completes and its
patch sharing the seed's scratch whole; no file
deleted. Speed gain zero on a phone until it runs
there, download no. Swap gate: 0 pass, 8 partial,
2 blocked.

The last three named divergences now stand closed
whole. Probing the proven chain first pinned the
semantics: a pass whose draws all skip - zero
indices, a partial primitive, a clip-all draw -
records its start where a later pass composes over
or samples its surface, the seed over the writer
under it, the exact load, or the clear its address
spells, and skips exact where nothing reads it at
whatever address it stands, a depth load standing
with the clear and a depth store or a later depth
sample refusing ChainShape whole; a pass drawing
into no named surface skips exact where it stores
nothing a later pass reads; and a new surface at
the presented address clears to the chain clear
wherever it stands in the chain, an intermediate
surface transparent black, which was the whole of
the raw-grid half alpha - a blend over the
presented surface lands opaque single-sample and
raw-grid alike, the clear-every-frame knob gating
intermediate surfaces alone. A cube claim prices
the descriptor's whole guest span, one face's
pitched span at every face it carries: a writer, a
depth plane or the reader's own target over a
later face or the pitch padding alone refuses
Texture whole, a writer past the span and one flat
face replicated over the cube draw exact, and a
writer an earlier chain committed claims only
where the descriptor names its bytes unwritten.
Pixel-exact and refusal-exact on lavapipe against
the proven chain for the skipping pass offset,
exact, sampled exact and through a window,
partial, clipped, depth-loading, multisampled and
unread, the unnamed and targetless drawn pass
between drawn passes, the presented-address clear
single-sample and raw, and the cube claim over
second and last faces, a plane, padding alone,
its own target in a later face, a plain sampler
naming six faces, and across chains written and
unwritten, where this chain refused or drew past
every one named before this slice. What remains
named: a depth-only pass and a non-plain target
format or gamma refuse named where the proven
chain draws them, and a cube claim over a
compressed or mip-chained descriptor, a
superseded surface, or a retained surface in a
single scene stands uncompared. Full vitars-gpu
suite 870 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and
Boost setup. Organisation: no new file, the pass
disposition standing in the guest chain judgement
beside the trailing judgement it completes and
the cube claim in the texture judgement beside
the tight-row claim; no file deleted. Speed gain
zero on a phone until it runs there, download no.
Swap gate: 0 pass, 8 partial, 2 blocked.

Depth-only passes and non-plain targets now draw
where the proven chain draws them. A depth-only pass
records no colour attachment: empty where a later
pass samples its plane exact, all-skip or drawn
where its store acts or a later sample stands, and
skipping exact where neither does; its depth
writeback rides the presented colour entry in scene
order, a trailing store draws, a trailing pass
storing nothing and a chain with no presented colour
pass refuse ChainShape whole, the blend equation is
judged before the pass discards it, a pure
destination reader draws fragment-elided and one
whose fragment can discard refuses DestinationBlend.
Every colour kind rasterises into its own attachment
format - plain, gamma, packed and alpha-single byte
kinds, float, and raw64 single-sample whatever mode
it names - with the gamma clear decoded so the
stored bytes spell the clear, the raw64 clear zero,
the alpha lane whole where a float format stores
none, destination reads in place or by copy by kind,
exact compose loading its own retained picture, a
same-extent reformat clearing or loading its own
identity and never seeding from the earlier kind's
bytes, and an exact gamma sample binding through the
descriptor's own view. Gamma, packed, alpha-single
and float finals present in place; a raw64 final
keeps its bytes. Byte kinds read back four bytes a
texel, float and raw64 eight. Pixel-exact and
refusal-exact on lavapipe against the proven chain
for every kind solid, blended and empty, presentable
and small finals, exact compose and reformat,
gamma exact samples, destination readers, the
multisample count each kind's framebuffer spells,
and the depth-only dispositions above. What remains
named: a seed, overlay or exact sample over a
packed, float or raw64 retained surface, a self
window or memory-window fill over a non-plain
target, and mixed plane injection over a non-plain
colour reconstruction refuse named where the proven
chain draws some of them, and a cube claim over a
compressed or mip-chained descriptor, a superseded
surface, or a retained surface in a single scene
stands uncompared. Full vitars-gpu suite 872 passed,
87 ignored; Clippy vitars-gpu --all-targets clean
with -D warnings, workspace Clippy blocked locally
by the Dynarmic pin and Boost setup. Organisation:
no new file, the kind standing on the scene plan
beside the depth-only fact and the writeback riding
the presented entry at the chain finish; no file
deleted. Speed gain zero on a phone until it runs
there, download no. Swap gate: 0 pass, 8 partial,
2 blocked.

Non-plain retained interactions now draw where the
proven chain draws them. One guest-byte
reconstruction serves them whole: a retained
surface's attachment texels encode back to its
guest bytes at its own texel width - packed, float,
raw, alpha and single-lane kinds alike - paint over
the descriptor's or target's tight rows in record
order through the byte overlay, and decode through
the descriptor's spelling or the target format's
own exact spelling into the picture. The overlay
seed composes into and out of every kind that way,
the exact surface under its neighbours included,
an inexact target mapping or a seed the overlay
does not cover refusing ChainShape whole; exact and
overlay samples over a non-plain surface decode in
its own spelling or a foreign one, a window past
the coverage refusing Texture; a self window of a
non-plain target converts live in the split, loaded
in the prerender half, or from the clear encoded as
the target's own texel, another texel width over
the target and a raw target refusing Texture; a
memory window fills from a raw surface's words
whole and into a non-plain target, every other
non-plain source refusing MemoryWindow; and mixed
plane injection patches over the non-plain colour
reconstruction in word rows whole. Pixel-exact and
refusal-exact on lavapipe against the proven chain
for every seed pairing spelled, exact, foreign and
offset samples, self windows, window fills and
mixed crossings above. What remains named: a cube
claim over a compressed or mip-chained descriptor,
a superseded surface, or a retained surface in a
single scene stands uncompared, beside extraction
undecided, the refusal detail word, a repeated
clip assignment, precedence and multi-draw order,
and CPU materialisation. Full vitars-gpu suite 873
passed, 87 ignored; Clippy vitars-gpu --all-targets
clean with -D warnings, workspace Clippy blocked
locally by the Dynarmic pin and Boost setup.
Organisation: no new file, the reconstruction
standing in the byte overlay and conversion beside
the plain spellings they generalise; no file
deleted. Speed gain zero on a phone until it runs
there, download no. Swap gate: 0 pass, 8 partial,
2 blocked.

Extraction now decides the verdict families it used
to leave open. Each effective draw links inside
extraction under the options the proven planner
spells for its scene - guest attributes, zero-bias
units, the patched program, the destination spelling
the stated device serves - memoised, and the verdict
is the earliest refusing site in the proven order:
scene gates in sequence, then each draw in guest
order through its gates, link, blend, destination,
windows, attributes, sampler units and counts, clip
fixup, geometry, bound textures and viewport. Link,
clip fixup, declared sampler units, linked attribute
locations and formats, the destination read and its
replacement blend decide from the descriptor whole;
device limits and features decide where the caller
states the device (the recorder states its own) and
stand at the Vulkan floors, undecided past them,
where it does not; a depth hand-off decides where
the caller states its resolution against the retained
store. Detail words spell the proven detail formats
where its site carries the shape - link, blend,
binding, counts, address modes, store windows,
diagnostic - and the condition where the proven site
logs file and line. A repeated clip assignment wraps
its first and leaves the second as written on both
paths, words exact; a declared sampler unit nothing
binds fetches the 1x1 zero texel, six zero faces for
a cube unit, and a unit past the clip block's bias
lanes samples at no bias, pixel-exact on lavapipe.
The verdict matrix measures 117 shapes: 115 agree, 2
undecided (the eligible shapes, resource cache and
format features unstated), 0 precedence and 0
eligibility differences, refusal counts identical
family by family, and eight multi-draw pairs name
the first refusing draw in guest order. What remains
named: extraction's cache and format-feature bounds,
a bound texture's retained claim, destination format
features, memory-window overlap and packing, chain
composition, an unstated depth hand-off or device
past the floors, the detail word against the proven
log, a cube claim over a compressed or mip-chained
descriptor, a superseded surface, or a retained
surface in a single scene, CPU materialisation, and
the remaining readback types. Full vitars-gpu suite
878 passed, 87 ignored; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: no new file, extraction standing
in facts beside the eligibility judgement it feeds,
the dead precedence rank and repeated-assignment
refusal deleted whole; no file deleted. Speed gain
zero on a phone until it runs there, download no.
Swap gate: 0 pass, 8 partial, 2 blocked.

Cube claim variants now price and refuse whole. A
descriptor's guest span prices as the proven claim
prices it, in the texture judgement beside the shape
it generalises: compressed blocks rather than decoded
rows, a declared mip chain's tail level by level and
face by face, Morton padding only where the layout
can stand swizzled, a pitch under the padded stride
pricing linear rows, and the own target at the same
span, so a writer past a compressed cube draws exact
where pricing decoded rows refused by false overlap
and a writer over a mip tail refuses where pricing
level 0 alone let it stand. A colour surface a depth
store superseded in its chain still claims a
descriptor no standing surface answers, outside the
plane's own range, cube and plain alike, its own
pass's colour included where the pass is not the
chain's final pass and the final composite standing
over its own store. A retained surface in a single
scene claims an unwritten descriptor whole, cube and
plain alike, where no substitution serves it; a
written descriptor is a recycled allocation's own
bytes and draws exact, and a surface a single scene
wrote claims nothing after it, as the proven store
holds chain surfaces alone. A bound texture's
retained claim decides in extraction where the caller
states its retained colour ranges, priced at the
guest span whole with the proven detail word, and
stands undecided where the store is unstated.
Pixel-exact and refusal-exact on lavapipe against the
proven chain and scene entry for every shape spelled.
What remains named: extraction's resource memory and
format-feature bounds, destination format features,
memory-window overlap and packing, chain composition,
an unstated depth hand-off or device past the floors,
the detail word against the proven log, CPU
materialisation, and the remaining readback types.
Full vitars-gpu suite 881 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new file, the span
standing in the texture judgement, the superseded
ranges in the retained store beside the chain planes,
and the stated claim in extraction beside the depth
hand-off it mirrors; no file deleted. Speed gain zero
on a phone until it runs there, download no. Swap
gate: 0 pass, 8 partial, 2 blocked.

CPU materialisation and the remaining readback types
now spell whole where a surface must be read. A wider
descriptor texel reconstructs from a narrower retained
surface's guest bytes whole: the eight-byte spellings
over plain, packed, float and alpha writers and a raw64
seed over plain draw pixel-exact against the proven
chain, where the proven chain materialises the surface
for the CPU, and the seam a descriptor declares must
spell its base format over a retained surface, the
wrong seam refusing under Texture. The probe found the
proven guest decode's third U16 lane unmasked, its
value overflowing whole where the second word stood;
the lane masks now, as the CPU decode always spelled
it. A raw multisample final resolves exact by kind and
stride: a byte-kind final presents in place at any
guest stride, gamma resolving through its sRGB
spelling whole, packed, alpha and single-lane kinds
beside plain, and a float raw final or a single raw
scene hands back the resolved picture bytes at the
guest extent, never the stored grid, the wide-stride
grid sampling and composing exact beside them. The
Android loop no longer software-renders a raw final
whole. Pixel-exact and refusal-exact on lavapipe
against the proven chain and scene entry for every
shape spelled. What remains named: extraction's
resource memory and format-feature bounds, destination
format features, memory-window overlap and packing,
chain composition, an unstated depth hand-off or device
past the floors, the detail word against the proven
log, the internal-resolution final's scaled readback
and box resolve with its retained materialisation, and
the surface-stats diagnostic's forced readback. Full
vitars-gpu suite 883 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new file, the wider
reconstruction standing in the overlay judgement it
generalises, the resolved readback beside the expansion
it follows, and the Android raw-final guard deleted
whole; no file deleted. Speed gain zero on a phone
until it runs there, download no. Swap gate: 0 pass,
8 partial, 2 blocked.

Forced readback now spells whole in both its spellings.
Internal resolution asks only of the final drawn pass:
where the shape proves whole - single sample, byte
colour, no destination or self-window read, no
window-position or explicit-derivative read, no depth
hand-off, a composition seed the format blits both
ways - it rasterises at twice the guest extent into a
transient attachment, the exact seed upscaled in
nearest blocks, and box-resolves into the retained
guest picture, whose bytes cross whole and present
from bytes with no final image and no hold; gamma
resolves through its sRGB spelling, a wider stride,
region clip, depth test, textured final and the
retained seed of a second scaled chain draw exact,
and every other shape - destination reader, downscale,
raw, float, packed, depth load or store, self window,
window position, an overlay seed spelled in crops or
guest bytes, a single scene - stays native rather than
refusing. The retained materialisation stands in the
GPU picture at the guest extent where the proven chain
keeps CPU bytes alone; the texels handed back, sampled
exact by the next chain and composed over, are the
same. With VITARS_SURFACE_STATS=1 every thirtieth
submitted chain forces every drawn colour pass to read
back, stands the scale down that chain, logs bounded
per-target statistics and the non-final scenes' draw
state at the finish, and clears the forced bytes whole
before handback, so the sampled chain's targets, final
image, hold and originally named small bytes read
exact against the proven chain, depth-only and raw
intermediates included. Pixel-exact against the proven
chain and scene entry for every shape spelled. What
remains named: extraction's resource memory and
format-feature bounds, destination format features,
memory-window overlap and packing, chain composition,
an unstated depth hand-off or device past the floors,
the detail word against the proven log, and the
surface diagnostic's log spelling past its statistics
- the proven substitution verdict and dummy-bind
lines, and a raw intermediate's stored-grid statistics
where the resolved picture is sampled here. Full
vitars-gpu suite 885 passed, 87 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new file, the scale
standing in the scene plan beside the stored extent it
doubles, the diagnostic in the chain finish beside the
harvest it clears, and the seed upscale in the
contract shader it generalises; no file deleted.
Speed gain zero on a phone until it runs there,
download no. Swap gate: 0 pass, 8 partial, 2 blocked.

Extraction now decides where its entry states the
device whole. Probing the proven planner first pinned
the sites: the depth format choice and its stencil
plane, the framebuffer gate's colour counts, the raw
expand and seed gates, the colour attachment's
required features, the destination in-place gate
against the copy spelling's sampled-and-transfer
ask, the texture shape's dimension limits and format
gate, the storage window's descriptor limits, and
the arena, staging and cache hard caps behind the
resource limit. The extraction entry now declares
those answers as plain values matching the proven
planner's queries - limits, colour, depth and upload
format features, sample counts and image answers -
beside the caller's start, retained arms, knobs and
cache occupancy, and the recorder reads its own
device the same way at opening. Where the entry
states them whole, as the matrix entry states the
proven device, a fresh renderer's empty caches and
retained stores, and the single-scene clear start,
the eligible shapes decide beside the refusing
ones: the verdict matrix measures 117 shapes, 117
agree, 0 undecided, 0 precedence and 0 eligibility
differences, refusal counts identical family by
family, where the two eligible shapes stood
undecided before this slice. Detail words spell the
proven formats at the new sites - the destination
copy, the texture format, the multisampled depth
transfer with its chosen format, the storage window
- and the condition where the proven site logs file
and line. What remains named: memory-window overlap
and packing, chain composition, a depth hand-off's
retained store and texture staging pricing where
the caller does not state its entry whole, and the
detail word against the proven log with its
diagnostic lines. Full vitars-gpu suite 888 passed,
87 ignored; Clippy vitars-gpu --all-targets clean
with -D warnings, workspace Clippy blocked locally
by the Dynarmic pin and Boost setup. Organisation:
no new file, the device answers standing in facts
beside the limits they complete and read at the
recorder's opening beside its other device answers;
no file deleted. Speed gain zero on a phone until
it runs there, download no. Swap gate: 0 pass, 8
partial, 2 blocked.

Extraction now decides the entry the caller states
whole past the device: the retained store, the chain
composition and the staging pricing. Probing the
proven planner first pinned the sites: a window over
its own colour or depth surface, over an earlier
depth plane, over an earlier colour surface filling
where the identity layout and a texel-grid copy spell
it whole and refusing where they do not, a superseded
raw64 surface drawing the captured bytes, and the
packed block against its binding range at the fixed
or reach length; the chain disposition, the overlay
seed and the trailing pass; the depth hand-off
resolved against the retained store pending before
committed; and the arena and staging budgets priced
at upper bounds whole - window blocks at their
declared or reach lengths, bound textures' decoded
chains beside the target. The extraction entry now
declares earlier and chain colour surfaces, earlier
depth ranges, the retained depth store and the pass
disposition as plain values, and the guest states its
own store, cache occupancy, knobs and disposition at
planning while the shadow judge extracts a chain
whole against the surfaces its earlier passes wrote,
the pre-chain store unstated and named. The
disposition, colour-read and trailing judgements
moved into facts whole, one spelling for the chain
submit and extraction alike. The verdict matrix
measures 120 shapes, 120 agree, 0 undecided, 0
precedence and 0 eligibility differences, eligible
windows in either stage and a textured draw among
them, and the detail word stands inside the captured
proven log line whole for the own-target window,
store window and primitive shapes. What remains
named: the pre-chain store a shadow chain cannot
state, a bound texture naming its own target past
the self-window scan and the reconstruction judgement
past an exact standing answer, the full plane-writer
detail past a chain window refusal's class and claim
counts, and the detail word past the captured shapes
with its diagnostic lines. Full vitars-gpu suite 895
passed, 87 ignored; Clippy vitars-gpu --all-targets
clean with -D warnings, workspace Clippy blocked
locally by the Dynarmic pin and Boost setup.
Organisation: no new file, the store answers standing
in facts beside the device answers they complete and
read from the recorder's surfaces beside their other
judgements; no file deleted. Speed gain zero on a
phone until it runs there, download no. Swap gate:
0 pass, 8 partial, 2 blocked.

The refounded renderer is now the Android default where
direct Vulkan presentation is on, at Ali's order to wire
it for a phone test and improve gradually from there.
Absence of `VITARS_RENDERER` and the exact `refounded`
value select it; the exact `proven` value and any typo
opt out to the old direct-Vulkan renderer. If the
refounded backend cannot open, the frame loop falls
through to the proven Vulkan attempt and then wgpu on
the same window; a present failure still rebuilds wgpu,
and a refused guest chain keeps the whole-frame software
picture through the refounded swapchain. The shadow
judge remains diagnostic-only under the exact
`refounded` value beside a proven fallback, so the
default run constructs none. This wiring deletes
nothing: the old Vulkan tree and wgpu stay until the
phone proves the new default, refusals are counted
there, and the batch-deletion push route exists.

An own target at no window spelling now refuses whole
over an earlier answer too. Probing the proven chain
first pinned the divergence: a differing pitch either
way, another texel width, a multisampled target, a
rectangle crossing the edge, the grace row past the
target and a split texel each refused under Texture
there beside the writer where an earlier pass wrote
the same bytes, while the refounded guest copied the
earlier red out of the retained overlay and drew. The
exact window alone answers from the earlier surface,
mip-chained included, as the gamma, wide and mip
shapes already proved; the refusal now stands before
the retained answer wherever no window spells the own
target, the vertex stage and a cube naming its own
target over the earlier surface refusing whole named
beside them. Full vitars-gpu suite 895 passed, 87
ignored on lavapipe; Clippy vitars-gpu --all-targets
clean with -D warnings, workspace Clippy blocked
locally by the Dynarmic pin and Boost setup.
Organisation: no new file, the judgement standing in
guest beside the retained answer it precedes; no file
deleted. Speed gain zero on a phone until it runs
there, download no. Swap gate: 0 pass, 8 partial,
2 blocked.

The default wiring now stands verified whole against the
remote tree, and the refusal log names its families. The
parallel default slice had landed on the remote while this
tree still carried the knob-only spelling, so the six
default files stand merged here whole - selection, open
fallback to the proven attempt then wgpu, present fallback
to wgpu, the shadow judge diagnostic-only beside a proven
fallback - and the stale proven-default headers and gate
evidence now spell the default they serve. A refused chain
was counted as one total in the summary a phone log
carries; every refusal site now counts whole under its
eligibility family, with the unsupported and recorder
buckets named beside them, and the summary line spells
`refused_by=[...]` with counts, fail-before pinned by a
refusing chain counted twice under chain shape. Speed old
against new on the heaviest local shape: the six passes -
solid, blended compose, retained sample, multisample
downscale, depth store, final sample - at 960x544 with 64
draws a pass, five rounds release on lavapipe, three runs,
stand at parity whole, refounded 1.20-1.23s a chain
against proven 1.14-1.22s, software raster bounding both,
the refounded record segment 45-54ms of it and host
buffers created 16256 against 640 reused over eleven
chains naming the next host cost to pool; the small
six-pass shape re-measured release stands refounded
1.29-1.92ms against proven 1.03-1.43ms a chain, record
0.51-0.55ms. Host numbers only, no phone frame cost read
from them. Cleanup audit, counted whole: the refounded
renderer stands 70 files and 84,363 lines, 30 test files
and 33,509 of those lines, no shell at ten lines or under;
the old tree stands 351 files and 92,799 lines under
`vulkan/` - 151 of them emptied shells at ten lines or
under, each naming the file its work moved to - beside
33 files and 28,778 lines under `gxm/`. The unused
foundation modules `core`, `draw` and `texture_cache`
stand 307, 756 and 593 lines with no caller outside
themselves; they are deletable in shape but not by the
snapshot push route, which creates and updates files in
one commit and deletes none, so they wait with the old
tree for the batch-deletion route and phone proof, and
nothing is emptied to fake the deletion. Full
vitars-gpu suite 896 passed, 88 ignored on lavapipe;
Clippy vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new file, the counts
standing in guest beside the totals they complete; no
file deleted. Speed gain zero
on a phone until it runs there. Swap gate: 0 pass, 8
partial, 2 blocked.

The host buffer pool now carries a whole many-draw
chain. Probing the counters first pinned the bypass:
the pool already existed by exact shape, but its cap
stood at 64 buffers whole, so the heavy six-pass
chain at 960x544 with 64 draws a pass - 1536 host
buffers live at once, four a draw - reused 64 a chain
and recreated 1472, 16256 created against 640 reused
over eleven chains. The pool now buckets by exact
size and usage under size-class caps: small uniform,
window and geometry buffers to 2048 held and 8MiB,
large staging and readback buffers to 16 held and
32MiB apart so their bytes never starve the small
class, 1024 a shape either way, retired only past
the fence that named them and counted created against
reused in the summary as before. The colour and depth
readback buffers join the same pool where they stood
created and destroyed a pass outside it. Fail-before
pinned by a 64-draw chain run twice: 256 created,
then 192 more created against 64 reused; after, the
second chain creates none and reuses all 256, pixel
for pixel. Speed old against new, lavapipe release,
host only: the heavy shape over eleven chains creates
1536 host buffers against 15360 reused where it
created 16256 against 640, totals at parity whole
against the proven chain with software raster
bounding both and the record segment noisy between
runs; the small six-pass shape stands unchanged in
counts, 24 created against 4800 reused. Full
vitars-gpu suite 897 passed, 88 ignored on lavapipe;
Clippy vitars-gpu --all-targets clean with -D
warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Organisation: no new
file, the buckets standing in the recorder beside the
pool they replace; no file deleted. Speed gain on a
phone unproven until it runs there, download no on
this slice alone. Swap gate: 0 pass, 8 partial,
2 blocked.

The remaining local honesty now stands stated whole.
Probing the proven chain first pinned its spellings:
a chain window over an earlier pass's depth plane
logs the plane writer whole past its class and claim
counts, and the sampled diagnostic logs substitution
verdict and dummy-bind lines beside per-surface
statistics. Extraction now judges a bound texture
whole past the exact standing answer - its own
target at no window spelling refusing named however
whole an earlier answer stands, an exact window
deciding where the self-window knob stands stated
and standing undecided where it does not, and the
reconstruction over a meeting standing surface
covering, gracing or refusing inexact, seam and
mip arms named - guarded exact: an arm no descriptor
plus stated entry proves (a vertex exact window
beside a meeting surface, a depth-exact spelling a
retained plane might answer) stands undecided, never
guessed, and a surface a single scene wrote claims
nothing. The shadow judge declares the pre-chain
store whole: the proven renderer snapshots its
retained colour, committed depth planes with their
writers and retained depth before submission, the
Android loop snapshots before it submits and judges
after, and a window or bound texture meeting only a
pre-chain surface decides instead of standing
undecided; unstated, it stands open as before. A
chain window refusal spells its plane writers whole
- range, delta, depth, stencil, colour, extent and
grid scale - and its claiming colour surfaces with
standing and delta, the word standing inside the
captured proven chain line whole beside the
own-window, store-window and primitive words. The
sampled surface diagnostic spells its substitution
verdict a planned scene in the proven form, its
dummy binds a chain and total beside a dummy_binds
summary counter, and a raw intermediate's stored
grid whole at its stored extent beside its resolved
picture; the forced bytes and grid clear before
handback and the targets stand exact against the
proven chain. Refusals extraction now proves return
under their family with the detail word where the
guest judgement returned them unnamed. Full
vitars-gpu suite 902 passed, 88 ignored on lavapipe,
baseline 897; Clippy vitars-gpu --all-targets clean
with -D warnings, workspace Clippy blocked locally
by the Dynarmic pin and Boost setup, and the
Android shadow wiring uncompiled locally for the
same reason. Organisation: no new file, no file
deleted; the old tree and wgpu deletion stay gated
on phone proof. Speed gain zero: extraction and
diagnostic honesty only, download no on this slice
alone; one batched phone test reads refused_by,
dummy_binds and the host counters beside the
sampled lines. Swap gate: 0 pass, 8 partial,
2 blocked.

The first phone run of the default refused every chain
whole, 59 of 59 unsupported with no scene recorded, and
the log could not name the condition: the refusal line
deduplicated by shape and printed only the generic
words. A real-shaped chain reproduced it locally at
once. The builder hands a real title's draw over with
its fixed-function classification beside the guest
pair - MVP space where the parameter bank reaches
sixteen floats, the albedo texture named, the exposure
carried, a strip primitive - and planning refused any
draw that was not a plain NDC guest-shader triangle
list with the fragment program enabled, a shape only
the synthetic fixtures ever spelled. The classification
spells nothing on the guest path: the guest shaders
transform and shade, bound textures ride the pair, a
disabled fragment program writes no colour under the
state judgement, and strips, fans, lines, points and
edges stand expanded or by pipeline topology, an
unknown primitive already refused by name in
extraction. The same scene cap of 64 draws refused any
gameplay pass of hundreds; the bound now stands at
4096, the descriptor pool already sized from the draw
count. Fail-before pinned by one classified draw
refused as not a guest-shader NDC draw and by 200 such
draws refused past the cap; after, both record
pixel-exact against the proven chain on lavapipe, a
disabled-fragment draw beside them. The refusal line
now spells its shape and the summary counts
unsupported refusals by name, so a phone log names the
exact condition instead of a bucket. No cleanup, no
old-engine or wgpu deletion, Dynarmic untouched.

Cleanup, counted whole before and after: the refounded
renderer stood 70 files and 85,980 lines, 30 test files
and 33,992 of those lines, and stands 70 files and
85,859 lines, the same 30 test files at 33,887 lines.
Probing first found the copies byte-identical: the
guest test helper that brings an oracle draw inside the
eligible shape stood in 13 test files and the helper
that names a shape's retained address in 9, and the
refusal constructor stood in 5 judgement modules beside
the `Refusal` type it builds. Each now stands once -
the test helpers in the guest tests' own module, the
constructor in `vertex` beside its type - and every
other copy is an import, 121 lines gone with no file
added, none deleted and no behaviour moved. The unused
foundation modules `core`, `draw` and `texture_cache`
still stand 307, 756 and 593 lines with no caller
outside themselves; merging or deleting them needs file
deletions the snapshot push route cannot make in one
commit, so they wait for the batch-deletion route with
the old tree and wgpu, gated on phone proof, and
nothing is emptied to fake it. Full vitars-gpu suite
903 passed, 88 ignored on lavapipe, baseline 903;
Clippy vitars-gpu --all-targets clean with -D
warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Speed gain zero:
organisation only, download no on this slice alone.
Swap gate: 0 pass, 8 partial, 2 blocked.

Line, point and edge draws now draw by their topology
whole. Auditing the classified path past its fix found
the next shape a gameplay chain can carry: the builder
expands triangles into a list but hands a line, point
or edge draw over in segment or point order, and the
refounded pipeline spelled every draw a triangle list
while the plan judgement required an index count in
multiples of three - so eight segment indices or four
point indices refused the chain whole as a recorder
shape, and a count that happened to divide by three
drew as triangles, where the proven chain binds the
line or point topology. The draw plan now carries the
judged topology, the plan judgement counts whole
primitives by it, the pipeline key names it so a line
and a triangle under the same words and state never
serve each other, and creation spells it. A line or
point pass also stays native under the internal
resolution setting, its one-pixel width no extent-free
shape at twice the size. Fail-before pinned by a line
list refused whole; after, line, edge and point chains
and a mixed line-triangle-point scene record
pixel-exact against the proven chain on lavapipe.
Full vitars-gpu suite 904 passed, 88 ignored,
baseline 903; Clippy vitars-gpu --all-targets clean
with -D warnings, workspace Clippy blocked locally by
the Dynarmic pin and Boost setup. Organisation: no
new file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof. Speed gain zero
where no such draw stands; where one does, the chain
records on the GPU instead of refusing to software or
painting triangles. Swap gate: 0 pass, 8 partial,
2 blocked.

Plain uploaded textures now stay resident whole. A
plain texture was created, uploaded and destroyed per
draw per chain, its sampler created and destroyed
beside it, where the proven chain keeps the image in
a decode-identity cache and rebinds it. The plan now
carries the proven identity - texture and decode
identity, the guest chain's decode identity, the
guest bytes named, and the level spelling - and the
recorder keys the resident image by that identity
with format, extent, layers, cube view, level count
and staged length, the gamma and float spellings in
the format word whole. A decode identity proves a
hit without reading texels; where none stands, or a
guest chain's levels carry none, the staged texels
pin beside the entry and compare whole, so changed
contents under one identity upload fresh. Retention
is least-recently-used under the proven 256 MiB cap,
one chain's set protected to half again, pending
entries never evicted; a miss stands pending until
its fence proves the upload landed, an aborted or
failed chain drops its pending entries whole, and a
retained colour or depth surface written over the
texture's guest bytes invalidates the resident copy,
evicted and invalidated images waiting in the
graveyard for the finish fence. Samplers cache by
exact state under the proven cap, trimmed at a
chain's open. The summary counts tex_hits,
tex_misses, tex_uploads, tex_cached, tex_bytes,
tex_evicted, tex_invalidated and samplers whole.
Fail-before: no counters stood and every draw
uploaded. After: eight draws naming one texture
upload once and hit seven times, the next chain hits
eight more with no upload, changed texels and a
gamma respelling each miss once, a retained write
over the guest address invalidates all three copies,
pixels exact against the proven chain on lavapipe.
Bench, lavapipe only: one 256x256 texture sampled by
64 draws at 960x544 fell from 91.6 to 61.3 ms a
chain, the proven chain 44.0 then 35.8 across the
same runs; the heavy retained chain stood 1726.8
then 1664.7 ms, inside run variance, carrying no
plain texture. Full vitars-gpu suite 905 passed, 89
ignored, baseline 904 and 88; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: no new file, no file deleted;
the old tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate: 0 pass, 8
partial, 2 blocked.

A resident hit now proves itself in planning, before
any texel materialises. Planning staged every plain
texture whole on every draw - the ring placement, the
zeroed plan copy and the decode the length check
forced - and only at record did the resident cache
answer, where the proven cache lookup judges the
identity first and a hit stages nothing. The plan now
carries the decode handles beside the identity and
the staged length judged from the shape alone, and
planning probes the resident entry by that key whole,
gamma and float spellings in the format word and the
level spelling beside it: a decode identity, or the
held handle naming the same decode where none stands,
proves the hit, the plan stands empty beside its
identity, and no copy, ring placement or decode
stands behind it. The decoded length is judged on
the miss path alone, where the bytes are read whole,
never in front of a hit or a retained serving. Where
identity proves nothing planning stages whole exactly
as before and the pinned compare at record decides,
so changed contents under one identity still upload
fresh and a rebuilt identity-less decode still hits
there. A proven entry stands used in its chain whole
at the probe, the single-scene epoch opening before
planning as a chain's does; an entry evicted past the
ceiling while its pass records still serves its
planned hit from the graveyard until the finish
fence, and an invalidated one refuses the scene
whole rather than sampling contents that no longer
stand. The summary counts tex_staged, the plain
texels planning staged whole. Fail-before: no count
stood and the hit chain's decode panicked if read.
After: plain, guest-chain and generated gamma hits
stage nothing and force no decode, pixels exact on
lavapipe, changed texels and gamma respellings
missing as before. Bench, lavapipe only: the same
256x256 texture sampled by 64 draws at 960x544
stood 57.3 to 60.6 ms a chain across three runs,
the proven chain 35.8 to 42.9 across the same runs,
against 61.3 before; tex_staged stood at the warmup
chain's 16,777,216 bytes and never moved across the
twenty hit chains. The remaining gap is per-draw
planning and recording the proven dedup does not
pay, not staging. Full vitars-gpu suite 906 passed,
89 ignored, baseline 905 and 89; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: no new file, no file deleted;
the old tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate: 0 pass, 8
partial, 2 blocked.

One retained serving a pass. The first phone chain
that drew whole took about eighteen seconds a frame
in the held chain's finish: recording and the guest
frame stood fast, and the fence drained a prerender
half that rebuilt every retained serving per draw -
the window crops, the packed decode, the plane patch
- beside plain textures uploading per draw, the
resident cache above answering those. A retained
serving now stands whole for its pass: the first
draw naming a plan copies and decodes it, every
later draw with the identical plan (unit and sampler
aside, the sampler cached by state) binds that one
image and records no second copy, decode or patch,
its sources unable to change while the pass records.
Live self windows still refill per reader. The
summary counts tex_servings and tex_serving_dedup,
and Android logs it at power-of-two frame counts
beside every thirtieth, so a slow first frame names
its finish wait and serving counts in the same log
instead of stranding them past thirty frames.
Fail-before: eight draws sampling one retained
surface built eight servings. After: one serving,
seven dedup binds, pixels exact against the proven
chain on lavapipe. Full vitars-gpu suite 907 passed,
89 ignored; Clippy vitars-gpu --all-targets clean
with -D warnings, workspace Clippy blocked locally
by the Dynarmic pin and Boost setup. Organisation:
no new file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

One retained serving a chain. The serving above
stood for its pass alone, so a chain sampling the
same retained window, conversion or plane in pass
after pass copied and decoded it again in every
pass's prerender half. The servings a chain builds
now stand beside its recorded passes whole: a later
pass naming the identical plan binds the first
pass's image and records no second copy, decode or
patch, where every source the serving read still
stands as the image it read, in the layout that
read left it in. A pass writing over a source - its
colour target, the depth and stencil planes it
names, or its depth store, priced as guest bytes
against the serving's sources, the plane sources by
key beside range - retires the serving before its
draws build and again after it commits, so no later
pass binds it stale; an evicted or recreated source
rebuilds whole, and live self windows still refill
per reader, never deduping. The views die with the
pass objects that built them after the chain's one
fence, and a failed pass clears every standing
serving with its objects. Fail-before: four draws
sampling one window in each of two passes built two
servings with six dedup binds. After: one serving,
seven dedup binds, and a pass writing over the
source between them rebuilds and samples the
rewrite whole, pixels exact against the proven
chain on lavapipe either way. Bench, lavapipe only:
a 960x544 picture sampled as a half-extent window
by eight draws in each of four passes fell from
74.1 to 59.3-62.7 ms a chain across runs, the proven
chain 58.3-61.5 across the same runs, servings one a
chain against four before. Full vitars-gpu suite 908
passed, 90 ignored, baseline 907 and 89; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new file, no file
deleted; the old tree and wgpu deletion stay gated
on phone proof, Dynarmic untouched. Swap gate: 0
pass, 8 partial, 2 blocked.

The guest pipeline cache now evicts like the proven
one whole. It cleared every pipeline at 256, so a
game naming more variants than that recompiled its
whole working set at the next chain or scene open,
and a single scene crossing the cap cleared while
its draws built, stranding built draws on cleared
or renumbered places. The cache now holds the proven
soft cap of 512: a chain or scene opens by evicting
the least recently used down to three quarters of
it, never whole and never under recorded work, a
chain crossing the cap grows whole for that chain,
and creation past the proven hard cap of 4096
refuses by name as `PipelineCacheFull`. The key
canonicalises the spellings creation cannot tell
apart - a disabled blend equation, depth compare,
depth bias and stencil faces - as the proven key
does, so one pipeline serves every spelling creation
spells alike. Descriptor set and pipeline layouts
cache by binding shape beside the pipelines, shared
as the proven cache shares them: a variant of a held
shape creates the pipeline alone instead of five
layouts beside it, and eviction destroys the
pipeline alone, no layout a held set names. The
sampler cache already stood at the proven cap with
quarter eviction; descriptor sets stay per draw,
their contents per draw whole. The summary counts
pipe_hits, pipe_misses, pipe_evicted and layouts
beside pipelines. Fail-before: 600 depth-bias
variants in one chain, then the hottest 128, stood
at 128 pipelines rebuilt whole. After: eviction to
384, the 128 all hit with 600 misses and 216 evicted
whole, one shared layout shape, the coldest variant
rebuilds once beside the survivors, and a single
300-variant scene records whole, pixels exact
against the proven chain on lavapipe either way.
Bench, lavapipe only: two alternating 300-variant
sets fell from 18.6 to 17.1 s over six chains, the
proven chain 16.7 then 16.3 across the same runs,
504 hits against none before; pipeline creation is
cheap on the host driver, so the count is the proof
and the phone decides the felt gain. Full vitars-gpu
suite 909 passed, 91 ignored, baseline 908 and 90;
Clippy vitars-gpu --all-targets clean with -D
warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Organisation: no new
file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

Descriptor pools and draw sets now stand pooled
whole. Every pass created and destroyed its own
descriptor pool, every draw allocated its four sets
alone and updated them in its own calls, where the
proven pooled resources hold their pool and sets
across scenes and write a scene's sets in one call.
A finished pass now returns its pool reset to the
recorder's held pools at its exact shape - max sets
and every pool size whole, capped at sixteen held,
past which a returned pool destroys - and a later
pass spelling that shape takes it again, the return
standing only where the finish fence, the idle or
the unsubmitted abort already proved nothing
submitted names its sets. The pass stands every
draw's pipeline first, allocates all its draw sets
in one call in draw order, gathers every draw's
descriptor writes whole beside their owned infos
and updates them in one call before recording; the
auxiliary conversion and patch sets keep their own
allocation inside the same pool whole. The summary
counts desc_pools_held, desc_pools_created,
desc_pools_reused, desc_set_allocs and
desc_set_updates. Fail-before: no count stood and a
steady chain created two pools, allocated 33 draw
sets and updated each draw alone. After: the steady
chain creates no pool, reuses both pass pools, and
stands at one allocation and one update a pass,
pixels exact against the proven chain on lavapipe.
Bench, lavapipe only: four passes of 64 textured
draws sampling one plain texture stood 67.4 ms a
chain before and 70.7-72.7 across runs after, the
proven chain 4.7-4.9 across the same runs;
descriptor calls are cheap on the host driver, so
the count is the proof - per chain 256 allocations
and about a thousand updates fell to four and four,
and four pool creations and destructions to none
steady - and the phone decides the felt gain. The
remaining gap is per-draw planning and recording
the proven dedup does not pay, not descriptor
calls. Full vitars-gpu suite 910 passed, 92
ignored, baseline 909 and 91; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and
Boost setup. Organisation: no new file, no file
deleted; the old tree and wgpu deletion stay gated
on phone proof, Dynarmic untouched. Swap gate: 0
pass, 8 partial, 2 blocked.

Extraction now decodes a fragment blob's destination
answers once whole. Profiling four passes of 64
textured draws sampling one plain texture split the
refounded chain (21 chains, lavapipe only) as
planning 221.6 ms - extraction 150.3 of it, draw
planning 68.9, the module words' source hash and
compare 46.2 inside that - pass building 174.6,
descriptor-set allocation 143.0 of that, objects
20.3, recording 4.4, pipelines 2.8, and the finish
fence wait 145.1 beside them. Inside extraction,
the dual-source plan recompiled the fragment whole
twice a draw, 137.6 ms between the unknown-device
judgement and the link options, where planning
memoises the same answers by blob identity and the
proven planner never recompiles per draw. The
answers - destination read and dual gates, functions
of the blob and the emission epoch alone, the gates'
zero test still reading each draw's own data - now
memoise in extraction by allocation identity under
the epoch, held weakly so a pointer answer stands
only while that allocation lives, capped and
clearing whole, an arm flip under the decode leaving
the answers unmemoised; each draw asks once and the
link options read that answer, and the multisampled
destination read answers from the same memo. The
summary counts dual_hits and dual_misses.
Fail-before: no count stood and the steady chain
recompiled its one fragment 512 times a chain.
After: one miss and 5375 hits over the bench's 21
chains, pixels exact against the proven chain on
lavapipe. Bench, lavapipe only: the four passes of
64 textured draws fell from 28.3-29.8 ms a chain to
22.8-23.4 across runs, the proven chain 1.1-1.3
across the same runs; descriptor-set allocation and
the finish wait stand next in the ledger, and the
phone decides the felt gain. Full vitars-gpu suite
911 passed, 93 ignored, baseline 910 and 92; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new
file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

Speed slice from the phone log at 1b209d65
(finish_wait_ms=28636.6 over 6 chains, refused 0,
8 servings rebuilt a chain): every live-path
pipeline barrier narrows from ALL_COMMANDS to the
stages its layouts actually touch (layout_sync;
present barriers keep their real hazards), retained
servings pool across chains whole (owned image
transfers at the fence, prune still retires a
serving whose source a later pass writes, LRU cap
128MiB, counters tex_serving_pool/hits/evicted),
descriptor-set bundles pool across chains, and the
summary now splits the chain cost whole:
record_ms, gpu_ms from bracketing timestamps where
the queue supports them, and barriers counted at
every site. The colour byte patch dispatch
parallelises and surface loss releases the window
whole instead of panicking in the fallback.
Lavapipe: full vitars-gpu suite 913 passed, 93
ignored; Clippy vitars-gpu --all-targets clean
with -D warnings; workspace Clippy blocked locally
by the Dynarmic/Boost setup. Organisation: no new
file, no file deleted; old tree and wgpu deletion
stay gated on phone proof, Dynarmic untouched.
Swap gate: 0 pass, 8 partial, 2 blocked.

The ten-bit nearest table now stands only where
the colour patch encode reads it. Every patch
spelling built the host table whole - 256 bytes
judged against 1024 words each - and carried its
256 words in the module text, though one format
spelling alone reads it, so every other format
paid the judging and the words' hash whole. The
table and its reader now stand only in that
spelling; every other format's words stand as
they stood before the table. Fail-before: the
plain spelling carried TEN_BIT_NEAREST whole.
After: it carries none, the ten-bit spelling
keeps the table identical for every byte, pixels
exact against the proven chain on lavapipe. Full
vitars-gpu suite 913 passed, 93 ignored; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic
pin and Boost setup. Organisation: no new file,
no file deleted; the old tree and wgpu deletion
stay gated on phone proof, Dynarmic untouched.
Swap gate: 0 pass, 8 partial, 2 blocked.

The finish fence wait was probed whole before the next
slice was chosen. On the four passes of 64 textured
draws (21 chains, lavapipe only) the synchronous chain
- its small final crossing by readback bytes, so the
deferral gate refuses whole - stood record 518-549 ms
and finish wait 186-190 beside gpu 182-186: the wait
is the GPU work itself, drained at submission because
the picture crosses by bytes. The same chain with a
presentable final defers whole: held across a simulated
15 ms guest frame the finish wait fell to 24.0 over 21
chains beside gpu 209.9, so the deferred finish already
stands at the latest safe point one flight allows -
the rings, servings, descriptor bundles, graveyard and
writeback harvest all return only behind that fence,
and the next chain's planning cannot pass it without a
second flight whole. What stood heavier in the steady
deferred chain was the module words lookup: every draw
scanned the linked source for the f16 gate, hashed its
3.8 KB whole and compared the text whole on a hit,
140-168 ms of hash alone over the bench's 20 steady
chains beside the 24.0 wait. A draw now names its
linked program allocation and the cache proves the
entry by that allocation's identity, held weakly under
the spelling and the device answers, so a steady draw
pays no gate scan, hash or text compare; a first draw,
another spelling or device, an evicted entry or a dead
identity takes the text path whole and stands the
identity on the entry it proves, and a reused address
finds the weak handle dead and can never claim another
program's words. The summary counts
module_identity_hits beside module_hits. Fail-before:
no identity stood and every one of the bench's 5375
steady hits hashed and compared the source whole.
After: module_identity_hits=5375 of 5375 hits, the
synthetic cache bench pricing a text hit at 8.9-9.2 ms
a 2000 against an identity hit at 1.34-1.36 on this
host, pixels exact against the proven chain on
lavapipe. Bench, lavapipe only, host load high and
timings spread wide: the counts are the proof and the
phone decides the felt gain. Full vitars-gpu suite 914
passed, 93 ignored, baseline 913 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic pin
and Boost setup. Organisation: no new file, no file
deleted; the old tree and wgpu deletion stay gated on
phone proof, Dynarmic untouched. Swap gate: 0 pass, 8
partial, 2 blocked.

A fresh ranked profile after the module-identity and
multisample-seed slices (lavapipe only, host load
1.5-3.7, counts the proof) split the steady deferred
chain - four passes of 64 textured draws, presentable
final held across a simulated 15 ms guest frame, 20
chains - as plan_scene 195-320 ms whole: extraction
90-142 of it (bound textures 37-56, the format gate's
dedup scan over every draw's bindings 38 of that,
link 6-12, the linked remainder beside them), draw
planning 96-161 (samples 25-45, vertex 26-40,
uniforms 8-13, clip feed 6-10, state and binding
5-8, link 5-10, module words 5-7), bodies 34-53,
recording 7-11, descriptor flush 4.5-7.5, pipelines
2.4-4.4, attachments 1.9-3.3, finish wait about
nothing beside gpu 150-187 overlapped whole. The
heavier 960x544 six-pass chain ranked extraction
first again (108-154 over five chains, bound
textures 87-128 of it), samples 58-95 and bodies
13-64 beside it; a varied chain of distinct plain
textures ranked samples and bodies beside the same
extraction. Extraction therefore stood heaviest
coherent: every draw re-judged the link, windows and
bound textures its identical neighbour had just
judged, and every bound texture scanned every draw's
bindings for the format gate's dedup answer.

One distinct draw shape now judges once a scene. The
scene, context and device stand fixed across a
scene's draws, so a draw naming the same programs,
SA bank, windows, attributes and texture lists by
shared-allocation identity, beside every state word
extraction spells and the emission epoch, replays
the first draw's facts and undecided families at its
own site ranks whole - the conditional texture
undecided included - and the dedup counts stand
counted once a scene beside it. Nothing stands
across scenes: the store a later pass plans against
judges fresh whole. The summary counts
extract_draw_hits and extract_draw_misses for the
recorder's own chains. Fail-before: no count stood
and the bench's 5376 draws extracted 5376 times.
After: 84 misses and 5292 hits over the bench's 21
chains, dual_hits falling 5375 to 83 beside them,
pixels exact against the proven chain on lavapipe
and a repeated refusing draw spelling the same
facts, detail words, verdict and undecided ranks as
one. Bench, lavapipe only: the four passes stood
21.2 ms a chain before (record 303.7 over 21) and
16.4-17.8 after (record 221.5-225.8), the proven
chain 4.3-4.6 across the same runs; the heavy
chain's record stood 34.3 ms a chain after, against
48-63 with profile timers before. Full vitars-gpu
suite 917 passed, 93 ignored, baseline 915 and 93
at the multisample seed; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and
Boost setup. Organisation: no new file, no file deleted;
the old tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate: 0 pass, 8
partial, 2 blocked.
The multisample-seed snapshot had landed over the
module-identity commit and clobbered its guest.rs
half - the summary counter and the words_linked
call - while its shader and docs halves stood; this
slice's guest.rs restores that half beside the
extraction counters, so identity hits count again
whole.

Sample planning stood next in the ledger, probed
whole first with section timers on the same two
workloads, lavapipe only, host load 1.5-3.5. On the
four passes of 64 textured draws (21 chains) draw
planning split samples 30-32 ms whole, vertex
26-31, words 17-43, state 15-16, link 10-12,
uniforms 9-10; inside one texture judgement the
claims queries stood 4-6, descriptor, mips and the
knob reads 7, the meeting and grace queries 3, the
upload judgement 8 with its two device queries 3 of
it, and no single item carried the section - the
whole re-judgement of an identical texture did. On
the heavier 960x544 six-pass chain samples stood
141.6 whole against vertex 18.4, the retained
claims scan 133.6 of it, so sample planning stood
heaviest coherent on both shapes: every draw
re-judged the claims, descriptor, mips, knobs and
device answers its identical neighbour had just
judged, where the proven chain answers a bound
texture from its resident and retained caches
without re-asking the store whole.

One bound texture now judges once a scene. A later
draw binding the same texture under the same
descriptor and sampler words whole, the same guest
address and unwritten witness, and the same texel
identity the resident cache proves by - the decode
allocation itself where no decode identity stands -
replays the first plan whole, the ranges, retained
store, knobs and device it judged against standing
fixed across the scene's draws. Only a plan staging
no texels and naming no window of the scene's own
target stands in the memo, so a replay places
nothing in the staging ring, clones no texel bytes
and reads no written rectangle the draws between
grew; an upload miss stages whole a draw until its
resident hit stands, and an own-target texture
judges fresh whole however often it repeats. A
resident plan re-proves its hit on replay, keeping
the cache's recency and epoch exact, and an entry
that no longer proves judges fresh and stands
replaced. The memo caps at 64 distinct textures a
scene and clears at every scene, where the store a
later pass plans against judges fresh whole. The
summary counts tex_plan_hits and tex_plan_misses.
Fail-before: no count stood and the bench's 5376
draws judged 5376 texture plans. After: 5229 hits
and 147 misses over the bench's 21 chains - the
first scene staging its upload a draw, each later
scene judging once - and 1386 hits of 1408 textured
draws on the heavy chain, pixels exact against the
proven chain on lavapipe, a draw differing in one
sampler word judging under its own key, and an
own-target texture replaying never. Bench, lavapipe
only, host load high and timings spread wide: the
steady record stood 210-219 ms over 21 chains
before and 200-203 after in one load window, the
proven chain 4.5-5.6 ms a chain across those runs,
and the heavy record 12.7 ms a chain after against
34.3 at the extraction slice; the counts are the
proof and the phone decides the felt gain. Full
vitars-gpu suite 918 passed, 93 ignored, baseline
917 and 93 at the extraction slice; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic
pin and Boost setup. Organisation: no new file, no
file deleted; the old tree and wgpu deletion stay
gated on phone proof, Dynarmic untouched. Swap
gate: 0 pass, 8 partial, 2 blocked.

A fresh split of the three families the sample slice
left standing, probed whole first with section timers
on the same two workloads, lavapipe only, host load
high and timings spread wide, ranked bodies first on
both shapes. On the four passes of 64 textured draws
(21 chains) bodies stood pipelines 4.4 ms whole,
objects 45.8 and recording 7.3 beside vertex 27.8
(layout 14.1, pack 6.0, index 7.7) and words 15.3
with the identity hits standing whole; inside the
objects the SA and clip buffers stood 26.7 and the
geometry staging 11.0. On the heavier 960x544
six-pass chain bodies stood objects 48.2 beside
words 23.9 and vertex 20.2, the SA buffers 30.1 and
geometry 11.6 of the objects. Every draw took,
mapped and unmapped three uniform buffers and a
geometry buffer of its own, and cloned its geometry
whole to stage it, where the proven chain stages a
pass body in its arena.

One pass body now stands in its host arenas whole.
Every draw's SA banks and clip block place at the
uniform alignment planning states, its geometry
sixteen-aligned beside them, chunked between draws
at 64 MiB so one draw's pieces never split and no
single allocation grows past a device limit where
the per-draw buffers stood; each chunk maps once and
every placement writes under that map, indices
spelled straight into it. The descriptor writes and
the vertex and index binds name the arena and the
placement offset, window blocks keep their own
buffers whole for their retained fills, and the
arenas die with the pass past its fence, released on
every failure path a taken chunk stands on. The
summary counts body_arenas and body_arena_bytes.
Fail-before: no count stood and the bench's 21 chains
took 1025 host buffers created and 20480 reused, four
a draw. After: 84 arenas, four a chain, 5 created
and 80 reused beside them, 66 arenas over the heavy
bench's eleven chains, pixels exact against the
proven chain on lavapipe and a varied pass of 32
distinct strips and colours exact whole, so no
placement aliases its neighbour. Bench, lavapipe
only, host load high: the counts are the proof, the
objects section falling 45.8 to 13.6-13.8 ms whole
over the steady bench's 21 chains with the arena
build itself 7.2 beside it, and 48.2 to 10.5 over
the heavy chain with the build 4.3, the proven chain
spreading 5.0-29.8 ms a chain across those same load
windows; the phone decides the felt gain. Full
vitars-gpu suite 919 passed, 93 ignored, baseline 918
and 93 at the texture-plan slice; Clippy vitars-gpu
--all-targets clean with -D warnings, workspace
Clippy blocked locally by the Dynarmic pin and Boost
setup. Organisation: no new file, no file deleted;
the old tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate: 0 pass, 8
partial, 2 blocked.

A fresh split of the families the arena slice left
standing, probed whole first with section timers on
the same two workloads, lavapipe only, host load high
and timings spread wide, ranked the module words
first on both shapes. On the four passes of 64
textured draws (21 chains) the words stood 13.2-13.4
ms whole with the identity hits standing whole,
beside textures 9.5-9.6, uniforms 8.2-8.6, the link
7.4 and the vertex family 27.0 whole (linked
attributes 4.0, layout judgement 4.5, index judgement
3.6, pack 6.4, index copy 7.1); on the heavier
960x544 six-pass chain the words stood heaviest
again. Every steady draw hashed the identity key and
upgraded a weak handle to prove the allocation it
had just proved, where the synthetic shape prices
that identity hit at 673 ns against the text hit's
4.6 us.

One front entry now stands in front of the identity
index: the last proven linked allocation, held
strong so its address can never be reused by another
program while the entry stands, beside the program
hashes, spelling and device whole. A draw naming
that allocation under the same program, spelling and
device answers by pointer alone; anything else - a
first draw, another allocation, spelling, device or
program - falls through to the identity index and
the text path unchanged and stands the front there,
and a zero cap stands none. The summary counts
module_front_hits beside module_identity_hits.
Fail-before: no count stood and every one of the
bench's 5375 hits hashed the identity key. After:
module_front_hits=5375 of 5375 identity hits over
the steady bench's 21 chains and 4180 of 4222 over
the heavy chain's eleven, pixels exact against the
proven chain on lavapipe. Bench, lavapipe only, host
load high: the counts are the proof, the words
section falling 12.6-14.4 to 9.1-9.7 ms whole over
the steady bench's 21 chains in one load window and
the synthetic identity hit 673 to 125 ns; the phone
decides the felt gain. Full vitars-gpu suite 920
passed, 93 ignored, baseline 919 and 93 at the arena
slice; Clippy vitars-gpu --all-targets clean with
-D warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Organisation: no new
file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

A fresh split of the families the front-entry slice
left standing, probed whole first with section timers
on the same two workloads, lavapipe only, host load
high and timings spread wide, ranked the vertex
family first on both shapes. On the four passes of
64 textured draws (21 chains) the vertex family
stood about 30 ms whole (linked attributes 4.4,
layout judgement 4.6, geometry and index judgement
5.6, pack 7.8, index copy 7.7), beside textures
11.4 with the plan hits standing whole (key and mix
2.4, scan and clone 2.4, resident re-proof 1.2, the
147 miss judgements 2.3), uniforms 10.7 (banks 4.6,
clip block and placements 6.2) and the link 8.3
(call 5.9, preparation 2.4); on the heavier 960x544
six-pass chain the vertex subparts stood beside the
same families again. Every steady draw re-judged
its layout, re-packed its rows and re-copied its
indices whole, though the capture hands consecutive
draws of one mesh the same vertex, index, attribute
and linked-program allocations.

One front entry now stands in front of the vertex
judgement: the last geometry judged and packed
whole, its source allocations held strong so no
address can be reused by another geometry while the
entry stands, beside the stride, primitive, index
count and width whole. A draw naming those
allocations under the same scalars replays the
packed rows and clamped indices, now shared whole
in the draw plan; anything else judges, packs and
clamps fresh whole and stands at the front in its
turn. The geometry ring still places every draw,
replayed or not, so its refusal stands per draw,
and the device answers the layout judged against
are the recorder's own for its whole life. The
summary counts geometry_front_hits and
geometry_front_misses beside tex_plan_hits.
Fail-before: no count stood and every one of the
bench's 5376 draws packed its geometry whole.
After: geometry_front_hits=5375 of 5376 draws over
the steady bench's 21 chains and 4158 of 4224 over
the heavy bench's eleven, a fresh vertex allocation
alternating with the first packing whole each time,
pixels exact against the proven chain on lavapipe.
Bench, lavapipe only, host load high and timings
spread wide: the counts are the proof, the steady
record spreading 204.7-769.5 ms over 21 chains
after against 477.6-555.9 before in neighbouring
load windows, the proven chain 7.7-20.1 ms a chain
across those same windows; the phone decides the
felt gain. Full vitars-gpu suite 921 passed, 93
ignored, baseline 920 and 93 at the front-entry
slice; Clippy vitars-gpu --all-targets clean with
-D warnings, workspace Clippy blocked locally by
the Dynarmic pin and Boost setup. Organisation: no
new file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

One scene stages a resident texture once. The phone
chain that first drew whole improved, then fell back
as its finish wait collapsed and tex_staged exploded
past a gigabyte: planning runs a scene whole before
any draw records, so the resident entry a first
binding uploads at record proved nothing to the
second binding in planning, the texture-plan memo
held only plans staging no texels, and every draw
bound to one texture staged its texels whole again
beside the one upload and the hits recording after
it. The memo now holds a staged resident plan
stripped of its texels and copies beside a pending
mark, where the cache admits its image inside the
cap whole, and every later binding that scene
replays it as the planned hit the first draw's
upload answers at record, in draw order; a plan past
the cap uploads per scene and stands nowhere, an
own-target window never replays as before, and the
memo cap rises to 512 stripped plans so a scene's
whole working set of distinct textures stands in it.
A staged plan hitting the pinned copy at record -
the same identity under a rebuilt identity-less
decode - leaves the entry adopting that decode as
proof, so the stripped replays behind it prove by
identity instead of refusing against the old handle.
Fail-before: 64 draws sampling one 64x64 texture
staged 1,048,576 bytes beside one upload and 63
hits, and the plain-texture bench's warmup chain
staged 16,777,216. After: the same scene stages
16,384 once, eighty distinct textures bound twice
each stage once each, a rebuilt decode stages once
beside no new upload, and the bench stands at
262,144 staged bytes over its 21 chains, pixels
exact against the proven chain on lavapipe; the
heavy bench stages nothing, its servings standing
whole. Bench timings under high host load spread
too wide to price; the staged counts are the proof
and the phone decides the felt gain. Full
vitars-gpu suite 922 passed, 93 ignored, baseline
921 and 93 at the geometry-front slice; Clippy
vitars-gpu --all-targets clean with -D warnings,
workspace Clippy blocked locally by the Dynarmic
pin and Boost setup. Organisation: no new file, no
file deleted; the old tree and wgpu deletion stay
gated on phone proof, Dynarmic untouched. Swap
gate: 0 pass, 8 partial, 2 blocked.

A fresh split of the families the staging slice left
standing, probed whole first with section timers on
the same two workloads, lavapipe only, host load
high and timings spread wide, ranked the uniforms
and textures together first on the steady shape and
the uniforms first on the heavy. On the four passes
of 64 textured draws (21 chains) the uniforms stood
10.2-13.7 ms whole (banks 2.7-3.3, clip block and
placements 6.0-10.1), beside textures 10.5-12.7
(lookup 5.5, the miss and hit branch 2.1-4.2 with
its 84 scene misses) and the link 7.2-7.5
(preparation 3.4, call 3.8-4.0); on the heavier
960x544 six-pass chain the uniforms added about
10 ms over its eleven chains beside the link's 5.4
and the textures' 2.5. Every steady draw allocated
and copied both SA banks whole and spelled its
clip lanes whole, though the capture hands
consecutive draws of one body the same SA and
bound-texture allocations.

One front entry now stands in front of the uniform
judgement: the last uniform body padded and spelled
whole, its SA and bound-texture source allocations
held strong so no address can be reused by another
body while the entry stands, beside the declared
lane counts and the clip words whole. A draw naming
those allocations under the same counts and words
replays the padded banks, now shared whole in the
draw plan, and the spelled clip block; anything
else pads and spells fresh whole and stands at the
front in its turn. The uniform ring still places
every draw, replayed or not, in the same order, so
its refusal stands per draw, and the window blocks
beside the banks judge and place their own whole
either way. The summary counts uniform_front_hits
and uniform_front_misses beside geometry_front_hits.
Fail-before: no count stood and every one of the
bench's 5376 draws padded its banks whole. After:
uniform_front_hits=5375 of 5376 draws over the
steady bench's 21 chains and 4158 of 4224 over the
heavy bench's eleven, a fresh SA allocation
alternating with the first padding whole each time,
pixels exact against the proven chain on lavapipe.
Bench, lavapipe only, host load high and timings
spread wide: the counts are the proof, the steady
record spreading 250.5-1014.7 ms over 21 chains
after against 492.4 before in neighbouring load
windows, the proven chain 4.2-16.2 ms a chain
across those same windows; the phone decides the
felt gain. Full vitars-gpu suite 923 passed, 93
ignored, baseline 922 and 93 at the staging slice;
Clippy vitars-gpu --all-targets clean with
-D warnings, workspace Clippy blocked locally by the
Dynarmic pin and Boost setup. Organisation: no new
file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

The uniform slice's split left the link beside the
uniforms and textures: 7.2-7.5 ms whole over the
steady bench's 21 chains (preparation 3.4, the
memoised call 3.8-4.0) and 5.4 over the heavy
bench's eleven. Every steady draw prepared its
link options whole and called the memoised link
again, though the capture hands consecutive draws
of one program the same vertex, fragment and
patched-against programs, guest attributes, bound
textures, fragment SA bank and fragment memory
windows by shared allocation.

One front entry now stands in front of the link
judgement: the last linked program, its source
allocations held strong so no address can be
reused by another program while the entry stands,
beside the device, pass and state words whole and
the emission epoch. A draw naming those
allocations under the same words and epoch replays
the linked program and its dual-source ask; the
options the allocations do not name are functions
of those allocations whole. Anything else prepares
and links fresh whole and stands at the front in
its turn; a link that fails stands nowhere, so its
refusal judges per draw as before, and an emission
arm flipping under the link stands the entry
nowhere. The summary counts link_front_hits and
link_front_misses beside uniform_front_hits.
Fail-before: no count stood and every one of the
bench's draws prepared and called the link whole.
After: 64 identical textured draws in each of four
passes link once whole beside 255 replays, a fresh
fragment allocation alternating with the first
linking whole each time, pixels exact against the
proven chain on lavapipe. Organisation: no new
file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate: 0 pass, 8 partial, 2 blocked.

One retained serving stages once a scene. Recording
already copied and decoded a serving once a chain,
but planning staged its texels whole per draw: a
grace zero base, the guest levels after it and a
self-window clear each built their texels and placed
them in the staging ring for every binding, the same
explosion the plain upload staged before it, filling
the 512 MB ring with copies of one serving until the
cap refused the chain. The exact, crop, overlay and
plane servings stage nothing and stand as they stood.
A binding this scene already staged now plans empty
beside its stage and records as the hit the first
binding's serving answers, proven by the plan shape
whole and the texel source beside it - the shape
alone for a zero base, the guest levels' decode
handle, the clear and its target spelling - so
changed levels under one window never dedup onto the
first binding's pixels, and a deduped binding forces
no level decode. The stage never reuses: a full
binding proving a pooled serving adopts its stage
onto it, so an empty binding answers only from the
serving its own scene staged or proved, and refuses
whole where none stands rather than building from
texels planning never staged. The first binding a
scene still stages whole beside a pooled serving, as
the plain staged memo stands for one scene alone.
The summary counts tex_serving_staged and
tex_serving_staged_dedup beside tex_staged, so the
next phone log splits serving staged bytes by
distinct servings against draws. Fail-before: 64
draws sampling one grace serving with guest levels
staged 6,400 bytes for one serving, and 64 self-clear
readers staged 8,192. After: 100 and 128 staged, 63
deduped bindings either way, one serving, the pooled
reader staging once more and rebuilding none, changed
levels staging and building their own serving whole,
pixels exact against the proven chain on lavapipe
throughout. Reconciled onto the ledger stack; the named lavapipe tests
pass in the reconciled tree and the full vitars-gpu suite
and Clippy are verified at the integrated head. Organisation: no new file, no file deleted;
the old tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate: 0 pass, 8
partial, 2 blocked.

The auxiliary tail no longer stands a barrier between
an auxiliary pass and its reader. Every auxiliary pass
- expansion, resolve, conversion, depth conversion and
the depth plane expansion - wrote its destination in
the colour-attachment layout and left an explicit
barrier to move it to the layout the next reader
names, shader-read for a sample or transfer-source
for a copy, and the depth readback returned its
attachment to the attachment layout only for the
hand-off copy after it to leave that layout again.
Each auxiliary pass now leaves its destination in its
reader's layout whole, its external dependencies
ordering the destination's earlier accesses before
its writes and the reader after them: the grid
shader-read where the resolve averages it and in its
resting transfer-source layout where none stands, a
resolved or scaled picture transfer-source, a
converted image shader-read, a depth plane
transfer-source for its copy. A depth readback
standing before the hand-off copy leaves the
attachment in the layout that copy reads, and a plane
an earlier conversion this pass already read, and an
overlay-seeded picture, read again with no barrier
whole. The raw resolve stays a shader average whole:
a hardware resolve beside the expansion would round
where the device chooses, not where the proven
spelling stores, so it cannot stand pixel-exact.
Fail-before: a steady raw chain with both depth
planes named stood 12 barriers, a split depth
load-and-store chain 12. After: 9 and 11, pixels and
planes exact against the proven chain on lavapipe
either way. Reconciled onto the ledger stack; the named lavapipe tests
pass in the reconciled tree and the full vitars-gpu suite
and Clippy are verified at the integrated head. No new file, none deleted; the old tree and
wgpu deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

Retained colour and depth rest in their readers'
layouts whole. The picture rested transfer-source
behind every chain, so presenting the final image
flipped it shader-read around the quad and back,
a raw grid flipped around its present resolve and
the resolved picture flipped after it, and depth
rested in its attachment or transfer layout behind
its pass, its readback returning there only for a
later reader to leave it again. Colour now rests
shader-read, the layout its sampled, seed and
present readers name - an expansion grid and a
scaled picture no copy follows leave there whole,
a plain picture transitions there at the tail, and
a final diagnostic copy settles back there - while
a picture a readback copy read rests transfer-source
behind that copy, no barrier flipping it solely to
rest and its next reader transitioning from there
in the barrier it already stands. Depth rests depth
read-only whole however its pass left it: a plain
readback returns there, an expansion already left
it there with no return barrier, and a store behind
its hand-off copy, an adopted store with no readback
return and a load source apart from the store settle
there at the tail, riding the colour tail barrier
where one stands. Presenting flips nothing: the
quad samples the resting picture in place, and a raw
grid rests shader-read for its resolve, whose
external dependencies order the resolved picture
before the quad. Every consumer was audited against
the recorded layout - exact and seed sources, seed
crops, window fills, colour and depth loads, depth
hand-off and sampled conversion, serving reuse -
each transitioning from where the surface stands in
the barrier it already stood. Fail-before: a steady
final chain with a retained depth store plus its
present stood 5 barriers, a raw final plus its
present 6, a steady raw chain with both depth planes
named 9. After: 3, 3 and 8, a split depth load-and-
store chain standing 11 either way, pixels and
planes exact against the proven chain on lavapipe
throughout. Reconciled onto the ledger stack; the named lavapipe tests
pass in the reconciled tree and the full vitars-gpu suite
and Clippy are verified at the integrated head. No new file, none deleted; the old tree and
wgpu deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

Planning reads its knobs once a scene whole. The
record ledger split the steady four passes of 64
textured draws (lavapipe only, debug) as planning
the heavier half against building the pass, and
inside planning the sampler judgement beside the
vertex judgement, extraction standing near the
draw loop itself: every bound texture re-read the
two mip arms and the anisotropy cap behind the
knob table's lock, hash and environment lookup,
extraction stated the same mip arms again, and a
bound texture that judged whole still formatted
its refusal word whole, where the proven planner
caches its mip arms once and the reference shape
reads its settings at scene scope, never per
binding. The scene now reads the three values
once, extraction states that reading, and every
draw's textures judge against it carried in the
scene ranges, a changed setting answering from
the next scene as the anisotropy row already
stands; the extraction refusal word spells only
where a fact stands. The fullscreen auxiliary
passes were audited beside it and stand as they
stood: the seed already draws inside the guest
pass, the raw expansion and resolve are the
stored grid's own spelling and removing either
means retaining the multisample image under a
new identity, not a slice this size can prove,
and their passes and pipelines already cache
whole. The summary counts knob_reads.
Fail-before: one scene of 64 draws binding one
texture stood at 194 knob reads. After: 3, the
second scene 6, the bench's 84 scenes 252 where
16,296 stood, pixels exact against the proven
chain on lavapipe throughout. Bench, lavapipe
only, host load high and timings spread wide
across both engines: the count is the proof and
the phone decides the felt gain. Reconciled onto the ledger stack; the named lavapipe tests
pass in the reconciled tree and the full vitars-gpu suite
and Clippy are verified at the integrated head. No new file, none deleted; the old
tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate 0 pass, 8
partial, 2 blocked.

One draw plans one geometry allocation whole. The
vertex ledger priced every draw's geometry four
times over before its bytes reached the host buffer:
the packed rows with the zero vertex, a clamped copy
of the captured indices whole, that copy widened
into a 32-bit index list, and recording cloning the
rows and extending the list back into bytes beside
them, a 16-bit draw's indices crossing at twice
their guest width where the reference shape uploads
indices at the width the guest spelled. The plan
now stands one block whole - packed rows, the zero
row, then the whole primitives' indices clamped in
place at the guest's own width - and recording
writes that block to the host buffer as it stands,
binding UINT16 where the guest spelled 16 bits: a
clamp there names the zero vertex wherever one
stands, as the index judgement already refused the
vertex count a 16-bit spelling cannot name, and the
index offset stands a stride multiple, aligned for
either width whole. The ring placement still prices
the captured index bytes whole, trailing partial
primitive included, so its refusal stands as it
stood. The summary counts geometry_allocs and
geometry_bytes. Fail-before: 64 draws of four packed
rows and six clamped 16-bit indices stood at 192
planning allocations and 12,544 bytes, the record
clone beside them uncounted. After: 64 allocations
and 11,008 bytes, pixels exact against the proven
chain on lavapipe throughout, the clamped index
fetching the zero vertex whole. The extraction
judgement beside it was audited and stands as it
stood: extraction links each draw through the memo
and scans the linked words for its facts, planning
links through the same memo and scans again for
elision, and a window draw links a third time in
the resource bound; sharing the linked program and
its scans between extraction and planning crosses
the refusal sites' ordering, so it is its own slice
with its own proof, not this one. Reconciled onto the ledger stack; the named lavapipe tests
pass in the reconciled tree and the full vitars-gpu suite
and Clippy are verified at the integrated head. No new file, none
deleted; the old tree and wgpu deletion stay gated
on phone proof, Dynarmic untouched. Swap gate 0
pass, 8 partial, 2 blocked.

Extraction and planning share one linked-program
judgement a draw whole. Extraction linked every draw
through the memo and scanned the linked words for its
facts - the f16 enable, the fragment-elision blockers,
the clip assignment - planning linked through the same
memo and scanned again for elision, and a window draw
linked a third time where the resource pricing priced
its windows, each ask paying the memo's locks, option
compares and word scans beside the judgement itself.
One judgement now stands a draw whole - its link
options, the emission epoch, the linked program or its
refusal, and the scans taken once - asked first where
the resource pricing prices a window draw, answered
whole at the draw's own sites beside it, and carried
to planning beside the rasterising draws, where the
plan asks it whole. The refusal sites and their ranks
stand as they stood: the resource bound still asks
before the draw facts, a link refusal still names its
site behind the primitive, store-window, cull and
stencil facts, and the verdict keeps the earliest site
whole. Planning answers from the judgement only where
its own spelling matches arm for arm under the same
emission epoch, patched-against program by identity
beside them; a spelling that differs - a depth-only
pass masking its colour whole and asking no dual
lowering, an alpha target writing no stored channel -
judges its own link beside it rather than planning
another spelling's program, so pixels and refusals
stand exact either way. The lowering knobs push before
extraction links, as the proven path pushes them
before its link, so the first scene judges under the
arms planning asks under. The summary counts
link_judgements and link_shared. Fail-before: one
scene of 64 textured draws stood at 128 judgements and
no shared ask, extraction and planning linking every
draw apart. After: 64 judgements and 64 shared, and 64
window draws beside them 64 judgements and 128 shared
more, the resource pricing, the draw facts and the
plan answering from the one judgement, pixels exact
against the proven chain on lavapipe throughout.
Reconciled onto the ledger stack; the named lavapipe tests
pass in the reconciled tree and the full vitars-gpu suite
and Clippy are verified at the integrated head. No new file, none
deleted; the old tree and wgpu deletion stay gated on
phone proof, Dynarmic untouched. Swap gate 0 pass, 8
partial, 2 blocked.

Extraction and planning share one destination answer a
draw whole. Extraction asked its memo per draw -
whether the fragment reads the destination colour and
whether the dual-source lowering fires on the draw's
own gate data, a window draw asking in the resource
pricing and again at its draw facts, the link asking
beside them at a multisample count - and planning
decoded the same blob behind a memo of its own,
asking it at the reader scan, the clip feed and every
draw plan, each ask paying a lock and hash or a linear
scan, a gate-list clone and the gate test beside the
answer itself. One answer now stands a draw whole -
the reads-destination and dual-source answers under
the emission epoch they decoded under, stood at the
site that first asks so the refusal sites and their
ranks stand as they stood, answered whole at the
draw's own sites and the link beside it, and carried
to planning beside the rasterising draws, where the
reader scan, the scale gate, the clip feed and the
draw plan answer from it whole. Planning answers from
the standing answer only where its epoch still stands;
an arm flip since extraction asks the one shared memo
extraction itself asks, the planning memo deleted
whole, so pixels and refusals stand exact either way.
The shared memo's gates stand behind a shared handle,
so an ask clones the handle, never the gate list. The
summary counts dest_answers and dest_shared.
Fail-before: one scene of 64 textured draws stood at
64 extraction memo asks (63 hits, 1 miss) and 192
planning asks of its own memo, the one blob decoded
twice, once behind each memo. After: 64 answers and
192 shared, and 64 window draws beside them 64 answers
and 256 shared more, the resource pricing, the draw
facts and planning answering from the one answer,
pixels exact against the proven chain on lavapipe
throughout. Full vitars-gpu suite 922 passed, 93
ignored, baseline 921 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings. No new file,
none deleted; the old tree and wgpu deletion stay
gated on phone proof, Dynarmic untouched. Swap gate
0 pass, 8 partial, 2 blocked.

The internal-resolution gate shares one window-position
answer across draws whole. Whether a fragment reads its
window position's x or y or takes an explicit
derivative recompiles the fragment whole, and the gate
asked it per draw, so a scaled pass of many draws over
one fragment blob paid that decode a draw. One memo by
blob identity now answers every draw over the blob,
under the emission epoch the answer decoded under: an
arm flip since the decode asks again beside it, and a
flip under the decode leaves the answer unmemoised for
that draw alone, so pixels and refusals stand exact
either way. The gate asks in its own order still -
after the destination read, before the self-window
scan - so a draw the earlier arm settles never asks, a
true answer still stops the gate at that draw and
keeps the pass native, and a native pass pays nothing
at all. The memo holds the blob weakly and clears
whole at its cap, as the destination memo beside it
does. The summary counts window_answers and
window_shared. Fail-before: one scaled scene of 64
draws over one fragment blob decoded it 64 times, no
counter naming the asks. After: 1 answer and 63
shared, and the same blob in a later scaled pass 64
shared more with no second decode, pixels exact
against the proven chain on lavapipe throughout. Full
vitars-gpu suite 924 passed, 93 ignored, baseline 922
and 93; Clippy vitars-gpu --all-targets clean with
-D warnings. No new file, none deleted; the old tree
and wgpu deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

One draw plans its linked attributes in one allocation
whole. Planning copied them three times over before
recording read them: the linked program's attributes
collected into a linked list, the layout judgement's
packed rows beside it, and a plan list copied from
those rows into the draw plan, each list priced a draw
however many draws shared the one linked program. The
layout judgement now walks the linked attributes as
the caller spells them, no linked list standing beside
its packed rows, and that one allocation stands into
the draw plan whole, its guest binding and fill
already packed into the geometry beside it and
recording reading the location, offset and format
alone, as the reference shape walks the program's
attributes directly. The refusal sites and their order
stand as they stood: a location past the device and an
unknown guest format refuse in linked order, the count
past its limit after them, and a draw declaring no
attribute allocates nothing. The pipeline key spells
its own attribute list at record as it cloned one
before, and the guest-attribute spelling the link
options carry stands beside this slice, owed its own.
The summary counts linked_attribute_allocs and
linked_attribute_bytes. Fail-before: one scene of 64
textured draws stood at 192 linked-attribute
allocations and 11,264 bytes. After: 64 and 6,144,
pixels exact against the proven chain on lavapipe
throughout. Full vitars-gpu suite 925 passed, 93
ignored, baseline 924 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings. No new file,
none deleted; the old tree and wgpu deletion stay
gated on phone proof, Dynarmic untouched. Swap gate
0 pass, 8 partial, 2 blocked.

Extraction and planning spell the guest attributes
once whole. The link options' guest-attribute list is
a pure function of the shared attribute list the vertex
program was created with, yet extraction collected it a
draw, the judgement cloned it beside its link, and
planning collected it again a draw only to compare its
spelling against the judgement's. The list now stands
shared in the link options whole, so cloning the
options clones a handle, and one memo by attribute-list
identity spells it once in the declared order the
renderer has always spelled it, holding the list weakly
and clearing whole at its cap as the destination and
window memos beside it do. Planning answers from the
standing judgement's spelling where it spells the
draw's attributes whole, and asks the one memo beside
it where extraction never judged the draw or judged
another layout, so the refusal sites and their order
stand as they stood and a draw declaring no attribute
allocates nothing. The proven spelling beside it
collects its sorted spec into the shared list in one
allocation where it collected and cloned two. The
summary counts guest_attr_allocs, guest_attr_bytes and
guest_attr_shared. Fail-before: one scene of 64
textured draws stood at 192 guest-attribute allocations
and 3,072 bytes, no shared ask. After: 1 allocation
and 16 bytes, 127 shared, and the same list in a later
scene 128 shared more with no second allocation,
pixels exact against the proven chain on lavapipe
throughout. Full vitars-gpu suite 926 passed, 93
ignored, baseline 925 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings, and vitars-shader
and vitars-core beside it. No new file, none deleted;
the old tree and wgpu deletion stay gated on phone
proof, Dynarmic untouched. Swap gate 0 pass, 8
partial, 2 blocked.

Recording spells the pipeline attribute list once
whole. The pipeline key collected its attribute list
a draw before the cache lookup, so a hit paid the
allocation whole only to compare it against the
standing key and drop it, and creation spelled its
descriptions from the draw beside that list. The
state words creation bakes now stand apart whole as
the probe a draw spells, allocating nothing, and a
standing key answers the draw's attributes in place
against the shared spelling its entry holds,
location, offset and format in order, as the
reference shape holds the vertex layout in its
cached pipeline. Only a miss past the hard cap
spells that shared list, so the pipeline identity -
the state words exact, the words' identity and
contents beside them, the canonicalised spellings
creation cannot tell apart - and the refusal site
stand as they stood, a refused draw and a draw
declaring no attribute allocating nothing. The
creation descriptions spell from the shared list
whole and stand only where a pipeline is created.
The summary counts pipeline_attr_allocs,
pipeline_attr_bytes and pipeline_attr_shared.
Fail-before: one scene of 64 textured draws stood at
65 record attribute allocations and 1,568 bytes, no
shared answer, the key list a draw beside the one
creation list. After: 2 allocations and 56 bytes, 63
shared, and the same pipeline in a later scene 64
shared more with no second spelling, one pipeline
standing whole, pixels exact against the proven
chain on lavapipe throughout. Full vitars-gpu suite
927 passed, 93 ignored, baseline 926 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings. No
new file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

Descriptor writes stand in one standing scratch
whole. A pass gathered its writes in four lists
growing from empty and dying at its end: the buffer
infos, the image infos, the write specs naming them
by place, and the flush list spelled beside those
for the one update call, each list reallocating
through its doublings however many passes spelled
the same shape, as the reference shape holds its
descriptor state across draws instead of gathering
it afresh. The four lists now stand cleared in the
recorder between passes and reserve the pass's
exact write count once, counted from the plan's own
spellings - a buffer write a non-empty SA bank and
the clip block a draw, a window write a window
standing, an image write a destination reader and
the sampler pair a texture - so the gather and the
flush spell in the standing capacity whole and no
list grows past its reserve. Past a 2 MiB capacity
the scratch drops at the pass's end instead of
standing, as the held pools beside it cap whole,
and a pass drawing nothing allocates nothing. The
pipeline creation descriptions beside this slice
stand only where a pipeline is created, never a
draw recorded, so they stay owed their own. The
summary counts desc_write_allocs, desc_write_bytes
and desc_write_reused. Fail-before: one scene of 64
textured draws stood at 22 write-list allocations
and 71,360 allocated capacity bytes, repeated whole
in the next scene. After: 4 allocations and 38,400
bytes reserved exact, and the same shape in a later
scene reuses the scratch whole with no second
allocation, pixels exact against the proven chain
on lavapipe throughout. Full vitars-gpu suite 928
passed, 93 ignored, baseline 927 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings. No
new file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

Per-draw object lists stand in pooled shells whole.
A draw's host-buffer list and texture list grew
from empty and died with the draw, the texture
list standing four deep for one texture, and the
pass's object list doubled through its growth
beside them; the pass also spelled its layout
sequence into a fresh list a pass only to compare
it against the held draw-set bundles and drop it
whole on the hit. The buffer and texture lists now
take pooled shells reserving their exact counts
once - the SA, clip, window and geometry buffers
standing, the sampler pairs bound - return empty
where the pass's finish proved nothing submitted
names their contents, and answer a later draw of
the same shape with no allocation, as the
reference shape holds its per-draw state across
draws instead of gathering it afresh; the pass's
object list stands in a pooled shell beside them,
and the layout sequence compares in place against
each pipeline's standing layouts, spelling its
list once only where a fresh bundle stands under
it. Shells cap whole: 4096 buffer and texture
shells at capacity eight, eight object shells at
capacity 2048, past which a returned shell drops.
The pipelines list and draw pool sizes a pass
stand beside this slice and stay owed their own,
as do a texture's inner crop, view and patch
lists where those spell. The summary counts
object_allocs, object_bytes and object_reused.
Fail-before: one scene of 64 textured draws stood
at 134 object-list allocations and 157,184
allocated capacity bytes, repeated whole in the
next scene. After: 130 allocations and 51,200
bytes reserved exact, and the same shape in a
later scene reuses the shells and the held bundle
whole with no second allocation, pixels exact
against the proven chain on lavapipe throughout.
Full vitars-gpu suite 929 passed, 93 ignored,
baseline 928 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings. No new
file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

Per-pass lists stand without a fresh heap list a
pass whole. A pass spelled three lists on the heap
and dropped them at its end: the pipeline places
reserved exact a pass, the draw pool sizes gathered
in a list of four or five beside them, and the
auxiliary pool shape collected into a list only to
compare it against the held pools and drop it whole
on the hit. The pipeline list now takes a pooled
shell reserving its exact count once and returning
empty where the objects copied their places, the
shell naming places alone under the object list's
caps, the draw pool sizes spell in a standing array
on the stack, the destination reader's size last
where it stands, as the reference shape spells its
pool sizes in a standing array, and the auxiliary
shape compares in place against each held pool's
standing sizes, spelling its stored list once only
where a fresh pool stands under it. A pass whose
seed already failed reserves nothing, and a pass
drawing nothing allocates nothing. A texture's
inner crop, view and patch group lists stand beside
this slice and stay owed their own, as do the patch
entry bytes gathered beside them. The summary counts
pass_list_allocs, pass_list_bytes and
pass_list_reused. Fail-before: one scene of 64
textured draws stood at 3 pass-list allocations and
560 allocated capacity bytes, repeated whole in the
next scene. After: 2 allocations and 528 bytes
reserved exact, and the same shape in a later scene
reuses the shell and compares the held pool in
place with no second allocation, pixels exact
against the proven chain on lavapipe throughout.
Full vitars-gpu suite 930 passed, 93 ignored,
baseline 929 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings. No new file,
none deleted; the old tree and wgpu deletion stay
gated on phone proof, Dynarmic untouched. Swap gate
0 pass, 8 partial, 2 blocked.

Patch entry bytes stand in one standing scratch
whole. A texture's inner lists were audited whole:
its crops reserve exact a serving, its aspect
views and their source pairs grow from empty at
one or two deep, and its patch and byte groups
reserve exact a group, each list small beside the
entry bytes the groups spell - a plane group's
bytes grew from empty through their doublings at
one sixteen-byte entry a guest byte, and a byte
group gathered its bounded entries in a growing
list beside the exact bytes it copied them into,
so a whole surface's group allocated and copied
megabytes through its growth however many groups
spelled the same shape. Both spellings now stand
in one cleared scratch in the recorder, reserved
exact at the counted entries once - a segment
byte a plane entry, a bounded chunk a byte entry
spelled straight into the bytes with no entry
list beside them - crossed into the group's host
buffer and returned before any other group
stands, as the reference shape spells its upload
through standing staging instead of gathering it
afresh. Past a 2 MiB capacity the scratch drops
at the group's end instead of standing, as the
descriptor write scratch beside it caps whole,
and a group spelling no entry allocates nothing.
The crops, views and group lists beside this
slice stand small and stay owed their own. The
summary counts patch_entry_allocs,
patch_entry_bytes and patch_entry_reused.
Fail-before: one diagonal byte group of 118
entries and one plane group of 32 stood at 14
entry allocations and 6,936 allocated capacity
bytes, repeated whole in the next pair. After: 1
allocation and 1,888 bytes reserved exact, the
plane group reusing the scratch whole, and the
same shapes at fresh addresses reusing it twice
more with no second allocation, pixels exact
against the proven chain on lavapipe throughout.
Full vitars-gpu suite 931 passed, 93 ignored,
baseline 930 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings. No new
file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2
blocked.

Texture inner lists stand in pooled shells whole.
A texture's crops and its patch and byte group
lists reserved exact and died with the texture a
scene, and its aspect views and their source pairs
grew from empty at one or two deep beside them,
each list allocating whole however many scenes
spelled the same shape, as the reference shape
holds its aspect views in named fields in its
cached surface instead of gathering them afresh.
The crops, views and group lists now take pooled
shells reserving their exact counts once - the
crops standing, the needed aspects, the injections
and byte groups beside them - return empty where
the finish proved nothing submitted names their
contents, on the failure paths beside them whole,
and answer a later texture of the same shape with
no allocation; the source pairs spell in a
standing array on the stack, and a texture
spelling no crop takes no shell. Shells cap
whole: 512 a list, at capacity 64 crops, two
views and eight groups, past which a returned
shell drops. The plan's own crop, injection and
segment lists beside this slice stay owed their
own. The summary counts inner_list_allocs,
inner_list_bytes and inner_list_reused.
Fail-before: one round of a depth conversion, a
window over two surfaces, a diagonal byte group
and a mixed descriptor stood at 8 inner list
allocations and 576 allocated capacity bytes,
repeated whole in the next round. After: 4
allocations and 344 bytes reserved exact, the
mixed crop and views reusing the window and depth
shells whole, and the same shapes at fresh
addresses reusing all six lists with no second
allocation, pixels exact against the proven chain
on lavapipe throughout. Full vitars-gpu suite 932
passed, 93 ignored, baseline 931 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings.
No new file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2
blocked.

Planning-side plan lists stand in pooled shells
whole. A plan's crops, overlay and seed byte
groups, plane injections and the segment lists
inside those groups grew from empty or reserved
exact and died with the plan a scene, the seed's
exact surface collecting a second list beside the
first and a diagonal overlay's refused crop
attempt growing past the crop cap and dropping
whole beside them, each list allocating however
many scenes spelled the same shape, as the
reference shape holds its surface state in its
cache instead of gathering it afresh. The lists
now take pooled shells planning fills whole - the
widest standing shell first, so a refused crop
attempt's grown shell answers its next attempt -
reserve exact where the mixed plan or the window
spells their counts, retain the seed's exact
surface out in place, and return empty where the
finish, the idle, the unsubmitted abort or a
build failure proved nothing submitted names
their contents; a shell a planning refusal
dropped returns nothing and its next take
allocates counted whole. Shells cap whole: 512 a
list at capacity 128 crops and eight groups, 64
segment shells at capacity 4096, past which a
returned shell drops. The extraction judgement's
own overlay lists, the mixed judgement's inner
lists, the row and cover temporaries and the
serving and staged plan clones beside this slice
stay owed their own. The summary counts
plan_list_allocs, plan_list_bytes and
plan_list_reused. Fail-before: one round of a
depth conversion, a window over two surfaces, a
diagonal byte group and a mixed descriptor stood
at 17 plan list allocations and 15,928 allocated
capacity bytes, repeated whole in the next round.
After: 14 allocations and 15,520 bytes, two lists
reusing shells an earlier chain returned, and the
same shapes at fresh addresses reusing all eight
later lists with no second allocation, pixels
exact against the proven chain on lavapipe.
Full vitars-gpu suite 932 passed, 93 ignored,
baseline 932 and 93; Clippy vitars-gpu
--all-targets clean with -D warnings. No new
file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2
blocked.

Extraction overlay lists stand for planning whole.
The extraction judgement spelled a bound texture's
overlay crops and byte groups fresh and dropped
them with the judgement, and planning then walked
the same rows and surfaces and spelled the same
lists again beside them, each site growing its
lists from empty however many scenes spelled the
same shape, as the reference shape holds its
surface state in its cache instead of gathering
it afresh. Extraction now fills its lists into
the plan pools' shells lent whole for the scene,
the widest standing shell first, a refused
spelling returning its grown shell for the next
attempt, and stands each judgement by descriptor
and meeting identity beside the facts: a repeated
binding answers from the standing judgement, and
planning takes its crops or byte groups whole
where its descriptor and meeting set match arm
for arm, spelling its own only where extraction
never judged the descriptor or judged it over
another meeting set, the mixed plane crossing
included. What no binding took returns its shells
to the pools when the next scene plans, and a
taken list returns empty where the finish proved
nothing submitted names it, as the plan lists
beside it spell; refusals and pixels stand exact
either way. The mixed judgement's inner lists,
the row and cover temporaries, a repeated
planning binding past the first take and the
serving and staged plan clones beside this slice
stay owed their own. The summary counts
overlay_allocs, overlay_bytes, overlay_shared and
overlay_reused. Fail-before, one round of a depth
conversion, a window over two surfaces, a
diagonal byte group and a mixed descriptor:
extraction stood 13 overlay allocations and
15,456 allocated capacity bytes with no ask
shared, beside planning's rebuild in its 14 plan
list allocations and 15,520 bytes. After: 12
overlay allocations and 15,264 bytes, planning
taking both standing judgements whole, plan
lists down to 2 allocations and 256 bytes beside
them, and the same shapes at fresh addresses
reusing all four later overlay lists with no
second allocation, pixels exact against the
proven chain on lavapipe. Full vitars-gpu suite
932 passed, 93 ignored, baseline 932 and 93;
Clippy vitars-gpu --all-targets clean with
-D warnings. No new file, none deleted; the old
tree and wgpu deletion stay gated on phone proof,
Dynarmic untouched. Swap gate 0 pass, 8 partial,
2 blocked.

Mixed judgement inner lists stand in pooled shells
whole. The mixed judgement spelled its ordered
writers and the segment list inside each, the
claimed and injected intervals and the plan's
injections and their segment lists fresh and
dropped them with the judgement, a piece list a
segment and a merged list a writer beside them,
each list allocating however many scenes spelled
the same crossing, as the reference shape holds
its surface state in its cache instead of
gathering it afresh. The lists now stand in shells
the planner lends whole across scenes, reserving
their spelled counts once - the writers, the
smaller row count a clip meets, the ordered
segments claimed and the inject entries beside
them - and return empty whatever the judgement
answers, the plan's injection shells returning
once planning copied their segments out whole;
the unclaimed pieces are judged in place where
they stand, the claimed intervals merge in their
own shell and a blocked writer's spans stand in
a standing array on the stack, so no piece,
merged or span list allocates beside them.
Shells cap whole: 512 ordered entries, 16,384
claimed and injected intervals, 64 injections,
and 64 segment shells a list at capacity 4096,
past which a returned shell drops. The row and
cover temporaries, a repeated planning binding
past the first take and the serving and staged
plan clones beside this slice stay owed their
own. The summary counts mixed_list_allocs,
mixed_list_bytes and mixed_list_reused.
Fail-before, one round of a depth conversion, a
window over two surfaces, a diagonal byte group
and a mixed descriptor: 26 mixed list allocations
and 4,000 allocated capacity bytes, 63 and 10,112
across the same shapes at fresh addresses beside
them. After: 7 allocations and 1,240 bytes, and
10 allocations and 2,600 bytes across both rounds
with four later lists reusing standing shells
whole, pixels and refusals exact against the
proven chain on lavapipe. Full vitars-gpu suite
932 passed, 93 ignored, baseline 932 and 93;
Clippy vitars-gpu --all-targets clean with
-D warnings. No new file, none deleted; the old
tree and wgpu deletion stay gated on phone proof,
Dynarmic untouched. Swap gate 0 pass, 8 partial,
2 blocked.

The row and cover temporaries now generate or
stand whole beside the judgements that walk them.
Descriptor, target, tight and padding row sets
were collected fresh a judgement - candidate,
geometry and row lists in the overlay shape, a
descriptor row list a crop and a segment spelling,
tight lists a surface and a mixed writer, and the
covered and merged lists a cover judgement, with
edge and span lists a crop cover and a collected
span list a byte cover beside them - however many
scenes spelled the same rows, as the reference
shape holds its surface state in its cache instead
of gathering it afresh. A row set is now one
arithmetic progression walked by a cursor where it
is judged, the overlay shape scalar whole, and the
covered intervals stand in one shell the recorder
lends across extraction, seed, mixed, grace and
source judgements, reserved at their spelled upper
bound once and merged in place, dropping past
16,384 intervals. A crop cover at the crop cap
stands its edges and spans in arrays on the stack
and a byte cover merges ordered groups by standing
cursors; past either shape the fallback list
allocates and is priced whole, never hidden. The
summary counts row_cover_allocs, row_cover_bytes
and row_cover_reused. Fail-before, one round of a
depth conversion, a window over two surfaces, a
diagonal byte group and a mixed descriptor: 125
row and cover allocations and 59,816 allocated
capacity bytes, 290 and 149,872 across the same
shapes at fresh addresses beside them. After: 3
allocations and 1,600 bytes with five later
judgements reusing the standing shell whole, and
3 allocations and 1,600 bytes across both rounds
with thirteen reuses, pixels and refusals exact
against the proven chain on lavapipe. A repeated
planning binding past the first take and the
serving and staged plan clones beside this slice
stay owed their own. Full vitars-gpu suite 932
passed, 93 ignored, baseline 932 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings.
No new file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2 blocked.

A repeated planning binding shares the standing
overlay whole past the first take. Extraction
spelled one judgement a descriptor and meeting
set and planning took its crops or byte groups
whole at the first binding, so a second binding
of the same descriptor in the scene walked the
rows and surfaces again and rebuilt the same
lists by growth beside the first, however many
draws bound it, as the reference shape holds its
surface state in its cache instead of gathering
it afresh. The judgement now counts the bindings
extraction asked it whole: planning shares the
standing lists into pooled shells reserving
their exact counts once beside each binding but
the last it expects, the judgement standing for
the next binding beside them, and the last
expected binding takes the standing lists whole
with no copy beside it, a lone binding taking
them whole as it stood. A refused spelling
stands `None` whole at every binding alike, and
a binding refusing downstream of the overlay
refuses by the same name over the shared lists;
planning asking past extraction's count spells
its own whole, as a descriptor extraction never
judged spells, and what no binding took returns
its shells to the plan pools when the next scene
plans beside it. Fail-before, a window over two
surfaces and a diagonal byte group each sampled
by three draws of one scene: six shared asks
stood where extraction and planning asked twelve
whole, and the later bindings rebuilt their lists
in 15 plan list allocations and 6,912 allocated
capacity bytes. After: ten shared asks beside
extraction's first spellings, seven exact
reserves and 2,400 bytes, and the same shapes at
fresh addresses sharing every ask again with no
second allocation and seven later lists reusing
their shells whole, pixels exact against the
proven chain on lavapipe and the downstream mip
refusal named whole over the shared crops. The
serving and staged plan clones beside this slice
stay owed their own. Full vitars-gpu suite 933
passed, 93 ignored, baseline 932 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings.
No new file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2
blocked.

A serving or staged plan stands in pooled shells
whole beside the plan it copies. Planning cloned
the staged skeleton whole a scene and recording
cloned the held serving key whole a serving, every
crop, byte group, injection, segment and upload
copy list allocating afresh beside the plan, the
colour and depth source lists collecting afresh
beside the key, and the key cloning the staged
texels whole wherever a zero base carried the
guest levels or a clear spelled them, comparing
those texels at every later binding, as the
reference shape holds its surface state in its
cache instead of gathering it afresh. The plan now
carries its serving proof whole - the guest levels
by their decode handle, a clear by its spelling,
a zero base by its shape - so the skeleton and the
key drop the texels the proof spells and a later
binding answers by the proof exactly as the staged
dedup already answered, changed levels or another
clear building their own serving whole. Every
cloned list and source list stands in its own
pooled shell reserving its exact count once,
returned where its serving retires, evicts or
drops in place, where its staged scene plans past,
and where an aborted recording drops it, never
taking a shell planning or extraction stands its
next list in; proof-less texels stand in a pooled
byte shell the same way. Fail-before, a grace
reader carrying the guest levels sampled by three
draws: six clone allocations and 332 bytes, the
100 proof-spelled texels cloned in the key whole.
After: four exact reserves and 184 bytes beside
the copy shell a deduped binding returned, the
same chain again reserving only the crop and
colour lists its retired serving still held in
the graveyard, changed levels and a self-window
clear building whole with no second allocation
beside them, pixels exact against the proven
chain on lavapipe and the mip refusal named whole
over the shared lists. Full vitars-gpu suite 934
passed, 93 ignored, baseline 933 and 93; Clippy
vitars-gpu --all-targets clean with -D warnings.
No new file, none deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic
untouched. Swap gate 0 pass, 8 partial, 2
blocked.

Window blocks and lists stand in pooled shells across
passes: judging a memory window, its fill copies and
captured bytes reuse returned shells under caps instead
of allocating a fresh list a draw, priced in the summary
as window_list_allocs, bytes and reused. Reconciled onto
the ledger stack; the named lavapipe tests pass in the
reconciled tree and the full vitars-gpu suite and Clippy
are verified at the integrated head. Organisation: no
new file, no file deleted; the old tree and wgpu
deletion stay gated on phone proof, Dynarmic untouched.
Swap gate: 0 pass, 8 partial, 2 blocked.

A retained serving's synthetic zero base clears on
the GPU at record instead of staging a full surface
of zeroes on the CPU every scene; only guest mip
levels stage. Phone log at 427a2e3 staged
1,015,234,560 serving bytes over 118 chains, one
720x408x4 base a scene. Fail-before the grace
reader staged 100 bytes a chain, 80 of them zero;
after, 20 level bytes, pixels exact against the
proven chain. Full vitars-gpu suite 948 passed, 93
ignored on lavapipe; Clippy vitars-gpu
--all-targets clean with -D warnings. No new file,
none deleted; old tree and wgpu deletion stay gated
on phone proof, Dynarmic untouched. Swap gate 0
pass, 8 partial, 2 blocked.

The link front keys on the programs and the scalars
derived from the draw (dual-source ask, zero-bias
units, multisampled destination, written mask),
never on the SA or texture-set allocations a title
hands fresh to every draw. Phone log at 427a2e3 hit
1,360 of 28,117. Fail-before 64 draws a pass under
fresh allocations hit 0 of 255 replays; after, 255,
pixels exact. Full vitars-gpu suite 948 passed, 93
ignored on lavapipe; Clippy clean. No new file,
none deleted; deletion stays gated on phone proof,
Dynarmic untouched. Swap gate 0 pass, 8 partial, 2
blocked.

## Closing note (2026-12-31)

The old graphics backend and the desktop app were deleted whole in
one commit on the owner's order, rather than ported: the direct
Vulkan renderer is the one GPU backend, a refused chain presents
the software picture through its swapchain, and a present failure
releases the backend for the bridge to rebuild. Mentions of the
deleted backend above are the historical record of this
restructure, not current state. Guest shading still passes
through WGSL as an intermediate form that naga translates to
SPIR-V. Phone proof of performance and graphics remains
outstanding.
