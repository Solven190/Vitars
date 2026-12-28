//! The swap gate audit and the first guest-scene wiring,
//! written from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! The audit, stated plainly. The proven entry path is
//! Android's frame loop (`vitars-android` gfx) holding a
//! `Presentation` and a `GxmSceneRenderer`: it submits a
//! whole guest chain (`submit_chain`), holds a deferrable
//! chain across the next guest frame while presenting its
//! predicted final image, finishes the held chain at the
//! next head (`finish_chain`: fence drain, colour and
//! depth readback, commit), lands held and owed colour and
//! depth writebacks into guest memory, presents through
//! the swapchain quad (`present_image` / `present_scene` /
//! `present_clear`, `wait_presented`), and drops the
//! renderer before the presentation, its graveyard and
//! pools destroyed after an idle. Direct Vulkan is that
//! default, wgpu the first fallback tier, the software
//! path serving refused chains.
//!
//! Against that path this tree now wires the whole
//! loop as the Android default: `guest` plans eligible guest
//! scenes whole through the governed shader, vertex,
//! texture, state, transform, clip and uniform plans
//! and records chains end to end, holding a deferrable
//! final pass across the guest frame with its predicted
//! final image presenting queued behind it, harvesting
//! colour and depth readback at the finish, pooling
//! retired images and host buffers by exact shape, and
//! presenting through its own surface and swapchain;
//! the Android frame loop selects it by default where
//! direct Vulkan presentation is on, the exact proven
//! value opting out to the old renderer. What remains is
//! named per gate below: the rest of the guest shape, the
//! verdict families no single scene spells, a real
//! workload's speed, phone proof, and wgpu deletion
//! separate after it. Beside the wired path,
//! [`ShadowJudge`] still extracts and judges every
//! guest chain the proven renderer submits under the
//! exact diagnostic value and tallies agreement against
//! its outcome, while the proven renderer alone draws
//! there; the default run constructs no shadow.
//! [`SWAP_GATES`] pins each gate's standing with its
//! counts, so the swap cannot read greener than it is:
//! no gate below is passed whole, and [`swap_ready`]
//! stays false until every one is.

use vitars_platform::gpu::RenderScene;

use super::dual_run::{Agreement, DualRunReport};
use super::facts::{ExtractionContext, PreChainStore, extract_chain};
use crate::vulkan::refusal::{IneligibleReason, diagnostic_knob_set};

/// How one swap gate stands. `Partial` is spelled-shape
/// proof without guest scenes; `Blocked` names wiring
/// that does not exist yet. Neither is a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateStatus {
    Pass,
    Partial,
    Blocked,
}

/// One swap gate: its standing, the counts behind it, and
/// the exact wiring or proof still owed. Evidence is
/// measured, never estimated: spelled-shape tallies from
/// the dual-run fixtures, file and line counts from the
/// trees as audited 2026-12-27.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapGate {
    pub name: &'static str,
    pub status: GateStatus,
    pub evidence: &'static str,
    pub owed: &'static str,
}

/// Every gate between this tree and the one swap commit
/// that deletes the old tree. The order is the wiring
/// order: verdict and pixels on spelled shapes first,
/// then the guest path in submission order, then speed,
/// phone proof, and wgpu deletion last and separate.
pub const SWAP_GATES: &[SwapGate] = &[
    SwapGate {
        name: "verdict dual-run on spelled shapes",
        status: GateStatus::Partial,
        evidence: "120 shapes: 120 agree, 0 undecided by extraction, 0 \
                   precedence differences, 0 eligibility differences, \
                   refusal counts identical family by family; the \
                   entry states the proven device whole - limits, \
                   colour, depth and upload format features, sample \
                   counts and image answers, a fresh renderer's \
                   cache occupancy and retained stores, and the \
                   single-scene start - so the eligible shapes, \
                   windows in either stage and a textured draw \
                   among them, decide beside the refusing ones, \
                   and extraction links \
                   each draw and judges the earliest refusing site \
                   in proven order, eight multi-draw pairs naming \
                   the first refusing draw, 16 of 21 refusal families \
                   spelled alone and in pairs, a bound texture's \
                   retained claim deciding where the caller states \
                   its retained colour ranges, priced at the \
                   descriptor's guest span whole, and DepthLoad, \
                   ClipFixup, StencilState, DiagnosticKnob \
                   and ChainShape spelled at their own entries: the \
                   hand-off, stencil and sample-count gates against the \
                   proven gates, the linked module against the proven \
                   clip fixup, a repeated assignment wrapping its \
                   first on both, extraction's stated knob, and chains \
                   against the proven chain, drawn counterparts \
                   pixel-exact on lavapipe",
        owed: "the five families have no single-scene shape; extraction \
               decides window overlap and packing, chain composition, \
               the depth hand-off store and texture staging pricing \
               where the entry stands stated whole - the guest states \
               its retained store, occupancy, knobs and disposition, \
               the shadow chain its earlier passes - and still leaves \
               the arms no descriptor plus stated entry proves \
               (a vertex exact self window beside a meeting \
               surface, a depth-exact spelling a retained plane \
               might answer) and the detail word past the \
               captured log-line shapes uncompared; the shadow \
               declares its pre-chain store whole, a bound \
               texture naming its own target and the \
               reconstruction past an exact standing answer \
               decide, and a chain window spells its plane \
               writers whole",
    },
    SwapGate {
        name: "pixel dual-run on spelled shapes",
        status: GateStatus::Partial,
        evidence: "exact bytes on lavapipe across the dual-run test \
                   files for transform, shader, vertex, texture, \
                   state, MSAA, retained, uniforms, pipeline, \
                   destination input, clip-w and present quad \
                   shapes (26 present shapes: eight orientations, \
                   five filters under fit, stretch and integer, \
                   and a turned downscale)",
        owed: "one eligible guest scene shape compares byte for \
               byte (clear, solid, textured, blended, multi-draw, \
               depth, stencil, multisample resolve, retained \
               colour and raw-grid composition, depth and \
               stencil hand-off, destination read in place, \
               dual-source and recovered modulate blend, \
               two readers, a reader composing onto the \
               retained picture, and the destination copy \
               split a denied gate takes: multisampled, \
               raw-grid and denied single-sample readers \
               copy whole and resume loading colour, \
               depth and stencil, pixel-exact, and \
               guest-memory windows in either stage, filling \
               from an earlier retained surface where one \
               stands, sampler units in either stage, and \
               attribute formats and component counts, and \
               an own target at no window spelling refusing \
               whole over an earlier answer: differing pitch \
               either way, another texel width, multisampled, \
               crossing the edge, the grace row, a split \
               texel, the vertex stage and a cube); \
               the rest \
               of the guest shape is not yet compared",
    },
    SwapGate {
        name: "guest scene submission and recording",
        status: GateStatus::Partial,
        evidence: "recorder owns ash device, queue, prerender and \
                   render pools and the fence; governed clear, \
                   solid-triangle and textured-quad plans record \
                   pixel-exact, and guest records one eligible \
                   RenderScene shape end to end behind the knob: \
                   frame slot, judged shader, vertex, texture, \
                   state, transform, clip and uniform plans, \
                   guest SPIR-V pipelines cached, prerender \
                   uploads, fence submission, exact readback, \
                   whole-scene refusal before anything records; \
                   the shape now stands depth and stencil \
                   attachments cleared to the guest values and \
                   multisample colour resolving in-pass, \
                   pixel-exact on lavapipe for depth order, \
                   masked depth write, reversed clear, bias, \
                   stencil and two-sided stencil, and 4x \
                   resolve with depth and texture (lavapipe \
                   carries no 2x framebuffer count, so both \
                   renderers refuse that count as TargetMsaa \
                   and the verdicts agree); retained colour \
                   composes at its stored extent, the raw grid \
                   seeds and expands per sample, and depth \
                   FORCE_LOAD and FORCE_STORE hand off in \
                   place or by copy, split addresses included, \
                   with refusal and overlap invalidation; \
                   destination reads stand in place as the \
                   colour attachment's own input attachment \
                   where the gate allows and split-and-copy \
                   where it denies, dual-source and \
                   recovered-blend lowerings blending in the \
                   unit; guest-memory windows bind beside \
                   each SA bank, fixed or per-draw storage, \
                   pixel-exact in either stage, filling from \
                   an earlier retained colour surface in \
                   record order where a window names one, \
                   own-surface, retained-depth, \
                   texel-splitting and missing-capture \
                   windows and store windows refusing under \
                   the proven families; plain 2D samplers \
                   in either stage bind single-level RGBA8 \
                   textures at any unit the descriptor \
                   limits carry, pairs fragment first in \
                   ascending unit order and vertex after \
                   them, pixel-exact alone, \
                   linear-repeating, both stages sampling, \
                   two units a stage with dependent \
                   fetches crossed, and beside a plain \
                   textured draw; attributes fetch in the \
                   guest's own formats and component \
                   counts, the repacked lane where the \
                   device cannot fetch whole, surplus \
                   lanes at the linker's fill, pixel-exact \
                   for unorm, snorm, scaled, half and \
                   float colours, two-component position \
                   and colour, three attributes and an \
                   unbound one; whole chains record in \
                   submission order, composing onto \
                   retained targets, sampling an earlier \
                   target exact in place, handing depth \
                   off between passes, skipping exact \
                   empty passes, an intermediate image \
                   clearing transparent black, targets \
                   named final and small-writeback, and \
                   a refused chain handing nothing back \
                   and invalidating every surface it \
                   named, pixel-exact against the proven \
                   chain on lavapipe, every pass recording \
                   into its own pair and committing at record \
                   so the chain submits once behind one fence \
                   under one frame slot, a refused pass \
                   aborting the recorded chain unsubmitted; \
                   an exact retained source under \
                   a four-lane channel selector samples \
                   through a component-routed view, the \
                   routed values asserted explicit where \
                   the proven chain binds it plain and \
                   returns the unrouted colour, and a \
                   window over retained surfaces at \
                   their row pitch copies the overlay of \
                   their rectangles out of them in record \
                   order, pixel-exact against the proven \
                   chain for one surface, for two surfaces \
                   with the later overwriting the earlier \
                   where they overlap, and for an exact \
                   surface standing under a later \
                   neighbour, and a differing-pitch window \
                   whose rows stand whole inside a surface \
                   copying each row segment where it lies, \
                   a window past the overlay or crossing \
                   the bottom edge refusing whole, and a \
                   slack-anchored descriptor one guest row \
                   past a retained surface sampling \
                   transparent zero there over its copied \
                   rows, pixel-exact against the proven \
                   chain, two rows past refusing inexact \
                   whole, another base format at the \
                   surface's texel width routing or \
                   decoding its packed lanes over that \
                   reconstruction, and a retained depth \
                   or stencil plane sampled exact - stored \
                   or retained for the sample alone, \
                   multisampled at the raster extent or \
                   stored grid, split load and store \
                   addresses, the reader's own plane, \
                   linear filtering the converted lane \
                   whole - converting in the prerender \
                   half, pixel-exact against the proven \
                   chain, a window into a plane or an \
                   extent it does not stand at refusing \
                   whole named at any pitch past the \
                   tight row, a descriptor crossing \
                   from retained colour into an earlier \
                   plane injecting the plane bytes it \
                   crosses over the reconstruction at the \
                   surface's texel width - depth and \
                   stencil tails, a plane over the colour \
                   rows, a packed spelling, a differing \
                   pitch and a tiled origin segment, \
                   pixel-exact against the proven chain, \
                   a multisampled plane crossing refusing \
                   whole named, a plane spelling at a \
                   standing colour base decoding the \
                   reconstructed bytes at its own width \
                   over the overlay, grace row and mixed \
                   plane tail, several planes meeting at \
                   the base injecting in pass order, a \
                   window into a plane an earlier pass in \
                   its chain wrote - differing pitch, \
                   grace row, depthless naming, gamma or \
                   mip-chained - and a plane spelling away \
                   from the base its tight rows touch \
                   refusing Texture whole, a plane only an \
                   earlier chain stored claiming nothing \
                   inexact so the captured bytes upload at \
                   any pitch, retained colour claiming \
                   only this chain's write or the \
                   unwritten witness, pixel-exact and \
                   refusal-exact against the proven \
                   chain, and a window of the pass's \
                   own target at its row pitch sampling \
                   the attachment as found under the \
                   reader or where nothing earlier \
                   answers, what the earlier draws wrote \
                   beside it refilled live in the segment \
                   split, an earlier retained or mixed \
                   answer standing where the pass neither \
                   wrote it nor reads under it, routed \
                   and packed spellings alike, pixel-exact \
                   against the proven chain, a differing \
                   pitch, another texel width, a \
                   multisampled target or a rectangle \
                   crossing the edge refusing whole named; \
                   an overlapping chain pass its exact \
                   identity does not name seeds the overlay \
                   of the surfaces earlier passes in its \
                   chain wrote into the retained picture in \
                   record order, over the zero base where \
                   the grace answers the rest, blended, \
                   destination-reading and replacing alike, \
                   multisampled and raw-grid compositions \
                   contracting the seeded picture per \
                   sample, pixel-exact against the proven \
                   chain, a required seed covering short \
                   refusing ChainShape whole on both, a \
                   wider-stride target the overlay covers \
                   seeding at its guest pitch and an empty \
                   pass at an inexact address skipping exact \
                   between drawn passes, a trailing pass \
                   naming another surface whole refusing \
                   ChainShape on both, pixel-exact against \
                   the proven chain, and upload-shaped \
                   textures whole: gamma through the sRGB \
                   spelling, declared mip chains \
                   guest-authored as written or generated \
                   stopping at the guest count, the float \
                   seams exact with the RG32F half \
                   respelling, an exact retained surface \
                   under gamma through its sRGB view, a \
                   gamma window and a mip window under \
                   the guest's own levels over retained \
                   colour, a declared chain nobody \
                   authored over retained colour refusing \
                   Texture on both, and a captured float \
                   upload over a plane an earlier chain \
                   committed, and cube textures whole: \
                   six faces by direction, one flat face \
                   replicated, face 0 on a plain sampler, \
                   gamma, guest and generated mip chains \
                   and the float seams in either stage, a \
                   non-square cube, three faces, a cube \
                   over retained colour and a cube naming \
                   its own target refusing Texture on \
                   both, and conversion spellings under \
                   gamma and mip chains whole: a self \
                   window under gamma routed and packed \
                   and under every wide float spelling on \
                   either seam, live, at the start and \
                   beside an earlier answer, a mip-chained \
                   self window refusing Texture where no \
                   earlier answer stands and the earlier \
                   chain standing where one does, gamma \
                   and a mip chain over every packed \
                   conversion of a retained window and \
                   the exact surface, the guest's levels \
                   below the decode or a generated chain \
                   gamma or not, the zero grace under \
                   both, and every wide spelling over \
                   retained colour decoding into the \
                   float image with its chain generating \
                   whether the guest authored levels or \
                   not, and the overlay seed in guest \
                   bytes whole where crops cannot spell \
                   it: a texel-unaligned composition \
                   byte-shifted at every byte offset, \
                   blended, replacing, destination-reading, \
                   multisampled and raw, over the zero \
                   grace and over a smaller writer, a \
                   narrower-stride writer at its \
                   stored-width pitch, and a diagonal \
                   overlay past the crop cap as byte \
                   segments, and the sampled overlay in \
                   guest bytes whole where crops cannot \
                   spell it: a diagonal descriptor past \
                   the crop cap routed and under a narrow \
                   conversion, gamma, linear, the guest's \
                   mip levels and a generated conversion \
                   chain over it, a narrow row and a \
                   pitch or descriptor splitting a word, \
                   two surfaces and an exact surface \
                   under a neighbour in record order, a \
                   plane tail over a splitting pitch and \
                   a diagonal past the grace refusing \
                   Texture on both, pixel-exact and \
                   refusal-exact against the proven \
                   chain, and every pass's disposition \
                   whole as the proven chain judges it: \
                   a pass whose draws all skip records \
                   its seed, exact load or clear where a \
                   later pass composes over or samples \
                   its surface and skips exact where \
                   nothing reads it, a pass drawing into \
                   no named surface skips where it \
                   stores nothing a later pass reads, a \
                   depth store or later depth sample on \
                   a skipping pass refuses ChainShape \
                   whole, and a new surface at the \
                   presented address clears to the chain \
                   clear wherever it stands so a blend \
                   over it lands opaque single-sample \
                   and raw-grid alike, and a cube claim \
                   priced over the descriptor's whole \
                   guest span - a writer, plane or own \
                   target over a later face or pitch \
                   padding refusing Texture whole, past \
                   the span and one flat replicated face \
                   drawing exact, a writer an earlier \
                   chain committed claiming only the \
                   unwritten witness - pixel-exact and \
                   refusal-exact against the proven \
                   chain; a depth-only pass draws empty, \
                   all-skip and drawn, stores and samples \
                   its plane exact and rides its writeback \
                   on the presented entry, and every \
                   colour kind - gamma, packed, \
                   alpha-single, float and raw64 - draws, \
                   composes, reformats at the same extent \
                   without seeding, reads its destination \
                   and presents or keeps its bytes exact \
                   against the proven chain; a seed, \
                   overlay or exact sample over a packed, \
                   float, raw64, alpha or single-lane \
                   retained surface reconstructs its guest \
                   bytes whole and decodes them through \
                   the descriptor or the target's own \
                   spelling, a self window of a non-plain \
                   target converts live, loaded or from \
                   the clear, a memory window fills from \
                   a raw surface and into a non-plain \
                   target, and mixed plane injection \
                   patches over a non-plain colour \
                   reconstruction, pixel-exact and \
                   refusal-exact against the proven \
                   chain for every shape spelled, and a cube claim \
                   priced at the descriptor's guest span whole - \
                   compressed blocks rather than decoded rows, the \
                   mip chain's tail face by face, the own target at \
                   the same span - a superseded surface a depth store \
                   retired, its own pass's colour where it is not the \
                   final pass included, and a retained surface in a \
                   single scene claiming an unwritten descriptor \
                   cube and plain alike, pixel-exact and refusal-exact \
                   against the proven chain and scene entry",
        owed: "the rest of the guest shape past the shapes spelled \
               above; the Android frame loop wires the shape that \
               stands behind the knob alone, holding a deferrable \
               chain across the guest frame",
    },
    SwapGate {
        name: "present",
        status: GateStatus::Partial,
        evidence: "present judgement spells swapchain terms, scaling, \
                   orientation, filter words, retained picture \
                   identity and acquire and present outcomes as \
                   plain values; the recorder owns the Android \
                   surface and swapchain on its own device and \
                   queue, records the scaled filtered quad and \
                   the clear through a colour-only pass, recreates \
                   on resize, suboptimal and out-of-date, recovers \
                   an acquired image undrawn where recording or \
                   submission fails, and wait_presented fences the \
                   last present; the quad is pixel-exact against \
                   the proven colour-only present on lavapipe \
                   across 26 shapes and a BGRA target, and a \
                   retained picture uploads only where its \
                   identity changes; the Android frame loop \
                   wires it behind the exact knob alone, an \
                   eligible chain's final GPU image presenting \
                   in place at its recorded generation with no \
                   CPU roundtrip or upload, pixel-exact against \
                   the same picture uploaded across fit, \
                   stretch, integer and a quarter turn, a stale \
                   generation refusing by name, and the CPU \
                   identity surviving final presents; a tight \
                   plain raw final presents in place too, its \
                   stored grid averaging whole into the \
                   resolved picture on the GPU at present, \
                   pixel-exact against the proven chain's \
                   resolved bytes on a diagonal edge whose \
                   samples disagree; gamma, packed, \
                   alpha-single and float finals present in \
                   place through the plain view of their \
                   retained image, and a raw64 final keeps \
                   its bytes and hands back no image",
        owed: "a real surface cycle and phone proof; \
               headless lavapipe cannot exercise acquire \
               and present against a surface, so the wired \
               loop is unproven on a phone, and the \
               2-sample raw grid cannot dual-run where \
               lavapipe carries no 2x framebuffer count",
    },
    SwapGate {
        name: "chain finish and deferral",
        status: GateStatus::Partial,
        evidence: "a pending chain holds a deferrable final pass \
                   across the guest frame: every pass records into \
                   its own pair and commits at record with \
                   retirements in the graveyard, the chain submits \
                   once behind one fence without waiting, its \
                   predicted final image presents in \
                   place queued behind it pixel-exact on lavapipe \
                   before any drain, a small colour readback crosses \
                   at the finish exact, one unfinished chain refuses \
                   a second chain, a CPU picture and an invalidation \
                   by name, and the gate refuses a small final \
                   synchronously under its family target for target \
                   with the proven chain; a depth writeback owed \
                   anywhere in the chain queues its plane copies in \
                   the pass that painted them and harvests at the \
                   finish, so the chain holds with the plane exact \
                   against the proven chain instead of refusing; the \
                   Android loop holds, finishes at the next head \
                   with fingerprint-guarded colour and depth \
                   writebacks landing a frame late, and finishes \
                   quiet at resize, recreation, release and \
                   fallback",
        owed: "phone proof of the hold, the present-worker pipeline \
               beside it, and the chain timing line beyond the \
               summary counts",
    },
    SwapGate {
        name: "readback and writeback",
        status: GateStatus::Partial,
        evidence: "bytes are named before a pass records: a \
                   presentable final drops its readback and hands \
                   back its GPU image, a small final and the \
                   latest small target keep tight-row bytes, an \
                   unnamed intermediate reads nothing back, and \
                   the wired Android loop lands the small colour \
                   writebacks under the proven selection, a held \
                   chain's landing a frame late under the \
                   fingerprint guard; depth and stencil planes a \
                   FORCE_STORE pass owes queue their copies in that \
                   pass - aspect copies at one sample, a per-sample \
                   expansion at the stored grid - and harvest at \
                   the finish in guest encoding, DF32, DF32_S8, \
                   packed S8D24, D16 and S8 alone pixel-exact \
                   against the proven chain on lavapipe, superseded \
                   plans queueing no copy and a forced count held \
                   back by name, the wired Android loop landing \
                   them held and owed under the same fingerprint \
                   guard; a byte-kind raw final hands back \
                   its final image and no bytes at any guest \
                   stride, its grid resolving at present in \
                   the kind's own spelling, gamma through \
                   sRGB whole, and a float raw final or a \
                   single raw scene hands back the resolved \
                   picture bytes at the guest extent, never \
                   the stored grid; a wider descriptor texel \
                   reconstructs from a narrower retained \
                   surface's guest bytes whole - the eight- \
                   byte spellings over plain, packed, float \
                   and alpha writers and a raw64 seed over \
                   plain - where the proven chain \
                   materialises the surface for the CPU, the \
                   wrong seam refusing under Texture; byte \
                   kinds read back four bytes a texel and \
                   float and raw64 eight, the alpha lane \
                   whole where the float format stores none, \
                   exact against the proven chain; an \
                   internal-resolution final rasterises at \
                   twice the guest extent where its shape \
                   proves whole, box-resolves into the \
                   retained guest picture and hands its \
                   bytes back whole with no final image and \
                   no hold, every other shape staying native \
                   exact, and with VITARS_SURFACE_STATS=1 \
                   every thirtieth chain forces every drawn \
                   colour pass to read back, stands the \
                   scale down, logs bounded per-target \
                   statistics and clears the forced bytes \
                   before handback, the sampled chain's \
                   targets, final image and hold exact \
                   against the proven chain",
        owed: "phone proof of the scaled final's byte \
               present and of the surface diagnostic's \
               substitution, dummy-bind and stored-grid \
               lines on a real title",
    },
    SwapGate {
        name: "graveyard, pools and drop",
        status: GateStatus::Partial,
        evidence: "a deferred commit's retirements wait in the \
                   graveyard for the finish fence and recycle \
                   there; retired and transient images pool by \
                   exact shape - format, extent, count, usage \
                   and aspect - capped by count and priced \
                   bytes, taken whole by a later scene of the \
                   same shape and counted created against \
                   reused in the summary, pixel-exact against \
                   the proven chain across the reuse; nothing \
                   recycles or takes from the pool while a \
                   chain flies, the one-unfinished-chain \
                   exclusion standing over both, and drop \
                   idles the device before destroying pool, \
                   graveyard, surfaces, presentation and \
                   device in that order",
        owed: "phone proof of the pool under a real title's \
               shape churn, and the converted-image pool \
               the rest of the guest shape may yet name",
    },
    SwapGate {
        name: "speed old against new on guest scenes",
        status: GateStatus::Partial,
        evidence: "a six-pass synthetic workload - solid, blended \
                   compose, retained sample, multisample \
                   downscale, depth store, final sample - \
                   benches old against new on lavapipe only, \
                   a hundred rounds: debug refounded \
                   synchronous 3.27ms a chain, deferred \
                   2.97ms, proven 2.80ms; release deferred \
                   1.10-1.13ms with a 0.99-1.03ms record \
                   segment against proven 1.12-1.21ms in the \
                   same runs after guest host buffers pooled \
                   by exact shape (5 created, 4819 reused), \
                   the record segment down from 1.19ms; \
                   chain passes then batched into one \
                   submission behind one fence, the deferred \
                   record segment falling to 0.29-0.35ms a \
                   chain from 0.90ms, the deferred total \
                   1.13-1.29ms against proven 1.17-1.51ms \
                   in the same runs where the finish pays \
                   the whole chain with no guest frame \
                   between; the same six passes at 960x544 \
                   with 64 draws a pass, five rounds release \
                   three runs, stand at parity whole - \
                   refounded 1.20-1.23s a chain against \
                   proven 1.14-1.22s, lavapipe raster \
                   bounding both, the refounded record \
                   segment 45-54ms of it and host buffers \
                   created 16256 against 640 reused over \
                   eleven chains naming the next host cost; \
                   the pool cap behind that - 64 buffers \
                   whole, however many a chain held live - \
                   now buckets by exact shape under size- \
                   class caps, small uniform, window and \
                   geometry buffers apart from large staging \
                   and readback, the same eleven chains \
                   creating 1536 against 15360 reused and \
                   the steady chain allocating none twice, \
                   totals still at parity whole on lavapipe \
                   raster; \
                   the small six-pass shape re-measured \
                   release stands refounded 1.29-1.92ms \
                   against proven 1.03-1.43ms a chain, \
                   record 0.51-0.55ms; host software \
                   Vulkan, no phone frame cost read from it",
        owed: "a real guest workload's per-frame cost ledger \
               compared, then phone frame times; host and \
               lavapipe numbers never stand in",
    },
    SwapGate {
        name: "phone proof",
        status: GateStatus::Blocked,
        evidence: "the refounded renderer is the Android \
                   default where direct Vulkan presentation is on \
                   and holds a deferrable chain across the guest \
                   frame, and no phone has run that default yet, \
                   so no graphics or frame time on the Samsung \
                   A15 stands behind it",
        owed: "a swap build on the Samsung A15 with correct graphics \
               and frame times at least as good as the pre-swap \
               build, judged from the phone log, before anything \
               else is removed",
    },
    SwapGate {
        name: "wgpu deletion",
        status: GateStatus::Blocked,
        evidence: "wgpu stays the first fallback tier and the \
                   software path serves refused chains; neither is \
                   touched by this audit",
        owed: "separate from the swap: refusal counts zero on the \
               phone workload, graphics phone-proven, shared \
               helpers extracted, and fresh say-so",
    },
];

/// Whether the one swap commit may land: every gate
/// passed whole. A partial gate is not a pass, so spelled
/// shapes alone can never open the swap.
pub fn swap_ready() -> bool {
    SWAP_GATES
        .iter()
        .all(|gate| gate.status == GateStatus::Pass)
}

/// The gates still owed, in wiring order.
pub fn owed_gates() -> impl Iterator<Item = &'static SwapGate> {
    SWAP_GATES
        .iter()
        .filter(|gate| gate.status != GateStatus::Pass)
}

/// Chains one shadow run tallies before it stops
/// recording: difference lists grow per chain, and a
/// diagnostic knob must not grow without bound on a long
/// title run. Past the cap the judge counts skipped
/// chains and says so in its summary.
pub const SHADOW_CHAIN_CAP: u64 = 4096;

/// The refounded verdict judged beside the proven
/// renderer on live guest chains, behind the knob. It
/// draws nothing, owns no device and cannot change the
/// picture: its whole output is the tally. A drawn chain
/// proves every scene drew; a refused chain names one
/// family for the chain, so the refounded side answers
/// with the first scene in guest order whose extracted
/// facts refuse, and the undecided families union across
/// the chain. Extraction proving a refusal where the
/// proven renderer drew is the signal this wiring exists
/// to catch; a drawn chain extraction cannot settle
/// counts undecided, never agreement.
#[derive(Debug, Default)]
pub struct ShadowJudge {
    report: DualRunReport,
    chains: u64,
    scenes: u64,
    skipped: u64,
}

impl ShadowJudge {
    /// The shadow for a `VITARS_RENDERER` value: only the
    /// exact diagnostic value constructs one. Absence now
    /// selects the refounded backend itself, so the default
    /// run pays nothing and judges nothing beside a proven
    /// fallback.
    pub fn from_knob(value: Option<&str>) -> Option<Self> {
        match value {
            Some("refounded") => Some(Self::default()),
            _ => None,
        }
    }

    /// Judge one submitted guest chain against the proven
    /// outcome: `None` where it drew, its refusing family
    /// where it refused whole. The extraction context
    /// states the run's own settings, read where the
    /// proven renderer reads them: the MSAA mode and the
    /// diagnostic-knob set. The chain extracts whole
    /// against the surfaces its earlier passes wrote,
    /// with the store before the chain unstated here
    /// (declared whole by
    /// [`ShadowJudge::observe_chain_with_store`]), and
    /// the depth format's stencil plane is the device's
    /// choice, unstated here.
    pub fn observe_chain(
        &mut self,
        scenes: &[RenderScene],
        proven: Option<IneligibleReason>,
    ) -> Agreement {
        self.observe_chain_with_store(scenes, proven, None)
    }

    /// Judge one chain beside the retained store
    /// standing before it, declared whole by the
    /// caller from the proven renderer's own store
    /// snapshot before submission: a window or bound
    /// texture meeting only a pre-chain surface, and
    /// a depth load only that store answers, decide
    /// whole instead of standing undecided. Without
    /// the declaration the store stands unstated, as
    /// before.
    pub fn observe_chain_with_store(
        &mut self,
        scenes: &[RenderScene],
        proven: Option<IneligibleReason>,
        store: Option<&PreChainStore>,
    ) -> Agreement {
        if self.chains >= SHADOW_CHAIN_CAP {
            self.skipped += 1;
            return Agreement::UndecidedByExtraction;
        }
        let context = ExtractionContext {
            msaa_mode: vitars_platform::knobs::msaa_mode(),
            diagnostic_knob: diagnostic_knob_set(),
            single_scene: false,
            depth_has_stencil: None,
            device: None,
            depth_handoff: None,
            retained_colour: None,
            colour_loads: None,
            self_window_possible: None,
            retain_depth_sample: None,
            zls_on: None,
            dest_input_enabled: None,
            resources: None,
            retain_colour: None,
            guest_mip_levels: None,
            generated_mips: None,
            earlier_colour: store.map(|store| store.earlier_colour.as_slice()),
            chain_colour: None,
            earlier_depth_ranges: None,
            earlier_depth_planes: store.map(|store| store.earlier_depth_planes.as_slice()),
            self_window_on: Some(crate::gpu_state::self_window_sampling()),
            retained_depth: store.map(|store| store.retained_depth.as_slice()),
            disposition: None,
            store_complete: store.is_some(),
        };
        let chain = extract_chain(scenes, &context);
        self.chains += 1;
        self.scenes += scenes.len() as u64;
        let shape = format!("guest chain scenes={}", scenes.len());
        self.report.record_extracted(&shape, &chain, proven)
    }

    pub fn chains(&self) -> u64 {
        self.chains
    }

    pub fn scenes(&self) -> u64 {
        self.scenes
    }

    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    pub fn report(&self) -> &DualRunReport {
        &self.report
    }

    /// The structured line the frame loop logs: chains and
    /// scenes judged, skipped past the cap, then the
    /// dual-run tally with both sides' refusal counts.
    pub fn summary(&self) -> String {
        format!(
            "refounded shadow: chains={} scenes={} skipped={} {}",
            self.chains,
            self.scenes,
            self.skipped,
            self.report.summary()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::oracle_fixtures::{draw, mem_fragment_program, scene};
    use super::super::facts::EarlierDepthPlane;

    #[test]
    fn the_swap_gate_is_not_ready_and_names_every_owed_gate() {
        assert!(!swap_ready());
        let owed: Vec<&str> = owed_gates().map(|gate| gate.name).collect();
        assert_eq!(
            owed,
            [
                "verdict dual-run on spelled shapes",
                "pixel dual-run on spelled shapes",
                "guest scene submission and recording",
                "present",
                "chain finish and deferral",
                "readback and writeback",
                "graveyard, pools and drop",
                "speed old against new on guest scenes",
                "phone proof",
                "wgpu deletion",
            ]
        );
        // Eight partial gates, two blocked on wiring or
        // proof that does not exist yet, none
        // passed: the checklist cannot read greener.
        let count = |status| {
            SWAP_GATES
                .iter()
                .filter(|gate| gate.status == status)
                .count()
        };
        assert_eq!(count(GateStatus::Pass), 0);
        assert_eq!(count(GateStatus::Partial), 8);
        assert_eq!(count(GateStatus::Blocked), 2);
        for gate in SWAP_GATES {
            assert!(gate.evidence.len() > 40, "{}", gate.name);
            assert!(gate.owed.len() > 40, "{}", gate.name);
        }
    }

    #[test]
    fn only_the_exact_knob_constructs_a_shadow() {
        assert!(ShadowJudge::from_knob(None).is_none());
        assert!(ShadowJudge::from_knob(Some("")).is_none());
        assert!(ShadowJudge::from_knob(Some("new")).is_none());
        assert!(ShadowJudge::from_knob(Some("Refounded")).is_none());
        let shadow = ShadowJudge::from_knob(Some("refounded")).expect("opt-in");
        assert_eq!(shadow.chains(), 0);
        assert_eq!(shadow.scenes(), 0);
        assert!(shadow.summary().contains("chains=0"));
    }

    #[test]
    fn a_drawn_chain_extraction_cannot_settle_counts_undecided() {
        let mut shadow = ShadowJudge::default();
        let scenes = [scene(vec![draw([1.0, 0.0, 0.0, 1.0])])];
        // The descriptor alone leaves the link and device
        // families open, so a proven draw is neither
        // agreement nor difference.
        assert_eq!(
            shadow.observe_chain(&scenes, None),
            Agreement::UndecidedByExtraction
        );
        assert_eq!(shadow.chains(), 1);
        assert_eq!(shadow.scenes(), 1);
        assert_eq!(shadow.report().agreements(), 0);
        assert_eq!(shadow.report().undecided().len(), 1);
        assert!(shadow.report().eligibility_differences().is_empty());
    }

    #[test]
    fn an_extracted_refusal_where_the_proven_drew_is_named() {
        let mut shadow = ShadowJudge::default();
        let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        no_target.target = None;
        // Extraction proves NoTarget from the descriptor; a
        // proven draw beside it is the eligibility
        // difference the shadow exists to catch, named with
        // both sides.
        assert_eq!(
            shadow.observe_chain(&[no_target], None),
            Agreement::EligibilityDifference
        );
        let differences = shadow.report().eligibility_differences();
        assert_eq!(differences.len(), 1);
        assert_eq!(differences[0].proven, None);
        assert_eq!(differences[0].refounded, Some(IneligibleReason::NoTarget));
        assert_eq!(
            shadow
                .report()
                .refounded_refusal_count(IneligibleReason::NoTarget),
            1
        );
    }

    #[test]
    fn a_refused_chain_answers_with_the_first_refusing_scene() {
        let mut shadow = ShadowJudge::default();
        let clean = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        let mut no_target = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
        no_target.target = None;
        // Guest order decides the chain's family: the clean
        // scene first proves nothing, the second refuses,
        // and the proven side naming the same family
        // agrees even though other families stand undecided.
        assert_eq!(
            shadow.observe_chain(&[clean, no_target], Some(IneligibleReason::NoTarget)),
            Agreement::Agree
        );
        assert_eq!(shadow.scenes(), 2);
        assert!(shadow.report().refusal_counts_match());
    }

    #[test]
    fn the_shadow_stops_recording_at_its_cap_and_says_so() {
        let mut shadow = ShadowJudge::default();
        shadow.chains = SHADOW_CHAIN_CAP;
        let scenes = [scene(vec![])];
        assert_eq!(
            shadow.observe_chain(&scenes, None),
            Agreement::UndecidedByExtraction
        );
        assert_eq!(shadow.chains(), SHADOW_CHAIN_CAP);
        assert_eq!(shadow.skipped(), 1);
        assert_eq!(shadow.report().shapes(), 0);
        assert!(shadow.summary().contains("skipped=1"));
    }

    #[test]
    fn a_declared_pre_chain_store_decides_a_window_whole() {
        // A window meeting only a plane the pre-chain
        // store declares refuses whole and agrees with
        // the proven refusal; the same chain with the
        // store unstated stands undecided, and beside
        // an empty declared store no refusal stands.
        let mut reader = draw([1.0, 0.0, 0.0, 1.0]);
        {
            let gxp = reader.gxp.as_mut().expect("gxp");
            gxp.fprog = mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(0x8000, vec![0u8; 64].into())];
        }
        let scenes = [scene(vec![reader])];
        let store = PreChainStore {
            earlier_colour: Vec::new(),
            earlier_depth_planes: vec![EarlierDepthPlane {
                ranges: [(0x8000, 64), (0, 0)],
                depth_addr: 0x8000,
                stencil_addr: 0,
                colour_addr: 0x7000,
                width: 8,
                height: 4,
                scale_x: 1,
                scale_y: 1,
            }],
            retained_depth: Vec::new(),
        };
        let mut shadow = ShadowJudge::default();
        assert_eq!(
            shadow.observe_chain_with_store(
                &scenes,
                Some(IneligibleReason::MemoryWindow),
                Some(&store),
            ),
            Agreement::Agree
        );
        let mut shadow = ShadowJudge::default();
        assert_eq!(
            shadow.observe_chain(&scenes, Some(IneligibleReason::MemoryWindow)),
            Agreement::UndecidedByExtraction
        );
        let empty = PreChainStore {
            earlier_colour: Vec::new(),
            earlier_depth_planes: Vec::new(),
            retained_depth: Vec::new(),
        };
        let mut shadow = ShadowJudge::default();
        assert_ne!(
            shadow.observe_chain_with_store(
                &scenes,
                Some(IneligibleReason::MemoryWindow),
                Some(&empty),
            ),
            Agreement::Agree
        );
    }

    /// Speed shape, run explicitly. Synthetic: shadow
    /// judgement over one spelled guest chain on this
    /// host. It prices the knob's diagnostic cost, not
    /// either renderer: the default run constructs no
    /// shadow beside the guest shape, so there is no
    /// old-against-new guest speed here.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_shadow_observe_synthetic() {
        let scenes = [
            scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
            scene(vec![draw([0.0, 1.0, 0.0, 1.0])]),
        ];
        let mut shadow = ShadowJudge::default();
        let start = std::time::Instant::now();
        for _ in 0..2000 {
            shadow.observe_chain(&scenes, None);
        }
        eprintln!(
            "shadow observe 2-scene chain x2000: {:?}; {}",
            start.elapsed(),
            shadow.summary()
        );
        assert_eq!(shadow.chains(), 2000);
    }
}
