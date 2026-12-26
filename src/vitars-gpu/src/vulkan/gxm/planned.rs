//! A scene planned whole before any Vulkan object for it exists:
//! the planned draws and their colour start, the pass intent,
//! the planned scene itself and the split
//! timings planning and submission report.

use super::*;

/// A draw's stencil references, front face then back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StencilRefs {
    pub(super) front: u32,
    pub(super) back: u32,
}

/// One sampled image a planned draw binds in set 2:
/// its binding, the planned texture index and the
/// sampler. The sampler binding follows the image
/// binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlannedTextureBind {
    pub(super) binding: u32,
    pub(super) texture: usize,
    pub(super) sampler: vk::Sampler,
}

/// One draw, planned whole before any Vulkan object for the scene
/// exists: pipeline, arena offsets, descriptor contents, viewport,
/// scissor and stencil references.
pub(super) struct PlannedDraw {
    pub(super) pipeline: usize,
    /// The resident geometry buffers, where the blob went
    /// resident: `None` binds the scene arena at the offset
    /// beside it, a resident buffer binds at offset zero.
    pub(super) vertex_buffer: Option<vk::Buffer>,
    pub(super) vertex_offset: u64,
    /// The repacked row stride the pipeline binds, so
    /// recording can spell the vertex offset as a bound
    /// remainder plus a `vertexOffset` whole rows in.
    pub(super) packed_stride: u32,
    pub(super) index_buffer: Option<vk::Buffer>,
    pub(super) index_offset: u64,
    pub(super) index_count: u32,
    pub(super) index_type: vk::IndexType,
    /// Buffer bindings: SA and depth uniforms, memory
    /// windows uniform or storage as the linked module
    /// declared them.
    pub(super) uniforms: Vec<Binding>,
    /// Sampled images in set 2.
    pub(super) textures: Vec<PlannedTextureBind>,
    pub(super) viewport: vk::Viewport,
    pub(super) scissor: vk::Rect2D,
    pub(super) stencil_refs: StencilRefs,
    /// Arena offset of this draw's depth block, patched with the clip
    /// verdict once every draw has planned (see `plan_scene`).
    pub(super) depth_block_offset: u64,
    pub(super) pair_key: u64,
    pub(super) viewport_enabled: bool,
    /// The draw reads the destination colour: execution
    /// copies the attachment before it and binds the copy.
    pub(super) needs_dest: bool,
    /// Live self-window textures to refill from the
    /// attachment in a cut before this draw.
    pub(super) self_refills: Vec<usize>,
}

/// What a scene's colour target starts from: a clear, the
/// exact image an earlier pass or frame left in that target
/// copied in on the GPU - an F11F11F10 seed forcing its
/// unstored alpha lane on the GPU as it lands - or its
/// materialised bytes where only those are held. Depth
/// and stencil have their own start: a clear,
/// or the retained surface a FORCE_LOAD scene names (see
/// `DepthIntent`).
pub(super) enum ColourStart {
    Clear([f32; 4]),
    LoadGpu(ColourRef),
    LoadCpu(Arc<[u8]>),
    /// The standing overlay composed on the GPU into
    /// the attachment itself, where the CPU seed would
    /// materialise its surfaces, reconstruct its bytes
    /// and upload them: the same seed, spelled where
    /// the surfaces already rest.
    LoadSeed(SeedPlan),
}

/// One GPU overlap seed, judged whole at chain start:
/// standing surfaces copied or encoded in pass
/// order into the scratch byte space and decoded per
/// texel under the target's own descriptor, or the one
/// surface the descriptor names converted through the
/// shader that replays its guest encode and the
/// descriptor's decode. Either writes the attachment
/// the load pass then reads, byte-identical to the CPU
/// seed's upload.
pub(super) enum SeedPlan {
    Decode {
        copies: Vec<ByteCopy>,
        row_bytes: u32,
        offset: u64,
        texel_bytes: u32,
        spec: GuestDecodeSpec,
    },
    Convert {
        spec: ColourConvertSpec,
        source: ColourRef,
    },
}

impl SeedPlan {
    /// Scratch bytes the decode copies stage through,
    /// as [`ColourSamplePlan::scratch_bytes`] spells
    /// them; a conversion stages none.
    pub(super) fn scratch_bytes(&self, width: u32, height: u32) -> u64 {
        match self {
            Self::Convert { .. } => 0,
            Self::Decode {
                copies,
                row_bytes,
                offset,
                texel_bytes,
                ..
            } => {
                let descriptor = *offset
                    + u64::from(height.saturating_sub(1)) * u64::from(*row_bytes)
                    + u64::from(width) * u64::from(*texel_bytes)
                    + 3;
                scratch_fill_bytes(
                    copies
                        .iter()
                        .map(|copy| {
                            copy.shift
                                + u64::from(copy.rows)
                                    * u64::from(copy.pitch_px)
                                    * u64::from(copy.guest_bpp)
                        })
                        .max()
                        .unwrap_or(0)
                        .max(descriptor),
                )
            }
        }
    }
}

impl ColourStart {
    pub(super) fn loads(&self) -> bool {
        !matches!(self, Self::Clear(_))
    }

    /// A multisampled GPU load whose retained image may
    /// bind directly as the seed texture, deleting the
    /// copy into a separate seed image.
    pub(super) fn seed_direct(&self, samples: u32) -> bool {
        samples > 1
            && matches!(self, Self::LoadGpu(colour) if colour.sampleable)
    }
}

/// What one chain pass asks of colour retention and CPU
/// readback, judged from the whole chain before it draws.
#[derive(Clone, Copy)]
pub(super) struct PassIntent {
    pub(super) retain_depth_sample: bool,
    pub(super) readback: bool,
    pub(super) retain_colour: bool,
    /// Render a single-sample GPU load in place in the
    /// retained image instead of seeding a fresh attachment
    /// with a whole-surface copy. The chain sets this only
    /// where ownership can transfer when the pass registers
    /// at submission.
    pub(super) adopt_colour: bool,
    /// Internal resolution scale asked for this pass: 2 on
    /// the chain's final pass where Settings named it, else
    /// 1. Planning judges the shape and may keep the pass
    /// native; see `PlannedScene::scale`.
    pub(super) scale: u32,
}


/// What one depth block's final bytes are a function
/// of: its 28 words, and the pair and viewport verdict
/// the clip patch rewrites the sign from. Identical
/// words under a different pair place apart, because
/// the patch may rewrite one sign and not the other.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DepthBlockKey {
    pub(super) words: [u32; 28],
    pub(super) pair_key: u64,
    pub(super) viewport_enabled: bool,
}

// Depth-block dedup probes a plan spent, for the
// probe tests: a draw probing the scene's depth-block
// map, however its offset was held.
#[cfg(test)]
thread_local! {
    static DEPTH_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn depth_probe_count() -> usize {
    DEPTH_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(super) fn reset_depth_probes() {
    DEPTH_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(super) fn note_depth_probe() {
    DEPTH_PROBES.with(|probes| probes.set(probes.get() + 1));
}

// Sampler-cache index probes a plan spent, for the
// probe tests: a bound texture probing the sampler
// index, however its sampler was held.
#[cfg(test)]
thread_local! {
    static SAMPLER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn sampler_probe_count() -> usize {
    SAMPLER_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(super) fn reset_sampler_probes() {
    SAMPLER_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(super) fn note_sampler_probe() {
    SAMPLER_PROBES.with(|probes| probes.set(probes.get() + 1));
}

// SA-bank dedup probes a plan spent, for the probe
// tests: a stage's bank probing the scene's SA map,
// however its offset was held.
#[cfg(test)]
thread_local! {
    static SA_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn sa_probe_count() -> usize {
    SA_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(super) fn reset_sa_probes() {
    SA_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(super) fn note_sa_probe() {
    SA_PROBES.with(|probes| probes.set(probes.get() + 1));
}

// Window-block dedup probes a plan spent, for the
// probe tests: a stage's windows probing the scene's
// window-block map, however its offset was held.
#[cfg(test)]
thread_local! {
    static WINDOW_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn window_probe_count() -> usize {
    WINDOW_PROBES.with(|probes| probes.get())
}

#[cfg(test)]
pub(super) fn reset_window_probes() {
    WINDOW_PROBES.with(|probes| probes.set(0));
}

#[cfg(test)]
pub(super) fn note_window_probe() {
    WINDOW_PROBES.with(|probes| probes.set(probes.get() + 1));
}

/// One GPU window fill planned whole: the standing
/// surface it reads, resting in transfer-source layout,
/// and where its texels land in the scene arena.
#[derive(Clone, Copy)]
pub(super) struct PlannedWindowFill {
    pub(super) source: ColourRef,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) rows: u32,
    pub(super) dst: u64,
    pub(super) row_pitch_px: u32,
    pub(super) texel_bytes: u32,
}

pub(super) struct PlannedScene {
    /// No colour attachment: the render pass carries the
    /// depth-stencil surface alone, at its stated extent,
    /// and nothing colour-shaped is seeded, retained or
    /// read back. `colour` and `guest_format` are then
    /// dummy spellings planning arithmetic alone reads.
    pub(super) depth_only: bool,
    /// No draw tests or writes depth, no stencil plane
    /// is touched, and no hand-off or later sample reads
    /// the attachment: the pass spells depthless, with
    /// no depth attachment cleared, tested or stored
    /// beside the colour. Counted for the timing line.
    pub(super) depth_unused: bool,
    /// The raster extent: the guest extent times `scale`.
    pub(super) width: u32,
    pub(super) height: u32,
    /// Internal resolution scale this pass actually renders
    /// at: 2 only where the shape is provable (single
    /// sample, byte colour, no destination or self-window
    /// reads, no depth hand-off), else 1. A scaled pass
    /// seeds upscaled, box-resolves its readback to the
    /// guest extent, and retains CPU bytes alone, so no
    /// retained image ever names the scaled extent.
    pub(super) scale: u32,
    pub(super) colour: ColourKind,
    pub(super) guest_format: u32,
    pub(super) depth_format: vk::Format,
    /// The attachments' sample count: 1, or the guest's exact
    /// 2x/4x, resolving into the retained colour image.
    pub(super) samples: u32,
    /// The colour surface's stored extent: the raw
    /// sample grid where `raw_msaa`, the raster extent
    /// otherwise. The retained image, the seed and the
    /// guest range all name it.
    pub(super) stored_width: u32,
    pub(super) stored_height: u32,
    /// The surface stores raw samples: the pass resolves
    /// into the pooled picture and expands per sample
    /// into the retained image at the stored extent.
    pub(super) raw_msaa: bool,
    /// The expansion pipeline index a raw pass retaining
    /// its surface expands through, where it retains.
    pub(super) expand: Option<usize>,
    /// Self-window textures converted from the attachment
    /// as found, before the pass.
    pub(super) self_start: Vec<usize>,
    /// Destination reads in this scene read the colour
    /// attachment as an input attachment instead of
    /// splitting the pass for a copy.
    pub(super) dest_input: bool,
    pub(super) start: ColourStart,
    /// The start image is the colour attachment itself:
    /// the pass loads it in place, so no seed copy is
    /// recorded. Registration at submission takes it out
    /// of the retained store and the flight carries its
    /// ownership until the finish hands it to the live
    /// slot the chain commits from.
    pub(super) adopt_colour: bool,
    /// The depth load image is the depth attachment
    /// itself, stored back under the same key: no entry
    /// copy. Registration at submission takes it out of
    /// the store holding it and stages it back under the
    /// store key, so the next pass loads it at once.
    pub(super) adopt_depth: bool,
    /// Copy the attachment back to the CPU: the final
    /// picture or a small writeback. Other passes stay on
    /// the GPU and read nothing back.
    pub(super) readback: bool,
    /// Copy the attachment into a retained GPU image in
    /// this submission, for composition, sampling or the
    /// next frame.
    pub(super) retain_colour: bool,
    /// The retained surface this scene loads depth-stencil from,
    /// when a FORCE_LOAD names one that is held: its key, for
    /// touching, and its image, resting in transfer-source
    /// layout. Nothing between planning and execution mutates
    /// the stores, so the handle is still the retained image.
    pub(super) depth_load: Option<(DepthKey, vk::Image, vk::ImageView)>,
    /// The surface this scene's depth-stencil is stored under
    /// after the pass, when it FORCE_STOREs.
    pub(super) depth_store: Option<DepthKey>,
    /// The surface retained for a later pass in the chain to
    /// sample, when the guest did not store it: staged in the
    /// sampled store, never committed as a hand-off.
    pub(super) depth_sample_store: Option<DepthKey>,
    /// The scene's separate stencil plane address, carried
    /// into whichever store the surface stages in.
    pub(super) stencil_addr: u32,
    /// Whether the retained image may carry sampled usage on
    /// this device, so a later pass can convert from it.
    pub(super) depth_store_sampleable: bool,
    /// The colour target's guest range, whose write retires
    /// overlapping depth surfaces once the pass drew. A scene
    /// with no draws writes no colour surface - its clear is a
    /// readback only - so it retires nothing.
    pub(super) colour_addr: u32,
    pub(super) colour_range: u64,
    pub(super) writes_colour: bool,
    pub(super) depth_clear: f32,
    pub(super) stencil_clear: u8,
    pub(super) draws: Vec<PlannedDraw>,
    pub(super) textures: Vec<PlannedTexture>,
    /// Vertex, index and uniform bytes in one host arena.
    /// Resident geometry bypasses it; what lands here is
    /// uniforms, memory windows and geometry not yet (or
    /// never) resident.
    pub(super) arena: Vec<u8>,
    /// Arena offsets of geometry blobs already placed this
    /// scene, by allocation identity: a mesh redrawn in the
    /// scene copies once. The held allocation keeps the
    /// identity from recycling while the scene plans.
    /// Fx-hashed, as the SA-bank map is: the key is two
    /// integers probed once a side on every hit the
    /// resident buffers do not answer, the shape SipHash
    /// prices dearest.
    pub(super) geometry:
        vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// Arena offsets of first-sighting geometry written
    /// straight into the arena this scene, by source
    /// identity: a dynamic blob redrawn in the scene
    /// repacks once, and the repeat never counts as the
    /// second sighting that would insert it. The held
    /// source keeps the identity from recycling while
    /// the scene plans; the clamp map also holds whether
    /// any index clamped, for the repeat's own refusal.
    /// Fx-hashed, as the vertex cache they miss into
    /// is: a miss probes both once a draw beside the
    /// cache probe that already missed.
    pub(super) dynamic_packed:
        vitars_platform::fasthash::FxHashMap<RepackKey, (Arc<[u8]>, u64)>,
    pub(super) dynamic_clamped:
        vitars_platform::fasthash::FxHashMap<ClampKey, (Arc<[u8]>, u64, bool)>,
    /// Arena offsets of SA banks already placed this scene,
    /// by allocation identity and declared extent: draws
    /// sharing one bank allocation - the capture hands the
    /// same one to every draw whose bank provably did not
    /// change - copy it once and bind the same offset. The
    /// held allocation keeps the identity from recycling
    /// while the scene plans; content is never compared, so
    /// distinct allocations of identical bytes place apart.
    /// Fx-hashed: the key is two integers probed once a
    /// stage bank, the shape SipHash prices dearest.
    pub(super) sa_banks: vitars_platform::fasthash::FxHashMap<(usize, usize), (Arc<[u8]>, u64)>,
    /// SA placements this scene deduped, and the arena bytes
    /// they did not write, for the chain timing line.
    pub(super) sa_dedup_hits: u64,
    pub(super) sa_dedup_bytes: u64,
    /// Packed window blocks already placed this scene,
    /// bucketed by identity hash: draws sharing one
    /// captured allocation under one spec pack once.
    /// Bucket lists come from the spares pool.
    /// Fx-hashed, as the SA-bank map is: the key is one
    /// integer probed once a window binding - 103-117
    /// dedup hits a chain on the phone - the shape
    /// SipHash prices dearest.
    pub(super) window_blocks:
        vitars_platform::fasthash::FxHashMap<u64, Vec<WindowPlacement>>,
    pub(super) window_buckets: Vec<Vec<WindowPlacement>>,
    pub(super) window_dedup_hits: u64,
    pub(super) window_dedup_bytes: u64,
    /// GPU window fills planned into the arena: image
    /// copies recorded before the pass, in pass order,
    /// landing an earlier surface's tight rows in the
    /// packed window blocks planning placed.
    pub(super) window_fills: Vec<PlannedWindowFill>,
    /// Depth blocks already placed this scene, by exact
    /// key: identical blocks bind one offset.
    pub(super) depth_blocks: vitars_platform::fasthash::FxHashMap<DepthBlockKey, u64>,
    /// The offset each draw state already probed this
    /// scene, by state identity and bias tail: the
    /// block's head, pair and viewport verdict are the
    /// state's own, so a repeat at one tail spells the
    /// probed key whole and answers here instead of
    /// re-hashing its 28 words. A state or tail new to
    /// the scene probes the map above, which still
    /// dedups distinct states spelling one block.
    pub(super) depth_memo: Vec<(u64, [u32; 16], u64)>,
    /// The sampler place each state already probed
    /// this scene, by exact key: a repeat stamps that
    /// place's eviction tick and binds its sampler
    /// without re-hashing the key into the index.
    /// Places stand whole while a scene plans -
    /// eviction runs at a chain or scene begin, never
    /// mid-scene, and creation only appends - so a
    /// place named here names its sampler until the
    /// scene's plan ends, refusal included.
    pub(super) sampler_memo: Vec<(SamplerKey, usize)>,
    /// Pooled draw binding lists this scene's draws
    /// refill, taken from the spares at assembly and
    /// handed back with the draws' own lists when the
    /// submitted scene is absorbed; see
    /// [`PlanSpares::uniform_lists`].
    pub(super) uniform_lists: Vec<Vec<Binding>>,
    pub(super) texture_lists: Vec<Vec<PlannedTextureBind>>,
    pub(super) refill_lists: Vec<Vec<usize>>,
    pub(super) depth_dedup_hits: u64,
    pub(super) depth_dedup_bytes: u64,
    /// This scene's arena bytes by family; see
    /// [`ArenaBytes`]. Every placement counts through
    /// [`PlannedScene::arena_reserve`], so the total is
    /// the arena's length.
    pub(super) arena_bytes: ArenaBytes,
    /// Texture staging bytes planning itself produced:
    /// generated mip chains, half conversions and the
    /// dummy texel, packed in placement order. A plain
    /// copy of decoded texels is not among them - it
    /// stages direct, below - so this list holds only
    /// bytes no source allocation already carries.
    pub(super) staging: Vec<u8>,
    /// Logical staging length: every placed piece and
    /// its alignment padding, direct pieces included.
    /// Copy offsets, the staging buffer's size and the
    /// seed offset all name this, never `staging.len()`.
    pub(super) staging_len: usize,
    /// Every staging piece in placement order, for the
    /// submit write into the mapped staging buffer.
    pub(super) staging_writes: Vec<StagingWrite>,
}

/// One piece of a scene's texture staging: where it
/// lands in the staging buffer, and where its bytes
/// come from at submission.
pub(super) struct StagingWrite {
    pub(super) dst: usize,
    pub(super) source: StagingSource,
}

/// Where one staging piece's bytes live until the
/// submit write copies them into the mapped buffer.
pub(super) enum StagingSource {
    /// Bytes planning produced, in `PlannedScene::staging`.
    Filled(std::ops::Range<usize>),
    /// Decoded texels copied straight from their source
    /// allocation: planning records the piece and copies
    /// nothing, so the bytes cross host memory once -
    /// source to mapping - instead of twice through a
    /// staging vector beside the decode. The held
    /// handle keeps the source alive until submission,
    /// and the decode is already resident: the miss
    /// path judged its length before placing the piece.
    Direct(Texels, std::ops::Range<usize>),
}


/// The judged facts one scene's tail assembly spells
/// into a [`PlannedScene`]: everything `plan_scene`
/// decided gate by gate, before the derivations the
/// assembly itself owns - the scaled extent, what a
/// depth-only or scaled pass may read back and retain,
/// the colour range a depth-only pass does not write,
/// and the depth clear clamped into range. A wrong
/// arm among those is a wrong picture or a lost
/// surface whole: a scaled pass retained at the scaled
/// extent, a depth-only pass reading back a colour
/// attachment it never had, an empty scene retiring
/// the depth surfaces under its clear.
pub(super) struct SceneAssembly {
    pub(super) depth_only: bool,
    pub(super) depth_unused: bool,
    /// The guest extent, before `scale`.
    pub(super) guest_width: u32,
    pub(super) guest_height: u32,
    pub(super) scale: u32,
    pub(super) colour: ColourKind,
    pub(super) guest_format: u32,
    pub(super) depth_format: vk::Format,
    pub(super) samples: u32,
    pub(super) stored_width: u32,
    pub(super) stored_height: u32,
    pub(super) raw_msaa: bool,
    pub(super) expand: Option<usize>,
    pub(super) dest_input: bool,
    pub(super) start: ColourStart,
    pub(super) adopt_colour: bool,
    pub(super) adopt_depth: bool,
    /// The pass intent's readback and retention asks,
    /// before the depth-only and scale derivations.
    pub(super) readback: bool,
    pub(super) retain_colour: bool,
    pub(super) depth_load: Option<(DepthKey, vk::Image, vk::ImageView)>,
    pub(super) depth_store: Option<DepthKey>,
    pub(super) depth_sample_store: Option<DepthKey>,
    pub(super) stencil_addr: u32,
    pub(super) depth_store_sampleable: bool,
    pub(super) colour_addr: u32,
    /// The colour target's guest bytes, before the
    /// depth-only derivation zeroes the range.
    pub(super) colour_bytes: u64,
    pub(super) has_draws: bool,
    /// The guest depth clear, before clamping.
    pub(super) depth_clear: f32,
    pub(super) stencil_clear: u8,
    /// Arena bytes to reserve from the draws' uniform
    /// estimate, and the draw list's reserve.
    pub(super) arena_reserve: usize,
    pub(super) draw_count: usize,
}

impl PlannedScene {

    /// Assemble the planned scene from its judged
    /// facts, taking the scene buffers out of the
    /// spares pool and reserving the arena and draw
    /// list to the planner's estimates. Every counter
    /// and dedup map starts empty: the spares return
    /// cleared, and a stale count would name bytes
    /// this scene never placed.
    pub(super) fn assemble(facts: SceneAssembly, spares: &mut PlanSpares) -> Self {
        let mut arena = std::mem::take(&mut spares.arena);
        arena.reserve(facts.arena_reserve);
        let mut draws = std::mem::take(&mut spares.draws);
        draws.reserve(facts.draw_count);
        Self {
            depth_only: facts.depth_only,
            depth_unused: facts.depth_unused,
            width: facts.guest_width * facts.scale,
            height: facts.guest_height * facts.scale,
            scale: facts.scale,
            colour: facts.colour,
            guest_format: facts.guest_format,
            depth_format: facts.depth_format,
            samples: facts.samples,
            stored_width: facts.stored_width,
            stored_height: facts.stored_height,
            raw_msaa: facts.raw_msaa,
            expand: facts.expand,
            self_start: Vec::new(),
            dest_input: facts.dest_input,
            start: facts.start,
            adopt_colour: facts.adopt_colour,
            adopt_depth: facts.adopt_depth,
            // A scaled pass reads back whole - its
            // picture resolves to the guest extent on
            // the CPU - and retains nothing, so no
            // retained image names the scaled extent.
            // A depth-only pass has no colour to do
            // either with.
            readback: !facts.depth_only && (facts.readback || facts.scale > 1),
            retain_colour: !facts.depth_only && facts.retain_colour && facts.scale == 1,
            depth_load: facts.depth_load,
            depth_store: facts.depth_store,
            depth_sample_store: facts.depth_sample_store,
            stencil_addr: facts.stencil_addr,
            depth_store_sampleable: facts.depth_store_sampleable,
            colour_addr: facts.colour_addr,
            colour_range: if facts.depth_only {
                0
            } else {
                facts.colour_bytes
            },
            // A scene with no draws writes no colour
            // surface - its clear is a readback only -
            // so it retires nothing under it.
            writes_colour: !facts.depth_only && facts.has_draws,
            depth_clear: if facts.depth_clear.is_nan() {
                1.0
            } else {
                facts.depth_clear.clamp(0.0, 1.0)
            },
            stencil_clear: facts.stencil_clear,
            draws,
            textures: std::mem::take(&mut spares.textures),
            arena,
            geometry: std::mem::take(&mut spares.geometry),
            dynamic_packed: std::mem::take(&mut spares.dynamic_packed),
            dynamic_clamped: std::mem::take(&mut spares.dynamic_clamped),
            sa_banks: std::mem::take(&mut spares.sa_banks),
            sa_dedup_hits: 0,
            sa_dedup_bytes: 0,
            window_blocks: std::mem::take(&mut spares.window_blocks),
            window_buckets: std::mem::take(&mut spares.window_buckets),
            window_dedup_hits: 0,
            window_dedup_bytes: 0,
            window_fills: Vec::new(),
            depth_blocks: std::mem::take(&mut spares.depth_blocks),
            depth_memo: std::mem::take(&mut spares.depth_memo),
            sampler_memo: std::mem::take(&mut spares.sampler_memo),
            uniform_lists: std::mem::take(&mut spares.uniform_lists),
            texture_lists: std::mem::take(&mut spares.texture_lists),
            refill_lists: std::mem::take(&mut spares.refill_lists),
            depth_dedup_hits: 0,
            depth_dedup_bytes: 0,
            arena_bytes: ArenaBytes::default(),
            staging: std::mem::take(&mut spares.staging),
            staging_len: 0,
            staging_writes: std::mem::take(&mut spares.staging_writes),
        }
    }

    /// The staging offset a piece of `len` bytes takes
    /// at `align`, under the same planning budget the
    /// arena pushes refuse past. Alignment padding
    /// before the piece is logical only: no copy names
    /// it, so nothing writes it.
    fn staging_offset(&self, len: usize, align: usize) -> PlanResult<usize> {
        let offset = self.staging_len.next_multiple_of(align.max(1));
        let end = offset
            .checked_add(len)
            .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
        if end > 512 * 1024 * 1024 {
            return refuse(IneligibleReason::ResourceLimit);
        }
        Ok(offset)
    }

    fn staging_commit(&mut self, dst: usize, source: StagingSource, len: usize) -> u64 {
        self.staging_writes.push(StagingWrite { dst, source });
        self.staging_len = dst + len;
        dst as u64
    }

    /// Place bytes planning produced, copied into the
    /// filled staging list.
    pub(super) fn staging_push(&mut self, bytes: &[u8], align: usize) -> PlanResult<u64> {
        let dst = self.staging_offset(bytes.len(), align)?;
        let start = self.staging.len();
        self.staging.extend_from_slice(bytes);
        Ok(self.staging_commit(
            dst,
            StagingSource::Filled(start..self.staging.len()),
            bytes.len(),
        ))
    }

    /// Place a plain copy of decoded texels direct from
    /// their source: no planning copy at all, the one
    /// copy is the submit write into the mapping.
    pub(super) fn staging_direct(
        &mut self,
        source: Texels,
        range: std::ops::Range<usize>,
        align: usize,
    ) -> PlanResult<u64> {
        debug_assert!(range.end <= source.len());
        let dst = self.staging_offset(range.len(), align)?;
        let len = range.len();
        Ok(self.staging_commit(dst, StagingSource::Direct(source, range), len))
    }

    /// Place `len` bytes `fill` writes in place in the
    /// filled staging list, with no zero-fill under them.
    ///
    /// # Safety
    ///
    /// `fill` must write every byte of the slice it is
    /// given and read none of it, as
    /// [`arena_reserve_filled`] requires.
    pub(super) unsafe fn staging_filled(
        &mut self,
        len: usize,
        align: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> PlanResult<u64> {
        let dst = self.staging_offset(len, align)?;
        let start = self.staging.len();
        // SAFETY: the caller's contract, forwarded.
        unsafe { arena_reserve_filled(&mut self.staging, len, 1, fill)? };
        Ok(self.staging_commit(
            dst,
            StagingSource::Filled(start..self.staging.len()),
            len,
        ))
    }

    /// Place whatever `build` appends to the filled
    /// staging list - a generated mip chain, built in
    /// place - at `align`. The caller priced the build
    /// against the planning budget before running it.
    pub(super) fn staging_built(
        &mut self,
        align: usize,
        build: impl FnOnce(&mut Vec<u8>),
    ) -> u64 {
        let dst = self.staging_len.next_multiple_of(align.max(1));
        let start = self.staging.len();
        build(&mut self.staging);
        let len = self.staging.len() - start;
        debug_assert!(dst + len <= 512 * 1024 * 1024);
        self.staging_commit(dst, StagingSource::Filled(start..self.staging.len()), len)
    }
}

/// The offscreen render passes for one depth format and sample
/// count, by colour load, depth load and depth store: colour
/// clears for a new target image and loads for a pass composing
/// onto an earlier one, depth-stencil clears or loads the
/// retained surface a FORCE_LOAD names, and stores only when a
/// FORCE_STORE copy follows, so a pass that discards its depth
/// never pays the tile writeback a store forces. All eight are
/// compatible render passes - same attachments and subpass,
/// differing only in load and store operations and initial
/// layouts, which compatibility ignores - so one pipeline cache
/// serves them all, planned against the clear variant. A
/// multisampled set carries a third attachment the colour
/// resolves into; its sample count makes it incompatible with
/// the single-sample set, so pipelines name their count and
/// each set is kept beside the others. Each pass is created on
/// first use.
pub(super) struct RenderPasses {
    pub(super) depth_format: vk::Format,
    pub(super) colour: ColourKind,
    pub(super) samples: u32,
    /// The set's passes carry the depth-stencil
    /// attachment alone; `colour` is then a dummy
    /// spelling no attachment names.
    pub(super) depth_only: bool,
    /// The set's passes carry no depth attachment.
    pub(super) depthless: bool,
    pub(super) passes: [[[[[[Option<vk::RenderPass>; 2]; 2]; 2]; 2]; 2]; 2],
}

impl RenderPasses {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every pass
        // was created on it by `render_pass`.
        unsafe {
            for pass in self
                .passes
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
                .flatten()
            {
                device.destroy_render_pass(*pass, None);
            }
        }
    }
}

/// The three per-draw plan families timed inside
/// `plan_draw`; everything else plan does is the rest.
#[derive(Clone, Copy, Default)]
pub(super) struct PlanSplit {
    pub(super) pipeline: std::time::Duration,
    pub(super) geometry: std::time::Duration,
    pub(super) texture: std::time::Duration,
}

/// The four submit families timed inside `submit_scene`:
/// descriptor set planning, descriptor allocation and
/// update with their info and write lists, the mapped
/// upload copies (arena, texture staging and seed), and
/// command recording. Everything else submit does is the
/// rest.
#[derive(Clone, Copy, Default)]
pub(super) struct SubmitSplit {
    pub(super) set_plan: std::time::Duration,
    pub(super) alloc_update: std::time::Duration,
    pub(super) arena_write: std::time::Duration,
    pub(super) record: std::time::Duration,
}

/// Guest pipeline lookups split by outcome and by where a
/// miss spent its time: pipeline-cache hits against
/// misses, SPIR-V words served from the shared cache
/// against fresh translations, and the translation
/// (clip fixup, hoist, naga, destination rewrite) against
/// the driver's own layout, module and pipeline creation.
/// Cumulative and differenced per chain for the timing
/// line, so a chain whose pipe time stands up names
/// whether it is lookup churn, translation or the driver.
#[derive(Clone, Copy, Default)]
pub(super) struct PipeStats {
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) spirv_hits: u64,
    pub(super) spirv_new: u64,
    pub(super) naga: std::time::Duration,
    pub(super) driver_create: std::time::Duration,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window-block map hashes with Fx, never
    /// SipHash: one integer key probed once a window
    /// binding, 103-117 dedup hits a chain on the
    /// phone beside the misses that placed them.
    #[test]
    fn window_block_map_hashes_with_fx() {
        use std::any::TypeId;
        fn type_id_of<T: 'static>(_: &T) -> TypeId {
            TypeId::of::<T>()
        }
        assert_eq!(
            type_id_of(PlanSpares::default().window_blocks.hasher()),
            TypeId::of::<std::hash::BuildHasherDefault<vitars_platform::fasthash::FxHasher>>(),
            "window-block map hasher"
        );
    }

    /// A submitted scene's draws hand their binding
    /// lists back pooled and cleared, beside whatever
    /// the scene never spent, and the next scene takes
    /// the pools whole: planning allocated a uniforms
    /// list a draw and a textures list a textured draw
    /// - 296 and 144 a chain in the measured shape -
    /// and absorbing the scene freed every one with
    /// the draws it cleared. A list that never
    /// allocated pools nothing.
    #[test]
    fn absorb_scene_pools_draw_lists_for_the_next_scene() {
        fn draw(
            uniforms: Vec<Binding>,
            textures: Vec<PlannedTextureBind>,
            self_refills: Vec<usize>,
        ) -> PlannedDraw {
            PlannedDraw {
                pipeline: 0,
                vertex_buffer: None,
                vertex_offset: 0,
                packed_stride: 0,
                index_buffer: None,
                index_offset: 0,
                index_count: 0,
                index_type: vk::IndexType::UINT16,
                uniforms,
                textures,
                viewport: vk::Viewport::default(),
                scissor: vk::Rect2D::default(),
                stencil_refs: StencilRefs { front: 0, back: 0 },
                depth_block_offset: 0,
                pair_key: 0,
                viewport_enabled: false,
                needs_dest: false,
                self_refills,
            }
        }
        let mut spares = PlanSpares::default();
        spares.uniform_lists.push(Vec::with_capacity(5));
        let leftover = spares.uniform_lists[0].as_ptr();
        let mut planned = PlannedScene::assemble(assembly(), &mut spares);
        assert_eq!(planned.uniform_lists.len(), 1, "assembly takes the pool");
        assert!(spares.uniform_lists.is_empty());
        let mut uniforms = Vec::with_capacity(5);
        uniforms.push(Binding {
            set: 3,
            binding: 0,
            offset: 64,
            range: 112,
            ty: vk::DescriptorType::UNIFORM_BUFFER,
        });
        let uniforms_ptr = uniforms.as_ptr();
        let textures = vec![PlannedTextureBind {
            binding: 0,
            texture: 7,
            sampler: vk::Sampler::null(),
        }];
        let textures_ptr = textures.as_ptr();
        let refills = vec![3usize];
        let refills_ptr = refills.as_ptr();
        planned.draws.push(draw(uniforms, textures, refills));
        planned.draws.push(draw(Vec::new(), Vec::new(), Vec::new()));
        spares.absorb_scene(&mut planned);
        assert!(planned.draws.is_empty() && spares.draws.is_empty());
        assert!(
            planned.uniform_lists.is_empty()
                && planned.texture_lists.is_empty()
                && planned.refill_lists.is_empty(),
            "the scene hands its pools back whole"
        );
        let pooled: Vec<_> = spares
            .uniform_lists
            .iter()
            .map(|list| list.as_ptr())
            .collect();
        assert_eq!(pooled.len(), 2, "leftover and the draw's list pool");
        assert!(pooled.contains(&leftover) && pooled.contains(&uniforms_ptr));
        assert!(
            spares
                .uniform_lists
                .iter()
                .all(|list| list.is_empty() && list.capacity() >= 5),
            "pooled uniforms stand cleared at their capacity"
        );
        assert_eq!(spares.texture_lists.len(), 1);
        assert_eq!(spares.texture_lists[0].as_ptr(), textures_ptr);
        assert!(spares.texture_lists[0].is_empty());
        assert_eq!(spares.refill_lists.len(), 1);
        assert_eq!(spares.refill_lists[0].as_ptr(), refills_ptr);
        assert!(spares.refill_lists[0].is_empty());
        let planned = PlannedScene::assemble(assembly(), &mut spares);
        assert_eq!(planned.uniform_lists.len(), 2, "next scene takes the pool");
        assert_eq!(planned.texture_lists.len(), 1);
        assert_eq!(planned.refill_lists.len(), 1);
    }

    fn assembly() -> SceneAssembly {
        SceneAssembly {
            depth_only: false,
            depth_unused: false,
            guest_width: 960,
            guest_height: 544,
            scale: 1,
            colour: ColourKind::Unorm8,
            guest_format: 0,
            depth_format: vk::Format::D24_UNORM_S8_UINT,
            samples: 1,
            stored_width: 960,
            stored_height: 544,
            raw_msaa: false,
            expand: None,
            dest_input: false,
            start: ColourStart::Clear([0.0; 4]),
            adopt_colour: false,
            adopt_depth: false,
            readback: false,
            retain_colour: false,
            depth_load: None,
            depth_store: None,
            depth_sample_store: None,
            stencil_addr: 0,
            depth_store_sampleable: false,
            colour_addr: 0x1000,
            colour_bytes: 960 * 544 * 4,
            has_draws: true,
            depth_clear: 0.5,
            stencil_clear: 0,
            arena_reserve: 0,
            draw_count: 0,
        }
    }

    #[test]
    fn assembly_derives_extent_readback_and_retention() {
        let mut spares = PlanSpares::default();
        // Native, asked for both: both stand.
        let mut facts = assembly();
        facts.readback = true;
        facts.retain_colour = true;
        let planned = PlannedScene::assemble(facts, &mut spares);
        assert_eq!((planned.width, planned.height), (960, 544));
        assert!(planned.readback && planned.retain_colour);
        assert_eq!(planned.colour_range, 960 * 544 * 4);
        assert!(planned.writes_colour);
        // Scaled: the extent doubles, readback is
        // forced even unasked, and retention is
        // refused even asked - no retained image may
        // name the scaled extent.
        let mut facts = assembly();
        facts.scale = 2;
        facts.retain_colour = true;
        let planned = PlannedScene::assemble(facts, &mut spares);
        assert_eq!((planned.width, planned.height), (1920, 1088));
        assert!(planned.readback, "a scaled pass reads back whole");
        assert!(!planned.retain_colour);
        // Depth-only: no colour attachment, so no
        // readback, no retention, no colour range and
        // no colour written, whatever was asked.
        let mut facts = assembly();
        facts.depth_only = true;
        facts.readback = true;
        facts.retain_colour = true;
        let planned = PlannedScene::assemble(facts, &mut spares);
        assert!(!planned.readback && !planned.retain_colour);
        assert_eq!(planned.colour_range, 0);
        assert!(!planned.writes_colour);
        // An empty colour scene writes no surface: its
        // clear retires nothing under it.
        let mut facts = assembly();
        facts.has_draws = false;
        let planned = PlannedScene::assemble(facts, &mut spares);
        assert!(!planned.writes_colour);
        assert_eq!(planned.colour_range, 960 * 544 * 4);
    }

    #[test]
    fn assembly_clamps_the_depth_clear() {
        let mut spares = PlanSpares::default();
        for (guest, planned_clear) in [
            (f32::NAN, 1.0),
            (-0.25, 0.0),
            (0.5, 0.5),
            (1.0, 1.0),
            (2.0, 1.0),
        ] {
            let mut facts = assembly();
            facts.depth_clear = guest;
            let planned = PlannedScene::assemble(facts, &mut spares);
            assert_eq!(planned.depth_clear, planned_clear, "guest clear {guest}");
        }
    }

    #[test]
    fn assembly_drains_spares_and_reserves() {
        let mut spares = PlanSpares::default();
        spares.arena.reserve(4096);
        let mut facts = assembly();
        facts.arena_reserve = 8192;
        facts.draw_count = 64;
        let planned = PlannedScene::assemble(facts, &mut spares);
        // The spare moves into the scene, reserved to
        // the estimate; growing past the spare may
        // reallocate, so capacity and emptiness are
        // the contract, never the pointer. The pool
        // keeps the empty spelling for the next scene.
        assert!(planned.arena.is_empty());
        assert!(planned.arena.capacity() >= 8192);
        assert!(planned.draws.capacity() >= 64);
        assert!(spares.arena.is_empty() && spares.draws.is_empty());
        assert!(planned.textures.is_empty() && planned.geometry.is_empty());
        assert_eq!(planned.sa_dedup_hits + planned.sa_dedup_bytes, 0);
        assert_eq!(planned.window_dedup_hits + planned.window_dedup_bytes, 0);
        assert_eq!(planned.depth_dedup_hits + planned.depth_dedup_bytes, 0);
        assert_eq!(planned.arena_bytes.total(), 0);
        assert_eq!(planned.staging_len, 0);
    }
}
