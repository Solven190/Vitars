//! Renderer construction and the entry points a caller
//! draws through: one scene, a whole chain, or a chain
//! submitted and finished later.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::descriptor_plan::SetPlanSpares;
use super::driver_cache::create_driver_cache;
use super::pipeline_cache::PipelineCache;
use super::refusal::IneligibleReason;
use super::refusal::record_refusal;
use super::scene_aux::AuxShared;
use super::scene_chain_pending::ChainSubmission;
use super::scene_clip_verdict::ClipVerdict;
use super::scene_convert_support::convert_support;
use super::scene_depth_store::DepthStore;
use super::scene_draw_state::DrawStateCache;
use super::scene_gates::PlanError;
use super::scene_live_state::Graveyard;
use super::scene_plan::ColourStart;
use super::scene_plan::PassIntent;
use super::scene_plan::PlanSplit;
use super::scene_plan::SubmitSplit;
use super::scene_plan::WindowFills;
use super::scene_plan_shape::stored_extent;
use super::scene_plan_spares::PlanSpares;
use super::scene_plan_surface::DirectBinds;
use super::scene_readback::ReadbackPool;
use super::scene_renderer::ChainTiming;
use super::scene_renderer::GxmChainOutcome;
use super::scene_renderer::GxmSceneOutcome;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::InFlight;
use super::scene_resources::SubmitSpares;
use super::scene_retained_targets::RetainedTargets;
use super::scene_shape_detail::note_once;
use super::scene_state::GxmState;
use super::scene_vertex_cache::VertexCache;
use super::texture_cache::TEXTURE_CACHE_CAP_BYTES;
use super::texture_cache::TextureCache;
use super::translate::ColourKind;
use vitars_platform::gpu::RenderScene;

impl GxmSceneRenderer {
    pub fn new(device: &Device) -> Self {
        Self::build(device, None)
    }

    /// A renderer whose driver pipeline cache persists in
    /// `cache_dir` across launches: loaded as initial data
    /// here, written back as pipelines accumulate and at
    /// drop. See `driver_cache` for the header validation
    /// and atomic save.
    pub fn with_cache_dir(device: &Device, cache_dir: &std::path::Path) -> Self {
        Self::build(device, Some(cache_dir))
    }

    fn build(device: &Device, cache_dir: Option<&std::path::Path>) -> Self {
        let (pipeline_cache, driver_cache) = create_driver_cache(
            device.handle(),
            device.pipeline_cache_identity(),
            cache_dir,
        );
        Self {
            state: GxmState {
                device: device.handle().clone(),
                pipeline: PipelineCache::new(pipeline_cache, driver_cache),
                samplers: Vec::new(),
                sampler_index: vitars_platform::fasthash::FxHashMap::default(),
                cache_tick: 0,
                pipelines_created: 0,
                samplers_created: 0,
                passes_created: 0,
                resources_created: 0,
                depth_images_created: 0,
                indexed_index_checked: 0,
                indexed_index_refused: 0,
                mirror_clamp_exact: 0,
                mirror_clamp_fallback: 0,
                texture_hits: 0,
                texture_misses: 0,
                texture_upload_bytes: 0,
                plan_split: PlanSplit::default(),
                draw_state_hits: 0,
                draw_state_misses: 0,
                draw_states: DrawStateCache::default(),
                submit_split: SubmitSplit::default(),
                set_plan_spares: SetPlanSpares::default(),
                submit_spares: SubmitSpares::default(),
                render_passes: Vec::new(),
                seed_pipelines: Vec::new(),
                alpha_fix: None,
                clip: ClipVerdict::new(),
                retained: RetainedTargets::new(),
                depth: DepthStore::new(),
                pending_depth: DepthStore::new(),
                sampled_depth: DepthStore::new(),
                aux: std::cell::RefCell::new(AuxShared::default()),
                depth_converts: Vec::new(),
                colour_converts: Vec::new(),
                guest_decodes: Vec::new(),
                guest_encodes: Vec::new(),
                plane_patches: Vec::new(),
                expands: Vec::new(),
                textures: TextureCache::new(TEXTURE_CACHE_CAP_BYTES),
                vertices: VertexCache::new(),
                spares: PlanSpares::default(),
                readback: std::cell::RefCell::new(ReadbackPool::new()),
            },
            pooled: Vec::new(),
            colour_pool: Vec::new(),
            depth_pool: Vec::new(),
            convert_pool: Vec::new(),
            graveyard: Graveyard::default(),
            convert_support: {
                let support = convert_support(device);
                note_once(format!(
                    "conversion support shader {} byte {} lane {} decode {} range {} raw-encode {}",
                    support.shader,
                    support.byte,
                    support.byte_lane,
                    support.byte_decode,
                    support.byte_decode_range,
                    support.byte_encode_raw
                ));
                support
            },
            chain_timing: ChainTiming::default(),
            identity_seen: vitars_platform::gpu::texture_identity_counts(),
            plan_time: std::time::Duration::ZERO,
            submit_time: std::time::Duration::ZERO,
            chain_pending: false,
            chains_submitted: 0,
        }
    }

    /// How many pipelines the cache holds; a second scene over the
    /// same pairs must not grow it.
    pub fn cached_pipelines(&self) -> usize {
        self.state.pipeline.len()
    }

    /// Persisted driver-cache bytes loaded at creation;
    /// zero where no cache directory, no file, or a file
    /// whose header named another device.
    #[cfg(test)]
    pub(crate) fn driver_cache_loaded_bytes(&self) -> usize {
        self.state.pipeline.driver_loaded_bytes()
    }

    /// Draw one scene into an offscreen target at its own extent,
    /// cleared to `clear`, and read the target back. An ineligible
    /// scene draws nothing and names why. Colour always clears
    /// here and is not retained; depth-stencil follows the
    /// scene's hand-off bits: a FORCE_LOAD starts from the
    /// retained surface it names, clearing when none is held,
    /// and a FORCE_STORE commits its surface for a later load,
    /// in this renderer only - guest memory is neither read nor
    /// written. A scene sampling a retained depth or stencil
    /// plane by its exact descriptor samples that surface
    /// converted; sampling its own depth target refuses, as
    /// nothing retained answers for the pass in flight. A scene
    /// with no draws is exactly its clear
    /// readback and neither loads nor stores depth nor disturbs
    /// a retained surface, as an empty pass produces no pass on
    /// the wgpu chain; a scene whose draws all skip still loads
    /// and stores depth as named, as its pass there does, while
    /// its colour is the clear. A drawn scene's colour and
    /// depth writes retire retained surfaces of the other kind
    /// they overlap. A refused or failed scene invalidates the
    /// surfaces it names, as a refused chain does, because
    /// another writer draws it instead.
    pub fn draw_scene(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        clear: [f32; 4],
    ) -> Result<GxmSceneOutcome, VulkanError> {
        if self.chain_pending {
            return Err(VulkanError::InvalidDraw(
                "scene drawn while a submitted chain is unfinished",
            ));
        }
        // No chain is in flight at a scene begin, so the
        // graveyard empties and a full pipeline or sampler
        // cache evicts its coldest here instead of mid-chain.
        self.flush_graveyard();
        self.state.textures.begin_chain();
        if let Err(error) = self.evict_full_caches(device) {
            self.invalidate_chain(std::slice::from_ref(scene));
            return Err(error);
        }
        self.state.save_driver_cache_if_due();
        self.begin_depth_frame();
        match self.draw_scene_from(
            device,
            scene,
            ColourStart::Clear(clear),
            PassIntent {
                retain_depth_sample: false,
                readback: true,
                retain_colour: false,
                adopt_colour: false,
                scale: 1,
            },
        ) {
            Ok(outcome @ GxmSceneOutcome::Drawn(_)) => {
                self.commit_pending_depth();
                Ok(outcome)
            }
            Ok(outcome @ GxmSceneOutcome::Ineligible(_)) => {
                self.invalidate_chain(std::slice::from_ref(scene));
                Ok(outcome)
            }
            Err(error) => {
                self.invalidate_chain(std::slice::from_ref(scene));
                Err(error)
            }
        }
    }

    /// `draw_scene` from a named colour start: the chain's
    /// composition pass loads its target's earlier image
    /// instead of clearing it, on the GPU where the image
    /// spells it exactly.
    pub(crate) fn draw_scene_from(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        intent: PassIntent,
    ) -> Result<GxmSceneOutcome, VulkanError> {
        match self.submit_scene_from(
            device,
            scene,
            start,
            intent,
            &DirectBinds::new(),
            &WindowFills::new(),
        )? {
            Ok(flight) => Ok(GxmSceneOutcome::Drawn(
                self.finish_scene(device, flight, false)?.0,
            )),
            Err(reason) => Ok(GxmSceneOutcome::Ineligible(reason)),
        }
    }

    /// `draw_scene_from` up to submission: plan and submit,
    /// leaving the fence to the caller. The chain submits
    /// independent passes back to back and waits them
    /// together; a single scene finishes at once above.
    pub(crate) fn submit_scene_from(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        pass_intent: PassIntent,
        direct: &DirectBinds,
        window_fills: &WindowFills,
    ) -> Result<Result<InFlight, IneligibleReason>, VulkanError> {
        if let ColourStart::Clear(clear) = &start
            && !clear.iter().all(|channel| channel.is_finite())
        {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        let whole = match &start {
            ColourStart::Clear(_) => true,
            ColourStart::LoadCpu(pixels) => scene.target.as_ref().is_some_and(|target| {
                let (stored_width, stored_height) = stored_extent(target);
                (stored_width as usize)
                    .checked_mul(stored_height as usize)
                    .and_then(|texels| texels.checked_mul(ColourKind::of(target).bytes_per_texel()))
                    .is_some_and(|bytes| bytes == pixels.len())
            }),
            ColourStart::LoadGpu(colour) => scene.target.as_ref().is_some_and(|target| {
                let (stored_width, stored_height) = stored_extent(target);
                colour.width == stored_width
                    && colour.height == stored_height
                    && colour.kind == ColourKind::of(target)
            }),
            // Judged whole against the target at chain
            // start: its extent is the descriptor's.
            ColourStart::LoadSeed(_) => scene.target.is_some(),
        };
        if !whole {
            return Err(VulkanError::InvalidDraw(
                "loaded colour image does not match the target extent",
            ));
        }
        if self.state.device.handle() != device.handle().handle() {
            return Err(VulkanError::InvalidDraw(
                "scene renderer caches belong to another Vulkan device",
            ));
        }
        let plan_started = std::time::Instant::now();
        let planned = match self.plan_scene(device, scene, start, pass_intent, direct, window_fills)
        {
            Ok(planned) => planned,
            Err(PlanError::Ineligible(reason)) => {
                self.plan_time += plan_started.elapsed();
                return Ok(Err(reason));
            }
            Err(PlanError::Vulkan(error)) => {
                self.plan_time += plan_started.elapsed();
                return Err(error);
            }
        };
        self.plan_time += plan_started.elapsed();
        let submit_started = std::time::Instant::now();
        let flight = self.submit_scene(device, planned);
        self.submit_time += submit_started.elapsed();
        Ok(Ok(flight?))
    }

    /// Draw a whole frame chain in submission order. A target's
    /// first pass loads the image earlier frames left in it,
    /// clearing only a new image - transparent black for an
    /// intermediate image, `clear` for the image the frame finally
    /// presents -
    /// and a later pass into that exact target again composes onto
    /// the image already there. Depth and stencil clear per scene
    /// unless the scene's hand-off bits say otherwise, as on the
    /// wgpu chain: a FORCE_STORE pass leaves its depth-stencil
    /// retained under its depth address and extent, visible to a
    /// FORCE_LOAD pass later in the same chain and committed
    /// across frames only when the whole chain drew, and a load
    /// with nothing retained starts cleared. A colour write and
    /// a depth store retire older retained surfaces of the
    /// other kind their guest ranges overlap, within the chain
    /// and at commit alike, so a later pass never loads a
    /// surface an earlier write replaced. A pass sampling an
    /// earlier target by its guest address samples its
    /// retained GPU image where the descriptor is exact, and
    /// otherwise the overlay of the live surfaces in pass
    /// order - a later surface overwrites its tight rows,
    /// earlier bytes remain elsewhere - never the stale
    /// guest bytes, and a pass
    /// sampling an earlier depth or
    /// stencil plane by its exact descriptor samples that
    /// surface converted to the declared format: the writer
    /// retains its depth-stencil for the chain when a later
    /// pass names it, stored or not, and a surface an earlier
    /// frame stored answers a sample in this one. The chain is
    /// strict: no inexact plane sample, and every drawn scene
    /// eligible whole, or nothing is handed back. A pass
    /// [`chain_pass`] skips exactly - empty, no effective draw
    /// with no depth side effect, or drawing into no named
    /// surface with none either - contributes nothing and
    /// returns no entry; a trailing skipped pass presents
    /// the last drawn pass only where it paints nothing and
    /// names that same surface or no surface, and a pass
    /// no exact skip
    /// serves refuses whole by class. One entry per drawn
    /// scene is returned, so a composed target appears once
    /// per pass into it; only its latest entry is its final
    /// image.
    pub fn draw_chain(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<GxmChainOutcome, VulkanError> {
        match self.submit_chain(device, scenes, clear, depth_writeback_texels)? {
            ChainSubmission::Drawn(pending) => Ok(GxmChainOutcome::Drawn(
                self.finish_chain(device, pending, false)?,
            )),
            ChainSubmission::Ineligible(reason) => Ok(GxmChainOutcome::Ineligible(reason)),
        }
    }

    /// `draw_chain` up to submission: every pass recorded
    /// and submitted, the fence wait, readbacks and commit
    /// left to [`Self::finish_chain`]. The caller may hold
    /// a deferrable chain across the guest's next frame so
    /// the GPU work overlaps it, presenting the predicted
    /// final image meanwhile; a chain the gate refuses
    /// finishes at once, exactly as `draw_chain` always
    /// has. One chain may be unfinished at a time: a
    /// second submit, or a scene draw, refuses until the
    /// held chain finishes, because the surface stores,
    /// caches and graveyard are one chain's state.
    pub fn submit_chain(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<ChainSubmission, VulkanError> {
        let outcome = self.submit_chain_inner(device, scenes, clear, depth_writeback_texels);
        // Counted at the one funnel every refusal
        // returns through, for the timing line.
        if let Ok(ChainSubmission::Ineligible(reason)) = &outcome {
            record_refusal(&mut self.chain_timing.refusals, *reason);
        }
        outcome
    }
}
