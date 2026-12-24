//! Drawing one scene and whole chains: entry points, retained
//! depth hand-off, readbacks, render passes and sampler/seed caches.

use super::*;

/// The attachments one offscreen pass spells, in
/// framebuffer order: colour, depth-stencil, and the
/// multisample resolve target. A depth-only pass carries
/// the depth-stencil attachment alone; a depthless pass
/// (no reader touches depth) carries no depth attachment
/// at all, and a colour store no reader touches discards
/// instead of storing, the resolve target included. A
/// multisampled colour attachment discards its samples
/// unless `preserve` keeps them for a split or an
/// expansion, whatever the resolve store does.
#[allow(clippy::too_many_arguments)]
pub(super) fn pass_attachments(
    depth_format: vk::Format,
    colour: ColourKind,
    samples: u32,
    load_colour: bool,
    load_depth: bool,
    store_depth: bool,
    preserve: bool,
    depth_only: bool,
    depthless: bool,
    store_colour: bool,
) -> Vec<vk::AttachmentDescription> {
    let load_or_clear = |load: bool| {
        if load {
            vk::AttachmentLoadOp::LOAD
        } else {
            vk::AttachmentLoadOp::CLEAR
        }
    };
    let multisampled = samples > 1;
    let mut attachments = Vec::new();
    if !depth_only {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(colour.format())
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_colour))
                .store_op(
                    if (multisampled && preserve) || (!multisampled && store_colour) {
                        vk::AttachmentStoreOp::STORE
                    } else {
                        vk::AttachmentStoreOp::DONT_CARE
                    },
                )
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(if load_colour {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        );
    }
    if !depthless {
        attachments.push(
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_depth))
                .store_op(if store_depth || preserve {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(load_or_clear(load_depth))
                .stencil_store_op(if store_depth || preserve {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .initial_layout(if load_depth {
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        );
    }
    if multisampled && !depth_only {
        // The resolve target: the single-sample image. The
        // resolve overwrites every texel, so nothing loads
        // into it; it stores only where a reader touches
        // the stored colour, and rests in attachment
        // layout for the readback barrier either way.
        attachments.push(
            vk::AttachmentDescription::default()
                .format(colour.format())
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(if store_colour {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                })
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        );
    }
    attachments
}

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
        let (pipeline_cache, driver_cache) = create_driver_cache(device, cache_dir);
        Self {
            state: GxmState {
                device: device.handle().clone(),
                pipelines: Vec::new(),
                layout_epoch: 0,
                pipeline_index: HashMap::with_capacity(128),
                samplers: HashMap::new(),
                cache_tick: 0,
                pipelines_created: 0,
                samplers_created: 0,
                passes_created: 0,
                resources_created: 0,
                depth_images_created: 0,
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
                pipe_stats: PipeStats::default(),
                spirv_cache: Vec::new(),
                render_passes: Vec::new(),
                seed_pipelines: Vec::new(),
                alpha_fix: None,
                clip: ClipVerdict::new(),
                retained: RetainedTargets::new(),
                depth: DepthStore::new(),
                pending_depth: DepthStore::new(),
                sampled_depth: DepthStore::new(),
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
                pipeline_cache,
                driver_cache,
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
        self.state.pipelines.len()
    }

    /// Persisted driver-cache bytes loaded at creation;
    /// zero where no cache directory, no file, or a file
    /// whose header named another device.
    #[cfg(test)]
    pub(crate) fn driver_cache_loaded_bytes(&self) -> usize {
        self.state
            .driver_cache
            .as_ref()
            .map_or(0, DriverCacheStore::loaded_bytes)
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

    /// Age the retained depth surfaces into a new frame and drop
    /// any pending store a previous chain left behind: pending
    /// state belongs to one chain, and a survivor would be a
    /// store no drawn frame committed.
    pub(super) fn begin_depth_frame(&mut self) {
        let device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, device.clone());
        self.state.depth.begin_frame(&mut destroy);
        debug_assert!(self.state.pending_depth.entries.is_empty());
        self.state.pending_depth.discard(&mut destroy);
        debug_assert!(self.state.sampled_depth.entries.is_empty());
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Commit the pending depth stores of a chain that drew
    /// whole, in pass order and under the cap, retiring the
    /// retained colour each store overwrites. Surfaces kept
    /// only for a sample in the chain end with it: the guest
    /// never stored them, so no later frame may load or sample
    /// them as its own.
    pub(super) fn commit_pending_depth(&mut self) {
        self.commit_pending_depth_keeping(None);
    }

    /// As `commit_pending_depth`, sparing the retained
    /// final composite at `keep_colour_addr` from the
    /// depth store that aliases it.
    pub(super) fn commit_pending_depth_keeping(&mut self, keep_colour_addr: Option<u32>) {
        let device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, device.clone());
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        commit_depth(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.retained,
            keep_colour_addr,
            &mut destroy,
            &mut destroy_colour,
        );
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Read one staged or committed depth-stencil surface back
    /// in guest plane form, before commit so the retained cap
    /// can never evict it under the readback. `None` when no
    /// store holds it - a later write in the chain retired
    /// it - or
    /// the device format cannot carry a plane the guest named:
    /// writing half a surface would leave the other plane
    /// stale beside fresh bytes, so the whole writeback is
    /// held back instead.
    pub(super) fn read_depth_writeback(
        &mut self,
        device: &Device,
        plan: DepthWritebackPlan,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        // The retained key names the raster extent and
        // count; the plan names the stored grid they hold.
        let (scale_x, scale_y) = sample_scale_for_count(plan.samples);
        let Some((key, image)) = self
            .state
            .pending_depth
            .entries
            .iter()
            .chain(self.state.depth.entries.iter())
            .find(|(key, entry)| {
                key.0 == plan.depth_addr
                    && key.1 == plan.width / scale_x
                    && key.2 == plan.height / scale_y
                    && key.4 == plan.samples
                    && (!plan.write_stencil
                        || plan.guest_format == 0x0126_6000
                        || entry.stencil_addr == plan.stencil_addr)
            })
            .map(|(key, entry)| (*key, entry.payload.image))
        else {
            return Ok(None);
        };
        let format = vk::Format::from_raw(key.3);
        if plan.write_stencil && !has_stencil(format) {
            return Ok(None);
        }
        if plan.samples > 1 {
            return self.read_msaa_depth_writeback(device, plan, image, format);
        }
        let Some((depth, stencil)) = read_depth_image_guest(
            &mut self.state.readback.borrow_mut(),
            device,
            image,
            format,
            plan.width,
            plan.height,
            plan.guest_format,
            plan.write_depth,
            plan.write_stencil,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(GxmDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 { 2 } else { 4 },
            depth,
            stencil,
        }))
    }
    /// `draw_scene` from a named colour start: the chain's
    /// composition pass loads its target's earlier image
    /// instead of clearing it, on the GPU where the image
    /// spells it exactly.
    pub(super) fn draw_scene_from(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        start: ColourStart,
        intent: PassIntent,
    ) -> Result<GxmSceneOutcome, VulkanError> {
        match self.submit_scene_from(device, scene, start, intent, &DirectBinds::new(), &WindowFills::new())? {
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
    pub(super) fn submit_scene_from(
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
                    .and_then(|texels|
                        texels.checked_mul(ColourKind::of(target).bytes_per_texel())
                    )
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
        let planned = match self.plan_scene(device, scene, start, pass_intent, direct, window_fills) {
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
        if let Ok(ChainSubmission::Ineligible(reason)) = &outcome
            && let Some(slot) = self.chain_timing.refusals.get_mut(reason.index())
        {
            *slot += 1;
        }
        outcome
    }

    fn submit_chain_inner(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<ChainSubmission, VulkanError> {
        let submit_started = std::time::Instant::now();
        let retained_scans_before = self.state.retained.scans;
        if self.chain_pending {
            return Err(VulkanError::InvalidDraw(
                "chain submitted while the previous chain is unfinished",
            ));
        }
        // No chain is in flight at a chain begin, so the
        // graveyard empties and a full pipeline or sampler
        // cache evicts its coldest here instead of mid-chain.
        self.flush_graveyard();
        self.state.textures.begin_chain();
        if let Err(error) = self.evict_full_caches(device) {
            self.invalidate_chain(scenes);
            return Err(error);
        }
        self.state.save_driver_cache_if_due();
        {
            let device_handle = self.state.device.clone();
            let mut destroy_colour =
                colour_recycler(&mut self.colour_pool, device_handle.clone());
            self.state.retained.begin_frame(&mut destroy_colour);
            // The previous chain drained before returning,
            // so no submission can still name a resident
            // geometry buffer a cache clear retired.
            self.state.vertices.destroy_retired(&device_handle);
        }
        self.begin_depth_frame();
        // Skip the passes no side effect makes load-bearing
        // (see `chain_pass`), as on the wgpu chain, where a
        // measured title's every frame opens with such a
        // pass. A pass no exact skip serves refuses whole
        // by class with its values, wherever it sits.
        let named = scenes;
        // The depth-sample and colour-read judgements scan
        // every binding, so they run only where a pass
        // could flip under them: a skip or a refusal class
        // either judgement can move, which needs draws to
        // read a clear or a plane a sample can name. The
        // steady all-drawn chain pays the disposition scan
        // alone.
        let mut passes: Vec<ChainPass> = named
            .iter()
            .map(|scene| chain_pass(scene, false, false))
            .collect();
        let mut retain_named: Option<Vec<bool>> = None;
        if passes.iter().zip(named).any(|(pass, scene)| {
            *pass != ChainPass::Draw
                && (!scene.draws.is_empty()
                    || scene.depth_addr != 0
                    || scene.stencil_addr != 0)
        }) {
            let retain = retain_depth_flags(named);
            let colour_read = colour_read_flags(named);
            for (((scene, pass), retain), colour_read) in
                named.iter().zip(&mut passes).zip(&retain).zip(&colour_read)
            {
                if *pass != ChainPass::Draw {
                    *pass = chain_pass(scene, *retain, *colour_read);
                }
            }
            retain_named = Some(retain);
        }
        let standing: Vec<bool> = passes
            .iter()
            .map(|pass| *pass == ChainPass::Draw)
            .collect();
        if let Some((index, ChainPass::Refuse(class))) = passes
            .iter()
            .enumerate()
            .find(|(_, pass)| matches!(pass, ChainPass::Refuse(_)))
            .map(|(index, pass)| (index, *pass))
        {
            note_pass_refusal(named, index, &standing, class);
            // Name what else the chain would refuse, so
            // one log carries every family it masks.
            note_dry_run_refusals(
                named,
                retain_named.get_or_insert_with(|| retain_depth_flags(named)),
                0,
            );
            self.invalidate_chain(named);
            return Ok(ChainSubmission::Ineligible(IneligibleReason::ChainShape));
        }
        // The presented pass must draw colour. Trailing
        // passes present the last drawn colour pass only
        // where they paint no colour and name that same
        // surface whole, no surface at all, or a depth
        // surface alone, which draws depth-only behind
        // the picture: a trailing pass naming another
        // colour surface leaves that surface's old
        // contents on screen, and one drawing into no
        // named surface is the guest's presented pass with
        // its surface unresolved - neither is the drawn
        // picture.
        let Some(last_drawn) = passes.iter().zip(named).rposition(|(pass, scene)| {
            *pass == ChainPass::Draw
                && scene
                    .target
                    .as_ref()
                    .is_some_and(|target| target.data_addr != 0)
        }) else {
            if let Some(index) = named.len().checked_sub(1) {
                note_pass_refusal(named, index, &standing, "no-drawn-pass");
            }
            note_dry_run_refusals(
                named,
                retain_named.get_or_insert_with(|| retain_depth_flags(named)),
                0,
            );
            self.invalidate_chain(named);
            return Ok(ChainSubmission::Ineligible(IneligibleReason::ChainShape));
        };
        let presented = named[last_drawn]
            .target
            .as_ref()
            .expect("a drawn pass names its target");
        if let Some((index, class)) = (last_drawn + 1..named.len()).find_map(|index| {
            let scene = &named[index];
            let unnamed = scene
                .target
                .as_ref()
                .is_none_or(|target| target.data_addr == 0);
            if unnamed
                && passes[index] != ChainPass::Draw
                && scene_has_effective_draw(scene)
            {
                Some((index, "trailing-unnamed-effective-draw"))
            } else if scene.target.as_ref().is_some_and(|target| {
                target.data_addr != 0
                    && !(target.data_addr == presented.data_addr
                        && target.width == presented.width
                        && target.height == presented.height
                        && target.stride_px == presented.stride_px
                        && target.format == presented.format
                        && target.gamma == presented.gamma
                        && target.multisample == presented.multisample
                        && target.msaa_downscale == presented.msaa_downscale)
            }) {
                Some((index, "trailing-skip-different-target"))
            } else {
                None
            }
        }) {
            note_pass_refusal(named, index, &standing, class);
            note_dry_run_refusals(
                named,
                retain_named.get_or_insert_with(|| retain_depth_flags(named)),
                0,
            );
            self.invalidate_chain(named);
            return Ok(ChainSubmission::Ineligible(IneligibleReason::ChainShape));
        }
        // Borrow the chain as captured when every pass draws;
        // cloning every scene's draw list per frame was pure
        // CPU. Only a chain with a skipped pass pays the copy.
        let filtered: Vec<RenderScene>;
        let scenes: &[RenderScene] = if passes.iter().all(|pass| *pass == ChainPass::Draw) {
            scenes
        } else {
            filtered = named
                .iter()
                .zip(&passes)
                .filter(|(_, pass)| **pass == ChainPass::Draw)
                .map(|(scene, _)| scene.clone())
                .collect();
            &filtered
        };
        // Which passes a later sample or mixed reader
        // retains the depth of, read by the mixed byte
        // space a scene below. There is no chain-shape
        // preflight: substitution, the chain start and
        // planning judge each pass as it records, and a
        // refusal drains the flights, invalidates the
        // chain whole and falls back to software.
        let retain_depth = retain_depth_flags(scenes);
        // One self-window spelling cache a chain,
        // shared by substitution a scene.
        let mut self_specs = SelfWindowSpecCache::default();
        // Claimed bindings substitution serves, summed
        // over the chain's scenes for the timing line.
        let mut claimed_stats = ClaimedStats::default();
        // The presented pass in the drawn chain: the last
        // colour pass, with any trailing depth-only pass
        // behind it.
        let final_index = scenes
            .iter()
            .rposition(|scene| {
                scene
                    .target
                    .as_ref()
                    .is_some_and(|target| target.data_addr != 0)
            })
            .expect("a drawn colour pass stands");
        let final_addr = scenes[final_index]
            .target
            .as_ref()
            .map(|target| target.data_addr);
        let mut targets: Vec<GxmChainTarget> = Vec::with_capacity(scenes.len());
        // The chain's live surfaces, GPU-resident: a depth
        // store overlapping one ends its standing without
        // removing it from the outcome.
        let mut live: Vec<LiveColour> = Vec::with_capacity(scenes.len());
        let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
        // Only small writebacks cross to the CPU; every
        // surface a later pass or frame reads retains on
        // the GPU instead, and the final picture presents
        // from its retained image where its kind allows
        // byte-exact sampling. A raw64 final, or a format
        // the device cannot sample, keeps the readback
        // picture. The final readback also stays when a
        // small writeback could name the final target.
        let mut readbacks = chain_readbacks(scenes, depth_writeback_texels);
        let retains = chain_retains(scenes);
        let final_kind = scenes[final_index]
            .target
            .as_ref()
            .map(ColourKind::of);
        // A final a depth store superseded does not stand
        // at commit, so its picture must cross by readback.
        let presentable = retains[final_index]
            && final_kind.is_some_and(|kind| {
                kind != ColourKind::Raw64
                    && device
                        .format_features(kind.format())
                        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                    // An image over the retained cap is destroyed
                    // at commit, so its picture must cross by
                    // readback instead of vanishing.
                    && scenes[final_index].target.as_ref().is_some_and(|target| {
                            // A raw final's retained image is
                            // its sample grid, not the picture:
                            // the resolved readback presents.
                            !raw_msaa(target)
                                && kind.readback_size(target.width, target.height)
                                    <= RETAINED_CAP as u64
                        })
            });
        if presentable {
            let small_writeback = scenes[final_index]
                .target
                .as_ref()
                .is_some_and(|target| {
                    !raw_msaa(target)
                        && depth_writeback_texels != 0
                        && ((target.width as u64).saturating_mul(target.height as u64)
                            <= depth_writeback_texels as u64
                            || painted_region_small(scenes, target, depth_writeback_texels))
                });
            if !small_writeback {
                readbacks[final_index] = false;
            }
        }
        // With `VITARS_SURFACE_STATS=1`, every thirtieth chain carries
        // the surface diagnostic: every pass reads back so the finish
        // can name the first zero surface, and the non-final scenes'
        // draw states are captured now. The original readback
        // selection travels with the chain so the diagnostic bytes are
        // cleared before commit and nothing downstream can tell. Off
        // by default: forcing every pass to read back one chain in
        // thirty is a diagnostic tax ordinary play must not pay.
        self.chains_submitted += 1;
        let surface_stats = vitars_platform::knobs::flag("VITARS_SURFACE_STATS")
            && self.chains_submitted.is_multiple_of(SURFACE_STATS_EVERY);
        let mut surface_diag = surface_stats.then(|| {
            let diag = ChainSurfaceDiag {
                chain: self.chains_submitted,
                readbacks: readbacks.clone(),
                draw_lines: chain_draw_lines(scenes),
                verdict_lines: Vec::new(),
                dummy_start: dummy_binds_total(),
            };
            for (scene, readback) in scenes.iter().zip(readbacks.iter_mut()) {
                *readback = scene.target.is_some();
            }
            diag
        });
        // Passes submitted but not yet waited, by target
        // index: each pass submits as soon as it is recorded,
        // so the GPU executes it while the CPU plans and
        // records the next, and their fences wait together
        // at the chain's end, instead of stalling the CPU
        // on every pass in turn. Recording every pass first
        // and submitting the batch at the end left the GPU
        // idle for the whole recording. Composition, exact
        // samples and the depth hand-off queue behind their
        // writer on the GPU: each pass registers its depth
        // store and retirements at submission, so planning
        // the next pass never waits a fence for bookkeeping.
        let flights: std::cell::RefCell<Vec<(Option<usize>, InFlight)>> = std::cell::RefCell::new(Vec::new());
        // Counted for the timing line: a record figure with
        // no draw or materialisation count cannot be split.
        let convert_support = self.convert_support;
        let materialisations = std::cell::Cell::new(0u64);
        // Substitution's materialisation wait, timed in
        // the closures below where the fence is: the
        // flush, the synchronous copy's wait and the
        // readback, against the reconstruction and clone
        // substitution times itself. The seed's
        // materialisations run outside substitution and
        // count by site alone, so the split sums to the
        // substitute figure it splits.
        let mat_wait = std::cell::Cell::new(std::time::Duration::ZERO);
        let mat_seed = std::cell::Cell::new(0u64);
        let conversions = std::cell::Cell::new(0u64);
        let shader_conversions = std::cell::Cell::new(0u64);
        let byte_conversions = std::cell::Cell::new(0u64);
        let f11_seeds = std::cell::Cell::new(0u64);
        let overlay_seeds = std::cell::Cell::new(0u64);
        let encode_parts = std::cell::Cell::new(0u64);
        let scene_stats = std::cell::Cell::new(SceneStats::default());
        let vertex_before = self.state.vertices.stats();
        let texture_before = (
            vitars_platform::gpu::forced_decodes_total(),
            self.state.texture_hits,
            self.state.texture_misses,
            self.state.texture_upload_bytes,
            self.state.textures.promotions(),
            self.state.textures.evictions(),
            self.state.textures.miss_reasons(),
        );
        let created_before = (
            self.state.pipelines_created,
            self.state.samplers_created,
            self.state.passes_created,
            self.state.resources_created,
            self.state.depth_images_created,
        );
        let plan_before = self.plan_time;
        let plan_split_before = self.state.plan_split;
        let pipe_before = self.state.pipe_stats;
        let submit_before = self.submit_time;
        let submit_split_before = self.state.submit_split;
        let record_started = std::time::Instant::now();
        // The record split for the timing line: the two
        // buckets cover the loop whole, so their sum is the
        // record figure and the next log proves the split.
        let mut substitute_time = std::time::Duration::ZERO;
        for (index, scene) in scenes.iter().enumerate() {
            let substitute_started = std::time::Instant::now();
            // A CPU materialisation queues its copy on the same
            // queue, so the passes it reads must be submitted
            // first: flush the batch on demand, only then.
            let readback = &self.state.readback;
            let materialize = |colours: &[ColourRef]| {
                materialisations.set(materialisations.get() + colours.len() as u64);
                let started = std::time::Instant::now();
                let bytes = (|| {
                    flush_flights(device, &mut flights.borrow_mut())?;
                    materialise_colour(&mut readback.borrow_mut(), device, colours)
                })();
                mat_wait.set(mat_wait.get() + started.elapsed());
                bytes
            };
            // The seed's materialisations, counted by
            // site beside substitution's: same flush and
            // readback, outside the substitute split.
            let seed_materialize = |colours: &[ColourRef]| {
                materialisations.set(materialisations.get() + colours.len() as u64);
                mat_seed.set(mat_seed.get() + colours.len() as u64);
                flush_flights(device, &mut flights.borrow_mut())?;
                materialise_colour(&mut readback.borrow_mut(), device, colours)
            };
            // A conversion pipeline is probed at
            // substitution, where a full cache or a failed
            // compile still leaves the CPU overlay to
            // answer the binding instead of refusing the
            // scene the overlay would have drawn.
            let converts = &mut self.state.colour_converts;
            let pipelines_created = std::cell::Cell::new(0u64);
            let pipeline_cache = self.state.pipeline_cache;
            let mut convert_ready = |spec: ColourConvertSpec| {
                let held = converts.len();
                let ready = colour_convert_pipeline(converts, pipeline_cache, device, spec).is_ok();
                if converts.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "conversion pipeline unavailable spec surface {:#x} colour_selector {}                          descriptor {:#x} descriptor_selector {} float_source {} src_offset {:?};                          CPU reconstruction answers",
                        spec.surface_base,
                        spec.colour_selector,
                        spec.descriptor_base,
                        spec.descriptor_selector,
                        spec.float_source,
                        spec.src_offset
                    ));
                }
                ready
            };
            // The guest decode pipeline is probed the
            // same way, for the spellings no image
            // format spells whole.
            let decodes = &mut self.state.guest_decodes;
            let mut decode_ready = |spec: GuestDecodeSpec| {
                let held = decodes.len();
                let ready =
                    guest_decode_pipeline(decodes, pipeline_cache, device, spec).is_ok();
                if decodes.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "guest decode pipeline unavailable descriptor {:#x} selector {}; \
                         CPU reconstruction answers",
                        spec.base_format, spec.selector
                    ));
                }
                ready
            };
            // The guest encode pipeline is probed the
            // same way, for a composite's packed writer.
            let encodes = &mut self.state.guest_encodes;
            let mut encode_ready = |spec: GuestEncodeSpec| {
                let held = encodes.len();
                let ready =
                    guest_encode_pipeline(encodes, pipeline_cache, device, spec).is_ok();
                if encodes.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "guest encode pipeline unavailable surface {:#x} colour_selector {} \
                         float_source {}; CPU reconstruction answers",
                        spec.surface_base, spec.colour_selector, spec.float_source
                    ));
                }
                ready
            };
            // The mixed byte space the earlier passes
            // left: standing colour surfaces by their
            // live slot,
            // every earlier pass drawn (the chain filtered
            // to drawn passes above), planes retained by
            // store or by a later reader. Plane bytes
            // cross on demand like colour bytes, from the
            // retained depth surface the writer left.
            let mut slot = 0usize;
            let live_flags: Vec<bool> = scenes[..index]
                .iter()
                .map(|earlier| {
                    if earlier.target.is_some() {
                        let standing = live.get(slot).is_some_and(|held| held.standing);
                        slot += 1;
                        standing
                    } else {
                        false
                    }
                })
                .collect();
            let drew_flags = vec![true; index];
            let planes = earlier_planes(&scenes[..index]);
            let (_, writers) = byte_writers(
                &scenes[..index],
                &live_flags,
                &drew_flags,
                &retain_depth[..index],
            );
            let sampled_depth = &self.state.sampled_depth;
            let pending_depth = &self.state.pending_depth;
            let committed_depth = &self.state.depth;
            let plane_bytes = |request: &PlaneRequest<'_>| {
                materialisations.set(materialisations.get() + 1);
                let started = std::time::Instant::now();
                let bytes = (|| {
                    flush_flights(device, &mut flights.borrow_mut())?;
                    read_plane_guest_bytes(
                        &mut readback.borrow_mut(),
                        device,
                        sampled_depth,
                        pending_depth,
                        committed_depth,
                        request,
                    )
                })();
                mat_wait.set(mat_wait.get() + started.elapsed());
                bytes
            };
            // The retained depth image a mixed patch reads,
            // resolved where the CPU crossing resolves it,
            // with its patch pipeline probed here: no image,
            // a format the device cannot sample, or a
            // pipeline the cache cannot build leaves the
            // CPU mixed reconstruction to answer.
            let patches = &mut self.state.plane_patches;
            let mut plane_source = |writer: &PlaneWriter, stencil: bool| {
                let (key, image) = plane_source_image(
                    sampled_depth,
                    pending_depth,
                    committed_depth,
                    writer,
                )?;
                let format = vk::Format::from_raw(key.3);
                if writer.writes_stencil() && !has_stencil(format) {
                    return None;
                }
                if !device
                    .format_features(format)
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                {
                    return None;
                }
                let spec = PlanePatchSpec {
                    guest_format: writer.guest_format,
                    stencil,
                };
                let held = patches.len();
                let ready =
                    plane_patch_pipeline(patches, pipeline_cache, device, spec).is_ok();
                if patches.len() > held {
                    pipelines_created.set(pipelines_created.get() + 1);
                }
                if !ready {
                    note_once(format!(
                        "plane patch pipeline unavailable guest_format {:#x} stencil {}; \
                         CPU reconstruction answers",
                        writer.guest_format, stencil
                    ));
                    return None;
                }
                Some(PlaneSource { image, format })
            };
            let substituted_result = substitute_rendered_with_specs(
                scene,
                &mut live,
                &mut self.state.retained,
                &materialize,
                &mut convert_ready,
                convert_support,
                &writers,
                &planes,
                &plane_bytes,
                &mut plane_source,
                &mut decode_ready,
                &mut encode_ready,
                &mut self_specs,
            );
            self.state.pipelines_created += pipelines_created.get();
            let (substituted, direct, window_fills, claimed) = match substituted_result {
                Ok(pair) => pair,
                Err(PlanError::Ineligible(reason)) => {
                    note_dry_run_refusals(&scenes[index..], &retain_depth[index..], index);
                    // Earlier passes finish first before the
                    // chain invalidates whole.
                    if let Err(error) =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live)
                    {
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Ok(ChainSubmission::Ineligible(reason));
                }
                Err(PlanError::Vulkan(error)) => {
                    let _ = self.drain_flights(
                        device,
                        &mut flights.borrow_mut(),
                        &mut targets,
                        &mut live,
                    );
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            };
            substitute_time += substitute_started.elapsed();
            claimed_stats.add(claimed);
            // The diagnostic chain names each binding's
            // substitution verdict: direct, converted,
            // CPU-reconstructed, or left to the guest
            // bytes / depth conversion at plan time.
            if let Some(diag) = surface_diag.as_mut()
                && index < 16
            {
                let mut verdicts: Vec<String> = Vec::new();
                for (draw_index, draw) in scene.draws.iter().take(6).enumerate() {
                    let Some(gxp) = draw.gxp.as_ref() else {
                        continue;
                    };
                    for (vertex, bound_textures) in
                        [(false, &gxp.textures), (true, &gxp.vertex_textures)]
                    {
                        for bound in bound_textures.iter().take(8) {
                            let action = direct
                                .iter()
                                .find(|(at, stage, unit, _)| {
                                    *at == draw_index
                                        && *stage == vertex
                                        && *unit == bound.unit as u32
                                })
                                .map_or("leave", |(_, _, _, bind)| match bind {
                                    SampleBind::Direct(_) => "direct",
                                    SampleBind::Convert(ConvertBind::Shader { .. }) => {
                                        "convert-shader"
                                    }
                                    SampleBind::Convert(ConvertBind::Byte {
                                        decode: Some(_),
                                        ..
                                    }) => "convert-decode",
                                    SampleBind::Convert(ConvertBind::Byte { .. }) => "convert-byte",
                                    SampleBind::Earlier => "cpu-or-self",
                                });
                            verdicts.push(format!(
                                "d{draw_index}{}u{}:{action}",
                                if vertex { "v" } else { "f" },
                                bound.unit
                            ));
                        }
                    }
                }
                diag.verdict_lines.push(format!(
                    "scene {index} substitution [{}]",
                    verdicts.join(" ")
                ));
            }
            // Everything left in the iteration: conversion
            // counting, chain start, planning, recording and
            // submitting the scene; the plan and submit
            // split accumulates inside `submit_scene_from`.
            {
                // Distinct conversions this scene executes,
                // as planning dedupes them: one spelling
                // bound by many draws converts once. Keys
                // borrow the binds; counting allocates no
                // string a bind.
                let mut shader_seen: Vec<(ColourConvertSpec, vk::Image)> =
                    Vec::with_capacity(direct.len());
                let mut byte_seen: Vec<(
                    u32,
                    u32,
                    u64,
                    u32,
                    vk::Format,
                    Option<GuestDecodeSpec>,
                    &[ByteCopy],
                    &[PlanePatchGroup],
                )> = Vec::with_capacity(direct.len());
                for (_, _, _, bind) in &direct {
                    let fresh = match bind {
                        SampleBind::Convert(ConvertBind::Shader { spec, source }) => {
                            let key = (*spec, source.image);
                            if shader_seen.contains(&key) {
                                false
                            } else {
                                shader_seen.push(key);
                                true
                            }
                        }
                        SampleBind::Convert(ConvertBind::Byte {
                            copies,
                            row_bytes,
                            components,
                            offset,
                            texel_bytes,
                            format,
                            patch,
                            decode,
                        }) => {
                            let same = |held: &(
                                u32,
                                u32,
                                u64,
                                u32,
                                vk::Format,
                                Option<GuestDecodeSpec>,
                                &[ByteCopy],
                                &[PlanePatchGroup],
                            )| {
                                held.0 == *row_bytes
                                    && held.1 == *components
                                    && held.2 == *offset
                                    && held.3 == *texel_bytes
                                    && held.4 == *format
                                    && held.5 == *decode
                                    && held.6.len() == copies.len()
                                    && held.6.iter().zip(copies).all(|(held, copy)| {
                                        held.source.image == copy.source.image
                                            && held.rows == copy.rows
                                            && held.shift == copy.shift
                                            && held.encode == copy.encode
                                    })
                                    && held.7.len() == patch.len()
                                    && held.7.iter().zip(patch).all(|(held, group)| {
                                        held.writer == group.writer
                                            && held.stencil == group.stencil
                                            && held.source.image == group.source.image
                                            && held.bytes == group.bytes
                                    })
                            };
                            if byte_seen.iter().any(same) {
                                false
                            } else {
                                byte_seen.push((
                                    *row_bytes,
                                    *components,
                                    *offset,
                                    *texel_bytes,
                                    *format,
                                    *decode,
                                    copies,
                                    patch,
                                ));
                                true
                            }
                        }
                        SampleBind::Direct(_) | SampleBind::Earlier => false,
                    };
                    if fresh {
                        conversions.set(conversions.get() + 1);
                        match bind {
                            SampleBind::Convert(ConvertBind::Shader { .. }) => {
                                shader_conversions.set(shader_conversions.get() + 1);
                            }
                            SampleBind::Convert(ConvertBind::Byte { copies, .. }) => {
                                byte_conversions.set(byte_conversions.get() + 1);
                                encode_parts.set(
                                    encode_parts.get()
                                        + copies
                                            .iter()
                                            .filter(|copy| copy.encode.is_some())
                                            .count() as u64,
                                );
                            }
                            SampleBind::Direct(_) | SampleBind::Earlier => {}
                        }
                    }
                }
            }
            let target = scene.target.as_ref();
            // Composition loads the target's latest image; a
            // first pass loads the image earlier frames left
            // in this exact target, clearing only when it is
            // new - the tiler loads the surface at scene
            // begin, and a title that wants a clear draws
            // one. The clear-every-frame knob gates
            // intermediates only: the presented image loads
            // across frames regardless.
            let is_final = target.is_some_and(|target| Some(target.data_addr) == final_addr);
            // A depth-only pass starts no colour surface:
            // the dummy clear names nothing it loads.
            let chain_start = match target {
                Some(target) => Self::chain_start(
                    &mut self.state.retained,
                    target,
                    &mut live,
                    if is_final { clear } else { [0.0, 0.0, 0.0, 0.0] },
                    !is_final && crate::gpu_state::rtt_clear_every_frame(),
                    &seed_materialize,
                    convert_support,
                    &mut convert_ready,
                    &mut decode_ready,
                    &mut encode_ready,
                ),
                None => Ok((ColourStart::Clear([0.0; 4]), None, false)),
            };
            let (start, live_source, seeded) = match chain_start {
                Ok(start) => start,
                Err(PlanError::Ineligible(reason)) => {
                    note_dry_run_refusals(&scenes[index..], &retain_depth[index..], index);
                    if let Err(error) =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live)
                    {
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Ok(ChainSubmission::Ineligible(reason));
                }
                Err(PlanError::Vulkan(error)) => {
                    let _ =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            };
            if seeded {
                overlay_seeds.set(overlay_seeds.get() + 1);
                if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &start {
                    encode_parts.set(
                        encode_parts.get()
                            + copies.iter().filter(|copy| copy.encode.is_some()).count()
                                as u64,
                    );
                }
            }
            if target.is_some_and(|target| {
                alpha_fix_needed(target.format, ColourKind::of(target))
            }) && matches!(start, ColourStart::LoadGpu(_))
            {
                f11_seeds.set(f11_seeds.get() + 1);
            }
            // Internal resolution asks only of the final
            // pass, the one presented; planning keeps it
            // native where the shape is not provable, and
            // only a pass that actually scales readbacks
            // for its box resolve and drops GPU retention.
            let scale = if index == final_index && !surface_stats {
                vitars_platform::knobs::internal_resolution()
            } else {
                1
            };
            let intent = PassIntent {
                retain_depth_sample: retain_depth[index],
                readback: readbacks[index],
                retain_colour: retains[index],
                scale,
                // A GPU load renders in place where planning
                // allows it, instead of seeding a fresh
                // attachment with a whole-surface copy.
                adopt_colour: retains[index]
                    && matches!(start, ColourStart::LoadGpu(_)),
            };
            match self.submit_scene_from(device, &substituted, start, intent, &direct, &window_fills) {
                Ok(Ok(flight)) => {
                    // A depth-only pass returns no entry and
                    // stands no live colour slot; its flight
                    // names neither.
                    let mut flight_index = None;
                    if let Some(target) = scene.target.as_ref() {
                        flight_index = Some(targets.len());
                        targets.push(GxmChainTarget {
                        data_addr: target.data_addr,
                        width: target.width,
                        height: target.height,
                        stride_px: target.stride_px,
                        format: target.format,
                        gamma: target.gamma,
                        raw_msaa: raw_msaa(target),
                        // Filled by `drain_flights` where this
                        // pass reads back; empty where its
                        // colour stayed on the GPU.
                            rgba: Arc::from(&[][..]),
                            depth_writeback: Vec::new(),
                            final_image: None,
                        });
                    }
                    let mut stats = scene_stats.get();
                    stats.sets += flight.stats.sets;
                    stats.sets_reused += flight.stats.sets_reused;
                    stats.writes += flight.stats.writes;
                    stats.fallback_groups += flight.stats.fallback_groups;
                    stats.fallback_draws += flight.stats.fallback_draws;
                    stats.arena_bytes += flight.stats.arena_bytes;
                    stats.sa_dedup_hits += flight.stats.sa_dedup_hits;
                    stats.sa_dedup_bytes += flight.stats.sa_dedup_bytes;
                    stats.window_dedup_hits += flight.stats.window_dedup_hits;
                    stats.window_dedup_bytes += flight.stats.window_dedup_bytes;
                    stats.depth_dedup_hits += flight.stats.depth_dedup_hits;
                    stats.depth_dedup_bytes += flight.stats.depth_dedup_bytes;
                    stats.depth_unused_pixels += flight.stats.depth_unused_pixels;
                    stats.depth_unused_passes += flight.stats.depth_unused_passes;
                    stats.colour_store_unread_pixels += flight.stats.colour_store_unread_pixels;
                    stats.colour_store_unread_passes += flight.stats.colour_store_unread_passes;
                    stats.binds.add(flight.stats.binds);
                    scene_stats.set(stats);
                    if let Some(target) = scene.target.as_ref() {
                        let mut slot = LiveColour::new(TargetSurface::from(target));
                        slot.gpu = flight.colour_ref;
                        if flight.planned.adopt_colour {
                            slot.adopted_from = live_source;
                        }
                        live.push(slot);
                        ranges.push((target.data_addr, target_bytes(target)));
                    }
                    flights.borrow_mut().push((flight_index, flight));
                    // This pass's depth store is the later
                    // write over any colour image it overlaps,
                    // its own included: none of them is the
                    // surface a later pass composes onto or
                    // samples.
                    {
                        let mut standing: Vec<bool> =
                            live.iter().map(|slot| slot.standing).collect();
                        let keep =
                            (index >= final_index).then(|| live.len() - 1);
                        mark_depth_store_superseded(
                            &ranges,
                            &mut standing,
                            scene,
                            crate::gpu_state::zls_on(),
                            keep,
                        );
                        for (slot, standing) in live.iter_mut().zip(standing) {
                            slot.standing = standing;
                        }
                    }
                    // Submit now, not at the chain's end: the
                    // GPU runs this pass while the CPU plans
                    // and records the next. Queue order keeps
                    // every cross-pass barrier edge, and the
                    // fence still waits at drain.
                    if let Err(error) =
                        flush_flights(device, &mut flights.borrow_mut())
                    {
                        // A failed submit may never signal its
                        // fence, so draining could wait forever:
                        // dropping the flights idles the device
                        // through their resources instead, before
                        // anything they name is recycled.
                        flights.borrow_mut().clear();
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                }
                Ok(Err(reason)) => {
                    note_dry_run_refusals(&scenes[index..], &retain_depth[index..], index);
                    if let Err(error) =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live)
                    {
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Ok(ChainSubmission::Ineligible(reason));
                }
                Err(error) => {
                    let _ =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
        }
        let recorded = record_started.elapsed();
        let flights = flights.into_inner();
        // The final picture as submission already knows it:
        // the last pass's retained image, which the present
        // quad may sample queued behind the chain on the
        // same queue. Only a presentable final predicts;
        // anything else keeps the readback picture the
        // synchronous finish produces.
        let predicted = if presentable {
            flights
                .iter()
                .rev()
                .find(|(index, _)| *index == Some(targets.len() - 1))
                .and_then(|(_, flight)| flight.colour_ref)
                .filter(|colour| colour.present_view != vk::ImageView::null())
                .map(|colour| GxmFinalImage {
                    image: colour.image,
                    view: colour.present_view,
                    width: colour.width,
                    height: colour.height,
                })
        } else {
            None
        };
        // Depth writebacks planned whole now, so the finish
        // needs no scene. The gate reads the same
        // superseded-filtered plans the finish executes: a
        // plan a later pass overwrote owes guest memory
        // nothing, so it must not refuse the hold either.
        let zls_on = crate::gpu_state::zls_on();
        let raw_depth_plans: Vec<Option<DepthWritebackPlan>> = scenes
            .iter()
            .map(|scene| depth_writeback_plan(scene, zls_on, depth_writeback_texels))
            .collect();
        // Each plan rides a target entry: a colour pass's
        // own, a depth-only pass's the presented entry,
        // in scene order either way.
        let mut colour_at = 0usize;
        let entry_of: Vec<usize> = scenes
            .iter()
            .map(|scene| {
                if scene.target.is_some() {
                    let at = colour_at;
                    colour_at += 1;
                    at
                } else {
                    targets.len() - 1
                }
            })
            .collect();
        let depth_plans: Vec<(usize, DepthWritebackPlan)> = raw_depth_plans
            .iter()
            .enumerate()
            .filter_map(|(index, plan)| {
                plan.filter(|plan| {
                    !depth_writeback_superseded(&scenes[index + 1..], zls_on, plan)
                })
                .map(|plan| (entry_of[index], plan))
            })
            .collect();
        // What the commit will record, in bytes: standing
        // slots only, an adopted source's ownership moving
        // to its composing slot as the commit spells it.
        let mut standing: Vec<bool> = live.iter().map(|slot| slot.standing).collect();
        for slot in &live {
            if let Some(source) = slot.adopted_from {
                standing[source] = false;
            }
        }
        let record_bytes: usize = live
            .iter()
            .zip(&standing)
            .filter(|(_, standing)| **standing)
            .map(|(slot, _)| {
                let surface = slot.surface;
                let target = RttTarget {
                    data_addr: surface.addr,
                    width: surface.width,
                    height: surface.height,
                    format: surface.format,
                    gamma: surface.gamma,
                    msaa_downscale: false,
                    multisample: 0,
                    stride_px: surface.stride_px,
                };
                ColourKind::of(&target).readback_size(surface.width, surface.height)
                    as usize
            })
            .sum();
        let refusal = defer_refusal(
            presentable,
            predicted.is_some(),
            !depth_plans.is_empty(),
            self.state.retained.bytes,
            record_bytes,
        );
        if let Some(reason) = refusal {
            note_once(format!("chain deferral refused: {}", reason.as_str()));
        }
        let stats = scene_stats.get();
        let vertex_after = self.state.vertices.stats();
        let passes = flights.len() as u64;
        self.chain_pending = true;
        Ok(ChainSubmission::Drawn(PendingChain {
            flights,
            targets,
            live,
            metas: scenes.iter().map(ChainSceneMeta::of).collect(),
            depth_plans,
            presentable,
            readback_owed: readbacks.iter().any(|readback| *readback),
            predicted,
            refusal,
            surface_diag,
            timing: PendingTiming {
                pre: record_started.duration_since(submit_started),
                claimed_bindings: claimed_stats.claimed_bindings,
                distinct_claimed: claimed_stats.distinct_claimed,
                post: submit_started.elapsed().saturating_sub(
                    record_started.duration_since(submit_started) + recorded,
                ),
                record: recorded,
                substitute: substitute_time,
                substitute_mat_wait: mat_wait.get(),
                substitute_recon: claimed_stats.split.recon,
                substitute_clone: claimed_stats.split.clone,
                cpu_distinct: claimed_stats.split.cpu_distinct,
                clone_draws: claimed_stats.split.clone_draws,
                mat_live: claimed_stats.split.mat_live,
                mat_retained: claimed_stats.split.mat_retained,
                mat_window: claimed_stats.split.mat_window,
                window_fills: claimed_stats.split.window_fills,
                mat_plane: claimed_stats.split.mat_plane,
                mat_seed: mat_seed.get(),
                plan: self.plan_time - plan_before,
                plan_pipeline: self.state.plan_split.pipeline - plan_split_before.pipeline,
                plan_geometry: self.state.plan_split.geometry - plan_split_before.geometry,
                plan_texture: self.state.plan_split.texture - plan_split_before.texture,
                retained_scans: self.state.retained.scans - retained_scans_before,
                retained_held: self.state.retained.images.len() as u64,
                submit: self.submit_time - submit_before,
                submit_set_plan: self.state.submit_split.set_plan
                    - submit_split_before.set_plan,
                submit_alloc_update: self.state.submit_split.alloc_update
                    - submit_split_before.alloc_update,
                submit_arena_write: self.state.submit_split.arena_write
                    - submit_split_before.arena_write,
                submit_record: self.state.submit_split.record
                    - submit_split_before.record,
                pipelines_created: self.state.pipelines_created - created_before.0,
                pipe_hits: self.state.pipe_stats.hits - pipe_before.hits,
                pipe_misses: self.state.pipe_stats.misses - pipe_before.misses,
                spirv_hits: self.state.pipe_stats.spirv_hits - pipe_before.spirv_hits,
                spirv_new: self.state.pipe_stats.spirv_new - pipe_before.spirv_new,
                pipe_naga: self.state.pipe_stats.naga - pipe_before.naga,
                pipe_driver_create: self.state.pipe_stats.driver_create
                    - pipe_before.driver_create,
                samplers_created: self.state.samplers_created - created_before.1,
                passes_created: self.state.passes_created - created_before.2,
                resources_created: self.state.resources_created - created_before.3,
                depth_images_created: self.state.depth_images_created - created_before.4,
                draws: scenes.iter().map(|scene| scene.draws.len() as u64).sum(),
                passes,
                materialisations: materialisations.get(),
                conversions: conversions.get(),
                shader_conversions: shader_conversions.get(),
                byte_conversions: byte_conversions.get(),
                f11_seeds: f11_seeds.get(),
                overlay_seeds: overlay_seeds.get(),
                encode_parts: encode_parts.get(),
                sets: stats.sets,
                sets_reused: stats.sets_reused,
                writes: stats.writes,
                fallback_groups: stats.fallback_groups,
                fallback_draws: stats.fallback_draws,
                arena_bytes: stats.arena_bytes,
                sa_dedup_hits: stats.sa_dedup_hits,
                sa_dedup_bytes: stats.sa_dedup_bytes,
                window_dedup_hits: stats.window_dedup_hits,
                window_dedup_bytes: stats.window_dedup_bytes,
                depth_dedup_hits: stats.depth_dedup_hits,
                depth_dedup_bytes: stats.depth_dedup_bytes,
                depth_unused_pixels: stats.depth_unused_pixels,
                depth_unused_passes: stats.depth_unused_passes,
                colour_store_unread_pixels: stats.colour_store_unread_pixels,
                colour_store_unread_passes: stats.colour_store_unread_passes,
                binds: stats.binds,
                vertex_hits: vertex_after.0 - vertex_before.0,
                vertex_misses: vertex_after.1 - vertex_before.1,
                forced_decodes: vitars_platform::gpu::forced_decodes_total()
                    .saturating_sub(texture_before.0),
                texture_hits: self.state.texture_hits - texture_before.1,
                texture_misses: self.state.texture_misses - texture_before.2,
                texture_upload_bytes: self.state.texture_upload_bytes - texture_before.3,
                promotions_before: texture_before.4,
                evictions_before: texture_before.5,
                texture_miss_reasons: self
                    .state
                    .textures
                    .miss_reasons()
                    .since(texture_before.6),
            },
        }))
    }

    /// The colour start of one chain pass: the standing
    /// overlay's seed where an earlier surface wrote
    /// into its tight rows, the latest live image of its
    /// exact target, the retained image an earlier frame
    /// left there, or a clear. A required seed that does
    /// not spell, or an exact image no slot holds,
    /// refuses the chain: the stale or cleared fallback
    /// would render wrong pixels whole. The seed flag
    /// counts overlay seeds in the timing line. GPU images seed on the GPU,
    /// an F11F11F10 surface's unstored alpha lane forced
    /// there as the seed lands; a CPU seed's bytes carry
    /// it already.
    pub(super) fn chain_start(
        retained: &mut RetainedTargets,
        target: &RttTarget,
        live: &mut [LiveColour],
        clear: [f32; 4],
        clear_every_frame: bool,
        materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
        support: ConvertSupport,
        convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
        decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
        encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
    ) -> PlanResult<(ColourStart, Option<usize>, bool)> {
        // The GPU seed first, where it spells the
        // overlay exact: no fence, no reconstruction, no
        // upload. A miss leaves the CPU seed whole.
        if let Some(plan) = gpu_seed(target, live, support, convert_ready, decode_ready, encode_ready) {
            return Ok((ColourStart::LoadSeed(plan), None, true));
        }
        match overlap_seed(target, live, materialize)? {
            OverlapSeed::Bytes(bytes) => {
                return Ok((ColourStart::LoadCpu(bytes), None, true));
            }
            OverlapSeed::Refused => {
                // The earlier surfaces whose tight rows
                // wrote into this target, and the standing
                // overlay the seed would compose from:
                // naming the later target alone left the
                // claimer - the surface to answer - out
                // of the log whole. A refusal path, so
                // the claimer list formats here and the
                // detail carries it whole.
                let earlier: Vec<(TargetSurface, bool)> =
                    live.iter().map(|slot| (slot.surface, slot.standing)).collect();
                return refuse_detail_keyed(
                    IneligibleReason::ChainShape,
                    format!(
                        "required overlay seed unavailable target {}x{} stride {} format {:#x} gamma {}",
                        target.width, target.height, target.stride_px, target.format, target.gamma
                    ),
                    || {
                        format!(
                            "required overlay seed unavailable target {:#x} {}x{} stride {} format {:#x} gamma {} {} {}",
                            target.data_addr,
                            target.width,
                            target.height,
                            target.stride_px,
                            target.format,
                            target.gamma,
                            seed_claimer_detail(target, &earlier),
                            standing_detail(&earlier)
                        )
                    },
                );
            }
            OverlapSeed::NotNeeded => {}
        }
        let (stored_width, stored_height) = stored_extent(target);
        if let Some((index, slot)) = live.iter_mut().enumerate().rev().find(|(_, slot)| {
            slot.standing
                && slot.surface.addr == target.data_addr
                && slot.surface.width == stored_width
                && slot.surface.height == stored_height
                && slot.surface.stride_px == target.stride_px
                && slot.surface.format == target.format
                && slot.surface.gamma == target.gamma
        }) {
            if let Some(gpu) = slot.gpu {
                return Ok((ColourStart::LoadGpu(gpu), Some(index), false));
            } else if let Some(cpu) = &slot.cpu {
                return Ok((ColourStart::LoadCpu(cpu.clone()), None, false));
            }
            return refuse_detail_keyed(
                IneligibleReason::ChainShape,
                format!(
                    "exact composition image missing target {}x{} stride {} format {:#x} gamma {}",
                    target.width, target.height, target.stride_px, target.format, target.gamma
                ),
                || {
                    format!(
                        "exact composition image missing target {:#x} {}x{} stride {} format {:#x} gamma {}",
                        target.data_addr,
                        target.width,
                        target.height,
                        target.stride_px,
                        target.format,
                        target.gamma
                    )
                },
            );
        }
        // Raw64 clears every frame: no cross-frame
        // accumulation of register words.
        if ColourKind::of(target) == ColourKind::Raw64 {
            return Ok((ColourStart::Clear([0.0; 4]), None, false));
        }
        Ok((
            retained.start(retained_key(target), clear, clear_every_frame),
            None,
            false,
        ))
    }

    /// Recycle every live image a refused or failed chain
    /// still owns. Callers drained the flights first, so
    /// nothing submitted names them.
    pub(super) fn recycle_live(&mut self, live: &mut [LiveColour]) {
        let device = self.state.device.clone();
        for slot in live {
            if let Some(image) = slot.owned.take() {
                recycle_colour(&mut self.colour_pool, &device, image);
            }
        }
    }

    /// A refused chain is drawn whole by the software chain, so
    /// every surface it names stops being what this renderer
    /// retained under it: its colour targets, its depth and
    /// split-load surfaces and its stencil plane, each
    /// invalidating retained colour and depth alike, and its
    /// staged depth stores are discarded uncommitted.
    pub(super) fn invalidate_chain(&mut self, scenes: &[RenderScene]) {
        let metas: Vec<ChainSceneMeta> = scenes.iter().map(ChainSceneMeta::of).collect();
        self.invalidate_metas(&metas);
    }

    /// `invalidate_chain` over the slim scene metadata a
    /// submitted chain carries to its finish, where the
    /// scenes themselves are gone.
    pub(super) fn invalidate_metas(&mut self, metas: &[ChainSceneMeta]) {
        let device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, device.clone());
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        self.state.pending_depth.discard(&mut destroy);
        self.state.sampled_depth.discard(&mut destroy);
        for scene in metas {
            if let Some(target) = &scene.target {
                self.state.retained.invalidate(target, &mut destroy_colour);
                let range =
                    target_bytes(target);
                self.state
                    .depth
                    .invalidate_range(target.data_addr, range, &mut destroy);
            }
            // The depth surfaces at the target's extent, or the
            // extent a depth-only pass rasterised at, priced
            // widest: the meta spells no guest format, and
            // over-wide invalidation only retires a retained
            // surface early, where a claim priced this way
            // would refuse a neighbour whole.
            let (width, height) = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or(scene.depth_extent)
                .unwrap_or((1, 1));
            let samples = scene.target.as_ref().map_or(1, scene_samples);
            let texels = (width as u64)
                .saturating_mul(height as u64)
                .saturating_mul(u64::from(samples));
            for (addr, range) in [
                (scene.depth_addr, texels.saturating_mul(4)),
                (scene.depth_load_addr, texels.saturating_mul(4)),
                (scene.stencil_addr, texels),
            ] {
                if addr != 0 {
                    self.state
                        .retained
                        .invalidate_range(addr, range, &mut destroy_colour);
                    self.state.depth.invalidate_range(addr, range, &mut destroy);
                }
            }
        }
        // Every caller drained the flights or holds none,
        // so the graveyard's images are unnamed now.
        drop(destroy);
        drop(destroy_colour);
        self.flush_graveyard();
    }

    /// The offscreen render pass for `depth_format` at `samples`
    /// and one colour/depth start and end, created on first
    /// use. Colour clears or loads, and stores only where
    /// `store_colour` names a reader of the stored surface;
    /// a multisampled colour attachment instead discards its
    /// samples and resolves into the single-sample image, and
    /// a composition load seeds its samples inside the pass,
    /// so its load variant is the clear one. Depth-stencil
    /// clears or loads the retained surface the load copy
    /// seeded, and stores only when the store copy follows.
    /// A depth-only pass carries the depth-stencil attachment
    /// alone; a depthless pass, whose depth no reader
    /// touches, carries no depth attachment at all, so no
    /// tile depth is cleared, tested or stored beside the
    /// colour. `preserve` stores the multisampled colour
    /// samples and the depth-stencil surface at the pass
    /// end: a destination-read split ends and resumes the
    /// pass, so both must survive the boundary exactly.
    /// Every attachment is left in attachment layout for the
    /// caller's barriers, and a loaded attachment arrives in
    /// that layout from its seeding copy's barrier.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_pass_preserving(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        preserve: bool,
        dest_input: bool,
        depth_only: bool,
        depthless: bool,
        store_colour: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        // Canonical spellings: a depthless pass names no
        // depth format, load or store, and a depth-only
        // pass is never depthless and stores no colour.
        let depthless = depthless && !depth_only;
        let depth_format = if depthless {
            vk::Format::D32_SFLOAT
        } else {
            depth_format
        };
        let load_depth = load_depth && !depthless;
        let store_depth = store_depth && !depthless;
        let store_colour = store_colour || depth_only;
        let variant = [
            load_colour as usize,
            load_depth as usize,
            store_depth as usize,
            preserve as usize,
            dest_input as usize,
            store_colour as usize,
        ];
        let set = |passes: &RenderPasses| {
            passes.depth_format == depth_format
                && passes.colour == colour
                && passes.samples == samples
                && passes.depth_only == depth_only
                && passes.depthless == depthless
        };
        // The clear, colour-storing variant is the set's
        // anchor: pipelines are planned against it, so it
        // exists before another variant joins it.
        let anchor = [0, 0, 0, 0, dest_input as usize, 1];
        if variant != anchor
            && !self
                .state
                .render_passes
                .iter()
                .find(|passes| set(passes))
                .is_some_and(|passes| {
                    passes.passes[anchor[0]][anchor[1]][anchor[2]][anchor[3]][anchor[4]]
                        [anchor[5]]
                        .is_some()
                })
        {
            self.render_pass_preserving(
                device,
                depth_format,
                colour,
                samples,
                false,
                false,
                false,
                false,
                dest_input,
                depth_only,
                depthless,
                true,
            )?;
        }
        if let Some(pass) = self
            .state
            .render_passes
            .iter()
            .find(|passes| set(passes))
            .and_then(|passes| {
                passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]]
                    [variant[5]]
            })
        {
            return Ok(pass);
        }
        let d = device.handle();
        let multisampled = samples > 1;
        let attachments = pass_attachments(
            depth_format,
            colour,
            samples,
            load_colour,
            load_depth,
            store_depth,
            preserve,
            depth_only,
            depthless,
            store_colour,
        );
        // A destination-reading scene names the colour
        // attachment as its own input attachment too: both
        // references take the general layout, the one layout
        // a feedback loop may spell without an extension,
        // and the self-dependency below lets a by-region
        // barrier order earlier colour writes before the
        // fragment read that consumes them in tile memory.
        let colour_layout = if dest_input {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        };
        let colour_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(colour_layout)];
        let input_refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(colour_layout)];
        // The resolve target follows colour and, where one
        // stands, depth: attachment 1 depthless, else 2.
        let resolve_refs = [vk::AttachmentReference::default()
            .attachment(if depthless { 1 } else { 2 })
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(u32::from(!depth_only))
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let mut subpass =
            vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        if !depthless {
            subpass = subpass.depth_stencil_attachment(&depth_ref);
        }
        if !depth_only {
            subpass = subpass.color_attachments(&colour_refs);
        }
        if multisampled && !depth_only {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        if dest_input {
            subpass = subpass.input_attachments(&input_refs);
        }
        let subpasses = [subpass];
        // Entry: texture uploads (fragment reads), the seeding
        // copies (transfer writes) and any earlier use of the
        // attachments must finish before the loads, clears and
        // draws. Exit: the attachment writes must be visible
        // to whatever reads them next, the readback and store
        // copies' transfer reads included. A depthless pass
        // names no fragment-test stage or depth access: no
        // depth surface stands for either to order.
        let depth_stages = if depthless {
            vk::PipelineStageFlags::empty()
        } else {
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
        };
        let depth_write = if depthless {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
        };
        let depth_read_write = if depthless {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
        };
        let mut dependencies = vec![
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | depth_stages,
                )
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | depth_stages)
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | depth_write,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | depth_read_write,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | depth_stages)
                .dst_stage_mask(
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE | depth_write)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::SHADER_READ),
        ];
        if dest_input {
            dependencies.push(
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(0)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::INPUT_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .dependency_flags(vk::DependencyFlags::BY_REGION),
            );
        }
        let pass_info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        // SAFETY: pass_info and everything it borrows outlive the call.
        let pass = unsafe { d.create_render_pass(&pass_info, None) }?;
        self.state.passes_created += 1;
        let index = match self.state.render_passes.iter().position(set) {
            Some(index) => index,
            None => {
                self.state.render_passes.push(RenderPasses {
                    depth_format,
                    colour,
                    samples,
                    depth_only,
                    depthless,
                    passes: [[[[[[None; 2]; 2]; 2]; 2]; 2]; 2],
                });
                self.state.render_passes.len() - 1
            }
        };
        let passes = &mut self.state.render_passes[index];
        debug_assert!(
            passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]][variant[5]]
                .is_none()
        );
        passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]][variant[5]] =
            Some(pass);
        Ok(pass)
    }

    pub(super) fn sampler(&mut self, device: &Device, key: SamplerKey) -> PlanResult<vk::Sampler> {
        if let Some((sampler, last_used)) = self.state.samplers.get_mut(&key) {
            self.state.cache_tick += 1;
            *last_used = self.state.cache_tick;
            return Ok(*sampler);
        }
        // Past the soft cap the cache grows until the next
        // chain begin evicts its coldest; only the hard
        // cap refuses.
        if self.state.samplers.len() >= SAMPLER_CACHE_HARD_CAP {
            return refuse(IneligibleReason::ResourceLimit);
        }
        let filter = |linear: bool| {
            if linear {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter(key.mag_linear))
            .min_filter(filter(key.min_linear))
            .mipmap_mode(if key.mip_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(address_mode(key.addr_u).ok_or_else(|| {
                note_refusal(
                    IneligibleReason::SamplerState,
                    format!("addr modes {} {}", key.addr_u, key.addr_v),
                );
                IneligibleReason::SamplerState
            })?)
            .address_mode_v(address_mode(key.addr_v).ok_or_else(|| {
                note_refusal(
                    IneligibleReason::SamplerState,
                    format!("addr modes {} {}", key.addr_u, key.addr_v),
                );
                IneligibleReason::SamplerState
            })?)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mip_lod_bias(0.0)
            .min_lod(key.lod_min as f32)
            .max_lod(f32::from_bits(key.max_lod_bits))
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK)
            .anisotropy_enable(key.anisotropy > 1)
            .max_anisotropy(key.anisotropy.max(1) as f32);
        // SAFETY: info outlives the call.
        let sampler =
            unsafe { device.handle().create_sampler(&info, None) }.map_err(VulkanError::from)?;
        self.state.cache_tick += 1;
        self.state.samplers_created += 1;
        self.state
            .samplers
            .insert(key, (sampler, self.state.cache_tick));
        Ok(sampler)
    }
    /// The cached composition-seed pipeline for one sample
    /// count and depth format, creating it against
    /// `render_pass` on a miss. Creation failure frees exactly
    /// what was made.
    pub(super) fn seed_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        depth_format: vk::Format,
        depthless: bool,
        colour: ColourKind,
        alpha_fix: bool,
        raw: bool,
        render_pass: vk::RenderPass,
    ) -> Result<usize, VulkanError> {
        // A depthless seed names no depth format.
        let depth_format = if depthless {
            vk::Format::D32_SFLOAT
        } else {
            depth_format
        };
        if let Some(index) = self.state.seed_pipelines.iter().position(|seed| {
            seed.samples == samples
                && seed.depth_format == depth_format
                && seed.depthless == depthless
                && seed.colour == colour
                && seed.alpha_fix == alpha_fix
                && seed.raw == raw
        }) {
            return Ok(index);
        }
        // The retained texel, loaded exactly: no filtering can
        // invent a colour the retained image does not hold.
        // An F11F11F10 seed forces the alpha lane its guest
        // format never stored, preserving the RGB halves.
        // A raw seed contracts the stored grid: each
        // sample loads its own stored texel, row-major.
        // A resolved seed loads the one texel into every
        // sample.
        let (scale_x, scale_y) = sample_scale_for_count(samples);
        let at = if raw {
            format!(
                "vec2<i32>(vec2<u32>(pos.xy) * vec2<u32>({scale_x}u, {scale_y}u) + vec2<u32>(sample % {scale_x}u, sample / {scale_x}u))"
            )
        } else {
            "vec2<i32>(pos.xy)".to_string()
        };
        let sample_param = if raw {
            ", @builtin(sample_index) sample: u32"
        } else {
            ""
        };
        let (tex_ty, out_ty, load) = if colour == ColourKind::Raw64 {
            (
                "texture_2d<u32>",
                "vec2<u32>",
                format!("textureLoad(seed_tex, {at}, 0).xy"),
            )
        } else if alpha_fix {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                format!("vec4<f32>(textureLoad(seed_tex, {at}, 0).rgb, 1.0)"),
            )
        } else {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                format!("textureLoad(seed_tex, {at}, 0)"),
            )
        };
        let words = wgsl_to_spirv(&format!(
            "@group(0) @binding(0) var seed_tex: {tex_ty};
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }}
             @fragment fn fs(@builtin(position) pos: vec4<f32>{sample_param}) -> @location(0) {out_ty} {{
                 return {load};
             }}"
        ))?;
        let d = device.handle().clone();
        let mut set_layout = vk::DescriptorSetLayout::null();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let built = (|| -> Result<vk::Pipeline, VulkanError> {
            set_layout = descriptor_layout(
                &d,
                &[(
                    0,
                    vk::DescriptorType::SAMPLED_IMAGE,
                    vk::ShaderStageFlags::FRAGMENT,
                )],
            )?;
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module = unsafe { d.create_shader_module(&module_info, None) }?;
            let set_layouts = [set_layout];
            let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            // SAFETY: layout_info and the layouts it borrows outlive the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(module)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            // One fragment per pixel writes every covered
            // sample, which is the seed: each sample starts
            // from the retained texel, not from a share of it.
            // A raw seed names its sample, so it shades once
            // per sample; planning refuses it where the
            // device cannot.
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(samples))
                .sample_shading_enable(raw)
                .min_sample_shading(if raw { 1.0 } else { 0.0 });
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .stencil_test_enable(false);
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows
            // outlive the call; the pass is the scene's own.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.pipelines_created += 1;
                self.state.seed_pipelines.push(CachedSeed {
                    samples,
                    depth_format,
                    depthless,
                    colour,
                    alpha_fix,
                    raw,
                    set_layout,
                    module,
                    layout,
                    pipeline,
                });
                Ok(self.state.seed_pipelines.len() - 1)
            }
            Err(error) => {
                // SAFETY: creation failed partway; nothing was
                // submitted naming these handles.
                unsafe {
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                    if set_layout != vk::DescriptorSetLayout::null() {
                        d.destroy_descriptor_set_layout(set_layout, None);
                    }
                }
                Err(error)
            }
        }
    }

    /// The cached alpha-fix pipeline and its render pass,
    /// created on first use: one float attachment loaded
    /// and stored in attachment layout, a fullscreen draw
    /// writing alpha one through an alpha-only mask.
    /// Creation failure frees exactly what was made.
    pub(super) fn alpha_fix_pipeline(
        &mut self,
        device: &Device,
    ) -> Result<(vk::RenderPass, vk::Pipeline), VulkanError> {
        if let Some(alpha_fix) = &self.state.alpha_fix {
            return Ok((alpha_fix.render_pass, alpha_fix.pipeline));
        }
        let words = wgsl_to_spirv(
            "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }
             @fragment fn fs() -> @location(0) vec4<f32> {
                 return vec4<f32>(0.0, 0.0, 0.0, 1.0);
             }",
        )?;
        let d = device.handle().clone();
        let mut module = vk::ShaderModule::null();
        let mut layout = vk::PipelineLayout::null();
        let mut render_pass = vk::RenderPass::null();
        let built = (|| -> Result<vk::Pipeline, VulkanError> {
            let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
            // SAFETY: module_info and the words it borrows outlive the call.
            module = unsafe { d.create_shader_module(&module_info, None) }?;
            let layout_info = vk::PipelineLayoutCreateInfo::default();
            // SAFETY: layout_info outlives the call.
            layout = unsafe { d.create_pipeline_layout(&layout_info, None) }?;
            let attachments = [vk::AttachmentDescription::default()
                .format(ColourKind::Float16.format())
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let colour_refs = [vk::AttachmentReference::default()
                .attachment(0)
                .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let subpasses = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colour_refs)];
            let dependencies = [
                vk::SubpassDependency::default()
                    .src_subpass(vk::SUBPASS_EXTERNAL)
                    .dst_subpass(0)
                    .src_stage_mask(
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                vk::SubpassDependency::default()
                    .src_subpass(0)
                    .dst_subpass(vk::SUBPASS_EXTERNAL)
                    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                    .dst_stage_mask(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::SHADER_READ,
                    ),
            ];
            let pass_info = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses)
                .dependencies(&dependencies);
            // SAFETY: pass_info and everything it borrows outlive the call.
            render_pass = unsafe { d.create_render_pass(&pass_info, None) }?;
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(module)
                    .name(c"vs"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(module)
                    .name(c"fs"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport_state = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(false)
                .depth_write_enable(false)
                .stencil_test_enable(false);
            // Alpha alone: the RGB halves the seed loaded
            // are the surface, preserved whole.
            let blend_attachments = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::A)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly)
                .viewport_state(&viewport_state)
                .rasterization_state(&rasterizer)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0);
            // SAFETY: pipeline_info and everything it borrows
            // outlive the call.
            let pipelines = unsafe {
                d.create_graphics_pipelines(self.state.pipeline_cache, &[pipeline_info], None)
            }
            .map_err(|(_, e)| VulkanError::from(e))?;
            Ok(pipelines[0])
        })();
        match built {
            Ok(pipeline) => {
                self.state.pipelines_created += 1;
                self.state.alpha_fix = Some(CachedAlphaFix {
                    module,
                    layout,
                    pipeline,
                    render_pass,
                });
                Ok((render_pass, pipeline))
            }
            Err(error) => {
                // SAFETY: creation failed partway; nothing was
                // submitted naming these handles.
                unsafe {
                    if render_pass != vk::RenderPass::null() {
                        d.destroy_render_pass(render_pass, None);
                    }
                    if layout != vk::PipelineLayout::null() {
                        d.destroy_pipeline_layout(layout, None);
                    }
                    if module != vk::ShaderModule::null() {
                        d.destroy_shader_module(module, None);
                    }
                }
                Err(error)
            }
        }
    }
}

/// One aspect rectangle's copy region into `offset` of
/// the host buffer, its rows tight at the rectangle's
/// own width.
fn depth_copy_region(
    aspect: vk::ImageAspectFlags,
    rect: PlaneRect,
    offset: u64,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(rect.width)
        .buffer_image_height(rect.height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: aspect,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: rect.x as i32,
            y: rect.y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: rect.width,
            height: rect.height,
            depth: 1,
        })
}

/// One retained depth-stencil image's guest plane bytes,
/// tight rows: the aspect copies encoded in the guest
/// form, depth and separate stencil. `None` where the
/// device format cannot carry a plane the guest named:
/// writing half a surface would leave the other plane
/// stale beside fresh bytes, so the whole read is held
/// back instead. The image rests in transfer-source
/// layout, its writer's fence waited by the caller.
#[allow(clippy::too_many_arguments)]
fn read_depth_image_guest(
    pool: &mut ReadbackPool,
    device: &Device,
    image: vk::Image,
    format: vk::Format,
    width: u32,
    height: u32,
    guest_format: u32,
    write_depth: bool,
    write_stencil: bool,
) -> Result<Option<(Vec<u8>, Vec<u8>)>, VulkanError> {
    let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
        return Ok(None);
    };
    let texels = width as u64 * height as u64;
    let depth_bytes = if write_depth {
        texels * texel_bytes
    } else {
        0
    };
    let stencil_offset = depth_bytes.div_ceil(4) * 4;
    let stencil_bytes = if write_stencil { texels } else { 0 };
    let whole = PlaneRect {
        stencil: false,
        x: 0,
        y: 0,
        width,
        height,
    };
    let mut regions = Vec::new();
    if write_depth {
        regions.push(depth_copy_region(vk::ImageAspectFlags::DEPTH, whole, 0));
    }
    if write_stencil {
        regions.push(depth_copy_region(
            vk::ImageAspectFlags::STENCIL,
            whole,
            stencil_offset,
        ));
    }
    let copied = copy_depth_regions(pool, device, image, stencil_offset + stencil_bytes, &regions)?;
    let copied_stencil =
        &copied[stencil_offset as usize..(stencil_offset + stencil_bytes) as usize];
    let depth = if write_depth {
        match encode_guest_depth(
            guest_format,
            format,
            &copied[..depth_bytes as usize],
            copied_stencil,
            texels as usize,
        ) {
            Some(depth) => depth,
            None => return Ok(None),
        }
    } else {
        Vec::new()
    };
    // A packed surface's stencil already rode into the
    // depth word; only a separate plane writes its own.
    let stencil = if write_stencil && guest_format != 0x0126_6000 {
        copied_stencil.to_vec()
    } else {
        Vec::new()
    };
    Ok(Some((depth, stencil)))
}

/// The retained depth image a plane writer left, newest
/// store first: kept for a sample, staged by its store,
/// then the committed surface an earlier frame stored
/// under the same key. The CPU crossing and the GPU
/// patch resolve the writer through this one lookup, so
/// neither can name a surface the other would not.
fn plane_source_image(
    sampled: &DepthStore<DepthImage>,
    pending: &DepthStore<DepthImage>,
    committed: &DepthStore<DepthImage>,
    writer: &PlaneWriter,
) -> Option<(DepthKey, vk::Image)> {
    [sampled, pending, committed]
        .iter()
        .flat_map(|store| store.entries.iter())
        .find(|(key, entry)| {
            key.0 == writer.depth_addr
                && key.1 == writer.width
                && key.2 == writer.height
                && key.4 == 1
                && (!writer.has_stencil_plane() || entry.stencil_addr == writer.stencil_addr)
        })
        .map(|(key, entry)| (*key, entry.payload.image))
}

/// One plane writer's requested guest bytes from the
/// retained depth surface it left in-chain, newest
/// store first: kept for a sample, staged by its store,
/// then the committed surface an earlier frame stored
/// under the same key. Only the texel rectangles
/// covering the request's ranges copy and encode - a
/// boundary sliver crosses as its own texels, not the
/// whole plane behind a fence drain - and the pieces
/// returned name their tight offsets, byte for byte
/// what the whole-plane read injected at those offsets.
/// `None` where no store holds it - a later write
/// retired it, or the device format cannot carry its
/// stencil - and the mixed reconstruction refuses
/// rather than injecting zeroes.
fn read_plane_guest_bytes(
    pool: &mut ReadbackPool,
    device: &Device,
    sampled: &DepthStore<DepthImage>,
    pending: &DepthStore<DepthImage>,
    committed: &DepthStore<DepthImage>,
    request: &PlaneRequest<'_>,
) -> Result<Option<PlaneBytes>, VulkanError> {
    let writer = request.writer;
    let Some((key, image)) = plane_source_image(sampled, pending, committed, writer) else {
        return Ok(None);
    };
    let format = vk::Format::from_raw(key.3);
    if writer.writes_stencil() && !has_stencil(format) {
        return Ok(None);
    }
    let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
        return Ok(None);
    };
    let Some(rects) = plane_copy_rects(writer, request.ranges) else {
        return Ok(None);
    };
    if rects.is_empty() {
        return Ok(Some(PlaneBytes {
            segments: Vec::new(),
            copied_bytes: 0,
        }));
    }
    // Lay the aspect copies out in one host buffer,
    // each region four-aligned as a copy offset must
    // be: a depth rectangle's depth aspect, plus its
    // stencil aspect where the packed guest word
    // carries the stencil byte; a stencil rectangle's
    // stencil aspect alone.
    struct Laid {
        rect: PlaneRect,
        depth_at: u64,
        stencil_at: u64,
    }
    let mut regions = Vec::new();
    let mut laid = Vec::with_capacity(rects.len());
    let mut total = 0u64;
    let mut copied_bytes = 0u64;
    for rect in rects {
        let texels = rect.width as u64 * rect.height as u64;
        let (mut depth_at, mut stencil_at) = (0, 0);
        if rect.stencil {
            total = total.div_ceil(4) * 4;
            stencil_at = total;
            regions.push(depth_copy_region(vk::ImageAspectFlags::STENCIL, rect, total));
            total += texels;
            copied_bytes += texels;
        } else {
            total = total.div_ceil(4) * 4;
            depth_at = total;
            regions.push(depth_copy_region(vk::ImageAspectFlags::DEPTH, rect, total));
            total += texels * texel_bytes;
            copied_bytes += texels * texel_bytes;
            if writer.guest_format == 0x0126_6000 {
                total = total.div_ceil(4) * 4;
                stencil_at = total;
                regions.push(depth_copy_region(vk::ImageAspectFlags::STENCIL, rect, total));
                total += texels;
                copied_bytes += texels;
            }
        }
        laid.push(Laid {
            rect,
            depth_at,
            stencil_at,
        });
    }
    let copied = copy_depth_regions(pool, device, image, total, &regions)?;
    // Encode each rectangle's texels in the guest form
    // and spell them as one tight piece a row, at the
    // offset that row holds in the whole plane.
    let mut segments = Vec::new();
    for laid in &laid {
        let rect = laid.rect;
        let texels = rect.width as usize * rect.height as usize;
        let guest = if rect.stencil {
            copied[laid.stencil_at as usize..laid.stencil_at as usize + texels].to_vec()
        } else {
            let depth = &copied[laid.depth_at as usize
                ..laid.depth_at as usize + texels * texel_bytes as usize];
            let stencil = if writer.guest_format == 0x0126_6000 {
                &copied[laid.stencil_at as usize..laid.stencil_at as usize + texels]
            } else {
                &[][..]
            };
            match encode_guest_depth(writer.guest_format, format, depth, stencil, texels) {
                Some(guest) => guest,
                None => return Ok(None),
            }
        };
        let sample = if rect.stencil {
            1
        } else {
            writer.depth_sample_bytes()
        };
        let row_bytes = rect.width as usize * sample;
        for row in 0..rect.height as usize {
            segments.push(PlaneSegment {
                stencil: rect.stencil,
                offset: ((rect.y as usize + row) * writer.width as usize + rect.x as usize)
                    * sample,
                bytes: guest[row * row_bytes..(row + 1) * row_bytes].to_vec(),
            });
        }
    }
    // Price the crossing against the whole-plane read
    // it replaces, so the next phone log proves the
    // copy shrank and by how much.
    let whole_texels = writer.width as u64 * writer.height as u64;
    let whole_bytes = whole_texels
        * ((if writer.writes_depth() { texel_bytes } else { 0 })
            + u64::from(writer.writes_stencil()));
    note_once(format!(
        "mixed plane subrect copy {}x{} guest_format {:#x} ranges {} range_bytes {} copied_bytes {} whole_bytes {}",
        writer.width,
        writer.height,
        writer.guest_format,
        request.ranges.len(),
        request.ranges.iter().map(|range| range.len).sum::<usize>(),
        copied_bytes,
        whole_bytes
    ));
    Ok(Some(PlaneBytes {
        segments,
        copied_bytes,
    }))
}
