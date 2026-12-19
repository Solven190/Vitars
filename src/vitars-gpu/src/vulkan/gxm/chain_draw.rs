//! Drawing one scene and whole chains: entry points, retained
//! depth hand-off, readbacks, render passes and sampler/seed caches.

use super::*;

impl GxmSceneRenderer {
    pub fn new(device: &Device) -> Self {
        // A failed creation keeps the null cache pipelines
        // were created with before; it only costs compile
        // time, never correctness.
        // SAFETY: the create info outlives the call and the
        // device is the one this renderer is created for.
        let pipeline_cache = unsafe {
            device
                .handle()
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        }
        .unwrap_or(vk::PipelineCache::null());
        Self {
            state: GxmState {
                device: device.handle().clone(),
                pipelines: Vec::new(),
                pipeline_index: HashMap::with_capacity(128),
                samplers: HashMap::new(),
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
                textures: TextureCache::new(TEXTURE_CACHE_CAP_BYTES),
                vertices: VertexCache::new(),
                pipeline_cache,
            },
            pooled: Vec::new(),
            colour_pool: Vec::new(),
            convert_pool: Vec::new(),
            chain_timing: ChainTiming::default(),
        }
    }

    /// How many pipelines the cache holds; a second scene over the
    /// same pairs must not grow it.
    pub fn cached_pipelines(&self) -> usize {
        self.state.pipelines.len()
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
        let mut destroy = |image: DepthImage| image.destroy(&device);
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
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        commit_depth(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.retained,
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
        &self,
        device: &Device,
        plan: DepthWritebackPlan,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        let Some((key, entry)) = self
            .state
            .pending_depth
            .entries
            .iter()
            .chain(self.state.depth.entries.iter())
            .find(|(key, entry)| {
            key.0 == plan.depth_addr
                && key.1 == plan.width
                && key.2 == plan.height
                && (!plan.write_stencil
                    || plan.guest_format == 0x0126_6000
                    || entry.stencil_addr == plan.stencil_addr)
        }) else {
            return Ok(None);
        };
        let format = vk::Format::from_raw(key.3);
        if plan.write_stencil && !has_stencil(format) {
            return Ok(None);
        }
        let Some(texel_bytes) = depth_copy_texel_bytes(format) else {
            return Ok(None);
        };
        let texels = plan.width as u64 * plan.height as u64;
        let depth_bytes = if plan.write_depth {
            texels * texel_bytes
        } else {
            0
        };
        let stencil_offset = depth_bytes.div_ceil(4) * 4;
        let stencil_bytes = if plan.write_stencil { texels } else { 0 };
        let total = (stencil_offset + stencil_bytes).max(16);
        let d = device.handle().clone();
        let (buffer, memory) = host_buffer(device, total, vk::BufferUsageFlags::TRANSFER_DST)?;
        // Set only when a submitted copy could not be waited
        // or idled: its handles are leaked, never destroyed in
        // flight.
        let mut leaked = false;
        // Every handle created here is destroyed on every path
        // after the fence, or before any submission names it.
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let family = device
                .candidate()
                .graphics_family
                .expect("selection only picks a graphics family");
            let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: pool_info outlives the call.
            let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
            let result = (|| -> Result<Vec<u8>, VulkanError> {
                let command_info = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1);
                // SAFETY: command_info outlives the call.
                let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
                let begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                // SAFETY: the command buffer was just allocated.
                unsafe { d.begin_command_buffer(command, &begin_info) }?;
                let mut regions = Vec::new();
                if plan.write_depth {
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(0)
                            .buffer_row_length(plan.width)
                            .buffer_image_height(plan.height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: plan.width,
                                height: plan.height,
                                depth: 1,
                            }),
                    );
                }
                if plan.write_stencil {
                    regions.push(
                        vk::BufferImageCopy::default()
                            .buffer_offset(stencil_offset)
                            .buffer_row_length(plan.width)
                            .buffer_image_height(plan.height)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::STENCIL,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: plan.width,
                                height: plan.height,
                                depth: 1,
                            }),
                    );
                }
                // SAFETY: recording on the live command buffer;
                // the retained image rests in transfer-source
                // layout, its store made visible by the fence
                // the drawing scene waited, and the buffer
                // outlives the fence wait below.
                unsafe {
                    d.cmd_copy_image_to_buffer(
                        command,
                        entry.payload.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer,
                        &regions,
                    );
                    d.end_command_buffer(command)?;
                }
                let fence_info = vk::FenceCreateInfo::default();
                // SAFETY: fence_info outlives the call.
                let fence = unsafe { d.create_fence(&fence_info, None) }?;
                let commands = [command];
                let submit = vk::SubmitInfo::default().command_buffers(&commands);
                let submitted = {
                    let _queue = device.lock_queue();
                    // SAFETY: submit outlives the call; the queue
                    // lock is held and everything recorded
                    // outlives the fence wait.
                    let sent =
                        unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) };
                    match sent {
                        Ok(()) => {
                            // SAFETY: the fence was just submitted
                            // on this device.
                            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }
                        }
                        Err(error) => Err(error),
                    }
                };
                if submitted.is_err() {
                    // The copy may still be executing: idle the
                    // device before anything it names is
                    // destroyed, and leak rather than destroy
                    // in flight if even that fails.
                    // SAFETY: device_wait_idle is valid on this
                    // device; on error the handles below are
                    // deliberately leaked by the caller path.
                    if unsafe { d.device_wait_idle() }.is_err() {
                        leaked = true;
                        return Err(VulkanError::from(submitted.expect_err("checked above")));
                    }
                }
                // SAFETY: the fence is waited, never submitted,
                // or the device is idle.
                unsafe { d.destroy_fence(fence, None) };
                submitted?;
                // SAFETY: the memory is host-visible and
                // coherent, and the fence proves the copy
                // finished.
                let bytes = unsafe {
                    let mapped = d.map_memory(memory, 0, total, vk::MemoryMapFlags::empty())?;
                    let bytes =
                        std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize).to_vec();
                    d.unmap_memory(memory);
                    bytes
                };
                Ok(bytes)
            })();
            if !leaked {
                // SAFETY: the pool's command buffer is finished
                // or was never submitted.
                unsafe { d.destroy_command_pool(pool, None) };
            }
            result
        })();
        if !leaked {
            // SAFETY: the buffer is finished or was never
            // submitted.
            unsafe {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
        }
        let copied = run?;
        let copied_stencil =
            &copied[stencil_offset as usize..(stencil_offset + stencil_bytes) as usize];
        let depth = if plan.write_depth {
            match encode_guest_depth(
                plan.guest_format,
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
        let stencil = if plan.write_stencil && plan.guest_format != 0x0126_6000 {
            copied_stencil.to_vec()
        } else {
            Vec::new()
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

    /// Materialise one retained colour image's tight bytes
    /// on the CPU, for the consumers that truly need them:
    /// an inexact sample reconstruction or a raw64 window.
    /// The copy queues behind any in-flight
    /// passes on the same queue and its fence proves them
    /// all, so the bytes are the surface as last written;
    /// the image rests in transfer-source layout before and
    /// after. Callers cache the bytes in the entry they
    /// came from, so a surface crosses at most once.
    pub(super) fn read_colour_image(
        device: &Device,
        colour: ColourRef,
    ) -> Result<Arc<[u8]>, VulkanError> {
        let size = colour
            .kind
            .readback_size(colour.width, colour.height)
            .max(16);
        let d = device.handle().clone();
        let (buffer, memory) = host_buffer(device, size, vk::BufferUsageFlags::TRANSFER_DST)?;
        let family = device
            .candidate()
            .graphics_family
            .expect("selection only picks a graphics family");
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: pool_info outlives the call.
        let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: fence_info outlives the call.
        let fence = match unsafe { d.create_fence(&fence_info, None) } {
            Ok(fence) => fence,
            Err(error) => {
                // SAFETY: nothing was submitted naming these.
                unsafe {
                    d.destroy_command_pool(pool, None);
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(error.into());
            }
        };
        let run = (|| -> Result<Vec<u8>, VulkanError> {
            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: command_info outlives the call.
            let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the command buffer was just allocated.
            unsafe { d.begin_command_buffer(command, &begin_info) }?;
            // SAFETY: recording on the live command buffer;
            // the retained image rests in transfer-source
            // layout and its owner outlives this submission,
            // whose fence is waited below.
            unsafe {
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(colour.image)
                        .subresource_range(range)],
                );
                d.cmd_copy_image_to_buffer(
                    command,
                    colour.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    buffer,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: colour.width,
                            height: colour.height,
                            depth: 1,
                        })],
                );
                d.end_command_buffer(command)?;
            }
            let commands = [command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            {
                let _queue = device.lock_queue();
                // SAFETY: submit outlives the call and the
                // queue lock is held.
                unsafe { d.queue_submit(device.graphics_queue(), &[submit], fence) }?;
            }
            // SAFETY: the fence was submitted above.
            unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }?;
            // SAFETY: host-visible coherent memory, sized
            // for the copy the fence proved finished.
            let bytes = unsafe {
                let mapped = d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())?;
                let bytes =
                    std::slice::from_raw_parts(mapped.cast::<u8>(), size as usize).to_vec();
                d.unmap_memory(memory);
                bytes
            };
            Ok(bytes)
        })();
        match run {
            Ok(mut bytes) => {
                // SAFETY: the fence proved the copy finished.
                unsafe {
                    d.destroy_fence(fence, None);
                    d.destroy_command_pool(pool, None);
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                bytes.truncate(
                    colour.kind.readback_size(colour.width, colour.height) as usize
                );
                fix_alpha_not_stored(colour.guest_format, &mut bytes);
                Ok(bytes.into())
            }
            Err(error) => {
                // A failed submit or wait may leave the copy
                // in flight: idle before destroying, and leak
                // rather than destroy in flight if even that
                // fails.
                // SAFETY: device_wait_idle is valid here.
                if unsafe { d.device_wait_idle() }.is_ok() {
                    // SAFETY: the device is idle.
                    unsafe {
                        d.destroy_fence(fence, None);
                        d.destroy_command_pool(pool, None);
                        d.destroy_buffer(buffer, None);
                        d.free_memory(memory, None);
                    }
                }
                Err(error)
            }
        }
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
        match self.submit_scene_from(device, scene, start, intent, &DirectBinds::new())? {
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
    ) -> Result<Result<InFlight, IneligibleReason>, VulkanError> {
        if let ColourStart::Clear(clear) = &start
            && !clear.iter().all(|channel| channel.is_finite())
        {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        let whole = match &start {
            ColourStart::Clear(_) => true,
            ColourStart::LoadCpu(pixels) => scene.target.as_ref().is_some_and(|target| {
                (target.width as usize)
                    .checked_mul(target.height as usize)
                    .and_then(|texels|
                        texels.checked_mul(ColourKind::of(target).bytes_per_texel())
                    )
                    .is_some_and(|bytes| bytes == pixels.len())
            }),
            ColourStart::LoadGpu(colour) => scene.target.as_ref().is_some_and(|target| {
                colour.width == target.width
                    && colour.height == target.height
                    && colour.kind == ColourKind::of(target)
            }),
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
        let planned = match self.plan_scene(device, scene, start, pass_intent, direct) {
            Ok(planned) => planned,
            Err(PlanError::Ineligible(reason)) => return Ok(Err(reason)),
            Err(PlanError::Vulkan(error)) => return Err(error),
        };
        Ok(Ok(self.submit_scene(device, planned)?))
    }

    /// Whether planning `scene` must wait the in-flight
    /// passes first. Composition onto, an exact sample of,
    /// and even a CPU materialisation of a live surface all
    /// queue behind its writer on the same queue, ordered
    /// by barriers, so none of them drains: the retained
    /// image is GPU-resident and its handle is known at
    /// submission. What drains is naming a retained image
    /// an in-flight pass's finish could retire and destroy
    /// under this pass, loading or sampling depth such a
    /// finish could replace, and planning past a full
    /// pipeline or sampler cache, whose clear destroys
    /// objects in-flight submissions still name.
    pub(super) fn chain_must_drain(
        &self,
        scene: &RenderScene,
        live: &[LiveColour],
        flights: &[(usize, InFlight)],
    ) -> bool {
        if flights.is_empty() {
            return false;
        }
        if self.state.pipelines.len() >= 512 || self.state.samplers.len() >= 256 {
            return true;
        }
        // Whether an in-flight pass's finish could retire a
        // retained or depth surface over this guest range:
        // its colour write, or its depth store's two planes.
        let retires = |addr: u32, range: u64| {
            flights.iter().any(|(_, flight)| {
                let planned = &flight.planned;
                (planned.writes_colour
                    && ranges_overlap(addr, range, planned.colour_addr, planned.colour_range))
                    || [planned.depth_store, planned.depth_sample_store]
                        .into_iter()
                        .flatten()
                        .any(|key| {
                            let texels = u64::from(key.1) * u64::from(key.2);
                            ranges_overlap(addr, range, key.0, texels * 4)
                                || ranges_overlap(addr, range, planned.stencil_addr, texels)
                        })
            })
        };
        let Some(target) = scene.target.as_ref() else {
            return true;
        };
        // A first pass loading retained colour names that
        // image; a composition pass names the live one.
        let composes_live = live.iter().any(|held| {
            held.standing
                && held.surface.addr == target.data_addr
                && held.surface.width == target.width
                && held.surface.height == target.height
                && held.surface.stride_px == target.stride_px
                && held.surface.format == target.format
                && held.surface.gamma == target.gamma
        });
        if !composes_live
            && self.state.retained.images.keys().any(|key| {
                *key == retained_key(target)
                    && retires(key.0, surface_bytes(key.3, key.1, key.2, key.4))
            })
        {
            return true;
        }
        // Depth this pass loads could be the surface an
        // in-flight pass stores or overwrites, whatever its
        // draws look like. Both planes count: a colour
        // write over the stencil plane retires the surface
        // at its finish, which would destroy an in-place
        // load's attachment under this pass.
        if scene.depth_addr != 0
            && scene.zls_control & 0x2 != 0
            && (retires(
                if scene.depth_load_addr != 0 {
                    scene.depth_load_addr
                } else {
                    scene.depth_addr
                },
                u64::from(target.width) * u64::from(target.height) * 4,
            ) || {
                // Retirement names the stored entry's
                // stencil plane, which a later scene may
                // spell at another address: check every
                // held surface at this depth address and
                // extent, plus this scene's own spelling.
                let load_addr = if scene.depth_load_addr != 0 {
                    scene.depth_load_addr
                } else {
                    scene.depth_addr
                };
                let texels =
                    u64::from(target.width) * u64::from(target.height);
                let held = self
                    .state
                    .pending_depth
                    .entries
                    .iter()
                    .chain(self.state.depth.entries.iter())
                    .filter(|(key, _)| {
                        key.0 == load_addr
                            && key.1 == target.width
                            && key.2 == target.height
                    })
                    .map(|(_, entry)| entry.stencil_addr);
                held.chain([scene.stencil_addr])
                    .any(|addr| addr != 0 && retires(addr, texels))
            })
        {
            return true;
        }
        scene
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .any(|gxp| {
            gxp.textures
                .iter()
                .chain(gxp.vertex_textures.iter())
                .any(|bound| {
                    let range = texture_guest_bytes(&bound.tex);
                    // A retained sample names that image only
                    // where no live surface answers first.
                    let live_claim = live.iter().any(|held| {
                        held.standing
                            && ranges_overlap(
                                bound.tex.data_addr,
                                range,
                                held.surface.addr,
                                surface_bytes(
                                    held.surface.stride_px,
                                    held.surface.width,
                                    held.surface.height,
                                    held.surface.format,
                                    ),
                                )
                        });
                    (!live_claim
                        && bound.tex.guest_bytes_unwritten
                        && self.state.retained.images.keys().any(|key| {
                            let held = surface_bytes(key.3, key.1, key.2, key.4);
                            ranges_overlap(bound.tex.data_addr, range, key.0, held)
                                && retires(key.0, held)
                        }))
                        // Depth this pass samples could be the
                        // surface an in-flight pass stores or
                        // overwrites.
                        || (depth_sample_shape(&bound.tex, false).is_some()
                            && retires(bound.tex.data_addr, range))
                })
        })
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
    /// strict: named targets, no empty pass, no inexact plane
    /// sample, and every scene eligible whole, or nothing is
    /// handed back. One entry per scene is returned, so a
    /// composed target appears once per pass into it; only its
    /// latest entry is its final image.
    pub fn draw_chain(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        clear: [f32; 4],
        depth_writeback_texels: u32,
    ) -> Result<GxmChainOutcome, VulkanError> {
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
        // A pass with no target, an unnamed target or no
        // effective draw leaves its surface untouched on
        // hardware; skipping it is exact, as on the wgpu
        // chain, where a measured title's every frame opens
        // with such a pass. The presented pass must draw.
        let draws = |scene: &RenderScene| {
            scene.target.as_ref().is_some_and(|target| {
                target.data_addr != 0
                    && scene_draws_anything(scene, target.width, target.height)
            })
        };
        // Borrow the chain as captured when every pass draws;
        // cloning every scene's draw list per frame was pure
        // CPU. Only a chain with a skipped pass pays the copy.
        let named = scenes;
        let filtered: Vec<RenderScene>;
        let scenes: &[RenderScene] = if scenes.iter().all(&draws) {
            scenes
        } else {
            filtered = scenes
                .iter()
                .filter(|scene| draws(scene))
                .cloned()
                .collect();
            &filtered
        };
        if scenes.is_empty() || !named.last().is_some_and(&draws) {
            self.invalidate_chain(named);
            return Ok(GxmChainOutcome::Ineligible(IneligibleReason::ChainShape));
        }
        if let Err(reason) = chain_shape(scenes) {
            self.invalidate_chain(scenes);
            return Ok(GxmChainOutcome::Ineligible(reason));
        }
        let final_addr = scenes
            .last()
            .and_then(|scene| scene.target.as_ref())
            .map(|target| target.data_addr);
        let mut targets: Vec<GxmChainTarget> = Vec::with_capacity(scenes.len());
        // The chain's live surfaces, GPU-resident: a depth
        // store overlapping one ends its standing without
        // removing it from the outcome.
        let mut live: Vec<LiveColour> = Vec::with_capacity(scenes.len());
        let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
        // Which passes a later pass samples the depth or
        // stencil of, by exact descriptor: the writer retains
        // its surface for the chain even when the guest never
        // stores it.
        let retain_depth: Vec<bool> = scenes
            .iter()
            .enumerate()
            .map(|(index, scene)| {
                scenes[index + 1..].iter().any(|later| {
                    later
                        .draws
                        .iter()
                        .filter_map(|draw| draw.gxp.as_ref())
                        .flat_map(|gxp| gxp.textures.iter().chain(gxp.vertex_textures.iter()))
                        .any(|bound| exact_depth_sample(&bound.tex, scene).is_some())
                })
            })
            .collect();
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
        let final_kind = scenes
            .last()
            .and_then(|scene| scene.target.as_ref())
            .map(ColourKind::of);
        // A final a depth store superseded does not stand
        // at commit, so its picture must cross by readback.
        let presentable = retains.last().copied().unwrap_or(false)
            && final_kind.is_some_and(|kind| {
                kind != ColourKind::Raw64
                    && device
                        .format_features(kind.format())
                        .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                    // An image over the retained cap is destroyed
                    // at commit, so its picture must cross by
                    // readback instead of vanishing.
                    && scenes.last().is_some_and(|scene| {
                        scene.target.as_ref().is_some_and(|target| {
                            kind.readback_size(target.width, target.height) <= RETAINED_CAP as u64
                        })
                    })
            });
        if presentable {
            let small_writeback = scenes.last().is_some_and(|scene| {
                scene.target.as_ref().is_some_and(|target| {
                    depth_writeback_texels != 0
                        && ((target.width as u64).saturating_mul(target.height as u64)
                            <= depth_writeback_texels as u64
                            || painted_region_small(scenes, target, depth_writeback_texels))
                })
            });
            if !small_writeback
                && let Some(readback) = readbacks.last_mut()
            {
                *readback = false;
            }
        }
        // Passes submitted but not yet waited, by target
        // index: each pass submits as soon as it is recorded,
        // so the GPU executes it while the CPU plans and
        // records the next, and their fences wait together
        // at the chain's end or the first bookkeeping
        // dependency, instead of stalling the CPU on every
        // pass in turn. Recording every pass first and
        // submitting the batch at the end left the GPU idle
        // for the whole recording. Composition and exact
        // samples queue behind their writer on the GPU.
        let flights: std::cell::RefCell<Vec<(usize, InFlight)>> = std::cell::RefCell::new(Vec::new());
        // Counted for the timing line: a record figure with
        // no draw or materialisation count cannot be split.
        // Which GPU conversions this device carries, from
        // its format answers alone: a conversion it cannot
        // carry keeps the CPU reconstruction in substitution,
        // never a refusal the reconstruction would not make.
        let convert_support = {
            let features = |format| device.format_features(format);
            let sampled_linear = vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
            let unorm = features(vk::Format::R8G8B8A8_UNORM);
            let srgb = features(vk::Format::R8G8B8A8_SRGB);
            ConvertSupport {
                shader: features(vk::Format::R16G16B16A16_SFLOAT)
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                    && unorm.contains(sampled_linear | vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                    && srgb.contains(sampled_linear)
                    && device
                        .image_format_properties(
                            vk::Format::R8G8B8A8_UNORM,
                            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                            vk::ImageCreateFlags::MUTABLE_FORMAT,
                        )
                        .is_some(),
                byte: unorm.contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
                    && srgb.contains(sampled_linear | vk::FormatFeatureFlags::TRANSFER_DST)
                    && [
                        vk::Format::R32G32_UINT,
                        vk::Format::R8G8B8A8_UNORM,
                        vk::Format::R8G8B8A8_SRGB,
                    ]
                    .iter()
                    .all(|format| features(*format).contains(vk::FormatFeatureFlags::TRANSFER_SRC)),
            }
        };
        note_once(format!(
            "conversion support shader {} byte {}",
            convert_support.shader, convert_support.byte
        ));
        let materialisations = std::cell::Cell::new(0u64);
        let conversions = std::cell::Cell::new(0u64);
        let f11_seeds = std::cell::Cell::new(0u64);
        let scene_stats = std::cell::Cell::new(SceneStats::default());
        let vertex_before = self.state.vertices.stats();
        let record_started = std::time::Instant::now();
        // The record split for the timing line: the three
        // buckets cover the loop whole, so their sum is the
        // record figure and the next log proves the split.
        let mut substitute_time = std::time::Duration::ZERO;
        let mut plan_submit_time = std::time::Duration::ZERO;
        let mut mid_drain_time = std::time::Duration::ZERO;
        let mut mid_drains = 0u64;
        for (index, scene) in scenes.iter().enumerate() {
            // The drain judgement and any wait it forces.
            let mid_drain_started = std::time::Instant::now();
            if self.chain_must_drain(scene, &live, &flights.borrow()) {
                mid_drains += 1;
                if let Err(error) =
                    self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live)
                {
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
            mid_drain_time += mid_drain_started.elapsed();
            let substitute_started = std::time::Instant::now();
            // A CPU materialisation queues its copy on the same
            // queue, so the passes it reads must be submitted
            // first: flush the batch on demand, only then.
            let materialize = |colour: ColourRef| {
                materialisations.set(materialisations.get() + 1);
                flush_flights(device, &mut flights.borrow_mut())?;
                Self::read_colour_image(device, colour)
            };
            // A conversion pipeline is probed at
            // substitution, where a full cache or a failed
            // compile still leaves the CPU overlay to
            // answer the binding instead of refusing the
            // scene the overlay would have drawn.
            let converts = &mut self.state.colour_converts;
            let pipeline_cache = self.state.pipeline_cache;
            let mut convert_ready = |spec: ColourConvertSpec| {
                let ready = colour_convert_pipeline(converts, pipeline_cache, device, spec).is_ok();
                if !ready {
                    note_once(format!(
                        "conversion pipeline unavailable spec surface {:#x} colour_selector {}                          descriptor {:#x} descriptor_selector {} float_source {};                          CPU reconstruction answers",
                        spec.surface_base,
                        spec.colour_selector,
                        spec.descriptor_base,
                        spec.descriptor_selector,
                        spec.float_source
                    ));
                }
                ready
            };
            let (substituted, direct) = match substitute_rendered(
                scene,
                &mut live,
                &mut self.state.retained,
                &materialize,
                &mut convert_ready,
                convert_support,
            ) {
                Ok(pair) => pair,
                Err(PlanError::Ineligible(reason)) => {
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
                    return Ok(GxmChainOutcome::Ineligible(reason));
                }
                Err(PlanError::Vulkan(error)) => {
                    let _ =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            };
            substitute_time += substitute_started.elapsed();
            // Everything left in the iteration: conversion
            // counting, chain start, planning, recording and
            // submitting the scene.
            let plan_submit_started = std::time::Instant::now();
            {
                // Distinct conversions this scene executes,
                // as planning dedupes them: one spelling
                // bound by many draws converts once. Keys
                // borrow the binds; counting allocates no
                // string a bind.
                let mut shader_seen: Vec<(ColourConvertSpec, vk::Image)> =
                    Vec::with_capacity(direct.len());
                let mut byte_seen: Vec<(u32, u32, u64, &[ByteCopy])> =
                    Vec::with_capacity(direct.len());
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
                            selector,
                            offset,
                            ..
                        }) => {
                            let same = |held: &(u32, u32, u64, &[ByteCopy])| {
                                held.0 == *row_bytes
                                    && held.1 == *selector
                                    && held.2 == *offset
                                    && held.3.len() == copies.len()
                                    && held.3.iter().zip(copies).all(|(held, copy)| {
                                        held.source.image == copy.source.image
                                            && held.rows == copy.rows
                                            && held.shift == copy.shift
                                    })
                            };
                            if byte_seen.iter().any(same) {
                                false
                            } else {
                                byte_seen.push((*row_bytes, *selector, *offset, copies));
                                true
                            }
                        }
                        SampleBind::Direct(_) => false,
                    };
                    if fresh {
                        conversions.set(conversions.get() + 1);
                    }
                }
            }
            let target = scene.target.as_ref().expect("chain shape checked");
            // Composition loads the target's latest image; a
            // first pass loads the image earlier frames left
            // in this exact target, clearing only when it is
            // new - the tiler loads the surface at scene
            // begin, and a title that wants a clear draws
            // one. The clear-every-frame knob gates
            // intermediates only: the presented image loads
            // across frames regardless.
            let is_final = Some(target.data_addr) == final_addr;
            let (start, live_source) = match self.chain_start(
                device,
                target,
                &mut live,
                if is_final { clear } else { [0.0, 0.0, 0.0, 0.0] },
                !is_final && crate::gpu_state::rtt_clear_every_frame(),
            ) {
                Ok(start) => start,
                Err(error) => {
                    let _ =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            };
            if alpha_fix_needed(target.format, ColourKind::of(target))
                && matches!(start, ColourStart::LoadGpu(_))
            {
                f11_seeds.set(f11_seeds.get() + 1);
            }
            let intent = PassIntent {
                retain_depth_sample: retain_depth[index],
                readback: readbacks[index],
                retain_colour: retains[index],
                // A GPU load renders in place where planning
                // allows it, instead of seeding a fresh
                // attachment with a whole-surface copy.
                adopt_colour: retains[index]
                    && matches!(start, ColourStart::LoadGpu(_)),
            };
            match self.submit_scene_from(device, &substituted, start, intent, &direct) {
                Ok(Ok(flight)) => {
                    let target = scene.target.as_ref().expect("chain shape checked");
                    targets.push(GxmChainTarget {
                        data_addr: target.data_addr,
                        width: target.width,
                        height: target.height,
                        stride_px: target.stride_px,
                        format: target.format,
                        gamma: target.gamma,
                        // Filled by `drain_flights` where this
                        // pass reads back; empty where its
                        // colour stayed on the GPU.
                        rgba: Arc::from(&[][..]),
                        depth_writeback: None,
                        final_image: None,
                    });
                    let mut stats = scene_stats.get();
                    stats.sets += flight.stats.sets;
                    stats.writes += flight.stats.writes;
                    stats.arena_bytes += flight.stats.arena_bytes;
                    scene_stats.set(stats);
                    let mut slot = LiveColour::new(TargetSurface::from(target));
                    slot.gpu = flight.colour_ref;
                    if flight.planned.adopt_colour {
                        slot.adopted_from = live_source;
                    }
                    live.push(slot);
                    flights.borrow_mut().push((index, flight));
                    ranges.push((
                        target.data_addr,
                        surface_bytes(
                            target.stride_px,
                            target.width,
                            target.height,
                            target.format
                        ),
                    ));
                    // This pass's depth store is the later
                    // write over any colour image it overlaps,
                    // its own included: none of them is the
                    // surface a later pass composes onto or
                    // samples.
                    if let Some((addr, range)) =
                        depth_store_range(scene, crate::gpu_state::zls_on())
                    {
                        let mut standing: Vec<bool> =
                            live.iter().map(|slot| slot.standing).collect();
                        mark_superseded(&ranges, &mut standing, addr, range);
                        // The store writes the stencil plane too.
                        mark_superseded(
                            &ranges,
                            &mut standing,
                            scene.stencil_addr,
                            (target.width as u64).saturating_mul(target.height as u64),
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
                    if let Err(error) =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live)
                    {
                        self.recycle_live(&mut live);
                        self.invalidate_chain(scenes);
                        return Err(error);
                    }
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Ok(GxmChainOutcome::Ineligible(reason));
                }
                Err(error) => {
                    let _ =
                        self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live);
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
            plan_submit_time += plan_submit_started.elapsed();
        }
        let recorded = record_started.elapsed();
        let drain_started = std::time::Instant::now();
        if let Err(error) =
            self.drain_flights(device, &mut flights.borrow_mut(), &mut targets, &mut live)
        {
            self.recycle_live(&mut live);
            self.invalidate_chain(scenes);
            return Err(error);
        }
        let timing = &mut self.chain_timing;
        timing.count += 1;
        timing.record += recorded;
        timing.drain += drain_started.elapsed();
        timing.substitute += substitute_time;
        timing.plan_submit += plan_submit_time;
        timing.mid_drain += mid_drain_time;
        timing.mid_drains += mid_drains;
        timing.draws += scenes.iter().map(|scene| scene.draws.len() as u64).sum::<u64>();
        timing.materialisations += materialisations.get();
        timing.conversions += conversions.get();
        timing.f11_seeds += f11_seeds.get();
        let stats = scene_stats.get();
        timing.sets += stats.sets;
        timing.writes += stats.writes;
        timing.arena_bytes += stats.arena_bytes;
        let vertex_after = self.state.vertices.stats();
        timing.vertex_hits += vertex_after.0 - vertex_before.0;
        timing.vertex_misses += vertex_after.1 - vertex_before.1;
        if timing.count >= 30 {
            let timing = std::mem::take(&mut self.chain_timing);
            let count = f64::from(timing.count);
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: chain timing over {} chains: record {:.1}ms drain {:.1}ms avg, {:.0} draws/chain, {:.1} materialisations/chain, {:.1} conversions/chain, {:.1} f11-seeds/chain, {:.0} sets/chain, {:.0} writes/chain, {:.0} arena KB/chain, {:.0} vertex-cache hits/chain, {:.0} misses/chain, {} pipelines held, {} resident geometry KB, substitute {:.1}ms plan+submit {:.1}ms mid-drain {:.1}ms {:.1} mid-drains/chain",
                timing.count,
                timing.record.as_secs_f64() * 1000.0 / count,
                timing.drain.as_secs_f64() * 1000.0 / count,
                timing.draws as f64 / count,
                timing.materialisations as f64 / count,
                timing.conversions as f64 / count,
                timing.f11_seeds as f64 / count,
                timing.sets as f64 / count,
                timing.writes as f64 / count,
                timing.arena_bytes as f64 / count / 1024.0,
                timing.vertex_hits as f64 / count,
                timing.vertex_misses as f64 / count,
                self.state.pipelines.len(),
                self.state.vertices.gpu_bytes() / 1024,
                timing.substitute.as_secs_f64() * 1000.0 / count,
                timing.plan_submit.as_secs_f64() * 1000.0 / count,
                timing.mid_drain.as_secs_f64() * 1000.0 / count,
                timing.mid_drains as f64 / count,
            );
        }
        // Stored depth-stencil small enough for a CPU reader
        // is read back for guest memory before anything
        // commits, latest store only: a later pass writing
        // colour or depth over either plane is the surface's
        // final contents, not this store. Reading first means
        // the retained cap can never evict the surface under
        // the readback, and a readback error invalidates the
        // chain like any other.
        let zls_on = crate::gpu_state::zls_on();
        for index in 0..scenes.len() {
            let Some(plan) = depth_writeback_plan(&scenes[index], zls_on, depth_writeback_texels)
            else {
                continue;
            };
            if depth_writeback_superseded(&scenes[index + 1..], zls_on, &plan) {
                continue;
            }
            match self.read_depth_writeback(device, plan) {
                Ok(writeback) => targets[index].depth_writeback = writeback,
                Err(error) => {
                    self.recycle_live(&mut live);
                    self.invalidate_chain(scenes);
                    return Err(error);
                }
            }
        }
        // The whole chain drew: only now do its standing
        // images become the retained surfaces, in pass order
        // so a composed target's latest image is the one kept
        // and cap eviction can never fire under a live frame.
        // An image a depth store superseded is not recorded
        // even when a later colour write retired that store
        // before commit: recording it would resurrect colour
        // the depth write already replaced. Each record
        // retires committed depth its target overwrites; the
        // depth commit behind them retires retained colour
        // in turn, so the later write of the two kinds is
        // the one retained.
        // An in-place composition rendered into its source
        // slot's image: ownership moves to the composing
        // slot and the source records nothing, so the image
        // is recorded once, as the latest surface.
        for index in 0..live.len() {
            if let Some(source) = live[index].adopted_from.take() {
                live[index].owned = live[source].owned.take();
                live[source].standing = false;
            }
        }
        let destroy_device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&destroy_device);
        let mut destroy_colour =
            colour_recycler(&mut self.colour_pool, destroy_device.clone());
        for ((scene, drawn), slot) in scenes.iter().zip(&targets).zip(&mut live) {
            if !slot.standing {
                if let Some(image) = slot.owned.take() {
                    destroy_colour(image);
                }
                continue;
            }
            let target = scene.target.as_ref().expect("chain shape checked");
            let cpu = slot
                .cpu
                .clone()
                .or_else(||
                (!drawn.rgba.is_empty()).then(|| drawn.rgba.clone())
            );
            let bytes = ColourKind::of(target).readback_size(target.width, target.height)
                as usize;
            debug_assert!(slot.owned.is_some() || cpu.is_some());
            record_colour(
                &mut self.state.retained,
                &mut self.state.depth,
                retained_key(target),
                slot.owned.take(),
                cpu,
                bytes,
                &mut destroy,
                &mut destroy_colour,
            );
        }
        drop(destroy_colour);
        self.commit_pending_depth();
        // The final picture, still on the GPU, when its
        // retained image survived commit standing and
        // sampleable. Commit may have retired it (a depth
        // store over it, the cap): then the caller falls
        // back to the readback bytes, which is why a
        // non-standing final kept its readback above only
        // through the small-writeback rule - a superseded
        // final with no readback and no image would leave
        // no picture, so it is checked here against the
        // retained store rather than assumed.
        if presentable
            && let Some(last) = targets.last_mut()
            && last.rgba.is_empty()
        {
            let key = scenes
                .last()
                .and_then(|scene| scene.target.as_ref())
                .map(retained_key);
            if let Some(gpu) = key
                .and_then(|key| self.state.retained.images.get(&key))
                .and_then(|entry| entry.gpu.as_ref())
                .filter(|gpu| gpu.present_view != vk::ImageView::null() && gpu.initialized)
            {
                last.final_image = Some(GxmFinalImage {
                    image: gpu.image,
                    view: gpu.present_view,
                    width: gpu.width,
                    height: gpu.height,
                });
            }
        }
        Ok(GxmChainOutcome::Drawn(targets))
    }

    /// The colour start of one chain pass: the latest live
    /// image of its exact target, the retained image an
    /// earlier frame left there, or a clear. GPU images
    /// seed on the GPU, an F11F11F10 surface's unstored
    /// alpha lane forced there as the seed lands.
    pub(super) fn chain_start(
        &mut self,
        _device: &Device,
        target: &RttTarget,
        live: &mut [LiveColour],
        clear: [f32; 4],
        clear_every_frame: bool,
    ) -> Result<(ColourStart, Option<usize>), VulkanError> {
        if let Some((index, slot)) = live.iter_mut().enumerate().rev().find(|(_, slot)| {
            slot.standing
                && slot.surface.addr == target.data_addr
                && slot.surface.width == target.width
                && slot.surface.height == target.height
                && slot.surface.stride_px == target.stride_px
                && slot.surface.format == target.format
                && slot.surface.gamma == target.gamma
        }) {
            if let Some(gpu) = slot.gpu {
                return Ok((ColourStart::LoadGpu(gpu), Some(index)));
            } else if let Some(cpu) = &slot.cpu {
                return Ok((ColourStart::LoadCpu(cpu.clone()), None));
            }
            debug_assert!(false, "a composing surface retained its image");
            return Ok((ColourStart::Clear(clear), None));
        }
        // Raw64 clears every frame: no cross-frame
        // accumulation of register words.
        if ColourKind::of(target) == ColourKind::Raw64 {
            return Ok((ColourStart::Clear([0.0; 4]), None));
        }
        Ok((
            self.state
                .retained
                .start(retained_key(target), clear, clear_every_frame),
            None,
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
        let device = self.state.device.clone();
        let mut destroy = |image: DepthImage| image.destroy(&device);
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        self.state.pending_depth.discard(&mut destroy);
        self.state.sampled_depth.discard(&mut destroy);
        for scene in scenes {
            if let Some(target) = &scene.target {
                self.state.retained.invalidate(target, &mut destroy_colour);
                let range =
                    surface_bytes(target.stride_px, target.width, target.height, target.format);
                self.state
                    .depth
                    .invalidate_range(target.data_addr, range, &mut destroy);
            }
            // The depth surfaces at the target's extent, or the
            // extent a depth-only pass rasterised at.
            let (width, height) = scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
                .or(scene.depth_extent)
                .unwrap_or((1, 1));
            let texels = (width as u64).saturating_mul(height as u64);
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
    }

    /// The offscreen render pass for `depth_format` at `samples`
    /// and one colour/depth start and depth end, created on
    /// first use. Colour clears or loads and stores; a
    /// multisampled colour attachment instead discards its
    /// samples and resolves into the single-sample image the
    /// caller reads back, and a composition load seeds its
    /// samples inside the pass, so its load variant is the
    /// clear one. Depth-stencil clears or loads the retained
    /// surface the load copy seeded, and stores only when the
    /// store copy follows. Every attachment is left in
    /// attachment layout for the caller's barriers (the
    /// readback and the depth store copy in `execute`), and a
    /// loaded attachment arrives in that layout from its
    /// seeding copy's barrier.
    pub(super) fn render_pass(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        dest_input: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        self.render_pass_preserving(
            device,
            depth_format,
            colour,
            samples,
            load_colour,
            load_depth,
            store_depth,
            false,
            dest_input,
        )
    }

    /// [`Self::render_pass`], optionally storing every
    /// attachment at the pass end: a destination-read split
    /// ends and resumes the pass, so the multisampled colour
    /// samples and the depth-stencil surface must survive the
    /// boundary exactly, where an ordinary pass discards what
    /// nothing later reads.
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
    ) -> Result<vk::RenderPass, VulkanError> {
        let variant = [
            load_colour as usize,
            load_depth as usize,
            store_depth as usize,
            preserve as usize,
            dest_input as usize,
        ];
        // The clear variant is the set's anchor: pipelines are
        // planned against it, so it exists before another variant
        // joins it.
        if variant[..4] != [0, 0, 0, 0]
            && !self.state.render_passes.iter().any(|passes| {
                passes.depth_format == depth_format
                    && passes.colour == colour
                    && passes.samples == samples
            })
        {
            self.render_pass(device, depth_format, colour, samples, false, false, false, dest_input)?;
        }
        if let Some(pass) = self
            .state
            .render_passes
            .iter()
            .find(|passes| {
                passes.depth_format == depth_format
                    && passes.colour == colour
                    && passes.samples == samples
            })
            .and_then(|passes| passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]])
        {
            return Ok(pass);
        }
        let d = device.handle();
        let load_or_clear = |load: bool| {
            if load {
                vk::AttachmentLoadOp::LOAD
            } else {
                vk::AttachmentLoadOp::CLEAR
            }
        };
        let multisampled = samples > 1;
        let mut attachments = vec![
            vk::AttachmentDescription::default()
                .format(colour.format())
                .samples(sample_flags(samples))
                .load_op(load_or_clear(load_colour))
                .store_op(if multisampled && !preserve {
                    vk::AttachmentStoreOp::DONT_CARE
                } else {
                    vk::AttachmentStoreOp::STORE
                })
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(if load_colour {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                })
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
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
        ];
        if multisampled {
            // The resolve target: the retained single-sample
            // image. The resolve overwrites every texel, so
            // nothing loads into it; it is stored and left in
            // attachment layout for the readback barrier.
            attachments.push(
                vk::AttachmentDescription::default()
                    .format(colour.format())
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            );
        }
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
        let resolve_refs = [vk::AttachmentReference::default()
            .attachment(2)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let mut subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colour_refs)
            .depth_stencil_attachment(&depth_ref);
        if multisampled {
            subpass = subpass.resolve_attachments(&resolve_refs);
        }
        if dest_input {
            subpass = subpass.input_attachments(&input_refs);
        }
        let subpasses = [subpass];
        // Entry: texture uploads (fragment reads), the seeding
        // copies (transfer writes) and any earlier use of the
        // attachments must finish before the loads, clears and
        // draws. Exit: the colour and depth-stencil writes must
        // be visible to whatever reads them next, the readback
        // and store copies' transfer reads included - the depth
        // store copy reads exactly what the fragment tests wrote.
        let mut dependencies = vec![
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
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
        let index = match self.state.render_passes.iter().position(|passes| {
            passes.depth_format == depth_format
                && passes.colour == colour
                && passes.samples == samples
        }) {
            Some(index) => index,
            None => {
                self.state.render_passes.push(RenderPasses {
                    depth_format,
                    colour,
                    samples,
                    passes: [[[[[None; 2]; 2]; 2]; 2]; 2],
                });
                self.state.render_passes.len() - 1
            }
        };
        let passes = &mut self.state.render_passes[index];
        debug_assert!(
            passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]].is_none()
        );
        passes.passes[variant[0]][variant[1]][variant[2]][variant[3]][variant[4]] = Some(pass);
        Ok(pass)
    }

    pub(super) fn sampler(&mut self, device: &Device, key: SamplerKey) -> PlanResult<vk::Sampler> {
        if let Some(sampler) = self.state.samplers.get(&key) {
            return Ok(*sampler);
        }
        if self.state.samplers.len() >= 256 {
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
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
        // SAFETY: info outlives the call.
        let sampler =
            unsafe { device.handle().create_sampler(&info, None) }.map_err(VulkanError::from)?;
        self.state.samplers.insert(key, sampler);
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
        colour: ColourKind,
        alpha_fix: bool,
        render_pass: vk::RenderPass,
    ) -> Result<usize, VulkanError> {
        if let Some(index) = self.state.seed_pipelines.iter().position(|seed| {
            seed.samples == samples
                && seed.depth_format == depth_format
                && seed.colour == colour
                && seed.alpha_fix == alpha_fix
        }) {
            return Ok(index);
        }
        // The retained texel, loaded exactly: no filtering can
        // invent a colour the retained image does not hold.
        // An F11F11F10 seed forces the alpha lane its guest
        // format never stored, preserving the RGB halves.
        let (tex_ty, out_ty, load) = if colour == ColourKind::Raw64 {
            (
                "texture_2d<u32>",
                "vec2<u32>",
                "textureLoad(seed_tex, vec2<i32>(pos.xy), 0).xy",
            )
        } else if alpha_fix {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                "vec4<f32>(textureLoad(seed_tex, vec2<i32>(pos.xy), 0).rgb, 1.0)",
            )
        } else {
            (
                "texture_2d<f32>",
                "vec4<f32>",
                "textureLoad(seed_tex, vec2<i32>(pos.xy), 0)",
            )
        };
        let words = wgsl_to_spirv(&format!(
            "@group(0) @binding(0) var seed_tex: {tex_ty};
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
                 let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
                 return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
             }}
             @fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) {out_ty} {{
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
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(sample_flags(samples));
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
                self.state.seed_pipelines.push(CachedSeed {
                    samples,
                    depth_format,
                    colour,
                    alpha_fix,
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
