//! Scene resources, command recording, submission and
//! finishing a submitted scene.

use super::*;

/// The retained image a scene's depth store copies into, owned
/// until submission registers it in the pending store. Declared
/// before `SceneResources` in `execute`, so on an error path the
/// resources drop first - idling the device when a submission
/// may still name this image - and only then is it destroyed.
pub(super) struct StagedDepthImage {
    pub(super) device: ash::Device,
    pub(super) image: Option<DepthImage>,
}

impl Drop for StagedDepthImage {
    fn drop(&mut self) {
        if let Some(image) = &self.image {
            image.destroy(&self.device);
        }
    }
}

/// The retained image a scene's colour copies into, owned
/// until its fence hands it to the chain's live slot. As
/// the depth guard, it drops after the scene resources, so
/// an error path idles before it destroys.
pub(super) struct StagedColourImage {
    pub(super) device: ash::Device,
    pub(super) image: Option<ColourImage>,
}

impl Drop for StagedColourImage {
    fn drop(&mut self) {
        if let Some(image) = &self.image {
            image.destroy(&self.device);
        }
    }
}

/// Everything one scene execution holds, destroyed in reverse order
/// on drop after an idle if a submission may still be running.
/// A set that drew whole returns to the renderer's pool instead.
pub(super) struct SceneResources {
    pub(super) device: ash::Device,
    pub(super) colour_image: vk::Image,
    pub(super) colour_memory: vk::DeviceMemory,
    pub(super) colour_view: vk::ImageView,
    /// The multisampled colour attachment a multisampled pass
    /// rasterises into, resolving into `colour_image`; null at
    /// one sample, where `colour_image` is the attachment.
    pub(super) msaa_image: vk::Image,
    pub(super) msaa_memory: vk::DeviceMemory,
    pub(super) msaa_view: vk::ImageView,
    /// The retained colour uploaded for the seed draw of a
    /// multisampled composition load; null otherwise.
    pub(super) seed_image: vk::Image,
    pub(super) seed_memory: vk::DeviceMemory,
    pub(super) seed_view: vk::ImageView,
    /// The destination copy a destination-reading draw binds;
    /// null when no draw reads the destination.
    pub(super) dest_image: vk::Image,
    pub(super) dest_memory: vk::DeviceMemory,
    pub(super) dest_view: vk::ImageView,
    pub(super) depth_image: vk::Image,
    pub(super) depth_memory: vk::DeviceMemory,
    pub(super) depth_view: vk::ImageView,
    pub(super) framebuffer: vk::Framebuffer,
    /// Framebuffer over the retained colour/depth attachments
    /// this scene renders directly into; null when it renders
    /// into the pooled attachments `framebuffer` names.
    pub(super) direct_framebuffer: vk::Framebuffer,
    /// The retained depth image's own view, where this
    /// scene renders directly into it; borrowed, never
    /// destroyed with the scene.
    pub(super) direct_depth_view: vk::ImageView,
    pub(super) command: vk::CommandBuffer,
    pub(super) arena_buffer: vk::Buffer,
    pub(super) arena_memory: vk::DeviceMemory,
    pub(super) staging_buffer: vk::Buffer,
    pub(super) staging_memory: vk::DeviceMemory,
    pub(super) readback_buffer: vk::Buffer,
    pub(super) readback_memory: vk::DeviceMemory,
    /// Persistent host mappings of the arena, staging and
    /// readback memories, as addresses (0 when unmapped):
    /// mapping and unmapping three buffers a pass was driver
    /// work a pooled set never needed to repeat. Unmapped in
    /// drop before the memories are freed.
    pub(super) mapped: [usize; 3],
    pub(super) textures: Vec<(vk::Image, vk::DeviceMemory, vk::ImageView)>,
    /// Which texture entries this struct must not destroy
    /// through `textures`: a retained-cache hit it already
    /// held, a miss handed to the cache after the fence,
    /// or a converted image `converted` owns.
    pub(super) cached_textures: Vec<bool>,
    /// The converted images this scene's conversions write,
    /// taken from the renderer's pool by shape or created
    /// whole; `converted_at` names each texture entry's
    /// converted image, where it has one. A scene that
    /// drew whole returns them to the pool at its fence;
    /// any other drop destroys them here.
    pub(super) converted: Vec<ConvertedImage>,
    pub(super) converted_at: Vec<Option<usize>>,
    /// Views over retained depth-stencil surfaces a depth
    /// conversion reads, and the alpha-fix framebuffer,
    /// destroyed with the scene.
    pub(super) convert_views: Vec<vk::ImageView>,
    pub(super) convert_framebuffers: Vec<vk::Framebuffer>,
    pub(super) descriptor_pool: vk::DescriptorPool,
    /// Descriptor sets allocated from `descriptor_pool`
    /// for `held_layouts`, kept with the pooled set: a
    /// later scene spelling the same layouts in the same
    /// order binds these again instead of resetting the
    /// pool and allocating its sets whole. Their contents
    /// are rewritten whole before every bind, so nothing
    /// a previous scene named is read through them.
    pub(super) held_sets: Vec<vk::DescriptorSet>,
    pub(super) held_layouts: Vec<vk::DescriptorSetLayout>,
    /// The layout epoch `held_sets` were allocated in.
    pub(super) held_epoch: u64,
    pub(super) command_pool: vk::CommandPool,
    pub(super) fence: vk::Fence,
    pub(super) submitted: bool,
    /// The pooled shape and capacities, once created whole.
    pub(super) meta: Option<ScenePoolMeta>,
}

impl SceneResources {
    pub(super) fn new(device: &ash::Device) -> Self {
        Self {
            device: device.clone(),
            colour_image: vk::Image::null(),
            colour_memory: vk::DeviceMemory::null(),
            colour_view: vk::ImageView::null(),
            msaa_image: vk::Image::null(),
            msaa_memory: vk::DeviceMemory::null(),
            msaa_view: vk::ImageView::null(),
            seed_image: vk::Image::null(),
            seed_memory: vk::DeviceMemory::null(),
            seed_view: vk::ImageView::null(),
            dest_image: vk::Image::null(),
            dest_memory: vk::DeviceMemory::null(),
            dest_view: vk::ImageView::null(),
            depth_image: vk::Image::null(),
            depth_memory: vk::DeviceMemory::null(),
            depth_view: vk::ImageView::null(),
            framebuffer: vk::Framebuffer::null(),
            direct_framebuffer: vk::Framebuffer::null(),
            direct_depth_view: vk::ImageView::null(),
            command: vk::CommandBuffer::null(),
            arena_buffer: vk::Buffer::null(),
            arena_memory: vk::DeviceMemory::null(),
            staging_buffer: vk::Buffer::null(),
            staging_memory: vk::DeviceMemory::null(),
            readback_buffer: vk::Buffer::null(),
            readback_memory: vk::DeviceMemory::null(),
            mapped: [0; 3],
            textures: Vec::new(),
            cached_textures: Vec::new(),
            converted: Vec::new(),
            converted_at: Vec::new(),
            convert_views: Vec::new(),
            convert_framebuffers: Vec::new(),
            descriptor_pool: vk::DescriptorPool::null(),
            held_sets: Vec::new(),
            held_layouts: Vec::new(),
            held_epoch: 0,
            command_pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            submitted: false,
            meta: None,
        }
    }
}

impl Drop for SceneResources {
    fn drop(&mut self) {
        if self.submitted {
            // SAFETY: the device is live; its owner outlives this struct.
            let _ = unsafe { self.device.device_wait_idle() };
        }
        // SAFETY: every non-null handle was created on this device by
        // the execution that owns this struct, and nothing submitted
        // is still running (fence waited, idled above, or never sent).
        unsafe {
            let d = &self.device;
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.command_pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.command_pool, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                d.destroy_descriptor_pool(self.descriptor_pool, None);
            }
            for framebuffer in &self.convert_framebuffers {
                d.destroy_framebuffer(*framebuffer, None);
            }
            for view in &self.convert_views {
                d.destroy_image_view(*view, None);
            }
            for image in &self.converted {
                image.destroy(d);
            }
            for ((image, memory, view), cached) in
                self.textures.iter().zip(&self.cached_textures)
            {
                if *cached {
                    continue;
                }
                d.destroy_image_view(*view, None);
                d.destroy_image(*image, None);
                d.free_memory(*memory, None);
            }
            if self.direct_framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.direct_framebuffer, None);
            }
            if self.framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.framebuffer, None);
            }
            for (buffer, memory, mapped) in [
                (self.readback_buffer, self.readback_memory, self.mapped[2]),
                (self.staging_buffer, self.staging_memory, self.mapped[1]),
                (self.arena_buffer, self.arena_memory, self.mapped[0]),
            ] {
                if mapped != 0 {
                    d.unmap_memory(memory);
                }
                if buffer != vk::Buffer::null() {
                    d.destroy_buffer(buffer, None);
                }
                if memory != vk::DeviceMemory::null() {
                    d.free_memory(memory, None);
                }
            }
            if self.depth_view != vk::ImageView::null() {
                d.destroy_image_view(self.depth_view, None);
            }
            if self.depth_image != vk::Image::null() {
                d.destroy_image(self.depth_image, None);
            }
            if self.depth_memory != vk::DeviceMemory::null() {
                d.free_memory(self.depth_memory, None);
            }
            if self.dest_view != vk::ImageView::null() {
                d.destroy_image_view(self.dest_view, None);
            }
            if self.dest_image != vk::Image::null() {
                d.destroy_image(self.dest_image, None);
            }
            if self.dest_memory != vk::DeviceMemory::null() {
                d.free_memory(self.dest_memory, None);
            }
            if self.seed_view != vk::ImageView::null() {
                d.destroy_image_view(self.seed_view, None);
            }
            if self.seed_image != vk::Image::null() {
                d.destroy_image(self.seed_image, None);
            }
            if self.seed_memory != vk::DeviceMemory::null() {
                d.free_memory(self.seed_memory, None);
            }
            if self.msaa_view != vk::ImageView::null() {
                d.destroy_image_view(self.msaa_view, None);
            }
            if self.msaa_image != vk::Image::null() {
                d.destroy_image(self.msaa_image, None);
            }
            if self.msaa_memory != vk::DeviceMemory::null() {
                d.free_memory(self.msaa_memory, None);
            }
            if self.colour_view != vk::ImageView::null() {
                d.destroy_image_view(self.colour_view, None);
            }
            if self.colour_image != vk::Image::null() {
                d.destroy_image(self.colour_image, None);
            }
            if self.colour_memory != vk::DeviceMemory::null() {
                d.free_memory(self.colour_memory, None);
            }
        }
    }
}

/// Copy `bytes` into a persistent host mapping at `offset`.
/// The mapping is host-visible and coherent and sized for the
/// write by the pool shape that created it, and nothing
/// submitted reads it yet (or, for readback, the fence proved
/// the copy finished).
pub(super) fn write_mapped(mapped: usize, offset: usize, bytes: &[u8]) {
    debug_assert!(mapped != 0);
    // SAFETY: as above; the caller owns the mapping's buffer
    // and no submission names it while this runs.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (mapped as *mut u8).add(offset),
            bytes.len()
        );
    }
}

/// Submit lists kept for reuse: a scene's descriptor
/// layouts, set lists, infos and writes return cleared,
/// so a steady scene allocates none of them. The
/// binding list borrows the plan and the write list
/// borrows the infos, so neither pools; the allocated
/// set list is the driver's own return.
#[derive(Default)]
pub(super) struct SubmitSpares {
    attach_views: Vec<Option<vk::ImageView>>,
    layouts: Vec<vk::DescriptorSetLayout>,
    group_sets: Vec<[vk::DescriptorSet; 3]>,
    texture_sets: Vec<vk::DescriptorSet>,
    draw_sets: Vec<[vk::DescriptorSet; 4]>,
    convert_sets: Vec<Option<(vk::DescriptorSet, vk::Framebuffer)>>,
    patch_sets: Vec<Vec<vk::DescriptorSet>>,
    encode_sets: Vec<Vec<Option<vk::DescriptorSet>>>,
    seed_encode_sets: Vec<Option<vk::DescriptorSet>>,
    buffer_infos: Vec<vk::DescriptorBufferInfo>,
    image_infos: Vec<vk::DescriptorImageInfo>,
    convert_infos: Vec<vk::DescriptorImageInfo>,
    convert_writes: Vec<(vk::DescriptorSet, u32, usize)>,
    patch_writes: Vec<(vk::DescriptorSet, u32, vk::DescriptorType, usize)>,
    decode_writes: Vec<(vk::DescriptorSet, usize)>,
}

/// One submitted scene whose fence has not been waited yet:
/// its plan, resources and staged colour stay alive until
/// `finish_scene` proves the submission done. Its surface
/// bookkeeping already landed at submission, so finishing
/// only confirms ownership and reads back. Field order is
/// drop order: the resources idle a submitted scene before
/// either colour guard destroys an image it named.
pub(super) struct InFlight {
    pub(super) planned: PlannedScene,
    pub(super) res: SceneResources,
    pub(super) staged_colour: StagedColourImage,
    /// The retained colour image this pass rendered in
    /// place in, taken out of the retained store at
    /// submission; ownership hands on at the fence.
    pub(super) adopted_colour: StagedColourImage,
    /// The retained colour image's handle, known at
    /// submission so a later pass can compose onto or
    /// sample it before this fence is waited.
    pub(super) colour_ref: Option<ColourRef>,
    pub(super) readback_size: u64,
    /// Sets, descriptor writes and arena bytes this scene
    /// spent, for the chain timing line.
    pub(super) stats: SceneStats,
}

/// Command binds one recording issued for guest draws,
/// by family: the record split's bind ledger, so a chain
/// log proves whether recording still rebinds per draw.
/// Seed, conversion and expansion binds are not guest
/// draws and stay uncounted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BindCounts {
    pub(super) descriptor_full: u64,
    pub(super) descriptor_texture: u64,
    pub(super) vertex: u64,
    pub(super) index: u64,
    pub(super) pipeline: u64,
    pub(super) viewport: u64,
    pub(super) scissor: u64,
    pub(super) stencil: u64,
}

impl BindCounts {
    pub(super) fn add(&mut self, other: BindCounts) {
        self.descriptor_full += other.descriptor_full;
        self.descriptor_texture += other.descriptor_texture;
        self.vertex += other.vertex;
        self.index += other.index;
        self.pipeline += other.pipeline;
        self.viewport += other.viewport;
        self.scissor += other.scissor;
        self.stencil += other.stencil;
    }
}

/// How a vertex placement binds: the offset remainder
/// under one row, and the whole rows before it as the
/// draw's `vertexOffset`. A placement on a row boundary
/// binds the buffer base; one between boundaries binds
/// its remainder, so arena placements at one stride
/// share a handful of bound offsets instead of rebinding
/// per draw. The clamped zero vertex keeps its slot:
/// bound remainder plus `(vertex_count + vertexOffset)`
/// rows is the zero row after the packed vertices,
/// exactly where binding the placement whole fetched it.
/// A stride of zero, or a row count past `i32`, binds
/// the placement whole as before.
pub(super) fn vertex_bind(offset: u64, packed_stride: u32) -> (u64, i32) {
    if packed_stride == 0 {
        return (offset, 0);
    }
    let stride = u64::from(packed_stride);
    match i32::try_from(offset / stride) {
        Ok(rows) => (offset % stride, rows),
        Err(_) => (offset, 0),
    }
}

/// How an index placement binds: the buffer base, and
/// the placement in elements as the draw's `firstIndex`,
/// so arena placements share one index bind per element
/// width instead of rebinding per draw. Arena geometry
/// reserves four-aligned and a resident buffer binds at
/// zero, so the division is exact; a placement it cannot
/// spell - misaligned, or past `u32` elements - binds
/// whole as before.
pub(super) fn index_bind(offset: u64, index_type: vk::IndexType) -> (u64, u32) {
    let bytes = match index_type {
        vk::IndexType::UINT16 => 2,
        vk::IndexType::UINT32 => 4,
        _ => return (offset, 0),
    };
    if !offset.is_multiple_of(bytes) {
        return (offset, 0);
    }
    match u32::try_from(offset / bytes) {
        Ok(first) => (0, first),
        Err(_) => (offset, 0),
    }
}

/// What one scene's recording spent, counted exact.
#[derive(Clone, Copy, Default)]
pub(super) struct SceneStats {
    pub(super) sets: u64,
    /// Of `sets`, how many the pooled resource set
    /// already held from its previous scene.
    pub(super) sets_reused: u64,
    pub(super) writes: u64,
    /// Candidate descriptor groups that split a set a
    /// draw, and their draws: the timing line's fallback
    /// frequency and cost.
    pub(super) fallback_groups: u64,
    pub(super) fallback_draws: u64,
    pub(super) arena_bytes: ArenaBytes,
    pub(super) sa_dedup_hits: u64,
    pub(super) sa_dedup_bytes: u64,
    pub(super) window_dedup_hits: u64,
    pub(super) window_dedup_bytes: u64,
    pub(super) depth_dedup_hits: u64,
    pub(super) depth_dedup_bytes: u64,
    /// Raster pixels of a pass whose depth attachment
    /// no reader touches, zero where it is touched:
    /// the depthless spelling's deciding size.
    pub(super) depth_unused_pixels: u64,
    pub(super) depth_unused_passes: u64,
    /// Stored colour texels of a pass no reader touches,
    /// zero where one does: the discard-store spelling's
    /// deciding size. The stored image is single-sample
    /// even where the pass multisamples - the samples
    /// discard and the resolve stores - so no sample
    /// multiplier stands here, unlike the depth pair.
    pub(super) colour_store_unread_pixels: u64,
    pub(super) colour_store_unread_passes: u64,
    pub(super) binds: BindCounts,
}

/// Submit every recorded-but-unsubmitted flight in pass order
/// in one queue submission, fenced by the last: queue order
/// proves the earlier passes done when that fence signals.
/// The chain flushes after each pass it records, so the GPU
/// executes that pass while the CPU plans the next; a CPU
/// materialisation flushes first so its copy queues behind
/// the passes it reads.
pub(super) fn flush_flights(
    device: &Device,
    flights: &mut [(Option<usize>, InFlight)],
) -> Result<(), VulkanError> {
    let pending: Vec<usize> = flights
        .iter()
        .enumerate()
        .filter(|(_, (_, flight))| !flight.res.submitted)
        .map(|(index, _)| index)
        .collect();
    if pending.is_empty() {
        return Ok(());
    }
    let commands: Vec<[vk::CommandBuffer; 1]> =
        pending.iter().map(|&i| [flights[i].1.res.command]).collect();
    let submits: Vec<vk::SubmitInfo> = commands
        .iter()
        .map(|command| vk::SubmitInfo::default().command_buffers(command))
        .collect();
    let fence = flights[*pending.last().expect("pending checked")].1.res.fence;
    for &i in &pending {
        flights[i].1.res.submitted = true;
    }
    let _queue = device.lock_queue();
    // SAFETY: submits and the command buffers they name outlive
    // the call; the queue lock is held and every resource the
    // recordings name outlives the fence wait in
    // `drain_flights`, which owns the flights until then. On
    // error some batches may have submitted, which `submitted`
    // already states, so drops idle before destroying.
    unsafe { device.handle().queue_submit(device.graphics_queue(), &submits, fence) }?;
    Ok(())
}

impl GxmSceneRenderer {
    /// Create the scene's resources, record uploads and draws,
    /// and submit without waiting: the caller decides when the
    /// fence is waited, so a chain's independent passes overlap
    /// the CPU planning of the next instead of stalling on
    /// every pass's readback in turn.
    pub(super) fn submit_scene(
        &mut self,
        device: &Device,
        planned: PlannedScene,
    ) -> Result<InFlight, VulkanError> {
        let mut spares = std::mem::take(&mut self.state.submit_spares);
        // A multisampled composition load clears its samples
        // and seeds them inside the pass, so it takes the clear
        // variant; only a single-sample load loads its image.
        // Only a destination read the input attachment does
        // not serve splits the pass and pays the preserve
        // stores; an input-attachment scene draws in one
        // pass and discards what nothing later reads, as an
        // ordinary scene does.
        let needs_dest =
            !planned.dest_input && planned.draws.iter().any(|draw| draw.needs_dest);
        // A live self window cuts the pass before its
        // reader, as a destination copy does, and resumes
        // loading both attachments.
        let needs_cut = needs_dest
            || planned
                .draws
                .iter()
                .any(|draw| !draw.self_refills.is_empty());
        // A raw expansion samples the multisampled
        // attachment per sample after the pass, so its
        // samples must be stored, not discarded.
        let preserve = needs_cut || planned.expand.is_some();
        // A colour store no reader touches discards, but
        // only uncut: every segment of a cut stores, since
        // the resumed pass loads the colour the split left
        // and a later cut copies the attachment a resumed
        // segment ended. Preserve alone does not store a
        // single-sample colour, so the store is spelled.
        let colour_unread =
            colour_store_unread(planned.depth_only, planned.retain_colour, planned.readback);
        let render_pass = self.render_pass_preserving(
            device,
            planned.depth_format,
            planned.colour,
            planned.samples,
            (planned.start.loads() || !planned.self_start.is_empty())
                && planned.samples == 1,
            planned.depth_load.is_some(),
            planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
            preserve,
            planned.dest_input,
            planned.depth_only,
            planned.depth_unused,
            !colour_unread || needs_cut,
        )?;
        // The resumed pass after a cut loads the attachments
        // exactly as the split left them.
        let resume_pass = if needs_cut {
            Some(self.render_pass_preserving(
                device,
                planned.depth_format,
                planned.colour,
                planned.samples,
                true,
                true,
                planned.depth_store.is_some() || planned.depth_sample_store.is_some(),
                true,
                planned.dest_input,
                planned.depth_only,
                planned.depth_unused,
                true,
            )?)
        } else {
            None
        };
        let d = device.handle().clone();
        let mut staged = StagedDepthImage {
            device: d.clone(),
            image: None,
        };
        let mut staged_colour = StagedColourImage {
            device: d.clone(),
            image: None,
        };
        let set_plan_started = std::time::Instant::now();
        // The scene's descriptor sets planned whole: shared
        // per judged group where dynamic offsets carry
        // them, texture sets deduplicated, counts exact
        // for the pool accounting below.
        let bindings: Vec<DrawBinding> = planned
            .draws
            .iter()
            .map(|draw| {
                let cached = &self.state.pipelines[draw.pipeline];
                DrawBinding {
                    pipeline: draw.pipeline,
                    dynamic: cached.dynamic,
                    samplers: (
                        cached.key.sampler_units.len(),
                        cached.key.vertex_sampler_units.len(),
                    ),
                    uniforms: &draw.uniforms,
                    textures: &draw.textures,
                    needs_dest: draw.needs_dest,
                }
            })
            .collect();
        let mut set_spares = std::mem::take(&mut self.state.set_plan_spares);
        let set_plan = plan_scene_sets(
            &bindings,
            planned.dest_input,
            planned.arena.len() as u64,
            &mut set_spares,
        );
        let set_plan_time = set_plan_started.elapsed();
        // The fixed resources come from the pool when a set of
        // this exact shape already drew whole, and are created
        // whole otherwise; either way they are this scene's
        // alone until it recycles or drops them.
        let needs = scene_needs(&planned, render_pass, needs_dest, &set_plan);
        // Best fit: the smallest pooled set that fits, so a
        // large set stays for the scene that needs it.
        let mut res = match self
            .pooled
            .iter()
            .enumerate()
            .filter(|(_, held)| held.meta.is_some_and(|meta| meta.fits(&needs)))
            .min_by_key(|(_, held)| {
                held.meta
                    .map(|meta| meta.buffers.iter().sum::<u64>())
                    .unwrap_or(u64::MAX)
            })
            .map(|(index, _)| index)
        {
            // Remove, not swap-remove: pool order is recycle
            // order, and eviction at recycle takes the front
            // as the longest idle set.
            Some(index) => self.pooled.remove(index),
            None => {
                self.state.resources_created += 1;
                create_scene_resources(device, &planned, &needs)?
            }
        };
        // The image this scene's depth-stencil is retained in,
        // for a hand-off store or a later sample alike: pooled
        // by shape where a replaced surface left one, created
        // whole otherwise. The attachment usage stays because
        // a view may not be created over a transfer-only
        // image, and sampled usage rides along where the
        // format allows it, for a later conversion to read.
        // Its view is the depth attachment this scene renders
        // directly into, and it stages on with the image
        // instead of dying with `res` at the fence.
        if planned.adopt_depth {
            // The retained depth image is the attachment
            // itself, through the view it already holds;
            // ownership transfers at registration.
            let (_, _, view) = planned.depth_load.expect("adopted depth loads");
            res.direct_depth_view = view;
        } else if planned.depth_store.is_some() || planned.depth_sample_store.is_some() {
            staged.image = Some(match take_pooled_depth(
                &mut self.depth_pool,
                planned.width,
                planned.height,
                planned.depth_format,
                planned.samples,
                planned.depth_store_sampleable,
            ) {
                Some(image) => image,
                None => {
                    let (image, memory, view) = create_image_samples(
                        device,
                        planned.width,
                        planned.height,
                        planned.depth_format,
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | if planned.depth_store_sampleable {
                                vk::ImageUsageFlags::SAMPLED
                            } else {
                                vk::ImageUsageFlags::empty()
                            },
                        depth_aspect(planned.depth_format),
                        sample_flags(planned.samples),
                    )?;
                    self.state.depth_images_created += 1;
                    DepthImage {
                        image,
                        memory,
                        view,
                        width: planned.width,
                        height: planned.height,
                        format: planned.depth_format,
                        samples: planned.samples,
                        sampleable: planned.depth_store_sampleable,
                    }
                }
            });
            res.direct_depth_view = staged.image.as_ref().expect("staged above").view;
        }
        // The image this scene's colour is retained in, for
        // composition, sampling or the next frame: pooled by
        // shape where a replaced surface left one, created
        // whole otherwise. Sampled usage rides along where
        // the format allows it, for a direct sample.
        if planned.retain_colour && !planned.adopt_colour {
            // A raw64 surface samples through reinterpretation
            // views, so both spellings must sample on this
            // device before a direct bind may name it; where
            // one cannot, the CPU reconstruction answers.
            let sampleable = if planned.colour == ColourKind::Raw64 {
                [
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::Format::R32G32_SFLOAT,
                ]
                    .iter()
                    .all(|format| {
                        device
                            .format_features(*format)
                            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                    })
            } else {
                device
                    .format_features(planned.colour.format())
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
            };
            // Only a NaN-capable float surface encodes
            // from its raw halves, so only its image pays
            // mutable format for the integer view; a raw
            // seed into this surface writes through the
            // integer view of the same image, so it pays
            // mutable format too, and a pooled image
            // serves it only where its integer view
            // proves the mutable creation.
            let raw_seed = matches!(
                &planned.start,
                ColourStart::LoadSeed(SeedPlan::Decode { spec, .. }) if spec.raw_texels
            );
            let raw_view = sampleable
                && planned.colour == ColourKind::Float16
                && self.convert_support.byte_encode_raw
                && matches!(
                    planned.guest_format & 0xF180_0000,
                    0xF000_0000 | 0x0080_0000 | 0x1080_0000
                );
            staged_colour.image = Some(
                match take_pooled_colour(
                    &mut self.colour_pool,
                    planned.stored_width,
                    planned.stored_height,
                    planned.colour,
                    sampleable,
                    raw_view || raw_seed,
                ) {
                    Some(image) => image,
                    None => {
                        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST
                            | if planned.colour != ColourKind::Raw64
                                && dest_input_format(device, planned.colour)
                            {
                                vk::ImageUsageFlags::INPUT_ATTACHMENT
                            } else {
                                vk::ImageUsageFlags::empty()
                            }
                            | if sampleable {
                                vk::ImageUsageFlags::SAMPLED
                            } else {
                                vk::ImageUsageFlags::empty()
                            };
                        // An sRGB surface presents through a
                        // UNORM view of the same texels, a
                        // raw64 surface samples through half and
                        // float views of its words, and a float
                        // surface encodes or seeds through an
                        // integer view of its raw halves; each
                        // needs mutable format at creation, the
                        // float surface only where that encode
                        // or seed can run.
                        let (image, memory, view) = if planned.colour == ColourKind::Srgb8
                            || raw_seed
                            || (sampleable
                                && (planned.colour != ColourKind::Float16 || raw_view))
                        {
                            create_image_mutable(
                            device,
                            planned.stored_width,
                            planned.stored_height,
                            planned.colour.format(),

                                usage,




                            vk::ImageAspectFlags::COLOR,
                        )?
                        } else {
                            create_image(
                                device,
                                planned.stored_width,
                                planned.stored_height,
                                planned.colour.format(),
                                usage,
                                vk::ImageAspectFlags::COLOR,
                            )?
                        };
                        let present_view = if !sampleable || planned.colour == ColourKind::Raw64 {
                            vk::ImageView::null()
                        } else if planned.colour == ColourKind::Srgb8 {
                            let info = vk::ImageViewCreateInfo::default()
                                .image(image)
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(vk::Format::R8G8B8A8_UNORM)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                });
                            // SAFETY: info names the bound image
                            // just created mutable-format.
                            match unsafe { d.create_image_view(&info, None) } {
                                Ok(view) => view,
                                Err(error) => {
                                    // SAFETY: nothing submitted
                                    // names the image yet.
                                    unsafe {
                                        d.destroy_image_view(view, None);
                                        d.destroy_image(image, None);
                                        d.free_memory(memory, None);
                                    }
                                    return Err(error.into());
                                }
                            }
                        } else {
                            view
                        };
                        let mut sample_views = [vk::ImageView::null(); 2];
                        if sampleable {
                            // A float surface whose guest format
                            // stores no alpha samples through an
                            // alpha-one view of the same texels,
                            // so a direct bind reads the alpha
                            // the guest format spells, not the
                            // fragment's; its second view is the
                            // integer spelling of its raw halves
                            // a NaN-capable encode reads.
                            let alpha_one = vk::ComponentMapping {
                                r: vk::ComponentSwizzle::R,
                                g: vk::ComponentSwizzle::G,
                                b: vk::ComponentSwizzle::B,
                                a: vk::ComponentSwizzle::ONE,
                            };
                            let identity = vk::ComponentMapping::default();
                            let views: &[(vk::Format, vk::ComponentMapping)] = match planned.colour
                            {
                                ColourKind::Raw64 => &[
                                    (vk::Format::R16G16B16A16_SFLOAT, identity),
                                    (vk::Format::R32G32_SFLOAT, identity),
                                ],
                                ColourKind::Unorm8 => &[(vk::Format::R8G8B8A8_SRGB, identity)],
                                ColourKind::Float16 if raw_view => {
                                    &[
                                        (vk::Format::R16G16B16A16_SFLOAT, alpha_one),
                                        (vk::Format::R32G32_UINT, identity),
                                    ]
                                }
                                ColourKind::Float16 => {
                                    &[(vk::Format::R16G16B16A16_SFLOAT, alpha_one)]
                                }
                                ColourKind::Srgb8 => &[],
                            };
                            for (slot, (format, components)) in sample_views.iter_mut().zip(views) {
                                let info = vk::ImageViewCreateInfo::default()
                                    .image(image)
                                    .view_type(vk::ImageViewType::TYPE_2D)
                                    .format(*format)
                                    .components(*components)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::COLOR,
                                        base_mip_level: 0,
                                        level_count: 1,
                                        base_array_layer: 0,
                                        layer_count: 1,
                                    });
                                // SAFETY: info names the bound image
                                // just created mutable-format.
                                match unsafe { d.create_image_view(&info, None) } {
                                    Ok(created) => *slot = created,
                                    Err(error) => {
                                        // SAFETY: nothing submitted
                                        // names the image yet.
                                        unsafe {
                                            for created in sample_views {
                                                if created != vk::ImageView::null() {
                                                    d.destroy_image_view(created, None);
                                                }
                                            }
                                            if present_view != vk::ImageView::null()
                                                && present_view != view
                                            {
                                                d.destroy_image_view(present_view, None);
                                            }
                                            d.destroy_image_view(view, None);
                                            d.destroy_image(image, None);
                                            d.free_memory(memory, None);
                                        }
                                        return Err(error.into());
                                    }
                                }
                            }
                        }
                        ColourImage {
                            image,
                            memory,
                            view,
                            present_view,
                            sample_views,
                            width: planned.stored_width,
                            height: planned.stored_height,
                            kind: planned.colour,
                            sampleable,
                            initialized: false,
                        }
                    }
                },
            );
        }
        // Render directly into the retained images: the colour
        // attachment (or the multisample resolve target) is the
        // retained colour image itself and the depth attachment
        // is the staged retained depth, so no pass copies its
        // surface out whole after drawing - on a tiler each such
        // copy stored every tile, copied it and loaded it again.
        // A framebuffer over those views is this scene's alone;
        // the pooled attachments stay for passes retaining
        // nothing.
        // A raw pass resolves into the pooled picture and
        // expands into the retained grid after: the
        // retained image is no framebuffer attachment.
        let direct_colour = if planned.raw_msaa {
            None
        } else {
            staged_colour.image.as_ref().map(|image| image.view)
        }
        .or(match &planned.start {
                ColourStart::LoadGpu(colour) if planned.adopt_colour => {
                    Some(colour.view)
                }
                _ => None,
            });
        let direct_depth = (res.direct_depth_view != vk::ImageView::null())
            .then_some(res.direct_depth_view);
        if direct_colour.is_some() || direct_depth.is_some() {
            let colour_view = direct_colour.unwrap_or(res.colour_view);
            let depth_view = direct_depth.unwrap_or(res.depth_view);
            // A depth-only framebuffer names the depth
            // view alone, a depthless one no depth view,
            // as their render passes do.
            let views = if planned.depth_only {
                vec![depth_view]
            } else if planned.depth_unused && planned.samples > 1 {
                vec![res.msaa_view, colour_view]
            } else if planned.depth_unused {
                vec![colour_view]
            } else if planned.samples > 1 {
                vec![res.msaa_view, depth_view, colour_view]
            } else {
                vec![colour_view, depth_view]
            };
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&views)
                .width(planned.width)
                .height(planned.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and
            // names live views of the pass's formats and counts;
            // the resume pass differs only in load/store ops, so
            // it is compatible with this framebuffer as it is
            // with the pooled one.
            res.direct_framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
        }
        // Texture staging first, then the composition seed: the
        // record step copies it from this offset into the colour
        // target before the load pass begins.
        let seed_offset = planned.staging_len as u64;
        // A scaled pass seeds from the guest surface
        // upscaled whole: nearest blocks, so the load is
        // the surface the guest left at the scaled extent.
        let seed_upscaled;
        let seed_bytes: &[u8] = match &planned.start {
            ColourStart::LoadCpu(pixels) if planned.scale > 1 => {
                seed_upscaled = upscale_nearest_2x(
                    pixels,
                    planned.stored_width,
                    planned.stored_height,
                );
                &seed_upscaled
            }
            ColourStart::LoadCpu(pixels) => pixels,
            ColourStart::Clear(_) | ColourStart::LoadGpu(_) | ColourStart::LoadSeed(_) => &[],
        };
        // Every mapped upload copy in one interval - arena,
        // texture staging and seed - so the split names the
        // whole host-to-mapping cost a scene pays, not the
        // arena's share of it. The seed's upscale above is
        // planning work and stays outside.
        let arena_write_started = std::time::Instant::now();
        if !planned.arena.is_empty() {
            write_mapped(res.mapped[0], 0, &planned.arena);
        }
        // Each staging piece from where its bytes live:
        // filled pieces from the staging list, plain
        // texture copies straight from the decode, the
        // one host copy those bytes make.
        for write in &planned.staging_writes {
            match &write.source {
                StagingSource::Filled(range) => {
                    write_mapped(res.mapped[1], write.dst, &planned.staging[range.clone()]);
                }
                StagingSource::Direct(source, range) => {
                    write_mapped(res.mapped[1], write.dst, &source[range.clone()]);
                }
            }
        }
        if !seed_bytes.is_empty() {
            write_mapped(res.mapped[1], seed_offset as usize, seed_bytes);
        }
        let arena_write_time = arena_write_started.elapsed();
        // The readback's own size, whatever scratch the
        // byte-view conversions stage through the same
        // buffer before it: capacity is not length.
        let readback_size = planned.colour.readback_size(planned.width, planned.height);

        // Attachment views for gamma and cube conversions,
        // aligned with `planned.textures`: the sample view
        // in `res.textures` is sRGB or cube, the
        // framebuffer names the layer-0 view the
        // conversion writes through.
        let mut attach_views = std::mem::take(&mut spares.attach_views);
        attach_views.clear();
        attach_views.reserve(planned.textures.len());
        res.textures.reserve(planned.textures.len());
        res.cached_textures.reserve(planned.textures.len());
        res.converted_at.reserve(planned.textures.len());
        for texture in &planned.textures {
            if let Some((image, view)) = texture.cached {
                res.textures.push((image, vk::DeviceMemory::null(), view));
                res.cached_textures.push(true);
                res.converted_at.push(None);
                attach_views.push(None);
                continue;
            }
            // A converted image is a colour attachment or a
            // transfer destination first and a sampled image
            // after, as an uploaded one is. It comes from
            // the pool by exact shape where a scene that
            // drew whole left one, and is created whole
            // otherwise; either way this scene owns it
            // until its fence returns it.
            let shape = match (&texture.colour_sample, &texture.depth_sample) {
                (
                    Some(
                        ColourSamplePlan::Shader {
                            spec,
                            gamma,
                            convert,
                            ..
                        }
                        | ColourSamplePlan::SelfWindow {
                            spec,
                            gamma,
                            convert,
                            ..
                        },
                    ),
                    _,
                ) => {
                    Some(ConvertedShape {
                        width: texture.width,
                        height: texture.height,
                        levels: texture.levels,
                        layers: texture.layers,
                        cube: texture.cube,
                        format: convert_format(*spec),
                        usage: vk::ImageUsageFlags::SAMPLED
                            | vk::ImageUsageFlags::COLOR_ATTACHMENT
                            | if texture.cube || texture.generate_mips {
                                vk::ImageUsageFlags::TRANSFER_SRC
                                    | vk::ImageUsageFlags::TRANSFER_DST
                            } else {
                                vk::ImageUsageFlags::empty()
                            },
                        view_kind: if descriptor_is_wide(spec.descriptor_base) {
                            0
                        } else if *gamma {
                            1
                        } else {
                            2
                        },
                        render_pass: self.state.colour_converts[*convert].render_pass,
                    })
                }
                (
                    Some(ColourSamplePlan::Byte {
                        components,
                        decode,
                        ..
                    }),
                    _,
                ) => Some(ConvertedShape {
                    width: texture.width,
                    height: texture.height,
                    levels: texture.levels,
                    layers: texture.layers,
                    cube: texture.cube,
                    // A guest decode writes the
                    // reconstruction's image whole: half
                    // texels, or the byte image sampled
                    // through its sRGB view under gamma.
                    format: match decode {
                        Some(decode) => guest_decode_format(decode.spec),
                        None => texture.format,
                    },
                    usage: vk::ImageUsageFlags::SAMPLED
                        | if decode.is_some() {
                            vk::ImageUsageFlags::COLOR_ATTACHMENT
                        } else {
                            vk::ImageUsageFlags::TRANSFER_DST
                        }
                        | if texture.cube || texture.generate_mips {
                            vk::ImageUsageFlags::TRANSFER_SRC
                                | if decode.is_some() {
                                    vk::ImageUsageFlags::TRANSFER_DST
                                } else {
                                    vk::ImageUsageFlags::empty()
                                }
                        } else {
                            vk::ImageUsageFlags::empty()
                        },
                    view_kind: match decode {
                        Some(decode) if decode.spec.float_output() => 0,
                        Some(_) if texture.format == vk::Format::R8G8B8A8_SRGB => 1,
                        Some(_) => 2,
                        None if *components == 0 => 0,
                        None => 2 + components,
                    },
                    render_pass: match decode {
                        Some(decode) => self.state.guest_decodes[decode.pipeline].render_pass,
                        None => vk::RenderPass::null(),
                    },
                }),
                (None, Some(sample)) => Some(ConvertedShape {
                    width: texture.width,
                    height: texture.height,
                    levels: texture.levels,
                    layers: texture.layers,
                    cube: texture.cube,
                    format: texture.format,
                    usage: vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    view_kind: 0,
                    render_pass: self.state.depth_converts[sample.convert].render_pass,
                }),
                (None, None) => None,
            };
            if let Some(shape) = shape {
                let image = match take_pooled_converted(&mut self.convert_pool, shape) {
                    Some(image) => image,
                    None => {
                        self.state.resources_created += 1;
                        create_converted_image(device, shape)?
                    }
                };
                attach_views.push(
                    (image.extra_view != vk::ImageView::null()).then_some(image.extra_view),
                );
                res.textures.push((image.image, image.memory, image.sample_view));
                res.cached_textures.push(true);
                res.converted_at.push(Some(res.converted.len()));
                res.converted.push(image);
                continue;
            }
            res.cached_textures.push(false);
            res.converted_at.push(None);
            attach_views.push(None);
            res.textures.push(create_image_layers(
                device,
                texture.width,
                texture.height,
                texture.levels,
                texture.layers,
                texture.cube,
                texture.format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | if texture.generate_mips {
                        vk::ImageUsageFlags::TRANSFER_SRC
                    } else {
                        vk::ImageUsageFlags::empty()
                    },
                vk::ImageAspectFlags::COLOR,
            )?);
        }

        // The composition seed of a multisampled load: its
        // pipeline from the cache and one sampled-image set.
        let seed_pipeline = if planned.samples > 1 && planned.start.loads() {
            Some(self.seed_pipeline(
                device,
                planned.samples,
                planned.depth_format,
                planned.depth_unused,
                planned.colour,
                alpha_fix_needed(planned.guest_format, planned.colour)
                    && matches!(planned.start, ColourStart::LoadGpu(_)),
                planned.raw_msaa,
                render_pass,
            )?)
        } else {
            None
        };
        // A single-sample F11F11F10 GPU seed forces its
        // unstored alpha lane in a pass of its own before
        // the guest draws, over the attachment the seed
        // landed in; the framebuffer rides with the
        // conversion framebuffers for destruction.
        let alpha_fix = if planned.samples == 1
            && alpha_fix_needed(planned.guest_format, planned.colour)
            && matches!(planned.start, ColourStart::LoadGpu(_))
        {
            let (alpha_pass, alpha_pipeline) = self.alpha_fix_pipeline(device)?;
            let attachments = [direct_colour.unwrap_or(res.colour_view)];
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(alpha_pass)
                .attachments(&attachments)
                .width(planned.width)
                .height(planned.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and
            // names the live colour attachment view.
            let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
            res.convert_framebuffers.push(framebuffer);
            Some((alpha_pass, alpha_pipeline, framebuffer))
        } else {
            None
        };
        // A GPU overlap seed writes the attachment
        // through its decode or conversion pipeline,
        // probed at chain start where the CPU seed could
        // still answer, so the cached pipeline is held.
        // An sRGB attachment takes the seed through its
        // UNORM view: the bytes land raw, as the CPU
        // seed's upload spelled them, never re-encoded.
        // A NaN-capable float attachment takes it
        // through its integer view: the half bits land
        // whole, a NaN's sign and payload included.
        let gpu_seed = match &planned.start {
            ColourStart::LoadSeed(plan) => {
                let (render_pass, pipeline) = match plan {
                    SeedPlan::Decode { spec, .. } => {
                        let index = self
                            .state
                            .guest_decodes
                            .iter()
                            .position(|held| held.spec == *spec)
                            .expect("seed decode probed at chain start");
                        (self.state.guest_decodes[index].render_pass, index)
                    }
                    SeedPlan::Convert { spec, .. } => {
                        let index = self
                            .state
                            .colour_converts
                            .iter()
                            .position(|held| held.spec == *spec)
                            .expect("seed conversion probed at chain start");
                        (self.state.colour_converts[index].render_pass, index)
                    }
                };
                let reinterpret = if planned.colour == ColourKind::Srgb8 {
                    Some(vk::Format::R8G8B8A8_UNORM)
                } else if matches!(
                    plan,
                    SeedPlan::Decode { spec, .. } if spec.raw_texels
                ) {
                    Some(vk::Format::R16G16B16A16_UINT)
                } else {
                    None
                };
                let attach_view = if let Some(format) = reinterpret {
                    match staged_colour.image.as_ref() {
                        Some(image)
                            if format == vk::Format::R8G8B8A8_UNORM
                                && image.present_view != vk::ImageView::null() =>
                        {
                            image.present_view
                        }
                        staged => {
                            let info = vk::ImageViewCreateInfo::default()
                                .image(staged.map_or(res.colour_image, |image| image.image))
                                .view_type(vk::ImageViewType::TYPE_2D)
                                .format(format)
                                .subresource_range(vk::ImageSubresourceRange {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    base_mip_level: 0,
                                    level_count: 1,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                });
                            // SAFETY: info names the mutable-format
                            // attachment image, held by the staged
                            // guard or `res` through the fence.
                            let view = unsafe { d.create_image_view(&info, None) }?;
                            res.convert_views.push(view);
                            view
                        }
                    }
                } else {
                    direct_colour.unwrap_or(res.colour_view)
                };
                let attachments = [attach_view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&attachments)
                    .width(planned.width)
                    .height(planned.height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call
                // and names the live attachment view.
                let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
                res.convert_framebuffers.push(framebuffer);
                Some((pipeline, framebuffer))
            }
            _ => None,
        };
        // Every descriptor set the scene binds, allocated in
        // one call and written in one update. Layout order:
        // sets 0, 1 and 3 a group, one a deduplicated
        // texture set, one a conversion, one the seed.
        let mut alloc_update_time = std::time::Duration::ZERO;
        let alloc_started = std::time::Instant::now();
        let convert_count = planned
            .textures
            .iter()
            .filter(|texture| {
                texture.depth_sample.is_some()
                    || matches!(
                        texture.colour_sample,
                        Some(
                            ColourSamplePlan::Shader { .. }
                                | ColourSamplePlan::SelfWindow { .. }
                                | ColourSamplePlan::Byte {
                                    decode: Some(_),
                                    ..
                                }
                        )
                    )
            })
            .count();
        let mut layouts = std::mem::take(&mut spares.layouts);
        layouts.clear();
        layouts.reserve(set_plan.sets as usize + convert_count + 1);
        for group in &set_plan.groups {
            let held = &self.state.pipelines[group.pipeline].layouts;
            layouts.extend_from_slice(&[held[0], held[1], held[3]]);
        }
        for &rep in &set_plan.texture_sets {
            layouts.push(self.state.pipelines[planned.draws[rep].pipeline].layouts[2]);
        }
        for texture in &planned.textures {
            if let Some(sample) = &texture.depth_sample {
                layouts.push(self.state.depth_converts[sample.convert].set_layout);
            } else if let Some(
                ColourSamplePlan::Shader { convert, .. }
                | ColourSamplePlan::SelfWindow { convert, .. },
            ) = &texture.colour_sample
            {
                layouts.push(self.state.colour_converts[*convert].set_layout);
            } else if let Some(ColourSamplePlan::Byte {
                decode: Some(decode),
                ..
            }) = &texture.colour_sample
            {
                layouts.push(self.state.guest_decodes[decode.pipeline].set_layout);
            }
        }
        for texture in &planned.textures {
            if let Some(ColourSamplePlan::Byte { patch, .. }) = &texture.colour_sample {
                for group in patch {
                    layouts.push(self.state.plane_patches[group.pipeline].set_layout);
                }
            }
        }
        // Guest encode sets, one a part a byte
        // conversion or the seed decode encodes: the
        // scratch as storage, the writer sampled.
        for texture in &planned.textures {
            if let Some(ColourSamplePlan::Byte { encodes, .. }) = &texture.colour_sample {
                for pipeline in encodes.iter().flatten() {
                    layouts.push(self.state.guest_encodes[*pipeline].set_layout);
                }
            }
        }
        if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &planned.start {
            for spec in copies.iter().filter_map(|copy| copy.encode) {
                let index = self
                    .state
                    .guest_encodes
                    .iter()
                    .position(|held| held.spec == spec)
                    .expect("seed encode probed at chain start");
                layouts.push(self.state.guest_encodes[index].set_layout);
            }
        }
        if let Some((index, _)) = gpu_seed {
            layouts.push(match &planned.start {
                ColourStart::LoadSeed(SeedPlan::Decode { .. }) => {
                    self.state.guest_decodes[index].set_layout
                }
                _ => self.state.colour_converts[index].set_layout,
            });
        }
        if let Some(index) = seed_pipeline {
            layouts.push(self.state.seed_pipelines[index].set_layout);
        }
        if let Some(index) = planned.expand {
            layouts.push(self.state.expands[index].set_layout);
        }
        // The pooled set's held descriptor sets serve
        // again where this scene spells their layouts in
        // their order: allocation was the submit split's
        // heavy family, a driver call a scene for sets a
        // steady chain respells whole. A different
        // spelling resets the pool - freeing the held
        // sets - and allocates its own, which then hold
        // for the next scene of that spelling. An empty
        // spelling leaves the held sets standing.
        let mut sets_reused = 0u64;
        let sets = if layouts.is_empty() {
            Vec::new()
        } else if res.held_epoch == self.state.layout_epoch
            && res.held_layouts == layouts
            && res.held_sets.len() == layouts.len()
        {
            sets_reused = layouts.len() as u64;
            std::mem::take(&mut res.held_sets)
        } else {
            if !res.held_sets.is_empty() {
                // SAFETY: the fence of the scene that last
                // bound the held sets was waited before
                // this set recycled, so nothing submitted
                // still names them or the pool.
                unsafe {
                    d.reset_descriptor_pool(
                        res.descriptor_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                }?;
                res.held_sets.clear();
                res.held_layouts.clear();
            }
            let set_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(res.descriptor_pool)
                .set_layouts(&layouts);
            // SAFETY: set_info outlives the call; the pool holds
            // at least these sets and descriptors.
            let allocated = unsafe { d.allocate_descriptor_sets(&set_info) }?;
            res.held_layouts.clone_from(&layouts);
            res.held_epoch = self.state.layout_epoch;
            allocated
        };
        let mut group_sets = std::mem::take(&mut spares.group_sets);
        group_sets.clear();
        group_sets.extend(
            sets.chunks_exact(3)
                .take(set_plan.groups.len())
                .map(|sets| [sets[0], sets[1], sets[2]]),
        );
        let mut texture_sets = std::mem::take(&mut spares.texture_sets);
        texture_sets.clear();
        texture_sets
            .extend_from_slice(&sets[set_plan.groups.len() * 3..set_plan.sets as usize]);
        let mut draw_sets = std::mem::take(&mut spares.draw_sets);
        draw_sets.clear();
        draw_sets.extend(planned.draws.iter().enumerate().map(|(index, _)| {
            let group = group_sets[set_plan.draw_group[index]];
            [
                group[0],
                group[1],
                texture_sets[set_plan.draw_texture_set[index]],
                group[2],
            ]
        }));
        alloc_update_time += alloc_started.elapsed();
        let mut convert_sets = std::mem::take(&mut spares.convert_sets);
        convert_sets.clear();
        convert_sets.reserve(planned.textures.len());
        let infos_started = std::time::Instant::now();
        // Infos first, whole, so the writes below can borrow
        // them without a reallocation moving what they name;
        // capacities are the plan's own counts, so no vec
        // here grows by doubling through a scene's draws.
        let uniform_count: usize =
            set_plan.groups.iter().map(|group| group.bindings.len()).sum();
        let bound_count: usize = set_plan
            .texture_sets
            .iter()
            .map(|&rep| planned.draws[rep].textures.len())
            .sum();
        let mut buffer_infos = std::mem::take(&mut spares.buffer_infos);
        buffer_infos.clear();
        buffer_infos.reserve(uniform_count);
        let mut image_infos = std::mem::take(&mut spares.image_infos);
        image_infos.clear();
        image_infos.reserve(bound_count);
        for group in &set_plan.groups {
            for (_, _, offset, range, _) in &group.bindings {
                buffer_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.arena_buffer)
                        .offset(*offset)
                        .range(*range),
                );
            }
        }
        for &rep in &set_plan.texture_sets {
            for (_, texture, sampler) in &planned.draws[rep].textures {
                image_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(*sampler)
                        .image_view(res.textures[*texture].2)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
        }
        alloc_update_time += infos_started.elapsed();
        // The destination binding: the copied attachment on
        // the split path, the colour attachment itself in
        // its general layout on the input-attachment path.
        let dest_info = if planned.dest_input {
            vk::DescriptorImageInfo::default()
                .image_view(direct_colour.unwrap_or(res.colour_view))
                .image_layout(vk::ImageLayout::GENERAL)
        } else {
            vk::DescriptorImageInfo::default()
                .image_view(res.dest_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        };
        // Conversion source views and framebuffers, aligned
        // with `planned.textures`; their infos join the batch.
        // A depth conversion binds two source views, a
        // colour conversion one.
        let mut convert_infos = std::mem::take(&mut spares.convert_infos);
        convert_infos.clear();
        convert_infos.reserve(convert_count * 2);
        let mut convert_writes = std::mem::take(&mut spares.convert_writes);
        convert_writes.clear();
        convert_writes.reserve(convert_count * 2);
        let mut decode_writes = std::mem::take(&mut spares.decode_writes);
        decode_writes.clear();
        let mut next_set = set_plan.sets as usize;
        for (index, texture) in planned.textures.iter().enumerate() {
            if let Some(
                ColourSamplePlan::Shader {
                    source: _, convert, ..
                }
                | ColourSamplePlan::SelfWindow { convert, .. },
            ) = &texture.colour_sample
            {
                let convert = &self.state.colour_converts[*convert];
                let set = sets[next_set];
                next_set += 1;
                convert_writes.push((set, 0, convert_infos.len()));
                convert_infos.push(
                    vk::DescriptorImageInfo::default()
                        // An sRGB surface converts from its
                        // UNORM view: the shader recovers
                        // the raw bytes, not the decoded
                        // colour the sRGB view would spell.
                        // A self window converts from this
                        // pass's colour attachment itself.
                        .image_view(match &texture.colour_sample {
                            Some(ColourSamplePlan::Shader { source, .. })
                                if source.kind == ColourKind::Srgb8 =>
                            {
                                source.present_view
                            }
                            Some(ColourSamplePlan::Shader { source, .. }) => source.view,
                            _ => direct_colour.unwrap_or(res.colour_view),
                        })
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
                let attach_view = attach_views[index].unwrap_or(res.textures[index].2);
                let converted = res.converted_at[index].expect("shader conversion converted");
                let framebuffer = converted_framebuffer(
                    &d,
                    &mut res.converted[converted],
                    convert.render_pass,
                    attach_view,
                )?;
                convert_sets.push(Some((set, framebuffer)));
                continue;
            }
            if let Some(ColourSamplePlan::Byte {
                row_bytes,
                offset,
                texel_bytes,
                decode: Some(decode),
                ..
            }) = &texture.colour_sample
            {
                // The decode binds the scratch from its
                // start, its range the descriptor's byte
                // space and the word its last byte names,
                // judged at substitution against the
                // storage range.
                let held = &self.state.guest_decodes[decode.pipeline];
                let set = sets[next_set];
                next_set += 1;
                decode_writes.push((set, buffer_infos.len()));
                buffer_infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(res.readback_buffer)
                        .offset(0)
                        .range(
                            *offset
                                + u64::from(texture.height.saturating_sub(1))
                                    * u64::from(*row_bytes)
                                + u64::from(texture.width) * u64::from(*texel_bytes)
                                + 3,
                        ),
                );
                let attach_view = attach_views[index].unwrap_or(res.textures[index].2);
                let converted = res.converted_at[index].expect("guest decode converted");
                let framebuffer = converted_framebuffer(
                    &d,
                    &mut res.converted[converted],
                    held.render_pass,
                    attach_view,
                )?;
                convert_sets.push(Some((set, framebuffer)));
                continue;
            }
            let Some(sample) = &texture.depth_sample else {
                convert_sets.push(None);
                continue;
            };
            let convert = &self.state.depth_converts[sample.convert];
            let set = sets[next_set];
            next_set += 1;
            for (binding, aspect, wanted) in [
                (0, vk::ImageAspectFlags::DEPTH, sample.spec.needs_depth()),
                (
                    1,
                    vk::ImageAspectFlags::STENCIL,
                    sample.spec.needs_stencil(),
                ),
            ] {
                if !wanted {
                    continue;
                }
                let view_info = vk::ImageViewCreateInfo::default()
                    .image(sample.source)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(sample.source_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                // SAFETY: view_info outlives the call and names
                // the retained surface, which outlives the
                // submission through the depth stores.
                let view = unsafe { d.create_image_view(&view_info, None) }?;
                res.convert_views.push(view);
                convert_writes.push((set, binding, convert_infos.len()));
                convert_infos.push(
                    vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                );
            }
            let attach_view = res.textures[index].2;
            let converted = res.converted_at[index].expect("depth conversion converted");
            let framebuffer = converted_framebuffer(
                &d,
                &mut res.converted[converted],
                convert.render_pass,
                attach_view,
            )?;
            convert_sets.push(Some((set, framebuffer)));
        }
        // Plane patch sets, aligned with `planned.textures`:
        // the scratch and the group's arena entries as
        // storage, the plane aspects it loads as sampled
        // images through views this scene alone holds.
        let mut patch_sets = std::mem::take(&mut spares.patch_sets);
        patch_sets.clear();
        patch_sets.reserve(planned.textures.len());
        let mut patch_writes = std::mem::take(&mut spares.patch_writes);
        patch_writes.clear();
        for texture in &planned.textures {
            let mut held = Vec::new();
            if let Some(ColourSamplePlan::Byte { patch, .. }) = &texture.colour_sample {
                for group in patch {
                    let set = sets[next_set];
                    next_set += 1;
                    held.push(set);
                    patch_writes.push((
                        set,
                        0,
                        vk::DescriptorType::STORAGE_BUFFER,
                        buffer_infos.len(),
                    ));
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(res.readback_buffer)
                            .offset(0)
                            .range(vk::WHOLE_SIZE),
                    );
                    patch_writes.push((
                        set,
                        1,
                        vk::DescriptorType::STORAGE_BUFFER,
                        buffer_infos.len(),
                    ));
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(res.arena_buffer)
                            .offset(group.entries_offset)
                            .range(group.entries_bytes),
                    );
                    let spec = group.group.spec();
                    for (binding, aspect, wanted) in [
                        (2, vk::ImageAspectFlags::DEPTH, spec.needs_depth()),
                        (3, vk::ImageAspectFlags::STENCIL, spec.needs_stencil()),
                    ] {
                        if !wanted {
                            continue;
                        }
                        let view_info = vk::ImageViewCreateInfo::default()
                            .image(group.group.source.image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(group.group.source.format)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: aspect,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            });
                        // SAFETY: view_info outlives the call and names
                        // the retained surface, which outlives the
                        // submission through the depth stores.
                        let view = unsafe { d.create_image_view(&view_info, None) }?;
                        res.convert_views.push(view);
                        patch_writes.push((
                            set,
                            binding,
                            vk::DescriptorType::SAMPLED_IMAGE,
                            convert_infos.len(),
                        ));
                        convert_infos.push(
                            vk::DescriptorImageInfo::default()
                                .image_view(view)
                                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
                        );
                    }
                }
            }
            patch_sets.push(held);
        }
        // Guest encode sets, aligned with each texture's
        // copies and with the seed decode's: the scratch
        // as storage and the writer sampled through its
        // UNORM view where it is sRGB, as a conversion
        // reads it, or through its integer view where
        // the encode reads raw halves. Their writes ride
        // the patch write list, the same two descriptor
        // shapes.
        let mut encode_sets = std::mem::take(&mut spares.encode_sets);
        encode_sets.clear();
        encode_sets.reserve(planned.textures.len());
        let mut seed_encode_sets = std::mem::take(&mut spares.seed_encode_sets);
        seed_encode_sets.clear();
        // One encode set's two writes, spelled once for
        // a texture's parts and the seed decode's alike.
        let mut write_encode_set =
            |set: vk::DescriptorSet, source: ColourRef, spec: GuestEncodeSpec| {
            patch_writes.push((
                set,
                0,
                vk::DescriptorType::STORAGE_BUFFER,
                buffer_infos.len(),
            ));
            buffer_infos.push(
                vk::DescriptorBufferInfo::default()
                    .buffer(res.readback_buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE),
            );
            patch_writes.push((
                set,
                1,
                vk::DescriptorType::SAMPLED_IMAGE,
                convert_infos.len(),
            ));
            convert_infos.push(
                vk::DescriptorImageInfo::default()
                    .image_view(if spec.raw_halves {
                        source.sample_views[1]
                    } else if source.kind == ColourKind::Srgb8 {
                        source.present_view
                    } else {
                        source.view
                    })
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            );
        };
        for texture in &planned.textures {
            let mut held = Vec::new();
            if let Some(ColourSamplePlan::Byte { copies, encodes, .. }) =
                &texture.colour_sample
            {
                for (copy, encode) in copies.iter().zip(encodes) {
                    if encode.is_none() {
                        held.push(None);
                        continue;
                    }
                    let set = sets[next_set];
                    next_set += 1;
                    held.push(Some(set));
                    write_encode_set(set, copy.source, copy.encode.expect("encode judged"));
                }
            }
            encode_sets.push(held);
        }
        if let ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) = &planned.start {
            for copy in copies {
                if copy.encode.is_none() {
                    seed_encode_sets.push(None);
                    continue;
                }
                let set = sets[next_set];
                next_set += 1;
                seed_encode_sets.push(Some(set));
                write_encode_set(set, copy.source, copy.encode.expect("encode judged"));
            }
        }
        // The GPU seed's set: the scratch as storage for
        // its decode, judged at chain start against the
        // storage range, or the converted surface sampled
        // through its UNORM view where it is sRGB.
        let gpu_seed_set = gpu_seed.map(|(pipeline, framebuffer)| {
            let set = sets[next_set];
            next_set += 1;
            match &planned.start {
                ColourStart::LoadSeed(SeedPlan::Decode {
                    row_bytes,
                    offset,
                    texel_bytes,
                    ..
                }) => {
                    decode_writes.push((set, buffer_infos.len()));
                    buffer_infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(res.readback_buffer)
                            .offset(0)
                            .range(
                                *offset
                                    + u64::from(planned.stored_height.saturating_sub(1))
                                        * u64::from(*row_bytes)
                                    + u64::from(planned.stored_width) * u64::from(*texel_bytes)
                                    + 3,
                            ),
                    );
                }
                ColourStart::LoadSeed(SeedPlan::Convert { source, .. }) => {
                    convert_writes.push((set, 0, convert_infos.len()));
                    convert_infos.push(
                        vk::DescriptorImageInfo::default()
                            .image_view(if source.kind == ColourKind::Srgb8 {
                                source.present_view
                            } else {
                                source.view
                            })
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    );
                }
                _ => {}
            }
            (pipeline, set, framebuffer)
        });
        // A sampleable retained image binds as the seed
        // texture itself; only a CPU seed or an unsampleable
        // image copies into the pooled seed image first.
        let seed_view = match &planned.start {
            ColourStart::LoadGpu(colour)
                if planned.start.seed_direct(planned.samples) =>
            {
                colour.view
            }
            _ => res.seed_view,
        };
        let seed_info = vk::DescriptorImageInfo::default()
            .image_view(seed_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let seed_set = seed_pipeline.map(|index| {
            let set = sets[next_set];
            next_set += 1;
            (index, set)
        });
        // The raw expansion: the multisampled attachment
        // sampled per stored texel into the retained grid.
        let expand_set = match planned.expand {
            Some(index) => {
                let set = sets[next_set];
                next_set += 1;
                let expand = &self.state.expands[index];
                let attachments = [staged_colour
                    .image
                    .as_ref()
                    .expect("raw expansion retains")
                    .view];
                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(expand.render_pass)
                    .attachments(&attachments)
                    .width(planned.stored_width)
                    .height(planned.stored_height)
                    .layers(1);
                // SAFETY: framebuffer_info outlives the call
                // and names the retained grid's live view.
                let framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
                res.convert_framebuffers.push(framebuffer);
                Some((index, set, framebuffer))
            }
            None => None,
        };
        debug_assert_eq!(next_set, sets.len());
        let expand_info = vk::DescriptorImageInfo::default()
            .image_view(res.msaa_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let writes_started = std::time::Instant::now();
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(
            set_plan.writes as usize
                + convert_writes.len()
                + patch_writes.len()
                + decode_writes.len()
                + usize::from(seed_set.is_some())
                + usize::from(expand_set.is_some()),
        );
        let mut buffer_at = 0usize;
        for (group, sets) in set_plan.groups.iter().zip(&group_sets) {
            for (set, binding, _, _, ty) in &group.bindings {
                // Group sets are 0, 1 and 3 in that order.
                let slot = if *set == 3 { 2 } else { *set as usize };
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[slot])
                        .dst_binding(*binding)
                        .descriptor_type(*ty)
                        .buffer_info(std::slice::from_ref(&buffer_infos[buffer_at])),
                );
                buffer_at += 1;
            }
            if group.needs_dest {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[2])
                        .dst_binding(1)
                        .descriptor_type(if planned.dest_input {
                            vk::DescriptorType::INPUT_ATTACHMENT
                        } else {
                            vk::DescriptorType::SAMPLED_IMAGE
                        })
                        .image_info(std::slice::from_ref(&dest_info)),
                );
            }
        }
        let mut image_at = 0usize;
        for (&rep, set) in set_plan.texture_sets.iter().zip(&texture_sets) {
            for (binding, _, _) in &planned.draws[rep].textures {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(*binding)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(std::slice::from_ref(&image_infos[image_at])),
                );
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(binding + 1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(std::slice::from_ref(&image_infos[image_at])),
                );
                image_at += 1;
            }
        }
        debug_assert_eq!(writes.len(), set_plan.writes as usize);
        for (set, binding, info) in &convert_writes {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&convert_infos[*info])),
            );
        }
        for (set, binding, ty, info) in &patch_writes {
            let write = vk::WriteDescriptorSet::default()
                .dst_set(*set)
                .dst_binding(*binding)
                .descriptor_type(*ty);
            writes.push(if *ty == vk::DescriptorType::STORAGE_BUFFER {
                write.buffer_info(std::slice::from_ref(&buffer_infos[*info]))
            } else {
                write.image_info(std::slice::from_ref(&convert_infos[*info]))
            });
        }
        for (set, info) in &decode_writes {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(*set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffer_infos[*info])),
            );
        }
        if let Some((_, set)) = seed_set {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&seed_info)),
            );
        }
        if let Some((_, set, _)) = expand_set {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&expand_info)),
            );
        }
        if !writes.is_empty() {
            // SAFETY: writes and the infos they borrow outlive
            // the call, and the sets are not in use yet.
            unsafe { d.update_descriptor_sets(&writes, &[]) };
        }

        alloc_update_time += writes_started.elapsed();
        let record_started = std::time::Instant::now();
        let command_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(res.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: command_info outlives the call.
        let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the command buffer was just allocated.
        unsafe { d.begin_command_buffer(command, &begin_info) }?;
        let adopted_colour = match &planned.start {
            ColourStart::LoadGpu(colour) if planned.adopt_colour => Some(*colour),
            _ => None,
        };
        let store_image = staged
            .image
            .as_ref()
            .map(|image| image.image)
            .or_else(|| {
                planned
                    .adopt_depth
                    .then(|| planned.depth_load.expect("adopted depth loads").1)
            });
        let store_colour = staged_colour
            .image
            .as_ref()
            .map(|image| (image.image, image.initialized))
            .or_else(|| adopted_colour.map(|colour| (colour.image, true)));
        let colour_attachment = if planned.raw_msaa {
            res.colour_image
        } else {
            staged_colour
                .image
                .as_ref()
                .map(|image| image.image)
                .or_else(|| adopted_colour.map(|colour| colour.image))
                .unwrap_or(res.colour_image)
        };
        let depth_attachment = staged
            .image
            .as_ref()
            .map(|image| image.image)
            .or_else(|| {
                planned
                    .adopt_depth
                    .then(|| planned.depth_load.expect("adopted depth loads").1)
            })
            .unwrap_or(res.depth_image);
        let framebuffer = if res.direct_framebuffer != vk::Framebuffer::null() {
            res.direct_framebuffer
        } else {
            res.framebuffer
        };
        let binds = self.record(
            device,
            &planned,
            &res,
            render_pass,
            framebuffer,
            colour_attachment,
            depth_attachment,
            command,
            &draw_sets,
            &set_plan.offsets,
            &convert_sets,
            &patch_sets,
            &encode_sets,
            &seed_encode_sets,
            seed_offset,
            store_image,
            store_colour,
            seed_set,
            gpu_seed_set,
            resume_pass,
            alpha_fix,
            expand_set,
        );
        // SAFETY: recording continues on the live command buffer.
        unsafe { d.end_command_buffer(command) }?;
        let record_time = record_started.elapsed();
        self.state.submit_split.set_plan += set_plan_time;
        self.state.submit_split.alloc_update += alloc_update_time;
        self.state.submit_split.arena_write += arena_write_time;
        self.state.submit_split.record += record_time;

        // Recording only: the caller submits through
        // `flush_flights` in pass order, so queue order - and
        // every barrier's cross-submission edge - is unchanged
        // whether a pass submits at once or with its batch.
        res.command = command;
        let colour_ref = staged_colour
            .image
            .as_ref()
            .map(|image| image.reference(planned.guest_format))
            .or(adopted_colour);
        debug_assert_eq!(planned.arena_bytes.total(), planned.arena.len() as u64);
        let stats = SceneStats {
            sets: sets.len() as u64,
            sets_reused,
            writes: writes.len() as u64,
            fallback_groups: set_plan.fallback_groups as u64,
            fallback_draws: set_plan.fallback_draws as u64,
            arena_bytes: planned.arena_bytes,
            sa_dedup_hits: planned.sa_dedup_hits,
            sa_dedup_bytes: planned.sa_dedup_bytes,
            window_dedup_hits: planned.window_dedup_hits,
            window_dedup_bytes: planned.window_dedup_bytes,
            depth_dedup_hits: planned.depth_dedup_hits,
            depth_dedup_bytes: planned.depth_dedup_bytes,
            depth_unused_pixels: if planned.depth_unused {
                u64::from(planned.width)
                    * u64::from(planned.height)
                    * u64::from(planned.samples)
            } else {
                0
            },
            depth_unused_passes: u64::from(planned.depth_unused),
            colour_store_unread_pixels: if colour_store_unread(
                planned.depth_only,
                planned.retain_colour,
                planned.readback,
            ) {
                u64::from(planned.width) * u64::from(planned.height)
            } else {
                0
            },
            colour_store_unread_passes: u64::from(colour_store_unread(
                planned.depth_only,
                planned.retain_colour,
                planned.readback,
            )),
            binds,
        };
        // The submit lists are dead once recording ends:
        // they return cleared for the next scene, with
        // the set plan's own buffers.
        set_spares.absorb(set_plan);
        self.state.set_plan_spares = set_spares;
        recycle(&mut spares.attach_views, attach_views);
        recycle(&mut spares.layouts, layouts);
        recycle(&mut spares.group_sets, group_sets);
        recycle(&mut spares.texture_sets, texture_sets);
        recycle(&mut spares.draw_sets, draw_sets);
        recycle(&mut spares.convert_sets, convert_sets);
        recycle(&mut spares.patch_sets, patch_sets);
        recycle(&mut spares.encode_sets, encode_sets);
        recycle(&mut spares.seed_encode_sets, seed_encode_sets);
        recycle(&mut spares.patch_writes, patch_writes);
        recycle(&mut spares.buffer_infos, buffer_infos);
        recycle(&mut spares.image_infos, image_infos);
        recycle(&mut spares.convert_infos, convert_infos);
        recycle(&mut spares.convert_writes, convert_writes);
        recycle(&mut spares.decode_writes, decode_writes);
        self.state.submit_spares = spares;
        // The scene's sets hold with its resources for
        // the next scene of the same spelling; an empty
        // spelling left the held sets standing above.
        if !sets.is_empty() {
            res.held_sets = sets;
        }
        // Register the pass in the surface stores now, at
        // submission, in the order its finish used to: the
        // depth store stages where the next pass's load or
        // sample already finds it, and the retirements drop
        // overlapped surfaces from lookup before the next
        // pass can name them. Retired images wait in the
        // graveyard for the drain, as this submission may
        // still name them. An in-place depth load takes its
        // surface out of whichever store holds the exact
        // image and registers it back under the store key;
        // an in-place colour load likewise leaves the
        // retained store, its ownership held by the flight.
        let adopted_depth = if planned.adopt_depth {
            let (key, image, _) = planned.depth_load.expect("adopted depth loads");
            if self
                .state
                .pending_depth
                .peek(&key)
                .is_some_and(|held| held.image == image)
            {
                self.state.pending_depth.take(&key)
            } else if self
                .state
                .depth
                .peek(&key)
                .is_some_and(|held| held.image == image)
            {
                self.state.depth.take(&key)
            } else {
                None
            }
        } else {
            None
        };
        debug_assert!(!planned.adopt_depth || adopted_depth.is_some());
        let adopted_colour = register_pass(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.sampled_depth,
            &mut self.state.retained,
            &mut self.graveyard.depth,
            &mut self.graveyard.colour,
            PassRegistration {
                depth_store: planned.depth_store,
                depth_sample_store: planned.depth_sample_store,
                depth_payload: staged.image.take().or(adopted_depth),
                stencil_addr: planned.stencil_addr,
                depth_bytes: depth_bytes(planned.width, planned.height, planned.samples),
                depth_load: planned.depth_load.map(|(key, _, _)| key),
                colour_write: planned
                    .writes_colour
                    .then_some((planned.colour_addr, planned.colour_range)),
                adopt_colour: match &planned.start {
                    ColourStart::LoadGpu(colour) if planned.adopt_colour => {
                        Some(colour.image)
                    }
                    _ => None,
                },
            },
        );
        Ok(InFlight {
            stats,
            planned,
            res,
            staged_colour,
            adopted_colour: StagedColourImage {
                device: d.clone(),
                image: adopted_colour,
            },
            colour_ref,
            readback_size,
        })
    }

    /// Wait one submitted scene's fence (unless the caller
    /// already waited every fence together) and confirm
    /// what submission already registered: texture uploads
    /// move into the retained cache, the retained colour
    /// hands on, and the readback crosses. Depth staging
    /// and retirements landed at submission, so nothing
    /// here re-stages or re-retires a surface a later pass
    /// already planned against.
    pub(super) fn finish_scene(
        &mut self,
        device: &Device,
        flight: InFlight,
        waited: bool,
    ) -> Result<(Vec<u8>, Option<ColourImage>), VulkanError> {
        // Binding order is drop order reversed: on an
        // error return the resources idle the submission
        // before either colour guard destroys its image.
        let InFlight {
            mut adopted_colour,
            mut staged_colour,
            mut res,
            mut planned,
            colour_ref: _,
            readback_size,
            stats: _,
        } = flight;
        let d = device.handle().clone();
        if !res.submitted {
            res.submitted = true;
            let commands = [res.command];
            let submit = vk::SubmitInfo::default().command_buffers(&commands);
            let _queue = device.lock_queue();
            // SAFETY: as `flush_flights`, for this one scene.
            unsafe { d.queue_submit(device.graphics_queue(), &[submit], res.fence) }?;
        }
        if !waited {
            // SAFETY: the fence was submitted on this device and
            // nothing has waited or reset it since.
            unsafe { d.wait_for_fences(&[res.fence], true, u64::MAX) }?;
        }
        res.submitted = false;
        // The fence proves this scene done, so its uploads
        // move into the retained cache. Whatever they evict
        // waits in the graveyard: a later pass in the chain
        // may have planned a hit on the evicted image, and
        // only the chain's drain proves it unnamed. A scene
        // that failed before the fence retains nothing: its
        // uploads die with `res` as they always did.
        for (index, texture) in planned.textures.iter_mut().enumerate() {
            let Some(key) = texture.cache_key else {
                continue;
            };
            if texture.cached.is_some() {
                continue;
            }
            let (image, memory, view) = res.textures[index];
            res.cached_textures[index] = true;
            let evicted = self.state.textures.insert(
                key,
                texture.source_len,
                texture.source_id.take(),
                texture.upload_bytes,
                CachedTextureImage {
                    image,
                    memory,
                    view,
                },
            );
            self.graveyard.textures.extend(evicted);
        }
        // The depth store, sampled retention and overlap
        // retirements registered at submission, before any
        // later pass planned; the fence only proves the GPU
        // work behind them done. A later refusal still
        // discards the staged stores uncommitted and
        // invalidates the named surfaces whole.
        // Only a pass the chain marked for the CPU reads
        // back; the rest hand their retained image on and
        // their pixels never cross.
        let mut pixels = if planned.readback {
            // SAFETY: the readback mapping is host-visible
            // and coherent, sized for the copy, and the
            // fence proves the copy finished.
            unsafe {
                std::slice::from_raw_parts(
                    res.mapped[2] as *const u8,
                    readback_size as usize
                )
                .to_vec()
            }
        } else {
            Vec::new()
        };
        fix_alpha_not_stored(planned.guest_format, &mut pixels);
        if planned.scale > 1 && !pixels.is_empty() {
            // The scaled attachment box-resolves to the
            // guest extent: writeback, present and the
            // retained CPU surface all name that extent.
            pixels = box_downscale_2x(
                &pixels,
                planned.width / planned.scale,
                planned.height / planned.scale,
                planned.colour == ColourKind::Srgb8,
            );
        }
        let mut retained = staged_colour
            .image
            .take()
            .or_else(|| adopted_colour.image.take());
        if let Some(image) = &mut retained {
            image.initialized = true;
        }
        recycle_scene_resources(&d, &mut self.pooled, &mut self.convert_pool, res);
        self.state.spares.absorb_scene(&mut planned);
        if !waited {
            // A single scene waited its own fence, so the
            // graveyard empties here; a chain's drain does
            // it once every flight finished.
            self.flush_graveyard();
        }
        Ok((pixels, retained))
    }

    /// Wait every in-flight fence together, then finish the
    /// passes in submission order into their target entries
    /// and empty the graveyard the drain just proved
    /// unnamed. One wait for the chain instead of one a
    /// pass: the GPU runs the passes back to back while
    /// the CPU planned ahead, and only the chain's end, a
    /// refusal, or an error forces this early. On a flush,
    /// fence or finish error the flights still held drop -
    /// idling the device through their resources - before
    /// the error returns, so no caller recycles live colour,
    /// invalidates the chain or flushes the graveyard under
    /// a submission still naming those images.
    pub(super) fn drain_flights(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(std::time::Duration, std::time::Duration), VulkanError> {
        let mut split = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        idle_flights_on_error(flights, |flights| -> Result<(), VulkanError> {
            split = self.drain_flights_waited(device, flights, targets, live)?;
            Ok(())
        })?;
        Ok(split)
    }

    /// The drain split for the timing line: fence wait
    /// against finish CPU, so a held chain proves whether
    /// its GPU work overlapped the guest frame.
    fn drain_flights_waited(
        &mut self,
        device: &Device,
        flights: &mut Vec<(Option<usize>, InFlight)>,
        targets: &mut [GxmChainTarget],
        live: &mut [LiveColour],
    ) -> Result<(std::time::Duration, std::time::Duration), VulkanError> {
        let finish_started = std::time::Instant::now();
        if flights.is_empty() {
            self.flush_graveyard();
            return Ok((std::time::Duration::ZERO, finish_started.elapsed()));
        }
        flush_flights(device, flights)?;
        // Only the last fence was submitted with the batch;
        // queue order proves every earlier pass done with it.
        let fence = flights
            .last()
            .expect("flights checked non-empty")
            .1
            .res
            .fence;
        let fence_started = std::time::Instant::now();
        // SAFETY: the fence was submitted on this device and
        // has not been waited or reset since.
        unsafe {
            device
                .handle()
                .wait_for_fences(&[fence], true, u64::MAX)
        }?;
        let fence_wait = fence_started.elapsed();
        for (index, flight) in flights.drain(..) {
            let (pixels, retained) = self.finish_scene(device, flight, true)?;
            // A depth-only flight names no target entry
            // and no live slot: its depth registered at
            // submission and nothing colour-shaped lands.
            if let Some(index) = index {
                if !pixels.is_empty() {
                    targets[index].rgba = pixels.into();
                    // A raw readback is the resolved picture,
                    // not the stored sample grid the live slot
                    // names: only materialised grid bytes may
                    // stand as its CPU image.
                    if !targets[index].raw_msaa {
                        live[index].cpu = Some(targets[index].rgba.clone());
                    }
                }
                live[index].owned = retained;
            }
        }
        self.flush_graveyard();
        Ok((fence_wait, finish_started.elapsed() - fence_wait))
    }

    pub(super) fn record(
        &self,
        device: &Device,
        planned: &PlannedScene,
        res: &SceneResources,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        colour_attachment: vk::Image,
        depth_attachment: vk::Image,
        command: vk::CommandBuffer,
        draw_sets: &[[vk::DescriptorSet; 4]],
        draw_offsets: &[([u32; 5], usize)],
        convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
        patch_sets: &[Vec<vk::DescriptorSet>],
        encode_sets: &[Vec<Option<vk::DescriptorSet>>],
        seed_encode_sets: &[Option<vk::DescriptorSet>],
        seed_offset: u64,
        store_image: Option<vk::Image>,
        store_colour: Option<(vk::Image, bool)>,
        seed_set: Option<(usize, vk::DescriptorSet)>,
        gpu_seed_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
        resume_pass: Option<vk::RenderPass>,
        alpha_fix: Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer)>,
        expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    ) -> BindCounts {
        let d = device.handle();
        let mut binds = BindCounts::default();
        // SAFETY: recording on the live command buffer; every
        // resource named outlives the submission through its
        // owner: `res` and the staged and adopted colour guards
        // in the flight that carries this recording, the
        // pipeline, sampler, conversion, texture and resident
        // vertex caches, and the retained and depth stores. An
        // image a retirement already took out of those stores
        // while this recording may still name it sits in the
        // graveyard, destroyed or recycled only once the chain
        // drains or an error path drops the flights and idles
        // the device first. The load and conversion sources
        // rest in transfer-source layout, their last write made
        // visible by the writer's store barrier across
        // submissions on the same queue, and the store image
        // registers in its store at submission, before any
        // later pass plans against it.
        unsafe {
            // One depth-stencil layout transition, both aspects
            // of the named format.
            let depth_barrier = |src_stage: vk::PipelineStageFlags,
                                 dst_stage: vk::PipelineStageFlags,
                                 src_access: vk::AccessFlags,
                                 dst_access: vk::AccessFlags,
                                 old_layout: vk::ImageLayout,
                                 new_layout: vk::ImageLayout,
                                 image: vk::Image,
                                 aspect: vk::ImageAspectFlags| {
                // A retained depth surface was written by the
                // fragment tests, not by a transfer: name that
                // write, and both shader stages as readers, so
                // the dependency chain never narrows to a
                // transfer scope a tiler may not flush from.
                let (src_stage, src_access) =
                    if src_access.contains(vk::AccessFlags::TRANSFER_READ)
                        || src_access.contains(vk::AccessFlags::TRANSFER_WRITE)
                    {
                        (
                            src_stage
                                | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                            src_access
                                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        )
                    } else {
                        (src_stage, src_access)
                    };
                let dst_stage = if dst_access.contains(vk::AccessFlags::SHADER_READ) {
                    dst_stage
                        | vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    dst_stage
                };
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        })],
                );
            };
            // One colour layout transition, for retained
            // images resting in transfer-source layout.
            let colour_barrier = |src_stage: vk::PipelineStageFlags,
                                  dst_stage: vk::PipelineStageFlags,
                                  src_access: vk::AccessFlags,
                                  dst_access: vk::AccessFlags,
                                  old_layout: vk::ImageLayout,
                                  new_layout: vk::ImageLayout,
                                  image: vk::Image| {
                    // A retained colour surface was written as
                    // an attachment, not by a transfer: name
                    // that write wherever a later consumer
                    // leaves the resting transfer layout, and
                    // name both shader stages wherever the
                    // consumer samples. A chain narrowed to
                    // transfer scopes alone left fullscreen
                    // passes sampling zero on the tiler while
                    // transfer readback held the picture.
                    let (src_stage, src_access) =
                        if src_access.contains(vk::AccessFlags::TRANSFER_READ) {
                            (
                                src_stage
                                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                                src_access
                                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                            )
                        } else {
                            (src_stage, src_access)
                        };
                    let (dst_stage, dst_access) =
                        if dst_access.contains(vk::AccessFlags::SHADER_READ) {
                            (
                                dst_stage
                                    | vk::PipelineStageFlags::VERTEX_SHADER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                dst_access,
                            )
                        } else if src_access
                            .contains(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                            && dst_access.contains(vk::AccessFlags::TRANSFER_READ)
                        {
                            (
                                dst_stage
                                    | vk::PipelineStageFlags::VERTEX_SHADER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                                dst_access | vk::AccessFlags::SHADER_READ,
                            )
                        } else {
                            (dst_stage, dst_access)
                        };
                    d.cmd_pipeline_barrier(
                        command,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[vk::ImageMemoryBarrier::default()
                            .src_access_mask(src_access)
                            .dst_access_mask(dst_access)
                            .old_layout(old_layout)
                            .new_layout(new_layout)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image)
                            .subresource_range(vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: 0,
                                layer_count: 1,
                            })],
                    );
                };
            // Colour conversions first, as depth conversions
            // below: the retained surface is read from its
            // resting transfer-source layout and restored
            // there, so composition, a direct bind and every
            // later scene find it where they expect. The
            // converted image is made shader-readable for
            // the pass, vertex samplers included.
            let memory_barrier = |src_stage, dst_stage, src_access, dst_access| {
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)],
                    &[],
                    &[],
                );
            };
            // GPU window fills first: the host bytes they
            // overwrite are already in the arena, the
            // sources rest in transfer-source layout, and
            // the shaders read the filled blocks through
            // the same descriptors as every packed window.
            // Overlapping destinations keep pass order at
            // a barrier between them, so the latest writer
            // wins only where it covers.
            if !planned.window_fills.is_empty() {
                let arena_barrier = |src_stage, dst_stage, src_access, dst_access| {
                    d.cmd_pipeline_barrier(
                        command,
                        src_stage,
                        dst_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[vk::BufferMemoryBarrier::default()
                            .buffer(res.arena_buffer)
                            .offset(0)
                            .size(vk::WHOLE_SIZE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .src_access_mask(src_access)
                            .dst_access_mask(dst_access)],
                        &[],
                    );
                };
                arena_barrier(
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::HOST_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                let mut written: Vec<(u64, u64)> = Vec::new();
                for fill in &planned.window_fills {
                    let span = (
                        fill.dst,
                        fill.dst
                            + u64::from(fill.rows - 1)
                                * u64::from(fill.row_pitch_px)
                                * u64::from(fill.texel_bytes)
                            + u64::from(fill.width) * u64::from(fill.texel_bytes),
                    );
                    if written
                        .iter()
                        .any(|&(start, end)| start < span.1 && span.0 < end)
                    {
                        arena_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE,
                        );
                        written.clear();
                    }
                    written.push(span);
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(fill.dst)
                        .buffer_row_length(fill.row_pitch_px)
                        .buffer_image_height(fill.rows)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(0)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D {
                            x: fill.x as i32,
                            y: fill.y as i32,
                            z: 0,
                        })
                        .image_extent(vk::Extent3D {
                            width: fill.width,
                            height: fill.rows,
                            depth: 1,
                        });
                    d.cmd_copy_image_to_buffer(
                        command,
                        fill.source.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.arena_buffer,
                        &[region],
                    );
                }
                arena_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::VERTEX_SHADER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
            }
            // Surfaces' tight rows landed in the scratch
            // byte space in pass order, each at its own
            // guest pitch and address, as the overlay
            // paints them: a byte conversion's descriptor
            // space and a GPU seed's alike. An identity
            // writer copies whole; a packed writer encodes
            // through its guest encode dispatch, its
            // source moved to shader-readable for the
            // dispatch and restored to its resting
            // transfer-source layout after, so composition,
            // a direct bind and every later scene find it
            // where they expect. The scratch clears first
            // where `fill` names it, so bytes only the
            // zero grace covers read zero. Sources rest in
            // transfer-source layout, their writes made
            // visible by the writer's store barrier: reads
            // here need no barrier against each other.
            // Parts paint in pass order where their
            // scratch spans race - overlap, or share a
            // word an encode rewrites whole; writes in
            // disjoint words commute, and the caller's
            // write-to-read barrier subsumes the last
            // part's ordering.
            // `encodes` aligns with `copies`: the encode
            // pipeline and set each part dispatches
            // through, `None` where it copies.
            let record_scratch_copies = |copies: &[ByteCopy],
                                         encodes: &[Option<(usize, vk::DescriptorSet)>],
                                         fill: Option<u64>| {
                if let Some(scratch) = fill {
                    // A fill size is a multiple of four
                    // or it is invalid: both scratch
                    // spellings already round their byte
                    // space up and the buffer is sized
                    // from that rounded count, so this
                    // rounding names the same fill.
                    d.cmd_fill_buffer(
                        command,
                        res.readback_buffer,
                        0,
                        scratch_fill_bytes(scratch),
                        0,
                    );
                    memory_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                let mut written: Vec<(u64, u64)> = Vec::new();
                for (copy, encode) in copies.iter().zip(encodes) {
                    let span = (
                        copy.shift,
                        copy.shift
                            + u64::from(copy.rows)
                                * u64::from(copy.pitch_px)
                                * u64::from(copy.guest_bpp),
                    );
                    if written
                        .iter()
                        .any(|held| scratch_spans_race(span, *held))
                    {
                        memory_barrier(
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    written.push(span);
                    if let Some((pipeline, set)) = encode {
                        colour_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            copy.source.image,
                        );
                        let held = &self.state.guest_encodes[*pipeline];
                        d.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.pipeline,
                        );
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.layout,
                            0,
                            &[*set],
                            &[],
                        );
                        let mut push = [0u8; 24];
                        for (slot, value) in push.chunks_exact_mut(4).zip([
                            u32::try_from(copy.shift).unwrap_or(u32::MAX),
                            copy.pitch_px * copy.guest_bpp,
                            copy.source.width,
                            copy.rows,
                            copy.guest_bpp,
                            0,
                        ]) {
                            slot.copy_from_slice(&value.to_le_bytes());
                        }
                        d.cmd_push_constants(
                            command,
                            held.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &push,
                        );
                        d.cmd_dispatch(
                            command,
                            guest_encode_threads(copy.source.width, copy.rows, copy.guest_bpp)
                                .div_ceil(64),
                            1,
                            1,
                        );
                        colour_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            copy.source.image,
                        );
                        continue;
                    }
                    d.cmd_copy_image_to_buffer(
                        command,
                        copy.source.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.readback_buffer,
                        &[vk::BufferImageCopy::default()
                            .buffer_offset(copy.shift)
                            .buffer_row_length(copy.pitch_px)
                            .buffer_image_height(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: copy.source.width,
                                height: copy.rows,
                                depth: 1,
                            })],
                    );
                }
            };
            // The scratch parts' writes made visible to
            // their reader: a copy's transfer write and an
            // encode's compute write alike.
            let scratch_write_barrier =
                |dst_stage: vk::PipelineStageFlags, dst_access: vk::AccessFlags| {
                    memory_barrier(
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        dst_stage,
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                        dst_access,
                    );
                };
            let mut scratch_used = false;
            // Byte conversions first, while every source
            // still rests in transfer-source layout; shader
            // conversions then move each distinct source to
            // shader-read once for all its conversions and
            // restore it once, instead of a layout
            // round-trip a conversion. The two kinds write
            // distinct converted images and only read the
            // retained sources, so their order against each
            // other spells nothing.
            for ((((texture, (image, _, _)), convert_set), patch_sets), encode_sets) in planned
                .textures
                .iter()
                .zip(&res.textures)
                .zip(convert_sets)
                .zip(patch_sets)
                .zip(encode_sets)
            {
                let Some(sample @ ColourSamplePlan::Byte {
                    copies,
                    row_bytes,
                    offset,
                    texel_bytes,
                    patch,
                    decode,
                    encodes,
                    ..
                }) = &texture.colour_sample
                else {
                    continue;
                };
                // The byte view through the scratch
                // buffer, cleared first so bytes only
                // the zero grace covers read zero,
                // unless the copies write every tight
                // row the upload reads: each surface's
                // tight rows land at its own guest
                // pitch in pass order, as the overlay
                // paints them, then the buffer uploads
                // as the descriptor image. An encode
                // source returns to its resting layout
                // before its dispatch ends.
                if scratch_used {
                    // The last conversion read the scratch
                    // by transfer or by decode fragment,
                    // and its encodes wrote it by compute.
                    memory_barrier(
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                scratch_used = true;
                let part_encodes: Vec<Option<(usize, vk::DescriptorSet)>> = encodes
                    .iter()
                    .zip(encode_sets)
                    .map(|(pipeline, set)| match (pipeline, set) {
                        (Some(pipeline), Some(set)) => Some((*pipeline, *set)),
                        _ => None,
                    })
                    .collect();
                record_scratch_copies(
                    copies,
                    &part_encodes,
                    (!sample.byte_rows_covered(texture.width, texture.height))
                        .then(|| sample.scratch_bytes(texture.width, texture.height)),
                );
                if patch.is_empty() {
                    if decode.is_some() {
                        scratch_write_barrier(
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_READ,
                        );
                    } else {
                        scratch_write_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ,
                        );
                    }
                } else {
                    // The mixed patch: the copies' scratch
                    // writes and the host-written entries
                    // become visible to compute, each plane
                    // source moves to read-only for its
                    // dispatch and back to its resting
                    // layout after, and the patched scratch
                    // becomes visible to the upload. The
                    // sources queue behind their writers on
                    // this queue, so no fence stands between
                    // the plane and the patch.
                    d.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::HOST
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[vk::MemoryBarrier::default()
                            .src_access_mask(
                                vk::AccessFlags::TRANSFER_WRITE
                                    | vk::AccessFlags::HOST_WRITE
                                    | vk::AccessFlags::SHADER_WRITE,
                            )
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                            )],
                        &[],
                        &[],
                    );
                    let mut patch_sources: Vec<(vk::Image, vk::Format)> = Vec::new();
                    for group in patch {
                        let source = (group.group.source.image, group.group.source.format);
                        if !patch_sources.contains(&source) {
                            patch_sources.push(source);
                            depth_barrier(
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::AccessFlags::TRANSFER_READ,
                                vk::AccessFlags::SHADER_READ,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                source.0,
                                depth_aspect(source.1),
                            );
                        }
                    }
                    for (group, set) in patch.iter().zip(patch_sets) {
                        let held = &self.state.plane_patches[group.pipeline];
                        d.cmd_bind_pipeline(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.pipeline,
                        );
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::COMPUTE,
                            held.layout,
                            0,
                            &[*set],
                            &[],
                        );
                        d.cmd_dispatch(
                            command,
                            (group.group.bytes.len() as u32).div_ceil(64),
                            1,
                            1,
                        );
                    }
                    for source in patch_sources {
                        depth_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            source.0,
                            depth_aspect(source.1),
                        );
                    }
                    if decode.is_some() {
                        memory_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        );
                    } else {
                        memory_barrier(
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                        );
                    }
                }
                if let Some(decode) = decode {
                    // The guest decode pass: the scratch
                    // byte space decoded per texel into
                    // the reconstruction's image, in
                    // place of the upload below.
                    let Some((set, framebuffer)) = convert_set else {
                        continue;
                    };
                    colour_barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        *image,
                    );
                    let held = &self.state.guest_decodes[decode.pipeline];
                    let pass_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(held.render_pass)
                        .framebuffer(*framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: texture.width,
                                height: texture.height,
                            },
                        });
                    d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                    d.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        held.pipeline,
                    );
                    d.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        held.layout,
                        0,
                        &[*set],
                        &[],
                    );
                    let mut push = [0u8; 16];
                    for (slot, value) in push.chunks_exact_mut(4).zip([
                        u32::try_from(*offset).unwrap_or(u32::MAX),
                        *row_bytes,
                        *texel_bytes,
                        0,
                    ]) {
                        slot.copy_from_slice(&value.to_le_bytes());
                    }
                    d.cmd_push_constants(
                        command,
                        held.layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        &push,
                    );
                    d.cmd_set_viewport(
                        command,
                        0,
                        &[vk::Viewport {
                            x: 0.0,
                            y: 0.0,
                            width: texture.width as f32,
                            height: texture.height as f32,
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }],
                    );
                    d.cmd_set_scissor(
                        command,
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: texture.width,
                                height: texture.height,
                            },
                        }],
                    );
                    d.cmd_draw(command, 3, 1, 0, 0);
                    d.cmd_end_render_pass(command);
                    finish_converted_image(
                        d,
                        command,
                        *image,
                        texture.width,
                        texture.height,
                        texture.levels,
                        texture.layers,
                        texture.cube,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    );
                    continue;
                }
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    *image,
                );
                d.cmd_copy_buffer_to_image(
                    command,
                    res.readback_buffer,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::BufferImageCopy::default()
                        .buffer_offset(*offset)
                        .buffer_row_length(row_bytes / texel_bytes)
                        .buffer_image_height(0)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: texture.width,
                            height: texture.height,
                            depth: 1,
                        })],
                );
                finish_converted_image(
                    d,
                    command,
                    *image,
                    texture.width,
                    texture.height,
                    texture.levels,
                    texture.layers,
                    texture.cube,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
            }
            let mut shader_sources: Vec<vk::Image> = Vec::new();
            for (texture, convert_set) in planned.textures.iter().zip(convert_sets) {
                if let (Some(ColourSamplePlan::Shader { source, .. }), Some(_)) =
                    (&texture.colour_sample, convert_set)
                    && !shader_sources.contains(&source.image)
                {
                    shader_sources.push(source.image);
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        source.image,
                    );
                }
            }
            for ((texture, (image, _, _)), convert_set) in
                planned.textures.iter().zip(&res.textures).zip(convert_sets)
            {
                let Some(ColourSamplePlan::Shader { convert, .. }) =
                    &texture.colour_sample
                else {
                    continue;
                };
                let Some((set, framebuffer)) = convert_set else {
                    continue;
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    *image,
                );
                let convert = &self.state.colour_converts[*convert];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(convert.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.pipeline,
                );
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.layout,
                    0,
                    &[*set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: texture.width as f32,
                        height: texture.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                finish_converted_image(
                    d,
                    command,
                    *image,
                    texture.width,
                    texture.height,
                    texture.levels,
                    texture.layers,
                    texture.cube,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                );
            }
            for source in shader_sources {
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                );
            }
            // Depth conversions first: the retained surface is
            // read in read-only layout and restored to its
            // resting transfer-source layout, so a depth load
            // later in this command buffer and every later
            // scene find it where they expect. The converted
            // image is made shader-readable for the pass.
            for ((texture, (image, _, _)), convert_set) in
                planned.textures.iter().zip(&res.textures).zip(convert_sets)
            {
                let (Some(sample), Some((set, framebuffer))) = (&texture.depth_sample, convert_set)
                else {
                    continue;
                };
                let convert = &self.state.depth_converts[sample.convert];
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
                let colour_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(convert.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    convert.layout,
                    0,
                    &[*set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: texture.width as f32,
                        height: texture.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(colour_range)],
                );
                depth_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    sample.source,
                    depth_aspect(sample.source_format),
                );
            }
            // Composition seed: the target's earlier image,
            // copied in whole before the pass, from its
            // retained GPU image or, for an F11F11F10 alpha
            // lane, from materialised bytes in staging. At
            // one sample it lands in the colour attachment
            // the load pass reads; under multisampling it
            // lands in the seed texture the seed draw writes
            // into every sample inside the pass.
            if planned.adopt_colour {
                // In place: the retained image rests in
                // transfer-source layout and the load pass
                // reads it as the attachment directly.
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
            } else if planned.start.seed_direct(planned.samples) {
                // The retained image binds as the seed
                // texture itself: shader-readable for the
                // seed draw, returned after the pass below.
                if let ColourStart::LoadGpu(colour) = &planned.start {
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour.image,
                    );
                }
            } else if let ColourStart::LoadSeed(plan) = &planned.start {
                // The standing overlay composed into the
                // attachment whole, in place of the CPU
                // seed's materialisation, reconstruction
                // and upload: surfaces copied and encoded
                // into scratch in pass order and decoded
                // under the target's descriptor, or the
                // one surface converted through its guest
                // encode and that decode. The attachment
                // rests in attachment layout after, as a
                // copied seed leaves it, for the load
                // pass and any self window to read.
                let (pipeline, set, framebuffer) = gpu_seed_set.expect("gpu seed set planned");
                let (render_pass, pipeline, layout) = match plan {
                    SeedPlan::Decode { copies, .. } => {
                        if scratch_used {
                            memory_barrier(
                                vk::PipelineStageFlags::TRANSFER
                                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::TRANSFER
                                    | vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::AccessFlags::TRANSFER_READ
                                    | vk::AccessFlags::SHADER_READ
                                    | vk::AccessFlags::SHADER_WRITE,
                                vk::AccessFlags::TRANSFER_WRITE
                                    | vk::AccessFlags::SHADER_READ
                                    | vk::AccessFlags::SHADER_WRITE,
                            );
                        }
                        scratch_used = true;
                        let part_encodes: Vec<Option<(usize, vk::DescriptorSet)>> = copies
                            .iter()
                            .zip(seed_encode_sets)
                            .map(|(copy, set)| match (copy.encode, set) {
                                (Some(spec), Some(set)) => Some((
                                    self.state
                                        .guest_encodes
                                        .iter()
                                        .position(|held| held.spec == spec)
                                        .expect("seed encode probed at chain start"),
                                    *set,
                                )),
                                _ => None,
                            })
                            .collect();
                        record_scratch_copies(
                            copies,
                            &part_encodes,
                            Some(plan.scratch_bytes(planned.stored_width, planned.stored_height)),
                        );
                        scratch_write_barrier(
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::SHADER_READ,
                        );
                        let held = &self.state.guest_decodes[pipeline];
                        (held.render_pass, held.pipeline, held.layout)
                    }
                    SeedPlan::Convert { source, .. } => {
                        colour_barrier(
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::FRAGMENT_SHADER,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            source.image,
                        );
                        let held = &self.state.colour_converts[pipeline];
                        (held.render_pass, held.pipeline, held.layout)
                    }
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[set],
                    &[],
                );
                if let SeedPlan::Decode {
                    row_bytes,
                    offset,
                    texel_bytes,
                    ..
                } = plan
                {
                    let mut push = [0u8; 16];
                    for (slot, value) in push.chunks_exact_mut(4).zip([
                        u32::try_from(*offset).unwrap_or(u32::MAX),
                        *row_bytes,
                        *texel_bytes,
                        0,
                    ]) {
                        slot.copy_from_slice(&value.to_le_bytes());
                    }
                    d.cmd_push_constants(command, layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
                }
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                if let SeedPlan::Convert { source, .. } = plan {
                    colour_barrier(
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        source.image,
                    );
                }
            } else if planned.start.loads() {
                let multisampled = planned.samples > 1;
                let image = if multisampled {
                    res.seed_image
                } else {
                    colour_attachment
                };
                colour_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    image,
                );
                match &planned.start {
                    ColourStart::LoadGpu(colour) if planned.scale > 1 => {
                        // The retained guest surface blits
                        // upscaled into the scaled attachment
                        // in exact nearest blocks, as the CPU
                        // seed upscales: the load is the
                        // surface the guest left, and a linear
                        // blit would blur its texel edges into
                        // values no pass wrote, which the box
                        // resolve then keeps.
                        d.cmd_blit_image(
                            command,
                            colour.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageBlit::default()
                                .src_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .src_offsets([
                                    vk::Offset3D { x: 0, y: 0, z: 0 },
                                    vk::Offset3D {
                                        x: planned.stored_width as i32,
                                        y: planned.stored_height as i32,
                                        z: 1,
                                    },
                                ])
                                .dst_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .dst_offsets([
                                    vk::Offset3D { x: 0, y: 0, z: 0 },
                                    vk::Offset3D {
                                        x: planned.width as i32,
                                        y: planned.height as i32,
                                        z: 1,
                                    },
                                ])],
                            vk::Filter::NEAREST,
                        );
                    }
                    ColourStart::LoadGpu(colour) => {
                        // The retained image rests in
                        // transfer-source layout, its store
                        // barrier having made the write
                        // visible to this read.
                        d.cmd_copy_image(
                            command,
                            colour.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageCopy::default()
                                .src_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .dst_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .extent(vk::Extent3D {
                                    width: planned.stored_width,
                                    height: planned.stored_height,
                                    depth: 1,
                                })],
                        );
                    }
                    _ => {
                        d.cmd_copy_buffer_to_image(
                            command,
                            res.staging_buffer,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::BufferImageCopy::default()
                                .buffer_offset(seed_offset)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .image_extent(vk::Extent3D {
                                    // A scaled pass seeds at its
                                    // raster extent; a raw pass
                                    // seeds its stored sample grid.
                                    width: if planned.scale > 1 {
                                        planned.width
                                    } else {
                                        planned.stored_width
                                    },
                                    height: if planned.scale > 1 {
                                        planned.height
                                    } else {
                                        planned.stored_height
                                    },
                                    depth: 1,
                                })],
                        );
                    }
                }
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    if multisampled {
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                    } else {
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    },
                    vk::AccessFlags::TRANSFER_WRITE,
                    if multisampled {
                        vk::AccessFlags::SHADER_READ
                    } else {
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    if multisampled {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                    },
                    image,
                );
            }

            // The seed copy precedes the texture barriers:
            // a pass may sample the very surface it composes
            // onto, and the copy must read that image in its
            // resting layout before a direct bind moves it
            // to shader-read.
            // Texture uploads: host staging to transfer, copy every
            // level of every layer, then make them shader-readable.
            let mut transitioned: Vec<vk::Image> = Vec::new();
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.depth_sample.is_some() || texture.colour_sample.is_some() {
                    continue;
                }
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: texture.levels,
                    base_array_layer: 0,
                    layer_count: texture.layers,
                };
                if texture.cached.is_some() {
                    if texture.direct {
                        // A retained colour image rests in
                        // transfer-source layout; make it
                        // shader-readable for this pass. The
                        // writer's store barrier states the
                        // write against this read across
                        // submissions on the same queue. A
                        // directly bound seed image is already
                        // shader-readable from its seed barrier.
                        // One image bound through two views
                        // (gamma and its opposite) transitions
                        // once; the second barrier would name
                        // a layout it no longer rests in.
                        if transitioned.contains(image) {
                            continue;
                        }
                        transitioned.push(*image);
                        let seeded = planned.start.seed_direct(planned.samples)
                            && matches!(&planned.start,
                                ColourStart::LoadGpu(colour) if colour.image == *image);
                        colour_barrier(
                            if seeded {
                                vk::PipelineStageFlags::FRAGMENT_SHADER
                            } else {
                                vk::PipelineStageFlags::TRANSFER
                            },
                            vk::PipelineStageFlags::VERTEX_SHADER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER,
                            if seeded {
                                vk::AccessFlags::SHADER_READ
                            } else {
                                vk::AccessFlags::TRANSFER_READ
                            },
                            vk::AccessFlags::SHADER_READ,
                            if seeded {
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                            } else {
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                            },
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            *image,
                        );
                        continue;
                    }
                    // A retained image rests shader-readable
                    // from its upload submission: it entered
                    // the cache only at that scene's waited
                    // fence, and nothing writes it again, so
                    // this scene's reads need no barrier
                    // against the upload or each other.
                    continue;
                }
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::HOST,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::HOST_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)],
                );
                let copies: Vec<vk::BufferImageCopy> = texture
                    .copies
                    .iter()
                    .map(|copy| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(copy.offset)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: copy.level,
                                base_array_layer: copy.layer,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: copy.width,
                                height: copy.height,
                                depth: 1,
                            })
                    })
                    .collect();
                d.cmd_copy_buffer_to_image(
                    command,
                    res.staging_buffer,
                    *image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copies,
                );
                if texture.generate_mips {
                    // Level 0 is staged; every level above it
                    // is blitted down from the one below, in
                    // order, each source level handed to the
                    // shader once its blit has read it. The
                    // last level was only ever a destination.
                    let level_range = |level: u32| vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: level,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: texture.layers,
                    };
                    let level_barrier = |level: u32,
                                         src_access: vk::AccessFlags,
                                         dst_access: vk::AccessFlags,
                                         old_layout: vk::ImageLayout,
                                         new_layout: vk::ImageLayout| {
                        d.cmd_pipeline_barrier(
                            command,
                            vk::PipelineStageFlags::TRANSFER,
                            if new_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                                vk::PipelineStageFlags::FRAGMENT_SHADER
                            } else {
                                vk::PipelineStageFlags::TRANSFER
                            },
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[vk::ImageMemoryBarrier::default()
                                .src_access_mask(src_access)
                                .dst_access_mask(dst_access)
                                .old_layout(old_layout)
                                .new_layout(new_layout)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(*image)
                                .subresource_range(level_range(level))],
                        );
                    };
                    for level in 1..texture.levels {
                        let (src_w, src_h) = (
                            (texture.width >> (level - 1)).max(1) as i32,
                            (texture.height >> (level - 1)).max(1) as i32,
                        );
                        let (dst_w, dst_h) = (
                            (texture.width >> level).max(1) as i32,
                            (texture.height >> level).max(1) as i32,
                        );
                        level_barrier(
                            level - 1,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        );
                        d.cmd_blit_image(
                            command,
                            *image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            *image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[vk::ImageBlit::default()
                                .src_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: level - 1,
                                    base_array_layer: 0,
                                    layer_count: texture.layers,
                                })
                                .src_offsets([
                                    vk::Offset3D::default(),
                                    vk::Offset3D { x: src_w, y: src_h, z: 1 },
                                ])
                                .dst_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: level,
                                    base_array_layer: 0,
                                    layer_count: texture.layers,
                                })
                                .dst_offsets([
                                    vk::Offset3D::default(),
                                    vk::Offset3D { x: dst_w, y: dst_h, z: 1 },
                                ])],
                            vk::Filter::LINEAR,
                        );
                        level_barrier(
                            level - 1,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        );
                    }
                    level_barrier(
                        texture.levels - 1,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    );
                    continue;
                }
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(range)],
                );
            }

            // Depth load: the retained surface copied into the
            // attachment whole, then handed to the pass in
            // attachment layout for its LOAD operations. The
            // retained image itself stays in transfer-source
            // layout for the next load.
            if planned.adopt_depth {
                // In place, as colour: resting layout to
                // attachment layout, LOAD reads it there.
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
            } else if let Some((_, source, _)) = planned.depth_load {
                // The retained image rests in transfer-source
                // layout; this states the store copy's write
                // against the load copy's read across submissions.
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                    depth_aspect(planned.depth_format),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    depth_attachment,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
            }

            // The F11F11F10 seed's alpha lane, forced to
            // one in place before the guest draws compose
            // onto the surface: the attachment rests in
            // attachment layout from its seed, and the
            // alpha-only write mask preserves the RGB
            // halves exactly.
            if let Some((alpha_pass, alpha_pipeline, alpha_framebuffer)) = alpha_fix {
                let clears = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0; 4] },
                }];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(alpha_pass)
                    .framebuffer(alpha_framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    })
                    .clear_values(&clears);
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, alpha_pipeline);
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
            }

            // Self windows the reader sees as the pass
            // found them convert before the pass, from
            // the seeded attachment or the clear
            // materialised into it; the pass then loads
            // the attachment either way.
            if !planned.self_start.is_empty() {
                if let ColourStart::Clear(clear) = planned.start {
                    colour_barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        colour_attachment,
                    );
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    d.cmd_clear_color_image(
                        command,
                        colour_attachment,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue {
                            float32: planned.colour.clear_value(clear),
                        },
                        &[range],
                    );
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour_attachment,
                    );
                } else {
                    colour_barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour_attachment,
                    );
                }
                for &index in &planned.self_start {
                    record_self_convert(self, d, command, planned, res, convert_sets, index);
                }
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
            }

            let clears = [
                vk::ClearValue {
                    color: if planned.colour == ColourKind::Raw64 {
                        vk::ClearColorValue { uint32: [0; 4] }
                    } else {
                        vk::ClearColorValue {
                        // Ignored under LOAD; named only for CLEAR.
                        float32: match planned.start {
                            ColourStart::Clear(clear) => planned.colour.clear_value(clear),
                            ColourStart::LoadGpu(_)
                            | ColourStart::LoadCpu(_)
                            | ColourStart::LoadSeed(_) => [0.0; 4],
                        },
                        }
                    },
                },
                vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: planned.depth_clear,
                        stencil: planned.stencil_clear as u32,
                    },
                },
            ];
            // A depth-only pass clears its sole attachment,
            // the depth-stencil value alone; a depthless
            // pass clears colour alone.
            let clears: &[vk::ClearValue] = if planned.depth_only {
                &clears[1..]
            } else if planned.depth_unused {
                &clears[..1]
            } else {
                &clears
            };
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                })
                .clear_values(clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            // The multisampled composition seed: every sample
            // starts from the retained texel, so the guest draws
            // compose onto it and the resolve returns uncovered
            // texels exactly as retained.
            if let Some((index, set)) = seed_set {
                let seed = &self.state.seed_pipelines[index];
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, seed.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    seed.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.width as f32,
                        height: planned.height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
            }
            // Destination reads split the pass: the attachment
            // as it stands before such a draw is copied whole
            // into the destination image the draw binds, then
            // the pass resumes loading both attachments. The
            // clear, load and seed make the first segment dirty
            // too, and every draw dirties the copy again.
            let mut dest_dirty = true;
            let mut dest_copied = false;
            // Dynamic state already bound: a run of draws
            // through one pipeline at one viewport rebinds
            // only its descriptor sets and buffers.
            let mut bound_pipeline: Option<usize> = None;
            let mut bound_sets: Option<(usize, [vk::DescriptorSet; 4], [u32; 5], usize)> = None;
            // Vertex and index binds judge apart: an index
            // placement moves `firstIndex`, not the bind,
            // and a vertex placement moves `vertexOffset`
            // past its bound remainder. Both stand across
            // a destination copy, which binds nothing, and
            // a self refill, whose conversion binds only
            // the pipeline, sets, viewport and scissor
            // reset below; stencil stands with them.
            let mut bound_vertex: Option<(vk::Buffer, u64)> = None;
            let mut bound_index: Option<(vk::Buffer, u64, vk::IndexType)> = None;
            let mut bound_viewport: Option<[u32; 6]> = None;
            let mut bound_scissor: Option<vk::Rect2D> = None;
            let mut bound_stencil: Option<(u32, u32)> = None;
            for ((draw, sets), offsets) in
                planned.draws.iter().zip(draw_sets).zip(draw_offsets)
            {
                if !draw.self_refills.is_empty() {
                    // A live self window refills from the
                    // attachment as the earlier draws left
                    // it: cut the pass, convert, resume
                    // loading colour and depth whole.
                    let resume = resume_pass.expect("planned with a self refill");
                    d.cmd_end_render_pass(command);
                    colour_barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        colour_attachment,
                    );
                    for &index in &draw.self_refills {
                        record_self_convert(
                            self, d, command, planned, res, convert_sets, index,
                        );
                    }
                    colour_barrier(
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        colour_attachment,
                    );
                    let resume_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(resume)
                        .framebuffer(framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: planned.width,
                                height: planned.height,
                            },
                        })
                        .clear_values(clears);
                    d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                    // The conversion bound its own pipeline,
                    // sets and dynamic viewport and scissor.
                    bound_pipeline = None;
                    bound_sets = None;
                    bound_viewport = None;
                    bound_scissor = None;
                }
                if draw.needs_dest && planned.dest_input {
                    // The input attachment reads the colour
                    // earlier draws wrote, in tile memory: a
                    // by-region barrier under the pass's
                    // self-dependency orders those writes
                    // before this fragment read, with no pass
                    // split and no surface copy.
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                        .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ);
                    d.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::BY_REGION,
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                if draw.needs_dest && !planned.dest_input && dest_dirty {
                    let resume = resume_pass.expect("planned with a destination read");
                    d.cmd_end_render_pass(command);
                    let colour_range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    let source = if planned.samples > 1 {
                        res.msaa_image
                    } else {
                        colour_attachment
                    };
                    let barrier = |src_stage, dst_stage, src_access, dst_access, old, new, image| {
                        d.cmd_pipeline_barrier(
                            command,
                            src_stage,
                            dst_stage,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[],
                            &[vk::ImageMemoryBarrier::default()
                                .src_access_mask(src_access)
                                .dst_access_mask(dst_access)
                                .old_layout(old)
                                .new_layout(new)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .image(image)
                                .subresource_range(colour_range)],
                        );
                    };
                    barrier(
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        source,
                    );
                    barrier(
                        if dest_copied {
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                        } else {
                            vk::PipelineStageFlags::TOP_OF_PIPE
                        },
                        vk::PipelineStageFlags::TRANSFER,
                        if dest_copied {
                            vk::AccessFlags::SHADER_READ
                        } else {
                            vk::AccessFlags::empty()
                        },
                        vk::AccessFlags::TRANSFER_WRITE,
                        if dest_copied {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::UNDEFINED
                        },
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        res.dest_image,
                    );
                    d.cmd_copy_image(
                        command,
                        source,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.dest_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageCopy::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                    barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        res.dest_image,
                    );
                    barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        source,
                    );
                    let resume_begin = vk::RenderPassBeginInfo::default()
                        .render_pass(resume)
                        .framebuffer(framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: planned.width,
                                height: planned.height,
                            },
                        })
                        .clear_values(clears);
                    d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                    dest_copied = true;
                }
                let cached = &self.state.pipelines[draw.pipeline];
                if bound_pipeline != Some(draw.pipeline) {
                    d.cmd_bind_pipeline(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        cached.pipeline
                    );
                    bound_pipeline = Some(draw.pipeline);
                    binds.pipeline += 1;
                }
                // Shared sets rebind only where a handle or
                // a dynamic offset moved; a lone texture-set
                // change binds set 2 alone.
                let bound = (draw.pipeline, *sets, offsets.0, offsets.1);
                if bound_sets != Some(bound) {
                    let texture_only = bound_sets.is_some_and(|held| {
                        held.0 == bound.0
                            && held.1[0] == bound.1[0]
                            && held.1[1] == bound.1[1]
                            && held.1[3] == bound.1[3]
                            && held.2 == bound.2
                            && held.3 == bound.3
                    });
                    if texture_only {
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            cached.layout,
                            2,
                            &sets[2..3],
                            &[],
                        );
                        binds.descriptor_texture += 1;
                    } else {
                        d.cmd_bind_descriptor_sets(
                            command,
                            vk::PipelineBindPoint::GRAPHICS,
                            cached.layout,
                            0,
                            sets,
                            &offsets.0[..offsets.1],
                        );
                        binds.descriptor_full += 1;
                    }
                    bound_sets = Some(bound);
                }
                let viewport = [
                    draw.viewport.x.to_bits(),
                    draw.viewport.y.to_bits(),
                    draw.viewport.width.to_bits(),
                    draw.viewport.height.to_bits(),
                    draw.viewport.min_depth.to_bits(),
                    draw.viewport.max_depth.to_bits(),
                ];
                if bound_viewport != Some(viewport) {
                    d.cmd_set_viewport(command, 0, &[draw.viewport]);
                    bound_viewport = Some(viewport);
                    binds.viewport += 1;
                }
                if bound_scissor != Some(draw.scissor) {
                    d.cmd_set_scissor(command, 0, &[draw.scissor]);
                    bound_scissor = Some(draw.scissor);
                    binds.scissor += 1;
                }
                if bound_stencil != Some(draw.stencil_refs) {
                    d.cmd_set_stencil_reference(
                        command,
                        vk::StencilFaceFlags::FRONT,
                        draw.stencil_refs.0,
                    );
                    d.cmd_set_stencil_reference(
                        command,
                        vk::StencilFaceFlags::BACK,
                        draw.stencil_refs.1,
                    );
                    bound_stencil = Some(draw.stencil_refs);
                    binds.stencil += 1;
                }
                let vertex_buffer = draw.vertex_buffer.unwrap_or(res.arena_buffer);
                let (vertex_bound, vertex_offset) =
                    vertex_bind(draw.vertex_offset, draw.packed_stride);
                if bound_vertex != Some((vertex_buffer, vertex_bound)) {
                    d.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[vertex_bound]);
                    bound_vertex = Some((vertex_buffer, vertex_bound));
                    binds.vertex += 1;
                }
                let index_buffer = draw.index_buffer.unwrap_or(res.arena_buffer);
                let (index_bound, first_index) =
                    index_bind(draw.index_offset, draw.index_type);
                if bound_index != Some((index_buffer, index_bound, draw.index_type)) {
                    d.cmd_bind_index_buffer(
                        command,
                        index_buffer,
                        index_bound,
                        draw.index_type,
                    );
                    bound_index = Some((index_buffer, index_bound, draw.index_type));
                    binds.index += 1;
                }
                d.cmd_draw_indexed(
                    command,
                    draw.index_count,
                    1,
                    first_index,
                    vertex_offset,
                    0,
                );
                dest_dirty = true;
            }
            d.cmd_end_render_pass(command);

            // Direct samples return their retained image to
            // its resting transfer-source layout, so the
            // next composition, sample or materialisation
            // finds it where it expects.
            let mut returned: Vec<vk::Image> = Vec::new();
            for (texture, (image, _, _)) in planned.textures.iter().zip(&res.textures) {
                if texture.direct && !returned.contains(image) {
                    returned.push(*image);
                    colour_barrier(
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        *image,
                    );
                }
            }

            // A directly bound seed image returns to its
            // resting layout too, unless a direct sample of
            // the same image already returned it above.
            if planned.start.seed_direct(planned.samples)
                && let ColourStart::LoadGpu(colour) = &planned.start
                && !planned
                    .textures
                    .iter()
                    .zip(&res.textures)
                    .any(|(texture, (image, _, _))| {
                        texture.direct && *image == colour.image
                    })
            {
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    colour.image,
                );
            }

            // A raw pass expands its samples into the
            // retained grid, each stored texel loading its
            // own sample; the resolved picture beside it
            // is the readback and present form.
            if let Some((index, set, expand_framebuffer)) = expand_set
                && let Some((retained, initialized)) = store_colour
            {
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    res.msaa_image,
                );
                colour_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    if initialized {
                        vk::AccessFlags::TRANSFER_READ
                    } else {
                        vk::AccessFlags::empty()
                    },
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    if initialized {
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    retained,
                );
                let expand = &self.state.expands[index];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(expand.render_pass)
                    .framebuffer(expand_framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.stored_width,
                            height: planned.stored_height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, expand.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    expand.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_set_viewport(
                    command,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: planned.stored_width as f32,
                        height: planned.stored_height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                d.cmd_set_scissor(
                    command,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.stored_width,
                            height: planned.stored_height,
                        },
                    }],
                );
                d.cmd_draw(command, 3, 1, 0, 0);
                d.cmd_end_render_pass(command);
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                );
                colour_barrier(
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    res.msaa_image,
                );
            }

            // The colour attachment rests in transfer-source
            // layout for composition, sampling or the next
            // frame: it is the retained image itself where the
            // pass retained, so nothing copies out whole; to
            // the CPU only where the final picture or a small
            // writeback needs the bytes. A pass neither
            // retains nor reads back copies nothing.
            if planned.readback || store_colour.is_some() {
                colour_barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    colour_attachment,
                );
                if let Some((retained, initialized)) = store_colour
                    && retained != colour_attachment
                    && expand_set.is_none()
                {
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        if initialized {
                            vk::AccessFlags::TRANSFER_READ
                        } else {
                            vk::AccessFlags::empty()
                        },
                        vk::AccessFlags::TRANSFER_WRITE,
                        if initialized {
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                        } else {
                            vk::ImageLayout::UNDEFINED
                        },
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        retained,
                    );
                    d.cmd_copy_image(
                        command,
                        colour_attachment,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        retained,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageCopy::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                    colour_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        retained,
                    );
                }
                if planned.readback {
                    // The scratch buffer's last byte-view read
                    // orders before this write reuses it.
                    if scratch_used {
                        memory_barrier(
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::AccessFlags::TRANSFER_READ
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE,
                        );
                    }
                    d.cmd_copy_image_to_buffer(
                        command,
                        colour_attachment,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.readback_buffer,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: planned.width,
                                height: planned.height,
                                depth: 1,
                            })],
                    );
                }
            }

            // Depth store: the attachment is the retained image
            // itself, resting in transfer-source layout for a
            // later load after this barrier; the copy below is
            // only for a pass whose attachment was not retained.
            // The barrier carries the fragment tests' writes to
            // the transfer read.
            if let Some(retained) = store_image {
                depth_barrier(
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    depth_attachment,
                    depth_aspect(planned.depth_format),
                );
                if retained == depth_attachment {
                    // Already resting where a later load expects.
                } else {
                depth_barrier(
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    depth_attachment,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                depth_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                }
            }
        }
        binds
    }
}

/// Convert one self window out of the colour attachment,
/// which the caller has already made shader-readable and
/// restores afterwards: the converted image is written
/// whole and made shader-readable for the reader. The
/// caller is recording on the live command buffer inside
/// `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
unsafe fn record_self_convert(
    renderer: &GxmSceneRenderer,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
    index: usize,
) {
    let texture = &planned.textures[index];
    let Some(ColourSamplePlan::SelfWindow { convert, .. }) = &texture.colour_sample else {
        return;
    };
    let Some((set, framebuffer)) = convert_sets[index] else {
        return;
    };
    let image = res.textures[index].0;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let barrier = |src_stage, dst_stage, src_access, dst_access, old_layout, new_layout| {
        // SAFETY: as the caller's recording contract.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)],
            );
        }
    };
    barrier(
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags::SHADER_READ,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    );
    let convert = &renderer.state.colour_converts[*convert];
    let pass_begin = vk::RenderPassBeginInfo::default()
        .render_pass(convert.render_pass)
        .framebuffer(framebuffer)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: texture.width,
                height: texture.height,
            },
        });
    // SAFETY: as the caller's recording contract.
    unsafe {
        d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
        d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
        d.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            convert.layout,
            0,
            &[set],
            &[],
        );
        d.cmd_set_viewport(
            command,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: texture.width as f32,
                height: texture.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            }],
        );
        d.cmd_set_scissor(
            command,
            0,
            &[vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: texture.width,
                    height: texture.height,
                },
            }],
        );
        d.cmd_draw(command, 3, 1, 0, 0);
        d.cmd_end_render_pass(command);
    }
    barrier(
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::SHADER_READ,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
}
