//! The Vulkan objects one scene submission owns: staged retained
//! images, scene resources and their spares, in-flight batches,
//! bind counts and scene statistics.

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

/// One texture image a scene binds, aligned with the
/// plan's textures: the image, the memory behind it
/// (null where another owner holds it) and the view
/// sampled through.
#[derive(Clone, Copy)]
pub(super) struct SceneTexture {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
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
    pub(super) textures: Vec<SceneTexture>,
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
            for (texture, cached) in
                self.textures.iter().zip(&self.cached_textures)
            {
                if *cached {
                    continue;
                }
                d.destroy_image_view(texture.view, None);
                d.destroy_image(texture.image, None);
                d.free_memory(texture.memory, None);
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

/// Write every mapped upload a planned scene carries -
/// arena, texture staging and the composition seed -
/// into its pooled mappings, returning the seed's
/// staging offset and the whole host-to-mapping time
/// the submit split records. The seed's upscale is
/// planning work and stays outside that interval.
pub(super) fn write_scene_uploads(
    planned: &PlannedScene,
    res: &SceneResources,
) -> (u64, std::time::Duration) {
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
    (seed_offset, arena_write_time)
}

/// Submit lists kept for reuse: a scene's descriptor
/// layouts, set lists, infos and writes return cleared,
/// so a steady scene allocates none of them. The
/// binding list borrows the plan and the write list
/// borrows the infos, so neither pools; the allocated
/// set list is the driver's own return.
#[derive(Default)]
pub(super) struct SubmitSpares {
    pub(super) attach_views: Vec<Option<vk::ImageView>>,
    pub(super) layouts: Vec<vk::DescriptorSetLayout>,
    pub(super) group_sets: Vec<[vk::DescriptorSet; 3]>,
    pub(super) texture_sets: Vec<vk::DescriptorSet>,
    pub(super) draw_sets: Vec<[vk::DescriptorSet; 4]>,
    pub(super) convert_sets: Vec<Option<(vk::DescriptorSet, vk::Framebuffer)>>,
    pub(super) patch_sets: Vec<Vec<vk::DescriptorSet>>,
    pub(super) encode_sets: Vec<Vec<Option<vk::DescriptorSet>>>,
    pub(super) seed_encode_sets: Vec<Option<vk::DescriptorSet>>,
    pub(super) buffer_infos: Vec<vk::DescriptorBufferInfo>,
    pub(super) image_infos: Vec<vk::DescriptorImageInfo>,
    pub(super) convert_infos: Vec<vk::DescriptorImageInfo>,
    pub(super) convert_writes: Vec<(vk::DescriptorSet, u32, usize)>,
    pub(super) patch_writes: Vec<(vk::DescriptorSet, u32, vk::DescriptorType, usize)>,
    pub(super) decode_writes: Vec<(vk::DescriptorSet, usize)>,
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

impl SceneStats {
    /// What one submitted scene spent, counted from its
    /// plan, its set plan and its recording's binds.
    pub(super) fn of(
        planned: &PlannedScene,
        sets_count: u64,
        sets_reused: u64,
        writes_count: u64,
        set_plan: &SceneSetPlan,
        binds: BindCounts,
    ) -> Self {
        Self {
            sets: sets_count,
            sets_reused,
            writes: writes_count,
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
        }
    }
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
