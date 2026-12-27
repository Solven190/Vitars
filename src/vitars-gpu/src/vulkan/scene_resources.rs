//! The Vulkan objects one scene submission owns: staged retained
//! images, scene resources and their spares, in-flight batches,
//! bind counts and scene statistics.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::descriptor_plan::SceneSetPlan;
use super::descriptor_scene::SceneDescriptorPool;
use super::device::Device;
use super::draw::BindCounts;
use super::scene::SceneCommands;
use super::scene::SceneRing;
use super::scene::submit_batch;
use super::scene_depth_image::DepthImage;
use super::scene_plan::ColourStart;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_scene::StagingSource;
use super::scene_plan_spares::ArenaBytes;
use super::scene_plan_surface::ColourRef;
use super::scene_resource_shape::ScenePoolMeta;
use super::scene_retained_colour::ColourImage;
use crate::gxm::average_rgba8;
use ash::vk;

/// The retained image a scene's depth store copies into, owned
/// until submission registers it in the pending store. Declared
/// before `SceneResources` in `execute`, so on an error path the
/// resources drop first - idling the device when a submission
/// may still name this image - and only then is it destroyed.
pub(crate) struct StagedDepthImage {
    pub(crate) device: ash::Device,
    pub(crate) image: Option<DepthImage>,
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
pub(crate) struct StagedColourImage {
    pub(crate) device: ash::Device,
    pub(crate) image: Option<ColourImage>,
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
pub(crate) struct SceneTexture {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
}

/// Everything one scene execution holds, destroyed in reverse order
/// on drop after an idle if a submission may still be running.
/// A set that drew whole returns to the renderer's pool instead.
pub(crate) struct SceneResources {
    pub(crate) device: ash::Device,
    pub(crate) colour_image: vk::Image,
    pub(crate) colour_memory: vk::DeviceMemory,
    pub(crate) colour_view: vk::ImageView,
    /// The multisampled colour attachment a multisampled pass
    /// rasterises into, resolving into `colour_image`; null at
    /// one sample, where `colour_image` is the attachment.
    pub(crate) msaa_image: vk::Image,
    pub(crate) msaa_memory: vk::DeviceMemory,
    pub(crate) msaa_view: vk::ImageView,
    /// The retained colour uploaded for the seed draw of a
    /// multisampled composition load; null otherwise.
    pub(crate) seed_image: vk::Image,
    pub(crate) seed_memory: vk::DeviceMemory,
    pub(crate) seed_view: vk::ImageView,
    /// The destination copy a destination-reading draw binds;
    /// null when no draw reads the destination.
    pub(crate) dest_image: vk::Image,
    pub(crate) dest_memory: vk::DeviceMemory,
    pub(crate) dest_view: vk::ImageView,
    pub(crate) depth_image: vk::Image,
    pub(crate) depth_memory: vk::DeviceMemory,
    pub(crate) depth_view: vk::ImageView,
    pub(crate) framebuffer: vk::Framebuffer,
    /// Framebuffer over the retained colour/depth attachments
    /// this scene renders directly into; null when it renders
    /// into the pooled attachments `framebuffer` names.
    pub(crate) direct_framebuffer: vk::Framebuffer,
    /// The retained depth image's own view, where this
    /// scene renders directly into it; borrowed, never
    /// destroyed with the scene.
    pub(crate) direct_depth_view: vk::ImageView,
    /// The prerender and render command pair, its
    /// pool and fence, and the phase that says
    /// whether a submission may still be running.
    pub(crate) commands: SceneCommands,
    /// The arena, staging and readback ring
    /// segments, their buffers and persistent
    /// mappings: mapping and unmapping three
    /// buffers a pass was driver work a pooled set
    /// never needed to repeat.
    pub(crate) ring: SceneRing,
    pub(crate) textures: Vec<SceneTexture>,
    /// Which texture entries this struct must not destroy
    /// through `textures`: a retained-cache hit it already
    /// held, a miss handed to the cache after the fence,
    /// or a converted image `converted` owns.
    pub(crate) cached_textures: Vec<bool>,
    /// The converted images this scene's conversions write,
    /// taken from the renderer's pool by shape or created
    /// whole; `converted_at` names each texture entry's
    /// converted image, where it has one. A scene that
    /// drew whole returns them to the pool at its fence;
    /// any other drop destroys them here.
    pub(crate) converted: Vec<ConvertedImage>,
    pub(crate) converted_at: Vec<Option<usize>>,
    /// Views over retained depth-stencil surfaces a depth
    /// conversion reads, and the alpha-fix framebuffer,
    /// destroyed with the scene.
    pub(crate) convert_views: Vec<vk::ImageView>,
    pub(crate) convert_framebuffers: Vec<vk::Framebuffer>,
    /// The descriptor pool and the sets it holds for
    /// reuse, in `crate::vulkan::descriptor_scene`
    /// (the restructure's tenth slice): a later scene
    /// spelling the same layouts in the same order
    /// binds the held sets again instead of resetting
    /// the pool and allocating its sets whole.
    pub(crate) descriptors: SceneDescriptorPool,
    /// The pooled shape and capacities, once created whole.
    pub(crate) meta: Option<ScenePoolMeta>,
}

impl SceneResources {
    pub(crate) fn new(device: &ash::Device) -> Self {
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
            commands: SceneCommands::empty(),
            ring: SceneRing::empty(),
            textures: Vec::new(),
            cached_textures: Vec::new(),
            converted: Vec::new(),
            converted_at: Vec::new(),
            convert_views: Vec::new(),
            convert_framebuffers: Vec::new(),
            descriptors: SceneDescriptorPool::empty(),
            meta: None,
        }
    }
}

impl Drop for SceneResources {
    fn drop(&mut self) {
        if self.commands.submitted() {
            // SAFETY: the device is live; its owner outlives this struct.
            let _ = unsafe { self.device.device_wait_idle() };
        }
        // SAFETY: every non-null handle was created on this device by
        // the execution that owns this struct, and nothing submitted
        // is still running (fence waited, idled above, or never sent).
        // The pair's fence and pool first, as the
        // loose handles destroyed before; the ring
        // segments at their buffers' old point
        // below, after the framebuffers.
        self.commands.destroy(&self.device);
        unsafe {
            let d = &self.device;
            self.descriptors.destroy(d);
            for framebuffer in &self.convert_framebuffers {
                d.destroy_framebuffer(*framebuffer, None);
            }
            for view in &self.convert_views {
                d.destroy_image_view(*view, None);
            }
            for image in &self.converted {
                image.destroy(d);
            }
            for (texture, cached) in self.textures.iter().zip(&self.cached_textures) {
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
            self.ring.destroy(d);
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

/// Write every mapped upload a planned scene carries -
/// arena, texture staging and the composition seed -
/// into its pooled mappings, returning the seed's
/// staging offset and the whole host-to-mapping time
/// the submit split records. The seed's upscale is
/// planning work and stays outside that interval.
pub(crate) fn write_scene_uploads(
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
            seed_upscaled = upscale_nearest_2x(pixels, planned.stored_width, planned.stored_height);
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
        res.ring.write_arena(0, &planned.arena);
    }
    // Each staging piece from where its bytes live:
    // filled pieces from the staging list, plain
    // texture copies straight from the decode, the
    // one host copy those bytes make.
    for write in &planned.staging_writes {
        match &write.source {
            StagingSource::Filled(range) => {
                res.ring
                    .write_staging(write.dst, &planned.staging[range.clone()]);
            }
            StagingSource::Direct(source, range) => {
                res.ring.write_staging(write.dst, &source[range.clone()]);
            }
        }
    }
    if !seed_bytes.is_empty() {
        res.ring.write_staging(seed_offset as usize, seed_bytes);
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
pub(crate) struct SubmitSpares {
    pub(crate) attach_views: Vec<Option<vk::ImageView>>,
    pub(crate) layouts: Vec<vk::DescriptorSetLayout>,
    pub(crate) group_sets: Vec<[vk::DescriptorSet; 3]>,
    pub(crate) texture_sets: Vec<vk::DescriptorSet>,
    pub(crate) draw_sets: Vec<[vk::DescriptorSet; 4]>,
    pub(crate) convert_sets: Vec<Option<(vk::DescriptorSet, vk::Framebuffer)>>,
    pub(crate) patch_sets: Vec<Vec<vk::DescriptorSet>>,
    pub(crate) encode_sets: Vec<Vec<Option<vk::DescriptorSet>>>,
    pub(crate) seed_encode_sets: Vec<Option<vk::DescriptorSet>>,
    pub(crate) buffer_infos: Vec<vk::DescriptorBufferInfo>,
    pub(crate) image_infos: Vec<vk::DescriptorImageInfo>,
    pub(crate) convert_infos: Vec<vk::DescriptorImageInfo>,
    pub(crate) convert_writes: Vec<(vk::DescriptorSet, u32, usize)>,
    pub(crate) patch_writes: Vec<(vk::DescriptorSet, u32, vk::DescriptorType, usize)>,
    pub(crate) decode_writes: Vec<(vk::DescriptorSet, usize)>,
}

/// One submitted scene whose fence has not been waited yet:
/// its plan, resources and staged colour stay alive until
/// `finish_scene` proves the submission done. Its surface
/// bookkeeping already landed at submission, so finishing
/// only confirms ownership and reads back. Field order is
/// drop order: the resources idle a submitted scene before
/// either colour guard destroys an image it named.
pub(crate) struct InFlight {
    pub(crate) planned: PlannedScene,
    pub(crate) res: SceneResources,
    pub(crate) staged_colour: StagedColourImage,
    /// The retained colour image this pass rendered in
    /// place in, taken out of the retained store at
    /// submission; ownership hands on at the fence.
    pub(crate) adopted_colour: StagedColourImage,
    /// The retained colour image's handle, known at
    /// submission so a later pass can compose onto or
    /// sample it before this fence is waited.
    pub(crate) colour_ref: Option<ColourRef>,
    pub(crate) readback_size: u64,
    /// Sets, descriptor writes and arena bytes this scene
    /// spent, for the chain timing line.
    pub(crate) stats: SceneStats,
}

/// What one scene's recording spent, counted exact.
#[derive(Clone, Copy, Default)]
pub(crate) struct SceneStats {
    pub(crate) sets: u64,
    /// Of `sets`, how many the pooled resource set
    /// already held from its previous scene.
    pub(crate) sets_reused: u64,
    pub(crate) writes: u64,
    /// Candidate descriptor groups that split a set a
    /// draw, and their draws: the timing line's fallback
    /// frequency and cost.
    pub(crate) fallback_groups: u64,
    pub(crate) fallback_draws: u64,
    pub(crate) arena_bytes: ArenaBytes,
    pub(crate) sa_dedup_hits: u64,
    pub(crate) sa_dedup_bytes: u64,
    pub(crate) window_dedup_hits: u64,
    pub(crate) window_dedup_bytes: u64,
    pub(crate) depth_dedup_hits: u64,
    pub(crate) depth_dedup_bytes: u64,
    /// Raster pixels of a pass whose depth attachment
    /// no reader touches, zero where it is touched:
    /// the depthless spelling's deciding size.
    pub(crate) depth_unused_pixels: u64,
    pub(crate) depth_unused_passes: u64,
    /// Stored colour texels of a pass no reader touches,
    /// zero where one does: the discard-store spelling's
    /// deciding size. The stored image is single-sample
    /// even where the pass multisamples - the samples
    /// discard and the resolve stores - so no sample
    /// multiplier stands here, unlike the depth pair.
    pub(crate) colour_store_unread_pixels: u64,
    pub(crate) colour_store_unread_passes: u64,
    pub(crate) binds: BindCounts,
}

impl SceneStats {
    /// What one submitted scene spent, counted from its
    /// plan, its set plan and its recording's binds.
    pub(crate) fn of(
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
                u64::from(planned.width) * u64::from(planned.height) * u64::from(planned.samples)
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
pub(crate) fn flush_flights(
    device: &Device,
    flights: &mut [(Option<usize>, InFlight)],
) -> Result<(), VulkanError> {
    let mut pending: Vec<&mut SceneCommands> = flights
        .iter_mut()
        .filter(|(_, flight)| !flight.res.commands.submitted())
        .map(|(_, flight)| &mut flight.res.commands)
        .collect();
    // Submits and the command buffers they name
    // outlive the call; every resource the
    // recordings name outlives the fence wait in
    // `drain_flights`, which owns the flights until
    // then. On error some batches may have
    // submitted, which the phase already states, so
    // drops idle before destroying.
    submit_batch(device, &mut pending)
}

/// The shape one converted image was created for, whole:
/// extent and layering, image format and usage, which views
/// it carries, and the conversion pass its framebuffer was
/// created against. `view_kind` spells the views: 0 plain,
/// 1 a gamma pair (sRGB sample view over a UNORM attachment
/// view), 2 plain over a mutable-format image, 2 plus a
/// byte view's packed lane routing (swizzled sample view,
/// identity view beside it). A pooled
/// image is reused only for its exact shape, so its views
/// and framebuffer are the ones the scene would have made.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConvertedShape {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) levels: u32,
    pub(crate) layers: u32,
    pub(crate) cube: bool,
    pub(crate) format: vk::Format,
    pub(crate) usage: vk::ImageUsageFlags,
    pub(crate) view_kind: u32,
    pub(crate) render_pass: vk::RenderPass,
}

/// One converted image: a colour or depth conversion's
/// destination, sampled by the pass that converted it and
/// nothing after. Creating and destroying one a conversion
/// a scene was driver work a steady chain repeated whole;
/// a set that drew whole returns it to the pool instead,
/// fence waited, and a later conversion of the same shape
/// takes it again. Every use begins from an undefined
/// layout - the conversion barrier transitions from
/// undefined - so the shader-readable layout it rests in
/// needs no repair, and its contents are rewritten whole
/// before anything samples it.
pub(crate) struct ConvertedImage {
    pub(crate) shape: ConvertedShape,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) sample_view: vk::ImageView,
    /// The second view the shape carries - a gamma or
    /// cube conversion's layer-0 attachment view, a byte
    /// view's identity view - or null where the sample
    /// view is the only one.
    pub(crate) extra_view: vk::ImageView,
    /// The framebuffer a shader or depth conversion draws
    /// through, created on first use against the shape's
    /// pass; null for a byte view, which copies instead.
    pub(crate) framebuffer: vk::Framebuffer,
}

impl ConvertedImage {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner waited the fence of the last
        // submission naming this image or idled the
        // device, and it was created on this device.
        unsafe {
            if self.framebuffer != vk::Framebuffer::null() {
                device.destroy_framebuffer(self.framebuffer, None);
            }
            if self.extra_view != vk::ImageView::null() {
                device.destroy_image_view(self.extra_view, None);
            }
            device.destroy_image_view(self.sample_view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }

    /// Texel bytes held, for the pool's byte cap: every
    /// level of every layer at its own extent.
    pub(crate) fn bytes(&self) -> u64 {
        let texel = match self.shape.format {
            vk::Format::R32G32B32A32_SFLOAT => 16,
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
            _ => 4,
        };
        let texels: u64 = (0..self.shape.levels.max(1))
            .map(|level| {
                u64::from((self.shape.width >> level).max(1))
                    * u64::from((self.shape.height >> level).max(1))
            })
            .sum();
        texels * u64::from(self.shape.layers.max(1)) * texel
    }
}

/// depth-only pass stores no colour at all.
pub(crate) fn colour_store_unread(depth_only: bool, retain_colour: bool, readback: bool) -> bool {
    !depth_only && !retain_colour && !readback
}

/// Box-resolve a 2x RGBA8 readback to the guest extent:
/// each guest texel is the rounded mean of its four scaled
/// texels, in linear space where the attachment held sRGB
/// bytes. The scaled final pass's writeback and present
/// bytes, exactly the supersample resolve the wgpu chain
/// spells in a shader.
pub(crate) fn box_downscale_2x(pixels: &[u8], width: u32, height: u32, srgb: bool) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let at = |dx: usize, dy: usize| {
                let base = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                [
                    pixels[base],
                    pixels[base + 1],
                    pixels[base + 2],
                    pixels[base + 3],
                ]
            };
            let mean = average_rgba8([at(0, 0), at(1, 0), at(0, 1), at(1, 1)], srgb);
            out[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&mean);
        }
    }
    out
}

/// Nearest-upscale guest RGBA8 seed bytes to the 2x extent
/// a scaled final pass renders into: each guest texel
/// becomes its exact 2x2 block, so the composition load
/// starts from the surface the guest left, undistorted.
pub(crate) fn upscale_nearest_2x(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (w, h) = (width as usize, height as usize);
    let mut out = vec![0u8; w * h * 16];
    for y in 0..h {
        for x in 0..w {
            let texel = &pixels[(y * w + x) * 4..(y * w + x) * 4 + 4];
            for dy in 0..2 {
                for dx in 0..2 {
                    let at = ((2 * y + dy) * 2 * w + 2 * x + dx) * 4;
                    out[at..at + 4].copy_from_slice(texel);
                }
            }
        }
    }
    out
}
