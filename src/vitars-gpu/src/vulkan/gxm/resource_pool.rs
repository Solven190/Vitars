//! Fixed scene resources kept across scenes for reuse.
//!
//! A scene used to create and destroy its attachments,
//! framebuffer, arena, staging and readback buffers,
//! descriptor pool, command pool and fence on every pass, so
//! a frame paid five memory allocations and a dozen object
//! creations and destructions a pass, however steady the
//! passes were. A set that drew whole now returns here,
//! fence waited and pools reset, and a later scene of the
//! exact same shape takes it again. Every attachment use
//! begins from an undefined layout - a clear, or a seeding
//! copy that transitions from undefined - so a reused image
//! needs no layout repair, and buffers and the descriptor
//! pool are grow-only capacities a scene binds inside.

use super::*;

/// The fixed shape one pooled set was created for: attachment
/// extent, formats and usage, the optional seed and
/// destination images, and the framebuffer's pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct SceneShape {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) colour_format: vk::Format,
    pub(super) depth_format: vk::Format,
    pub(super) samples: u32,
    pub(super) colour_usage: vk::ImageUsageFlags,
    pub(super) depth_usage: vk::ImageUsageFlags,
    /// The multisampled attachment's usage: sampled
    /// where a raw pass expands it per sample.
    pub(super) msaa_usage: vk::ImageUsageFlags,
    pub(super) seed: bool,
    /// The seed image's extent: the stored grid for a
    /// raw load, the raster extent otherwise.
    pub(super) seed_width: u32,
    pub(super) seed_height: u32,
    pub(super) dest: bool,
    pub(super) render_pass: vk::RenderPass,
}

/// What one scene execution needs from its fixed resources:
/// the shape, arena/staging/readback buffer bytes, descriptor
/// counts by pool slot (see `SceneSetPlan`) and sets.
#[derive(Clone, Copy)]
pub(super) struct SceneNeeds {
    pub(super) shape: SceneShape,
    pub(super) buffers: [u64; 3],
    pub(super) descriptors: [u32; 7],
    pub(super) sets: u32,
}

/// What a pooled set holds, in [`SceneNeeds`] terms.
#[derive(Clone, Copy)]
pub(super) struct ScenePoolMeta {
    pub(super) shape: SceneShape,
    pub(super) buffers: [u64; 3],
    pub(super) descriptors: [u32; 7],
    pub(super) sets: u32,
}

impl ScenePoolMeta {
    pub(super) fn fits(&self, needs: &SceneNeeds) -> bool {
        self.shape == needs.shape
            && self
                .buffers
                .iter()
                .zip(&needs.buffers)
                .all(|(held, wanted)| held >= wanted)
            && self
                .descriptors
                .iter()
                .zip(&needs.descriptors)
                .all(|(held, wanted)| held >= wanted)
            && self.sets >= needs.sets
    }
}

/// Pooled sets kept: two chains' distinct pass shapes, the
/// held chain recording beside the one in flight, bounded
/// by pinned bytes as well as count.
const SCENE_POOL_CAP: usize = 24;
const SCENE_POOL_BYTE_CAP: u64 = 96 * 1024 * 1024;

/// Buffer needs bucketed to a power of two, so per-frame
/// jitter in arena and staging sizes still fits a pooled
/// set instead of creating one beside it.
fn bucket_buffer(bytes: u64) -> u64 {
    let bytes = bytes.max(16 * 1024);
    bytes.checked_next_power_of_two().unwrap_or(bytes)
}

/// Descriptor and set counts bucketed like buffers, so
/// draw-count jitter still fits a pooled set.
fn bucket_count(count: u32) -> u32 {
    count.max(1).checked_next_power_of_two().unwrap_or(count)
}

/// Pinned bytes at real attachment sizes, derived from
/// the shape's own formats: colour, multisampled colour,
/// depth at its sample count, destination, seed, buffers.
fn pinned_bytes(meta: ScenePoolMeta) -> u64 {
    let texels = u64::from(meta.shape.width) * u64::from(meta.shape.height);
    let samples = u64::from(meta.shape.samples.max(1));
    let colour = match meta.shape.colour_format {
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_UINT => 8,
        _ => 4,
    };
    let depth = match meta.shape.depth_format {
        vk::Format::D32_SFLOAT_S8_UINT => 8,
        _ => 4,
    };
    let msaa = if meta.shape.samples > 1 {
        texels * samples * colour
    } else {
        0
    };
    let dest = if meta.shape.dest {
        texels * samples * colour
    } else {
        0
    };
    let seed = if meta.shape.seed && meta.shape.samples > 1 {
        u64::from(meta.shape.seed_width) * u64::from(meta.shape.seed_height) * colour
    } else {
        0
    };
    meta.buffers.iter().sum::<u64>()
        + texels * colour
        + msaa
        + texels * samples * depth
        + dest
        + seed
}

/// The shape one converted image was created for, whole:
/// extent and layering, image format and usage, which views
/// it carries, and the conversion pass its framebuffer was
/// created against. `view_kind` spells the views: 0 plain,
/// 1 a gamma pair (sRGB sample view over a UNORM attachment
/// view), 2 plain over a mutable-format image, 3 plus the
/// selector a byte view's lane permutation (swizzled sample
/// view, identity view beside it). A pooled
/// image is reused only for its exact shape, so its views
/// and framebuffer are the ones the scene would have made.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ConvertedShape {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) levels: u32,
    pub(super) layers: u32,
    pub(super) cube: bool,
    pub(super) format: vk::Format,
    pub(super) usage: vk::ImageUsageFlags,
    pub(super) view_kind: u32,
    pub(super) render_pass: vk::RenderPass,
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
pub(super) struct ConvertedImage {
    pub(super) shape: ConvertedShape,
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) sample_view: vk::ImageView,
    /// The second view the shape carries - a gamma
    /// conversion's UNORM attachment view, a byte view's
    /// identity view - or null where the sample view is
    /// the only one.
    pub(super) extra_view: vk::ImageView,
    /// The framebuffer a shader or depth conversion draws
    /// through, created on first use against the shape's
    /// pass; null for a byte view, which copies instead.
    pub(super) framebuffer: vk::Framebuffer,
}

impl ConvertedImage {
    pub(super) fn destroy(&self, device: &ash::Device) {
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

    /// Texel bytes held, for the pool's byte cap.
    fn bytes(&self) -> u64 {
        let texel = match self.shape.format {
            vk::Format::R32G32B32A32_SFLOAT => 16,
            vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_SFLOAT => 8,
            _ => 4,
        };
        u64::from(self.shape.width)
            * u64::from(self.shape.height)
            * u64::from(self.shape.layers.max(1))
            * texel
    }
}

/// Converted images kept, by count and by bytes: a chain's
/// conversions across its passes, since none returns until
/// the chain drains, with a cap so a title converting
/// ever-new large shapes does not pin the pool's history.
const CONVERT_POOL_CAP: usize = 32;
const CONVERT_POOL_BYTES: u64 = 48 << 20;

/// Take a pooled converted image of exactly this shape,
/// when one is held.
pub(super) fn take_pooled_converted(
    pool: &mut Vec<ConvertedImage>,
    shape: ConvertedShape,
) -> Option<ConvertedImage> {
    let index = pool.iter().position(|held| held.shape == shape)?;
    Some(pool.swap_remove(index))
}

/// Return a converted image to the pool, or destroy it
/// past the caps. The caller proved nothing submitted
/// still names it.
pub(super) fn recycle_converted(
    pool: &mut Vec<ConvertedImage>,
    device: &ash::Device,
    image: ConvertedImage,
) {
    let held: u64 = pool.iter().map(ConvertedImage::bytes).sum();
    if pool.len() >= CONVERT_POOL_CAP || held + image.bytes() > CONVERT_POOL_BYTES {
        image.destroy(device);
    } else {
        pool.push(image);
    }
}

/// Create one converted image whole for `shape`, freeing
/// whatever was made if a second view fails. The creation
/// spells exactly what the scene made before pooling: a
/// shader conversion's mutable-format UNORM image, sampled
/// through the gamma view where the binding declares one; a
/// byte view's layered image under its selector's lane
/// permutation; a depth conversion's layered image.
pub(super) fn create_converted_image(
    device: &Device,
    shape: ConvertedShape,
) -> Result<ConvertedImage, VulkanError> {
    let d = device.handle();
    let (image, memory, view) = if shape.view_kind == 1 || shape.view_kind == 2 {
        create_image_mutable(
            device,
            shape.width,
            shape.height,
            shape.format,
            shape.usage,
            vk::ImageAspectFlags::COLOR,
        )?
    } else {
        create_image_layers(
            device,
            shape.width,
            shape.height,
            shape.levels,
            shape.layers,
            shape.cube,
            shape.format,
            shape.usage,
            vk::ImageAspectFlags::COLOR,
        )?
    };
    let (sample_view, extra_view) = match shape.view_kind {
        1 => {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_SRGB)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: info names the bound image just
            // created mutable-format.
            match unsafe { d.create_image_view(&info, None) } {
                Ok(sample_view) => (sample_view, view),
                Err(error) => {
                    // SAFETY: nothing submitted names the
                    // image yet.
                    unsafe {
                        d.destroy_image_view(view, None);
                        d.destroy_image(image, None);
                        d.free_memory(memory, None);
                    }
                    return Err(error.into());
                }
            }
        }
        kind if kind >= 3 => {
            // A byte view under a SWIZZLE4 selector samples
            // through the lane permutation the descriptor
            // declares; the copies land the guest bytes
            // whole and the view routes them, as the CPU
            // decode permuted them.
            let components = match kind - 3 {
                1 => vk::ComponentMapping {
                    r: vk::ComponentSwizzle::B,
                    g: vk::ComponentSwizzle::G,
                    b: vk::ComponentSwizzle::R,
                    a: vk::ComponentSwizzle::A,
                },
                2 => vk::ComponentMapping {
                    r: vk::ComponentSwizzle::A,
                    g: vk::ComponentSwizzle::B,
                    b: vk::ComponentSwizzle::G,
                    a: vk::ComponentSwizzle::R,
                },
                _ => vk::ComponentMapping {
                    r: vk::ComponentSwizzle::G,
                    g: vk::ComponentSwizzle::B,
                    b: vk::ComponentSwizzle::A,
                    a: vk::ComponentSwizzle::R,
                },
            };
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(shape.format)
                .components(components)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: info names the bound image just created.
            match unsafe { d.create_image_view(&info, None) } {
                Ok(sample_view) => (sample_view, view),
                Err(error) => {
                    // SAFETY: nothing submitted names the
                    // image yet.
                    unsafe {
                        d.destroy_image_view(view, None);
                        d.destroy_image(image, None);
                        d.free_memory(memory, None);
                    }
                    return Err(error.into());
                }
            }
        }
        _ => (view, vk::ImageView::null()),
    };
    Ok(ConvertedImage {
        shape,
        image,
        memory,
        sample_view,
        extra_view,
        framebuffer: vk::Framebuffer::null(),
    })
}

/// The framebuffer a conversion draws through: the pooled
/// image's own where it already carries one - its shape
/// names the pass it was created against, so a pooled
/// framebuffer is only ever reused with that pass - or
/// created whole against `render_pass` and kept with the
/// image for its next scene.
pub(super) fn converted_framebuffer(
    device: &ash::Device,
    image: &mut ConvertedImage,
    render_pass: vk::RenderPass,
    attach_view: vk::ImageView,
) -> Result<vk::Framebuffer, VulkanError> {
    debug_assert_eq!(image.shape.render_pass, render_pass);
    if image.framebuffer == vk::Framebuffer::null() {
        let attachments = [attach_view];
        let framebuffer_info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(image.shape.width)
            .height(image.shape.height)
            .layers(1);
        // SAFETY: framebuffer_info outlives the call and
        // names the converted image's live attachment view.
        image.framebuffer = unsafe { device.create_framebuffer(&framebuffer_info, None) }?;
    }
    Ok(image.framebuffer)
}

/// The fixed resources `planned` needs, judged from the plan
/// alone before anything is created or reused.
pub(super) fn scene_needs(
    planned: &PlannedScene,
    render_pass: vk::RenderPass,
    needs_dest: bool,
    set_plan: &SceneSetPlan,
) -> SceneNeeds {
    let colour_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::SAMPLED
        | if planned.dest_input {
            // A destination-reading scene may name this
            // image as its own input attachment.
            vk::ImageUsageFlags::INPUT_ATTACHMENT
        } else {
            vk::ImageUsageFlags::empty()
        }
        | if planned.samples == 1
            && (planned.start.loads() || !planned.self_start.is_empty())
        {
            // A load copies in; a self window over a clear
            // materialises the clear before converting it.
            vk::ImageUsageFlags::TRANSFER_DST
        } else {
            vk::ImageUsageFlags::empty()
        };
    let depth_usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        | if planned.depth_load.is_some() {
            vk::ImageUsageFlags::TRANSFER_DST
        } else {
            vk::ImageUsageFlags::empty()
        }
        | if planned.depth_store.is_some() || planned.depth_sample_store.is_some() {
            vk::ImageUsageFlags::TRANSFER_SRC
        } else {
            vk::ImageUsageFlags::empty()
        };
    let seed = planned.samples > 1
        && planned.start.loads()
        && !planned.start.seed_direct(planned.samples);
    let seed_bytes = match &planned.start {
        ColourStart::LoadCpu(pixels) => pixels.len() as u64,
        ColourStart::Clear(_) | ColourStart::LoadGpu(_) => 0,
    };
    let convert_count = planned
        .textures
        .iter()
        .filter(|texture| {
            texture.depth_sample.is_some()
                || matches!(
                    texture.colour_sample,
                    Some(ColourSamplePlan::Shader { .. } | ColourSamplePlan::SelfWindow { .. })
                )
        })
        .count() as u32
        + planned.expand.is_some() as u32;
    let convert_images: u32 = planned
        .textures
        .iter()
        .filter_map(|texture| texture.depth_sample.as_ref())
        .map(|sample| sample.spec.needs_depth() as u32 + sample.spec.needs_stencil() as u32)
        .sum::<u32>()
        + planned
            .textures
            .iter()
            .filter(|texture| {
                matches!(
                    texture.colour_sample,
                    Some(ColourSamplePlan::Shader { .. } | ColourSamplePlan::SelfWindow { .. })
                )
            })
            .count() as u32
        + planned.expand.is_some() as u32;
    // Byte-view conversions stage through the readback
    // buffer before the pass; a readback copy recorded
    // after it overwrites the scratch whole, so one buffer
    // serves both in sequence.
    let scratch_bytes = planned
        .textures
        .iter()
        .filter_map(|texture| {
            texture
                .colour_sample
                .as_ref()
                .map(|sample| sample.scratch_bytes(texture.width, texture.height))
        })
        .max()
        .unwrap_or(0);
    // The seed descriptor set exists even where the
    // retained image binds directly and no seed image is
    // created for it.
    let seed_sets = (planned.samples > 1 && planned.start.loads()) as u32;
    SceneNeeds {
        shape: SceneShape {
            width: planned.width,
            height: planned.height,
            colour_format: planned.colour.format(),
            depth_format: planned.depth_format,
            samples: planned.samples,
            colour_usage,
            depth_usage,
            msaa_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | if planned.expand.is_some() {
                    vk::ImageUsageFlags::SAMPLED
                } else {
                    vk::ImageUsageFlags::empty()
                },
            seed,
            seed_width: planned.stored_width,
            seed_height: planned.stored_height,
            dest: needs_dest,
            render_pass,
        },
        buffers: [
            bucket_buffer(planned.arena.len() as u64 + set_plan.arena_pad),
            bucket_buffer(planned.staging.len() as u64 + seed_bytes),
            bucket_buffer(
                (if planned.readback {
                    planned.colour.readback_size(planned.width, planned.height)
                } else {
                    16
                })
                .max(scratch_bytes),
            ),
        ],
        descriptors: {
            // The set plan counts the draws exact, shared
            // and deduplicated; conversions and the seed
            // add their sampled images here.
            let mut descriptors = set_plan.descriptors;
            descriptors[2] += convert_images + seed_sets;
            descriptors.map(bucket_count)
        },
        sets: bucket_count(set_plan.sets + convert_count + seed_sets),
    }
}

/// Create one scene's fixed resources whole. On failure the
/// partial set drops and destroys what was made.
pub(super) fn create_scene_resources(
    device: &Device,
    planned: &PlannedScene,
    needs: &SceneNeeds,
) -> Result<SceneResources, VulkanError> {
    let d = device.handle().clone();
    let mut res = SceneResources::new(&d);
    res.meta = Some(ScenePoolMeta {
        shape: needs.shape,
        buffers: needs.buffers,
        descriptors: needs.descriptors,
        sets: needs.sets,
    });
    (res.colour_image, res.colour_memory, res.colour_view) = create_image(
        device,
        planned.width,
        planned.height,
        planned.colour.format(),
        needs.shape.colour_usage,
        vk::ImageAspectFlags::COLOR,
    )?;
    if planned.samples > 1 {
        (res.msaa_image, res.msaa_memory, res.msaa_view) = create_image_samples(
            device,
            planned.width,
            planned.height,
            planned.colour.format(),
            needs.shape.msaa_usage,
            vk::ImageAspectFlags::COLOR,
            sample_flags(planned.samples),
        )?;
        if needs.shape.seed {
            (res.seed_image, res.seed_memory, res.seed_view) = create_image(
                device,
                needs.shape.seed_width,
                needs.shape.seed_height,
                planned.colour.format(),
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
        }
    }
    (res.depth_image, res.depth_memory, res.depth_view) = create_image_samples(
        device,
        planned.width,
        planned.height,
        planned.depth_format,
        needs.shape.depth_usage,
        depth_aspect(planned.depth_format),
        sample_flags(planned.samples),
    )?;
    if needs.shape.dest {
        (res.dest_image, res.dest_memory, res.dest_view) = create_image_samples(
            device,
            planned.width,
            planned.height,
            planned.colour.format(),
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageAspectFlags::COLOR,
            sample_flags(planned.samples),
        )?;
    }
    let views: Vec<vk::ImageView> = if planned.samples > 1 {
        vec![res.msaa_view, res.depth_view, res.colour_view]
    } else {
        vec![res.colour_view, res.depth_view]
    };
    let framebuffer_info = vk::FramebufferCreateInfo::default()
        .render_pass(needs.shape.render_pass)
        .attachments(&views)
        .width(planned.width)
        .height(planned.height)
        .layers(1);
    // SAFETY: framebuffer_info outlives the call and names live views.
    res.framebuffer = unsafe { d.create_framebuffer(&framebuffer_info, None) }?;
    (res.arena_buffer, res.arena_memory) = host_buffer(
        device,
        needs.buffers[0],
        vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    (res.staging_buffer, res.staging_memory) =
        host_buffer(device, needs.buffers[1], vk::BufferUsageFlags::TRANSFER_SRC)?;
    (res.readback_buffer, res.readback_memory) = host_buffer(
        device,
        needs.buffers[2],
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    // Map the three host buffers once for the set's life: a
    // pooled set then writes and reads them with no map or
    // unmap call a pass. On failure the partial set drops and
    // unmaps whatever mapped before it.
    for (slot, memory, size) in [
        (0, res.arena_memory, needs.buffers[0]),
        (1, res.staging_memory, needs.buffers[1]),
        (2, res.readback_memory, needs.buffers[2]),
    ] {
        // SAFETY: the memory is host-visible and coherent,
        // sized `size`, and nothing else maps it.
        let mapped = unsafe { d.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) }?;
        res.mapped[slot] = mapped as usize;
    }
    let pool_sizes: Vec<vk::DescriptorPoolSize> = [
        (vk::DescriptorType::UNIFORM_BUFFER, needs.descriptors[0]),
        (vk::DescriptorType::STORAGE_BUFFER, needs.descriptors[1]),
        (vk::DescriptorType::SAMPLED_IMAGE, needs.descriptors[2]),
        (vk::DescriptorType::SAMPLER, needs.descriptors[3]),
        (vk::DescriptorType::INPUT_ATTACHMENT, needs.descriptors[4]),
        (vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, needs.descriptors[5]),
        (vk::DescriptorType::STORAGE_BUFFER_DYNAMIC, needs.descriptors[6]),
    ]
    .into_iter()
    .filter(|(_, count)| *count > 0)
    .map(|(ty, count)| {
        vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(count)
    })
    .collect();
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(&pool_sizes)
        .max_sets(needs.sets);
    // SAFETY: pool_info and its sizes outlive the call.
    res.descriptor_pool = unsafe { d.create_descriptor_pool(&pool_info, None) }?;
    let family = device
        .candidate()
        .graphics_family
        .expect("selection only picks a graphics family");
    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    // SAFETY: pool_info outlives the call.
    res.command_pool = unsafe { d.create_command_pool(&pool_info, None) }?;
    let fence_info = vk::FenceCreateInfo::default();
    // SAFETY: fence_info outlives the call.
    res.fence = unsafe { d.create_fence(&fence_info, None) }?;
    Ok(res)
}

/// Return a set that drew whole to the pool: its per-scene
/// texture objects are destroyed, its converted images
/// return to their pool by shape, its pools and fence reset
/// for the next scene of its shape. A set past the cap, or
/// one a reset refuses, drops whole instead; the converted
/// images are already pooled by then, fence waited either
/// way.
pub(super) fn recycle_scene_resources(
    device: &ash::Device,
    pooled: &mut Vec<SceneResources>,
    convert_pool: &mut Vec<ConvertedImage>,
    mut res: SceneResources,
) {
    for image in res.converted.drain(..) {
        recycle_converted(convert_pool, device, image);
    }
    res.converted_at.clear();
    // SAFETY: the scene's fence was waited before this call, so
    // nothing submitted still names these objects or pools.
    unsafe {
        if res.direct_framebuffer != vk::Framebuffer::null() {
            device.destroy_framebuffer(res.direct_framebuffer, None);
            res.direct_framebuffer = vk::Framebuffer::null();
        }
        if res.direct_depth_view != vk::ImageView::null() {
            device.destroy_image_view(res.direct_depth_view, None);
            res.direct_depth_view = vk::ImageView::null();
        }
        res.command = vk::CommandBuffer::null();
        for framebuffer in res.convert_framebuffers.drain(..) {
            device.destroy_framebuffer(framebuffer, None);
        }
        for view in res.convert_views.drain(..) {
            device.destroy_image_view(view, None);
        }
        for ((image, memory, view), cached) in
            res.textures.drain(..).zip(res.cached_textures.drain(..))
        {
            if cached {
                continue;
            }
            device.destroy_image_view(view, None);
            device.destroy_image(image, None);
            device.free_memory(memory, None);
        }
        // Pinned bytes, estimated whole: buffers, colour
        // and depth attachments, the multisampled image at
        // its sample count, seed and destination images.
        // The incoming set counts against the cap too.
        let pinned = pinned_bytes;
        let pooled_bytes: u64 = pooled
            .iter()
            .filter_map(|held| held.meta)
            .map(pinned)
            .sum::<u64>()
            + res.meta.map(pinned).unwrap_or(0);
        if pooled.len() >= SCENE_POOL_CAP
            || pooled_bytes > SCENE_POOL_BYTE_CAP
            || device
                .reset_descriptor_pool(res.descriptor_pool, vk::DescriptorPoolResetFlags::empty())
                .is_err()
            || device
                .reset_command_pool(res.command_pool, vk::CommandPoolResetFlags::empty())
                .is_err()
            || device.reset_fences(&[res.fence]).is_err()
        {
            return;
        }
    }
    pooled.push(res);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_bucket_and_pinned_is_real() {
        assert_eq!(bucket_count(0), 1);
        assert_eq!(bucket_count(328), 512);
        assert_eq!(bucket_count(512), 512);
        let meta = ScenePoolMeta {
            shape: SceneShape {
                width: 960,
                height: 544,
                colour_format: vk::Format::R8G8B8A8_UNORM,
                depth_format: vk::Format::D32_SFLOAT,
                samples: 1,
                colour_usage: vk::ImageUsageFlags::empty(),
                depth_usage: vk::ImageUsageFlags::empty(),
                msaa_usage: vk::ImageUsageFlags::empty(),
                seed: false,
                seed_width: 0,
                seed_height: 0,
                dest: false,
                render_pass: vk::RenderPass::null(),
            },
            buffers: [1024, 2048, 4096],
            descriptors: [0; 7],
            sets: 1,
        };
        // Buffers plus 12 bytes a texel, no phantom MSAA.
        assert_eq!(pinned_bytes(meta), 7168 + 960 * 544 * 8);
    }
}
