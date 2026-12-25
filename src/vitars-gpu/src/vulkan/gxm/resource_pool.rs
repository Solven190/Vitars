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
    /// The colour image was created mutable-format, so
    /// a GPU seed may write an sRGB attachment through
    /// its UNORM view. Only a seeded sRGB scene needs
    /// it; every other sRGB scene keeps the plain
    /// image, and a mutable set may serve it where one
    /// already stands.
    pub(super) colour_mutable: bool,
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
    /// The framebuffer carries the depth view alone and
    /// the set holds no colour image at all.
    pub(super) depth_only: bool,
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
        // Exact shape, save mutable format: a mutable
        // colour image serves a scene that needs no
        // second view, never the other way round.
        (self.shape == needs.shape
            || (self.shape.colour_mutable
                && !needs.shape.colour_mutable
                && SceneShape {
                    colour_mutable: false,
                    ..self.shape
                } == needs.shape))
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

/// Texel bytes one pooled set pins, by shape: buffers whole,
/// and each image `create_scene_resources` made for the
/// shape at its format's texel size - colour single-sample,
/// the multisampled and destination images and depth at the
/// sample count, the seed image only where the shape carries
/// one. Priced at a flat estimate instead, the measured
/// eight-pass float chain's sets each counted near three
/// times their real bytes and most were destroyed at recycle
/// and created again next chain.
fn pinned_bytes(meta: ScenePoolMeta) -> u64 {
    let shape = meta.shape;
    let texels = u64::from(shape.width) * u64::from(shape.height);
    let samples = u64::from(shape.samples.max(1));
    let colour_bpt = match shape.colour_format {
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::R32G32_UINT => 8,
        _ => 4,
    };
    let depth_bpt = match shape.depth_format {
        vk::Format::D32_SFLOAT_S8_UINT => 8,
        vk::Format::D16_UNORM => 2,
        _ => 4,
    };
    let mut bytes = meta.buffers.iter().sum::<u64>();
    if !shape.depth_only {
        bytes += texels * colour_bpt;
    }
    if samples > 1 {
        bytes += texels * samples * colour_bpt;
    }
    bytes += texels * samples * depth_bpt;
    if shape.seed {
        bytes += u64::from(shape.seed_width) * u64::from(shape.seed_height) * colour_bpt;
    }
    if shape.dest {
        bytes += texels * samples * colour_bpt;
    }
    bytes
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
    // A scaled pass stages its CPU seed upscaled whole
    // (see `upscale_nearest_2x`), so the staging buffer
    // holds scale-squared seed bytes: sizing it for the
    // guest surface alone would let the submit's unchecked
    // copy into the mapping run past the buffer.
    let seed_bytes = match &planned.start {
        ColourStart::LoadCpu(pixels) => {
            (pixels.len() as u64).saturating_mul(u64::from(planned.scale).pow(2))
        }
        ColourStart::Clear(_) | ColourStart::LoadGpu(_) | ColourStart::LoadSeed(_) => 0,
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
    // Plane patches dispatch one set a group, binding
    // the scratch and entries as storage and the plane
    // aspects they load as sampled images.
    let patch_groups: Vec<&PlannedPlanePatch> = planned
        .textures
        .iter()
        .filter_map(|texture| match &texture.colour_sample {
            Some(ColourSamplePlan::Byte { patch, .. }) => Some(patch.iter()),
            _ => None,
        })
        .flatten()
        .collect();
    let patch_sets = patch_groups.len() as u32;
    let patch_storage = patch_sets * 2;
    // Guest decodes bind the scratch as one storage
    // buffer a set, beside the patches' sets.
    let decode_sets = planned
        .textures
        .iter()
        .filter(|texture| {
            matches!(
                &texture.colour_sample,
                Some(ColourSamplePlan::Byte {
                    decode: Some(_),
                    ..
                })
            )
        })
        .count() as u32;
    let patch_images: u32 = patch_groups
        .iter()
        .map(|patch| {
            let spec = patch.group.spec();
            spec.needs_depth() as u32 + spec.needs_stencil() as u32
        })
        .sum();
    // Guest encodes dispatch one set a part, binding
    // the scratch as storage and the writer as a
    // sampled image: a byte conversion's parts and a
    // GPU seed decode's alike.
    let encode_sets = planned
        .textures
        .iter()
        .filter_map(|texture| match &texture.colour_sample {
            Some(ColourSamplePlan::Byte { encodes, .. }) => {
                Some(encodes.iter().filter(|encode| encode.is_some()).count() as u32)
            }
            _ => None,
        })
        .sum::<u32>()
        + match &planned.start {
            ColourStart::LoadSeed(SeedPlan::Decode { copies, .. }) => {
                copies.iter().filter(|copy| copy.encode.is_some()).count() as u32
            }
            _ => 0,
        };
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
        .unwrap_or(0)
        // A GPU seed's decode stages through the same
        // scratch, in sequence with the conversions.
        .max(match &planned.start {
            ColourStart::LoadSeed(plan) => {
                plan.scratch_bytes(planned.stored_width, planned.stored_height)
            }
            _ => 0,
        });
    // The seed descriptor set exists even where the
    // retained image binds directly and no seed image is
    // created for it. A GPU seed binds one set of its
    // own: the scratch as storage for its decode, or
    // the converted surface as a sampled image.
    let seed_sets = (planned.samples > 1 && planned.start.loads()) as u32;
    let (gpu_seed_storage, gpu_seed_images) = match &planned.start {
        ColourStart::LoadSeed(SeedPlan::Decode { .. }) => (1, 0),
        ColourStart::LoadSeed(SeedPlan::Convert { .. }) => (0, 1),
        _ => (0, 0),
    };
    SceneNeeds {
        shape: SceneShape {
            width: planned.width,
            height: planned.height,
            colour_format: planned.colour.format(),
            // Mutable format only where a GPU seed
            // writes the attachment through a
            // reinterpretation view - the sRGB
            // attachment through its UNORM view, a
            // NaN-capable float attachment through its
            // integer view; the seed judgement never
            // reads the pool, so eligibility cannot run
            // backwards from what a pooled set holds.
            colour_mutable: matches!(planned.start, ColourStart::LoadSeed(_))
                && (planned.colour == ColourKind::Srgb8
                    || matches!(
                        &planned.start,
                        ColourStart::LoadSeed(SeedPlan::Decode { spec, .. })
                            if spec.raw_texels
                    )),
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
            depth_only: planned.depth_only,
            render_pass,
        },
        buffers: [
            bucket_buffer(planned.arena.len() as u64 + set_plan.arena_pad),
            bucket_buffer(planned.staging_len as u64 + seed_bytes),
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
            descriptors[1] += patch_storage + decode_sets + gpu_seed_storage + encode_sets;
            descriptors[2] += convert_images + seed_sets + patch_images + gpu_seed_images + encode_sets;
            descriptors
        },
        sets: (set_plan.sets
            + convert_count
            + seed_sets
            + patch_sets
            + decode_sets
            + encode_sets
            + gpu_seed_storage
            + gpu_seed_images)
            .max(1),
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
    if !planned.depth_only {
        // An attachment a GPU seed writes through a
        // reinterpretation view - sRGB through its
        // UNORM view, so its bytes land raw as the CPU
        // seed's upload spelled them, a NaN-capable
        // float through its integer view, so a NaN
        // half's bits land whole: mutable format at
        // creation, as a retained image already spells
        // it. The shape names it, so a plain scene
        // creates the plain image.
        (res.colour_image, res.colour_memory, res.colour_view) =
            if needs.shape.colour_mutable {
                create_image_mutable(
                    device,
                    planned.width,
                    planned.height,
                    planned.colour.format(),
                    needs.shape.colour_usage,
                    vk::ImageAspectFlags::COLOR,
                )?
            } else {
                create_image(
                    device,
                    planned.width,
                    planned.height,
                    planned.colour.format(),
                    needs.shape.colour_usage,
                    vk::ImageAspectFlags::COLOR,
                )?
            };
    }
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
    let views: Vec<vk::ImageView> = if planned.depth_only {
        vec![res.depth_view]
    } else if planned.depth_unused && planned.samples > 1 {
        vec![res.msaa_view, res.colour_view]
    } else if planned.depth_unused {
        vec![res.colour_view]
    } else if planned.samples > 1 {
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
            | vk::BufferUsageFlags::STORAGE_BUFFER
            // Transfer-destination unconditionally: a GPU
            // window fill copies an earlier surface into
            // the packed window block, and a pooled
            // shape's eligibility never rests on which
            // buffers the pool happened to hold.
            | vk::BufferUsageFlags::TRANSFER_DST,
    )?;
    (res.staging_buffer, res.staging_memory) =
        host_buffer(device, needs.buffers[1], vk::BufferUsageFlags::TRANSFER_SRC)?;
    (res.readback_buffer, res.readback_memory) = host_buffer(
        device,
        needs.buffers[2],
        // Storage as well as transfer: a mixed patch
        // dispatch writes its guest bytes into the byte
        // view's scratch in place.
        vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::STORAGE_BUFFER,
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
/// return to their pool by shape, its command pool and
/// fence reset for the next scene of its shape. Its
/// descriptor pool is not reset: the sets it holds stay
/// allocated for a later scene spelling their layouts,
/// and a different spelling resets the pool at its own
/// allocation. A set past the cap, or one a reset refuses,
/// drops whole instead; the converted images are already
/// pooled by then, fence waited either way.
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
        // The direct depth view is the retained depth
        // image's own; it stages on with that image.
        res.direct_depth_view = vk::ImageView::null();
        res.command = vk::CommandBuffer::null();
        for framebuffer in res.convert_framebuffers.drain(..) {
            device.destroy_framebuffer(framebuffer, None);
        }
        for view in res.convert_views.drain(..) {
            device.destroy_image_view(view, None);
        }
        for (texture, cached) in
            res.textures.drain(..).zip(res.cached_textures.drain(..))
        {
            if cached {
                continue;
            }
            device.destroy_image_view(texture.view, None);
            device.destroy_image(texture.image, None);
            device.free_memory(texture.memory, None);
        }
        // The incoming set counts against the caps too. A
        // set that fits neither cap alone drops whole; one
        // that fits evicts the oldest pooled sets until it
        // does, so a shape the title stopped drawing cannot
        // pin the pool against the shape it draws now - the
        // clear-variant sets of a chain's first frame held
        // the pool whole while every later load-variant set
        // was destroyed at recycle and created again.
        // Resets first: a set a reset refuses drops whole
        // without evicting pooled sets for it.
        if device
                .reset_command_pool(res.command_pool, vk::CommandPoolResetFlags::empty())
                .is_err()
            || device.reset_fences(&[res.fence]).is_err()
        {
            return;
        }
        let incoming = res.meta.map(pinned_bytes).unwrap_or(0);
        if incoming > SCENE_POOL_BYTE_CAP {
            return;
        }
        let mut pooled_bytes: u64 = pooled
            .iter()
            .filter_map(|held| held.meta)
            .map(pinned_bytes)
            .sum();
        while pooled.len() >= SCENE_POOL_CAP
            || pooled_bytes + incoming > SCENE_POOL_BYTE_CAP
        {
            let oldest = pooled.remove(0);
            pooled_bytes -= oldest.meta.map(pinned_bytes).unwrap_or(0);
            drop(oldest);
        }
    }
    pooled.push(res);
}
