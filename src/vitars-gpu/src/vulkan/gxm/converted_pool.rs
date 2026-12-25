//! Converted images kept across scenes for reuse: the
//! shape one was created for, its pool by count and
//! bytes, and creating, framing and finishing one whole.

use super::*;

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
    /// The second view the shape carries - a gamma or
    /// cube conversion's layer-0 attachment view, a byte
    /// view's identity view - or null where the sample
    /// view is the only one.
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

    /// Texel bytes held, for the pool's byte cap: every
    /// level of every layer at its own extent.
    fn bytes(&self) -> u64 {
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
/// byte view's layered image under its routing's lane
/// permutation; a depth conversion's layered image. A
/// cube shape samples through a cube view and, where a
/// shader conversion writes it, carries the layer-0
/// attachment view beside it.
pub(super) fn create_converted_image(
    device: &Device,
    shape: ConvertedShape,
) -> Result<ConvertedImage, VulkanError> {
    let d = device.handle();
    let (image, memory, view) = if shape.view_kind == 1 || shape.view_kind == 2 {
        create_image_layers_mutable(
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
    // One more view of the image just made, freeing the
    // whole creation where it fails. A sample view
    // covers the whole chain; an attachment view the
    // one level and layer its framebuffer draws.
    let make_view = |format: vk::Format,
                     cube: bool,
                     layers: u32,
                     levels: u32,
                     components: vk::ComponentMapping,
                     held: &[vk::ImageView]|
     -> Result<vk::ImageView, VulkanError> {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(if cube {
                vk::ImageViewType::CUBE
            } else {
                vk::ImageViewType::TYPE_2D
            })
            .format(format)
            .components(components)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: levels,
                base_array_layer: 0,
                layer_count: layers,
            });
        // SAFETY: info names the bound image just created.
        match unsafe { d.create_image_view(&info, None) } {
            Ok(made) => Ok(made),
            Err(error) => {
                // SAFETY: nothing submitted names the
                // image or its views yet.
                unsafe {
                    for held in held {
                        d.destroy_image_view(*held, None);
                    }
                    d.destroy_image(image, None);
                    d.free_memory(memory, None);
                }
                Err(error.into())
            }
        }
    };
    let identity = vk::ComponentMapping::default();
    // The level-0, layer-0 attachment view a conversion
    // draws through, beside its sample view over the
    // whole chain; a byte view copies and needs none.
    let attach_view = |held: &[vk::ImageView]| {
        make_view(shape.format, false, 1, 1, identity, held)
    };
    let (sample_view, extra_view) = match shape.view_kind {
        1 => {
            let sample_view = make_view(
                vk::Format::R8G8B8A8_SRGB,
                shape.cube,
                shape.layers,
                shape.levels,
                identity,
                &[view],
            )?;
            if shape.cube || shape.levels > 1 {
                let extra_view = attach_view(&[view, sample_view])?;
                // SAFETY: the UNORM view over the whole
                // chain is named by nothing; the
                // attachment view replaces it.
                unsafe { d.destroy_image_view(view, None) };
                (sample_view, extra_view)
            } else {
                (sample_view, view)
            }
        }
        kind if kind >= 3 => {
            // A byte view samples through the lane
            // routing the descriptor declares; the copies
            // land the guest bytes whole and the view
            // routes them, as the CPU decode routed them.
            // The packed routing rides three bits a
            // channel past the kind's own offset.
            let packed = kind - 3;
            let lane = |shift: u32| match (packed >> shift) & 0x7 {
                1 => vk::ComponentSwizzle::ZERO,
                2 => vk::ComponentSwizzle::ONE,
                3 => vk::ComponentSwizzle::R,
                4 => vk::ComponentSwizzle::G,
                5 => vk::ComponentSwizzle::B,
                6 => vk::ComponentSwizzle::A,
                _ => vk::ComponentSwizzle::IDENTITY,
            };
            let components = vk::ComponentMapping {
                r: lane(0),
                g: lane(3),
                b: lane(6),
                a: lane(9),
            };
            let sample_view = make_view(
                shape.format,
                shape.cube,
                shape.layers,
                shape.levels,
                components,
                &[view],
            )?;
            (sample_view, view)
        }
        _ if (shape.cube || shape.levels > 1)
            && shape
                .usage
                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) =>
        {
            let extra_view = attach_view(&[view])?;
            (view, extra_view)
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

/// Finish a converted image whose level 0 layer 0 the
/// conversion just wrote in `src_layout`: a cube
/// conversion's layer 0 replicated over the other five,
/// as the reconstructed upload staged it, a declared
/// mip chain generated level by level from the one
/// below, as the upload generated it, and every level
/// of every layer made shader-readable for the pass,
/// vertex samplers included.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_converted_image(
    d: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    src_layout: vk::ImageLayout,
) {
    let shader_stage =
        vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER;
    let barrier = |base_level: u32,
                   level_count: u32,
                   base_layer: u32,
                   layer_count: u32,
                   src_stage: vk::PipelineStageFlags,
                   dst_stage: vk::PipelineStageFlags,
                   src_access: vk::AccessFlags,
                   dst_access: vk::AccessFlags,
                   old_layout: vk::ImageLayout,
                   new_layout: vk::ImageLayout| {
        // SAFETY: command is recording on this device and
        // image is the converted image it just wrote.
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
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: base_level,
                        level_count,
                        base_array_layer: base_layer,
                        layer_count,
                    })],
            );
        }
    };
    if cube {
        barrier(
            0,
            1,
            0,
            1,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
            src_access,
            vk::AccessFlags::TRANSFER_READ,
            src_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier(
            0,
            1,
            1,
            5,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // One region a destination layer: a copy's source
        // and destination layer counts match.
        let copies: Vec<vk::ImageCopy> = (1..6)
            .map(|layer| {
                vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: layer,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
            })
            .collect();
        // SAFETY: both layouts were just transitioned.
        unsafe {
            d.cmd_copy_image(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copies,
            );
        }
        if levels <= 1 {
            barrier(
                0,
                1,
                0,
                1,
                vk::PipelineStageFlags::TRANSFER,
                shader_stage,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            barrier(
                0,
                1,
                1,
                5,
                vk::PipelineStageFlags::TRANSFER,
                shader_stage,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            return;
        }
        // Level 0 whole to transfer-source for the first
        // blit: layer 0 rests there from the replication
        // read, the copies' layers move across.
        barrier(
            0,
            1,
            0,
            1,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier(
            0,
            1,
            1,
            5,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    } else if levels <= 1 {
        barrier(
            0,
            1,
            0,
            1,
            src_stage,
            shader_stage,
            src_access,
            vk::AccessFlags::SHADER_READ,
            src_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        return;
    } else {
        barrier(
            0,
            1,
            0,
            layers,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
            src_access,
            vk::AccessFlags::TRANSFER_READ,
            src_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    }
    // Each level blitted down from the one below, in
    // order, each source level handed to the shader once
    // its blit has read it; the last level was only ever
    // a destination.
    for level in 1..levels {
        barrier(
            level,
            1,
            0,
            layers,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let (src_w, src_h) = (
            (width >> (level - 1)).max(1) as i32,
            (height >> (level - 1)).max(1) as i32,
        );
        let (dst_w, dst_h) = (
            (width >> level).max(1) as i32,
            (height >> level).max(1) as i32,
        );
        // SAFETY: the source level rests in
        // transfer-source and the destination in
        // transfer-destination, both just transitioned.
        unsafe {
            d.cmd_blit_image(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageBlit::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level - 1,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .src_offsets([
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: src_w,
                            y: src_h,
                            z: 1,
                        },
                    ])
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level,
                        base_array_layer: 0,
                        layer_count: layers,
                    })
                    .dst_offsets([
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: dst_w,
                            y: dst_h,
                            z: 1,
                        },
                    ])],
                vk::Filter::LINEAR,
            );
        }
        barrier(
            level - 1,
            1,
            0,
            layers,
            vk::PipelineStageFlags::TRANSFER,
            shader_stage,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::SHADER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        if level + 1 < levels {
            barrier(
                level,
                1,
                0,
                layers,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        } else {
            barrier(
                level,
                1,
                0,
                layers,
                vk::PipelineStageFlags::TRANSFER,
                shader_stage,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
    }
}
