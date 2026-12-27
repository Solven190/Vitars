//! Converted images kept across scenes for reuse: the
//! shape one was created for, its pool by count and
//! bytes, and creating, framing and finishing one whole.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::device_resources::create_image_layers;
use super::device_resources::create_image_layers_mutable;
use super::scene_resources::ConvertedImage;
use super::scene_resources::ConvertedShape;
use ash::vk;

/// Converted images kept, by count and by bytes: a chain's
/// conversions across its passes, since none returns until
/// the chain drains, with a cap so a title converting
/// ever-new large shapes does not pin the pool's history.
const CONVERT_POOL_CAP: usize = 32;
const CONVERT_POOL_BYTES: u64 = 48 << 20;

/// Take a pooled converted image of exactly this shape,
/// when one is held.
pub(crate) fn take_pooled_converted(
    pool: &mut Vec<ConvertedImage>,
    shape: ConvertedShape,
) -> Option<ConvertedImage> {
    let index = pool.iter().position(|held| held.shape == shape)?;
    Some(pool.swap_remove(index))
}

/// Return a converted image to the pool, or destroy it
/// past the caps. The caller proved nothing submitted
/// still names it.
pub(crate) fn recycle_converted(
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
pub(crate) fn create_converted_image(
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
    let attach_view = |held: &[vk::ImageView]| make_view(shape.format, false, 1, 1, identity, held);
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
            && shape.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) =>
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
pub(crate) fn converted_framebuffer(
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
