//! Retained depth-stencil images and their pool: a
//! replaced surface returns by shape for a later store
//! to reuse, as a retained colour image does.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::scene_plan_surface::depth_bytes;
use ash::vk;

/// One retained depth-stencil image, its memory and the
/// attachment view of its whole aspect. The image rests in
/// transfer-source layout between uses; a conversion reads
/// one plane through a view made for that scene alone. The
/// shape rides along so a replaced surface returns to the
/// pool a later store of the same shape reuses, as a
/// retained colour image does: creating the image, its
/// memory and its view a store, every frame, was steady
/// driver work no pool served.
pub(crate) struct DepthImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: vk::Format,
    pub(crate) samples: u32,
    /// Created with sampled usage, for a later conversion
    /// to read; a pooled image without it never serves a
    /// store that needs it.
    pub(crate) sampleable: bool,
}

impl DepthImage {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device or waited the fence
        // of the last submission naming this image, and it was
        // created on this device.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Pooled retained depth images kept for reuse by shape,
/// by count and by estimated bytes, as the colour pool
/// bounds its own.
const DEPTH_POOL_CAP: usize = 12;
const DEPTH_POOL_BYTES: u64 = 32 << 20;

/// Return a replaced retained depth image to the pool for
/// a later store of the same shape, or destroy it past
/// the cap. The caller proved nothing submitted still
/// names it.
pub(crate) fn recycle_depth(pool: &mut Vec<DepthImage>, device: &ash::Device, image: DepthImage) {
    let held: u64 = pool
        .iter()
        .map(|held| depth_bytes(held.width, held.height, held.samples) as u64)
        .sum();
    if pool.len() >= DEPTH_POOL_CAP
        || held + depth_bytes(image.width, image.height, image.samples) as u64 > DEPTH_POOL_BYTES
    {
        image.destroy(device);
    } else {
        pool.push(image);
    }
}

/// The destroy callback retained depth removals go
/// through, recycling by shape.
pub(crate) fn depth_recycler<'a>(
    pool: &'a mut Vec<DepthImage>,
    device: ash::Device,
) -> impl FnMut(DepthImage) + 'a {
    move |image| recycle_depth(pool, &device, image)
}

/// Take a pooled retained depth image of exactly this
/// shape, when one is held. Sampled usage is a superset:
/// an image created with it serves a store that does not
/// need it, never the other way.
pub(crate) fn take_pooled_depth(
    pool: &mut Vec<DepthImage>,
    width: u32,
    height: u32,
    format: vk::Format,
    samples: u32,
    sampleable: bool,
) -> Option<DepthImage> {
    let index = pool.iter().position(|held| {
        held.width == width
            && held.height == height
            && held.format == format
            && held.samples == samples
            && (held.sampleable || !sampleable)
    })?;
    Some(pool.swap_remove(index))
}

/// A view of one plane of a retained depth-stencil
/// surface, made for the scene or expansion that reads
/// it and destroyed with that work: a conversion binds
/// the depth and stencil aspects apart, where the
/// attachment view names both whole.
pub(crate) fn plane_aspect_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
) -> Result<vk::ImageView, VulkanError> {
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    // SAFETY: view_info outlives the call and names a
    // retained surface the caller keeps alive past the
    // submission that reads the view.
    Ok(unsafe { device.create_image_view(&view_info, None) }?)
}
