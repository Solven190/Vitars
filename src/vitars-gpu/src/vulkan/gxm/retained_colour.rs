//! GPU-resident retained colour surfaces.
//!
//! A drawn pass copies its colour attachment into a retained
//! image in the same submission, as a depth store copies into
//! its retained surface. Composition, an exact sample and the
//! next frame's load then read that image on the GPU, so no
//! pass waits a fence to read its pixels back to the CPU and
//! no later pass uploads them again. CPU bytes exist only
//! where a consumer truly needs them: the final picture, a
//! small writeback, a raw64 window fill, or an inexact sample
//! reconstruction, each materialised on demand and cached in
//! the entry it came from.
//!
//! Retained images rest in transfer-source layout. A direct
//! sample transitions one to shader-readable for its pass and
//! back afterwards; every other reader copies out of it.
//! Destruction happens only where no submission can still
//! name the image: a waited fence, a drained chain, or the
//! renderer's drop after its idle. Replaced images recycle
//! into a small pool by shape, so a steady chain allocates
//! no retained image a frame either.

use super::*;

/// One retained colour image and the shape it was created
/// for, so a pooled image is only reused whole.
pub(super) struct ColourImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
    /// View the present quad samples: the image's own, or a
    /// UNORM reinterpretation of an sRGB surface so its
    /// bytes present exactly as the CPU picture held them.
    /// Null when the kind cannot present directly.
    pub(super) present_view: vk::ImageView,
    /// Reinterpretation views a surface samples through:
    /// a raw64 surface's words as four halves and as two
    /// floats, an unorm surface as sRGB, and a float
    /// surface through an alpha-one view of its own
    /// texels and an integer view of its raw half bits.
    /// Null where the kind spells none.
    pub(super) sample_views: [vk::ImageView; 2],
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) kind: ColourKind,
    /// Created with sampled usage, so a later pass may bind
    /// it directly where the descriptor spells it exactly.
    pub(super) sampleable: bool,
    /// Written at least once: it rests in transfer-source
    /// layout, where a fresh image is still undefined.
    pub(super) initialized: bool,
}

impl ColourImage {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner waited the fence of the last
        // submission naming this image, drained the chain
        // that held it, or idled the device, and it was
        // created on this device.
        unsafe {
            if self.present_view != vk::ImageView::null() && self.present_view != self.view {
                device.destroy_image_view(self.present_view, None);
            }
            for sample_view in self.sample_views {
                if sample_view != vk::ImageView::null() && sample_view != self.view {
                    device.destroy_image_view(sample_view, None);
                }
            }
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }

    pub(super) fn reference(&self, guest_format: u32) -> ColourRef {
        ColourRef {
            image: self.image,
            view: self.view,
            present_view: self.present_view,
            sample_views: self.sample_views,
            width: self.width,
            height: self.height,
            kind: self.kind,
            guest_format,
            sampleable: self.sampleable,
        }
    }
}

/// One live surface of a chain in progress: its identity,
/// whether it still stands as its address's colour, the GPU
/// image its pass retained (handle known at submission,
/// ownership arriving at its fence), and CPU bytes only
/// once a consumer materialised them.
pub(super) struct LiveColour {
    pub(super) surface: TargetSurface,
    pub(super) standing: bool,
    pub(super) gpu: Option<ColourRef>,
    pub(super) owned: Option<ColourImage>,
    pub(super) cpu: Option<Arc<[u8]>>,
    /// This pass rendered in place in an earlier live
    /// slot's image: that slot's ownership transfers here
    /// at commit and the earlier slot records nothing.
    pub(super) adopted_from: Option<usize>,
}

impl LiveColour {
    pub(super) fn new(surface: TargetSurface) -> Self {
        Self {
            surface,
            standing: true,
            gpu: None,
            owned: None,
            cpu: None,
            adopted_from: None,
        }
    }
}

/// Pooled retained images kept for reuse by shape, by
/// count and by bytes: a steady chain reuses a handful,
/// and a title rendering into ever-new large targets does
/// not pin the pool's whole history.
const COLOUR_POOL_CAP: usize = 12;
const COLOUR_POOL_BYTES: u64 = 32 << 20;

/// Return a replaced retained image to the pool for a later
/// pass of the same shape, or destroy it past the cap. The
/// caller proved nothing submitted still names it.
pub(super) fn recycle_colour(
    pool: &mut Vec<ColourImage>,
    device: &ash::Device,
    image: ColourImage,
) {
    let held: u64 = pool
        .iter()
        .map(|held| held.kind.readback_size(held.width, held.height))
        .sum();
    if pool.len() >= COLOUR_POOL_CAP
        || held + image.kind.readback_size(image.width, image.height) > COLOUR_POOL_BYTES
    {
        image.destroy(device);
    } else {
        pool.push(image);
    }
}

/// The destroy callback retained colour removals go
/// through, recycling by shape.
pub(super) fn colour_recycler<'a>(
    pool: &'a mut Vec<ColourImage>,
    device: ash::Device,
) -> impl FnMut(ColourImage) + 'a {
    move |image| recycle_colour(pool, &device, image)
}

/// Take a pooled retained image of exactly this shape, when
/// one is held.
pub(super) fn take_pooled_colour(
    pool: &mut Vec<ColourImage>,
    width: u32,
    height: u32,
    kind: ColourKind,
    sampleable: bool,
    raw_view: bool,
) -> Option<ColourImage> {
    // A surface encoding from its raw halves needs the
    // integer view its image was created with; a pooled
    // image without one would silently keep the CPU
    // overlay, so it never serves that surface.
    let index = pool.iter().position(|held| {
        held.width == width
            && held.height == height
            && held.kind == kind
            && held.sampleable == sampleable
            && (!raw_view || held.sample_views[1] != vk::ImageView::null())
    })?;
    Some(pool.swap_remove(index))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retained_scans_count_every_store_walk() {
        let mut retained = RetainedTargets::new();
        let key = TargetSurface {
            addr: 0x1000,
            width: 64,
            height: 64,
            stride_px: 64,
            format: 0,
            gamma: false,
        };
        retained.record(
            key,
            None,
            Some(Arc::from(vec![0u8; 64 * 64 * 4])),
            64 * 64 * 4,
            &mut |_| {},
        );
        assert_eq!(retained.scans, 0);
        assert_eq!(retained.sample_overlay_keys(0x1000, 16), vec![key]);
        let _ = retained.start(key, [0.0; 4], false);
        retained.invalidate_range(0x8000, 16, &mut |_| {});
        assert_eq!(retained.scans, 3);
        retained.begin_frame(&mut |_| {});
        assert!(retained.take_gpu(vk::Image::null()).is_none());
        let _ = retained.start(key, [0.0; 4], true);
        assert_eq!(retained.scans, 5);
        assert_eq!(retained.entries.len(), 1);
    }
}
