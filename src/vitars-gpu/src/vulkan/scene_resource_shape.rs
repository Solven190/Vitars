//! The shape one pooled scene resource set was
//! created for, and what a scene needs from it.
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing slice, `docs/vulkan-restructure.md`,
//! gate 3): the types the scene resources carry,
//! spelled here so recording names them in the target
//! tree; creating and recycling the pooled sets stays
//! with the old tree's resource pool for now.

use ash::vk;

/// The fixed shape one pooled set was created for: attachment
/// extent, formats and usage, the optional seed and
/// destination images, and the framebuffer's pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct SceneShape {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) colour_format: vk::Format,
    /// The colour image was created mutable-format, so
    /// a GPU seed may write an sRGB attachment through
    /// its UNORM view. Only a seeded sRGB scene needs
    /// it; every other sRGB scene keeps the plain
    /// image, and a mutable set may serve it where one
    /// already stands.
    pub(crate) colour_mutable: bool,
    pub(crate) depth_format: vk::Format,
    pub(crate) samples: u32,
    pub(crate) colour_usage: vk::ImageUsageFlags,
    pub(crate) depth_usage: vk::ImageUsageFlags,
    /// The multisampled attachment's usage: sampled
    /// where a raw pass expands it per sample.
    pub(crate) msaa_usage: vk::ImageUsageFlags,
    pub(crate) seed: bool,
    /// The seed image's extent: the stored grid for a
    /// raw load, the raster extent otherwise.
    pub(crate) seed_width: u32,
    pub(crate) seed_height: u32,
    pub(crate) dest: bool,
    /// The framebuffer carries the depth view alone and
    /// the set holds no colour image at all.
    pub(crate) depth_only: bool,
    pub(crate) render_pass: vk::RenderPass,
}

/// What one scene execution needs from its fixed resources:
/// the shape, arena/staging/readback buffer bytes, descriptor
/// counts by pool slot (see `SceneSetPlan`) and sets.
#[derive(Clone, Copy)]
pub(crate) struct SceneNeeds {
    pub(crate) shape: SceneShape,
    pub(crate) buffers: [u64; 3],
    pub(crate) descriptors: [u32; 7],
    pub(crate) sets: u32,
}

/// What a pooled set holds, in [`SceneNeeds`] terms.
#[derive(Clone, Copy)]
pub(crate) struct ScenePoolMeta {
    pub(crate) shape: SceneShape,
    pub(crate) buffers: [u64; 3],
    pub(crate) descriptors: [u32; 7],
    pub(crate) sets: u32,
}

impl ScenePoolMeta {
    pub(crate) fn fits(&self, needs: &SceneNeeds) -> bool {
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
