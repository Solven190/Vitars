//! The cached auxiliary pipeline entries recording
//! binds: seed, alpha-fix, expansion and guest encode.
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing slice, `docs/vulkan-restructure.md`,
//! gate 3).
//!
//! The entry types stand here; their creation and
//! cache ownership stand with the auxiliary families
//! (`scene_seed_pipeline`, `scene_depth_expand`,
//! `scene_guest_encode`), and recording reads the
//! caches from the renderer state directly - the
//! record host seam that once named them is gone
//! (the ownership and chain slice).

use ash::vk;

use super::scene_plan_surface::GuestEncodeSpec;
use super::translate::ColourKind;

/// One cached composition-seed pipeline, by sample count and
/// depth format: a fullscreen texel load that writes the
/// retained colour into every sample of a multisampled pass
/// before the guest draws compose onto it. The resolve then
/// hands uncovered texels back exactly as retained, which a
/// clear or a load of undefined samples could not.
pub(crate) struct CachedSeed {
    pub(crate) samples: u32,
    pub(crate) depth_format: vk::Format,
    /// Built against the depthless pass spelling, where
    /// `depth_format` names nothing.
    pub(crate) depthless: bool,
    pub(crate) colour: ColourKind,
    /// The seed forces the alpha lane to one: an
    /// F11F11F10 surface's unstored lane, exact as its
    /// CPU bytes always carried it.
    pub(crate) alpha_fix: bool,
    /// The seed contracts a stored raw-sample grid into
    /// each sample instead of seeding every sample with
    /// the resolved texel.
    pub(crate) raw: bool,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

impl CachedSeed {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by
        // `seed_pipeline`. The layouts and module are
        // shared auxiliary entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// The cached alpha-fix pipeline: a fullscreen draw
/// writing alpha one through an alpha-only write mask
/// into a single-sample F11F11F10 attachment its seed
/// loaded, preserving the RGB halves exactly where a
/// CPU seed once forced the lane across a fence wait.
/// One entry: the attachment format is the float kind's
/// own, whatever the depth format beside it.
pub(crate) struct CachedAlphaFix {
    pub(crate) module: vk::ShaderModule,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) render_pass: vk::RenderPass,
}

impl CachedAlphaFix {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and every
        // handle here was created on it by `alpha_fix_pipeline`.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_shader_module(self.module, None);
            device.destroy_render_pass(self.render_pass, None);
        }
    }
}

/// One cached expansion pipeline: the multisampled
/// attachment sampled per stored texel into a
/// single-sample image of the same colour kind.
pub(crate) struct CachedExpand {
    pub(crate) samples: u32,
    pub(crate) kind: ColourKind,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) render_pass: vk::RenderPass,
}

impl CachedExpand {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by
        // `expand_pipeline`. The layouts, module and pass
        // are shared auxiliary entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// One cached encode pipeline, by spelling.
pub(crate) struct CachedGuestEncode {
    pub(crate) spec: GuestEncodeSpec,
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) pipeline: vk::Pipeline,
}

impl CachedGuestEncode {
    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by
        // `guest_encode_pipeline`. The layouts and module
        // are shared auxiliary entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}
