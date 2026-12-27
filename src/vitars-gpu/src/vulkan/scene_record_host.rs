//! Scene recording host: the cached auxiliary
//! pipelines recording binds, named as one seam.
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing slice, `docs/vulkan-restructure.md`,
//! gate 3).
//!
//! The record sequencing inside both command halves
//! stands in the target tree (`scene_record` and the
//! record spellings it calls in order). What it cannot
//! own yet is the caches behind the pipelines it
//! binds, because their creation and ownership still
//! live in the old tree: the guest pipelines, the
//! colour and depth conversions, the guest decodes
//! and encodes, the plane patches, the composition
//! seeds and the per-sample expansions. Each cache is
//! one method here, read at exactly the point
//! recording always read it, so bind order, counts
//! and the draw calls are unchanged. The entry types
//! recording names stand here with the seam; their
//! creation stays with the auxiliary families. As
//! those owners move into the target tree, methods
//! leave this trait one by one; at the swap the trait
//! itself goes, and recording drives the renderer
//! state directly.

use ash::vk;

use super::pipeline_cache::CachedPipeline;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plane_patch::CachedPlanePatch;
use super::scene_sample_plan::{CachedColourConvert, CachedDepthConvert, CachedGuestDecode};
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

/// The cached pipelines scene recording binds. Every
/// method is read at the one point recording always
/// reached it; recording creates nothing.
pub(crate) trait RecordHost {
    /// The guest pipelines, by the index a planned
    /// draw names.
    fn guest_pipelines(&self) -> &[CachedPipeline];

    /// The cached colour conversion pipelines.
    fn colour_converts(&self) -> &[CachedColourConvert];

    /// The cached depth conversion pipelines.
    fn depth_converts(&self) -> &[CachedDepthConvert];

    /// The cached guest decode pipelines.
    fn guest_decodes(&self) -> &[CachedGuestDecode];

    /// The cached guest encode pipelines.
    fn guest_encodes(&self) -> &[CachedGuestEncode];

    /// The cached plane patch pipelines.
    fn plane_patches(&self) -> &[CachedPlanePatch];

    /// The cached composition-seed pipelines.
    fn seed_pipelines(&self) -> &[CachedSeed];

    /// The cached per-sample expansion pipelines.
    fn expands(&self) -> &[CachedExpand];
}
