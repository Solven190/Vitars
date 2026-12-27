//! The cached conversion pipelines a sample plan
//! names. The sampler state and the colour, depth,
//! decode and patch plans themselves live in
//! `crate::vulkan::scene_plan_texture` (the
//! restructure's planned-types slice).

use super::*;

/// One cached colour-conversion pipeline, by spec: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through. The
/// output is always RGBA8 UNORM; gamma samples it through
/// an sRGB view of the same texels.
pub(super) struct CachedColourConvert {
    pub(super) spec: ColourConvertSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedColourConvert {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by `colour_convert`. The
        // layouts, module and pass are shared auxiliary
        // entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// One cached guest-decode pipeline, by spelling: its
/// descriptor layout, module, layout, pipeline and the
/// single-attachment render pass it draws through.
pub(super) struct CachedGuestDecode {
    pub(super) spec: GuestDecodeSpec,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedGuestDecode {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by `guest_decode`. The
        // layouts, module and pass are shared auxiliary
        // entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// One cached depth-conversion pipeline, by spec and output
/// format: its descriptor layout, module, layout, pipeline
/// and the single-attachment render pass it draws through.
pub(super) struct CachedDepthConvert {
    pub(super) spec: DepthSampleSpec,
    pub(super) format: vk::Format,
    /// The source surface's sample count and whether the
    /// descriptor names its stored grid: both change the
    /// conversion shader's load.
    pub(super) samples: u32,
    pub(super) expand: bool,
    pub(super) set_layout: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
    pub(super) render_pass: vk::RenderPass,
}

impl CachedDepthConvert {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner idled the device first, and
        // the pipeline was created on it by `depth_convert`. The
        // layouts, module and pass are shared auxiliary
        // entries and outlive it.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

