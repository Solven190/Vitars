//! The record host the target tree's record sequencing
//! drives: the cached auxiliary pipelines recording
//! binds, still owned here, and the `record` entry the
//! scene submit calls, forwarding whole to
//! `crate::vulkan::scene_record::record_scene` (the
//! restructure's record-sequencing slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::*;

use crate::vulkan::pipeline_cache::CachedPipeline;
use crate::vulkan::scene_plane_patch::CachedPlanePatch;
use crate::vulkan::scene_record::record_scene;
use crate::vulkan::scene_record_host::RecordHost;
use crate::vulkan::scene_sample_plan::{
    CachedColourConvert, CachedDepthConvert, CachedGuestDecode,
};

impl RecordHost for GxmSceneRenderer {
    fn guest_pipelines(&self) -> &[CachedPipeline] {
        &self.state.pipeline.pipelines
    }

    fn colour_converts(&self) -> &[CachedColourConvert] {
        &self.state.colour_converts
    }

    fn depth_converts(&self) -> &[CachedDepthConvert] {
        &self.state.depth_converts
    }

    fn guest_decodes(&self) -> &[CachedGuestDecode] {
        &self.state.guest_decodes
    }

    fn guest_encodes(&self) -> &[CachedGuestEncode] {
        &self.state.guest_encodes
    }

    fn plane_patches(&self) -> &[CachedPlanePatch] {
        &self.state.plane_patches
    }

    fn seed_pipelines(&self) -> &[CachedSeed] {
        &self.state.seed_pipelines
    }

    fn expands(&self) -> &[CachedExpand] {
        &self.state.expands
    }
}

impl GxmSceneRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        &self,
        device: &Device,
        planned: &PlannedScene,
        res: &SceneResources,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        colour_attachment: vk::Image,
        depth_attachment: vk::Image,
        command: vk::CommandBuffer,
        draw_sets: &[[vk::DescriptorSet; 4]],
        draw_offsets: &[DynamicOffsets],
        convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
        patch_sets: &[Vec<vk::DescriptorSet>],
        encode_sets: &[Vec<Option<vk::DescriptorSet>>],
        seed_encode_sets: &[Option<vk::DescriptorSet>],
        seed_offset: u64,
        store_image: Option<vk::Image>,
        store_colour: Option<(vk::Image, bool)>,
        seed_set: Option<(usize, vk::DescriptorSet)>,
        gpu_seed_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
        resume_pass: Option<vk::RenderPass>,
        alpha_fix: Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer)>,
        expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    ) -> BindCounts {
        record_scene(
            self,
            device,
            planned,
            res,
            render_pass,
            framebuffer,
            colour_attachment,
            depth_attachment,
            command,
            draw_sets,
            draw_offsets,
            convert_sets,
            patch_sets,
            encode_sets,
            seed_encode_sets,
            seed_offset,
            store_image,
            store_colour,
            seed_set,
            gpu_seed_set,
            resume_pass,
            alpha_fix,
            expand_set,
        )
    }
}
