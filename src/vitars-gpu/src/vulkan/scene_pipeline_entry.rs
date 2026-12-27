//! The guest pipeline cache's old-tree caller and the
//! driver-cache persistence check. The auxiliary
//! pipelines' shared objects live in
//! `super::scene_aux` (the restructure's
//! sample sub-plan slice, `docs/vulkan-restructure.md`,
//! gate 3); the guest pipeline cache itself lives in
//! `super::pipeline_cache` (the ninth slice).
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::pipeline_key::PipelineKey;
use super::scene_gates::PlanError;
use super::scene_gates::PlanResult;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_state::GxmState;
use ash::vk;
use std::sync::Arc;

impl GxmState {
    /// The mid-run driver-cache persistence check, at a
    /// chain or scene begin.
    pub(crate) fn save_driver_cache_if_due(&mut self) {
        self.pipeline
            .save_driver_cache_if_due(&self.device, self.pipelines_created);
    }
}

impl GxmSceneRenderer {
    /// The cached pipeline for `key`, through the
    /// pipeline cache beside the old renderer: a key
    /// the cache did not keep returns to the plan
    /// spares here, exactly as it was absorbed before
    /// the move.
    pub(crate) fn pipeline(
        &mut self,
        device: &Device,
        key: PipelineKey,
        linked: &Arc<vitars_shader::LinkedProgram>,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize> {
        let (result, returned) = self.state.pipeline.pipeline(
            device,
            key,
            linked,
            render_pass,
            &mut self.state.cache_tick,
            &mut self.state.pipelines_created,
        );
        if let Some(key) = returned {
            self.state.spares.absorb_key(key);
        }
        result.map_err(PlanError::from)
    }
}
