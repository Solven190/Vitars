//! The plane patch pipeline's old-tree caller. The
//! groups, shader spelling and cached pipeline live in
//! `super::scene_plane_patch` (the
//! restructure's convert sub-plan slice,
//! `docs/vulkan-restructure.md`, gate 3).
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::scene_gates::PlanResult;
use super::scene_plan_plane::PlanePatchSpec;
use super::scene_plane_patch::plane_patch_pipeline;
use super::scene_renderer::GxmSceneRenderer;

impl GxmSceneRenderer {
    /// The cached patch pipeline for `spec`, creating it
    /// on a miss. Substitution probes this through the
    /// plane-source closure first, so by planning the
    /// pipeline is held and this only answers its index.
    pub(crate) fn plane_patch(
        &mut self,
        device: &Device,
        spec: PlanePatchSpec,
    ) -> PlanResult<usize> {
        let held = self.state.plane_patches.len();
        let index = plane_patch_pipeline(
            &mut self.state.plane_patches,
            &self.state.aux,
            self.state.pipeline.driver,
            device,
            spec,
        )?;
        if self.state.plane_patches.len() > held {
            self.state.pipelines_created += 1;
        }
        Ok(index)
    }
}
