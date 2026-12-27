//! The plane patch pipeline's old-tree caller. The
//! groups, shader spelling and cached pipeline live in
//! `crate::vulkan::scene_plane_patch` (the
//! restructure's convert sub-plan slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::*;

impl GxmSceneRenderer {
    /// The cached patch pipeline for `spec`, creating it
    /// on a miss. Substitution probes this through the
    /// plane-source closure first, so by planning the
    /// pipeline is held and this only answers its index.
    pub(super) fn plane_patch(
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
