//! Recording the direct returns: directly bound images
//! handed back to their resting transfer-source layout.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan::ColourStart;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_resources::SceneResources;
use super::scene_resources::SceneTexture;
use ash::vk;

/// Return every directly sampled retained image, and a
/// directly bound seed image no direct sample already
/// returned, to resting transfer-source layout, so the
/// next composition, sample or materialisation finds it
/// where it expects. The caller is recording on the live
/// command buffer inside `record`'s safety contract.
pub(crate) unsafe fn record_direct_returns(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Direct samples return their retained image to
        // its resting transfer-source layout, so the
        // next composition, sample or materialisation
        // finds it where it expects.
        let mut returned: Vec<vk::Image> = Vec::new();
        for (texture, SceneTexture { image, .. }) in planned.textures.iter().zip(&res.textures) {
            if texture.direct && !returned.contains(image) {
                returned.push(*image);
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    *image,
                );
            }
        }

        // A directly bound seed image returns to its
        // resting layout too, unless a direct sample of
        // the same image already returned it above.
        if planned.start.seed_direct(planned.samples)
            && let ColourStart::LoadGpu(colour) = &planned.start
            && !planned.textures.iter().zip(&res.textures).any(
                |(texture, SceneTexture { image, .. })| texture.direct && *image == colour.image,
            )
        {
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                colour.image,
            );
        }
    }
}
