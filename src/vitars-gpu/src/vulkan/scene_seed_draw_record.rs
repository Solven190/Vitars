//! Recording the multisampled composition seed draw:
//! every sample started from the retained texel.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_scene::PlannedScene;
use super::scene_record_host::RecordHost;
use ash::vk;

/// Draw the composition seed inside the begun pass, so
/// the guest draws compose onto the retained colour and
/// the resolve returns uncovered texels exactly as
/// retained, where the plan named a seed set. The caller
/// has begun the pass and records the guest draws after;
/// recording is on the live command buffer inside
/// `record`'s safety contract.
pub(crate) unsafe fn record_seed_draw(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    seed_set: Option<(usize, vk::DescriptorSet)>,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // The multisampled composition seed: every sample
        // starts from the retained texel, so the guest draws
        // compose onto it and the resolve returns uncovered
        // texels exactly as retained.
        if let Some((index, set)) = seed_set {
            let seed = &host.seed_pipelines()[index];
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, seed.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                seed.layout,
                0,
                &[set],
                &[],
            );
            d.cmd_set_viewport(
                command,
                0,
                &[vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: planned.width as f32,
                    height: planned.height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }],
            );
            d.cmd_set_scissor(
                command,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                }],
            );
            d.cmd_draw(command, 3, 1, 0, 0);
        }
    }
}
