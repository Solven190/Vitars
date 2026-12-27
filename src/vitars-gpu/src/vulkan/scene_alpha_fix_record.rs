//! Recording the alpha fix: the F11F11F10 seed's alpha
//! lane forced to one in place before the guest draws.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_scene::PlannedScene;
use ash::vk;

/// Force the seeded attachment's alpha lane to one
/// through the alpha-only pass, preserving the RGB halves
/// exactly, where the plan named one. The caller is
/// recording on the live command buffer inside `record`'s
/// safety contract.
pub(crate) unsafe fn record_alpha_fix(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    alpha_fix: Option<(vk::RenderPass, vk::Pipeline, vk::Framebuffer)>,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // The F11F11F10 seed's alpha lane, forced to
        // one in place before the guest draws compose
        // onto the surface: the attachment rests in
        // attachment layout from its seed, and the
        // alpha-only write mask preserves the RGB
        // halves exactly.
        if let Some((alpha_pass, alpha_pipeline, alpha_framebuffer)) = alpha_fix {
            let clears = [vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0; 4] },
            }];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(alpha_pass)
                .framebuffer(alpha_framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                })
                .clear_values(&clears);
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, alpha_pipeline);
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
            d.cmd_end_render_pass(command);
        }
    }
}
