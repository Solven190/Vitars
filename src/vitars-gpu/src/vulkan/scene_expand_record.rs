//! Recording the raw expand: a multisampled pass's
//! samples expanded into the retained stored grid.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use ash::vk;

/// Expand the raw samples into the retained grid, each
/// stored texel loading its own sample, where the plan
/// named an expand set and a retained colour image, and
/// hand both images back to the layouts the colour store
/// expects. The caller is recording on the live command
/// buffer inside `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_expand(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    store_colour: Option<(vk::Image, bool)>,
    expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // A raw pass expands its samples into the
        // retained grid, each stored texel loading its
        // own sample; the resolved picture beside it
        // is the readback and present form.
        if let Some((index, set, expand_framebuffer)) = expand_set
            && let Some((retained, initialized)) = store_colour
        {
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                res.msaa_image,
            );
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                if initialized {
                    vk::AccessFlags::TRANSFER_READ
                } else {
                    vk::AccessFlags::empty()
                },
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                if initialized {
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                } else {
                    vk::ImageLayout::UNDEFINED
                },
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                retained,
            );
            let expand = &host.expands()[index];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(expand.render_pass)
                .framebuffer(expand_framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.stored_width,
                        height: planned.stored_height,
                    },
                });
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, expand.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                expand.layout,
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
                    width: planned.stored_width as f32,
                    height: planned.stored_height as f32,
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
                        width: planned.stored_width,
                        height: planned.stored_height,
                    },
                }],
            );
            d.cmd_draw(command, 3, 1, 0, 0);
            d.cmd_end_render_pass(command);
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                retained,
            );
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                res.msaa_image,
            );
        }
    }
}
