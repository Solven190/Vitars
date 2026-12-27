//! Recording the scene-start self windows: the attachment
//! as the pass found it, converted before the pass.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan::ColourStart;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use super::scene_self_convert::record_self_convert;
use ash::vk;

/// Convert every self window the reader sees as the pass
/// found it, from the seeded attachment or the clear
/// materialised into it, and hand the attachment back in
/// attachment layout for the pass to load. The caller is
/// recording on the live command buffer inside `record`'s
/// safety contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_self_start(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    colour_attachment: vk::Image,
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Self windows the reader sees as the pass
        // found them convert before the pass, from
        // the seeded attachment or the clear
        // materialised into it; the pass then loads
        // the attachment either way.
        if !planned.self_start.is_empty() {
            if let ColourStart::Clear(clear) = planned.start {
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    colour_attachment,
                );
                let range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                d.cmd_clear_color_image(
                    command,
                    colour_attachment,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue {
                        float32: planned.colour.clear_value(clear),
                    },
                    &[range],
                );
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    colour_attachment,
                );
            } else {
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    colour_attachment,
                );
            }
            for &index in &planned.self_start {
                record_self_convert(host, d, command, planned, res, convert_sets, index);
            }
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                colour_attachment,
            );
        }
    }
}
