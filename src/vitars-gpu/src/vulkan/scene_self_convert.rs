//! Recording a self-window conversion out of the colour
//! attachment, for the reader that samples its own pass.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_convert_record::record_convert_push;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use ash::vk;

/// Convert one self window out of the colour attachment,
/// which the caller has already made shader-readable and
/// restores afterwards: the converted image is written
/// whole and made shader-readable for the reader. The
/// caller is recording on the live command buffer inside
/// `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_self_convert(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
    index: usize,
) {
    let texture = &planned.textures[index];
    let Some(ColourSamplePlan::SelfWindow { spec, convert, .. }) = &texture.colour_sample else {
        return;
    };
    let Some((set, framebuffer)) = convert_sets[index] else {
        return;
    };
    let image = res.textures[index].image;
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let barrier = |src_stage, dst_stage, src_access, dst_access, old_layout, new_layout| {
        // SAFETY: as the caller's recording contract.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(range)],
            );
        }
    };
    barrier(
        vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::AccessFlags::SHADER_READ,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::ImageLayout::UNDEFINED,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    );
    let convert = &host.colour_converts()[*convert];
    let pass_begin = vk::RenderPassBeginInfo::default()
        .render_pass(convert.render_pass)
        .framebuffer(framebuffer)
        .render_area(vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: texture.width,
                height: texture.height,
            },
        });
    // SAFETY: as the caller's recording contract.
    unsafe {
        d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
        d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
        d.cmd_bind_descriptor_sets(
            command,
            vk::PipelineBindPoint::GRAPHICS,
            convert.layout,
            0,
            &[set],
            &[],
        );
        record_convert_push(d, command, convert.layout, *spec);
        d.cmd_set_viewport(
            command,
            0,
            &[vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: texture.width as f32,
                height: texture.height as f32,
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
                    width: texture.width,
                    height: texture.height,
                },
            }],
        );
        d.cmd_draw(command, 3, 1, 0, 0);
        d.cmd_end_render_pass(command);
    }
    barrier(
        vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
        vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::SHADER_READ,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
}
