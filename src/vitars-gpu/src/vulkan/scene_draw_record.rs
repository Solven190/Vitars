//! Recording the guest draws inside the pass: destination
//! reads and self refills split it, bound state rebinds
//! only where it moved.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::draw::BindCounts;
use super::draw::DrawRecord;
use super::draw::DrawSync;
use super::draw::DynamicOffsets;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use super::scene_self_convert::record_self_convert;
use ash::vk;

/// Record every planned draw in order, counting the binds
/// it actually makes. The caller has begun the pass and
/// ends it after; recording is on the live command buffer
/// inside `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_draws(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    framebuffer: vk::Framebuffer,
    colour_attachment: vk::Image,
    draw_sets: &[[vk::DescriptorSet; 4]],
    draw_offsets: &[DynamicOffsets],
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
    resume_pass: Option<vk::RenderPass>,
    clears: &[vk::ClearValue],
) -> BindCounts {
    let mut sync = DrawSync::new();
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Destination reads split the pass: the attachment
        // as it stands before such a draw is copied whole
        // into the destination image the draw binds, then
        // the pass resumes loading both attachments. The
        // clear, load and seed make the first segment dirty
        // too, and every draw dirties the copy again.
        let mut dest_dirty = true;
        let mut dest_copied = false;
        for ((draw, sets), offsets) in planned.draws.iter().zip(draw_sets).zip(draw_offsets) {
            if !draw.self_refills.is_empty() {
                // A live self window refills from the
                // attachment as the earlier draws left
                // it: cut the pass, convert, resume
                // loading colour and depth whole.
                let resume = resume_pass.expect("planned with a self refill");
                d.cmd_end_render_pass(command);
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
                for &index in &draw.self_refills {
                    record_self_convert(host, d, command, planned, res, convert_sets, index);
                }
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    colour_attachment,
                );
                let resume_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(resume)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    })
                    .clear_values(clears);
                d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                // The conversion bound its own pipeline,
                // sets and dynamic viewport and scissor;
                // vertex, index and stencil binds stand
                // across it, as they stand across a
                // destination copy, which binds nothing.
                sync.after_convert();
            }
            if draw.needs_dest && planned.dest_input {
                // The input attachment reads the colour
                // earlier draws wrote, in tile memory: a
                // by-region barrier under the pass's
                // self-dependency orders those writes
                // before this fragment read, with no pass
                // split and no surface copy.
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ);
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::DependencyFlags::BY_REGION,
                    &[barrier],
                    &[],
                    &[],
                );
            }
            if draw.needs_dest && !planned.dest_input && dest_dirty {
                let resume = resume_pass.expect("planned with a destination read");
                d.cmd_end_render_pass(command);
                let colour_range = vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let source = if planned.samples > 1 {
                    res.msaa_image
                } else {
                    colour_attachment
                };
                let barrier = |src_stage, dst_stage, src_access, dst_access, old, new, image| {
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
                            .old_layout(old)
                            .new_layout(new)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image)
                            .subresource_range(colour_range)],
                    );
                };
                barrier(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source,
                );
                barrier(
                    if dest_copied {
                        vk::PipelineStageFlags::FRAGMENT_SHADER
                    } else {
                        vk::PipelineStageFlags::TOP_OF_PIPE
                    },
                    vk::PipelineStageFlags::TRANSFER,
                    if dest_copied {
                        vk::AccessFlags::SHADER_READ
                    } else {
                        vk::AccessFlags::empty()
                    },
                    vk::AccessFlags::TRANSFER_WRITE,
                    if dest_copied {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    res.dest_image,
                );
                d.cmd_copy_image(
                    command,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.dest_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[vk::ImageCopy::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .extent(vk::Extent3D {
                            width: planned.width,
                            height: planned.height,
                            depth: 1,
                        })],
                );
                barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    res.dest_image,
                );
                barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    source,
                );
                let resume_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(resume)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: planned.width,
                            height: planned.height,
                        },
                    })
                    .clear_values(clears);
                d.cmd_begin_render_pass(command, &resume_begin, vk::SubpassContents::INLINE);
                dest_copied = true;
            }
            let cached = &host.guest_pipelines()[draw.pipeline];
            sync.record(
                d,
                command,
                &DrawRecord {
                    pipeline_index: draw.pipeline,
                    pipeline: cached.pipeline,
                    layout: cached.layout,
                    sets,
                    offsets: *offsets,
                    viewport: draw.viewport,
                    scissor: draw.scissor,
                    stencil_refs: draw.stencil_refs,
                    vertex_buffer: draw.vertex_buffer.unwrap_or(res.ring.arena_buffer()),
                    vertex_offset: draw.vertex_offset,
                    packed_stride: draw.packed_stride,
                    index_buffer: draw.index_buffer.unwrap_or(res.ring.arena_buffer()),
                    index_offset: draw.index_offset,
                    index_count: draw.index_count,
                    index_type: draw.index_type,
                },
            );
            dest_dirty = true;
        }
    }
    sync.binds()
}
