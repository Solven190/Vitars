//! Recording the guest draws inside the pass: destination
//! reads and self refills split it, bound state rebinds
//! only where it moved.

use super::*;

/// The vertex bind already issued: its buffer and the
/// bound offset under it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundVertex {
    buffer: vk::Buffer,
    offset: u64,
}

/// The index bind already issued: its buffer, the bound
/// offset under it and the element width it binds in.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundIndex {
    buffer: vk::Buffer,
    offset: u64,
    ty: vk::IndexType,
}

/// The descriptor state already bound: the pipeline
/// layout the sets bind through, the four set handles,
/// and the dynamic offsets they bind with. Layouts are
/// shared by shape, so a pipeline change to a variant
/// of the same layout leaves the sets bound.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundSets {
    layout: vk::PipelineLayout,
    sets: [vk::DescriptorSet; 4],
    offsets: DynamicOffsets,
}

/// Record every planned draw in order, counting the binds
/// it actually makes. The caller has begun the pass and
/// ends it after; recording is on the live command buffer
/// inside `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn record_draws(
    renderer: &GxmSceneRenderer,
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
    let mut binds = BindCounts::default();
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
        // Dynamic state already bound: a run of draws
        // through one pipeline at one viewport rebinds
        // only its descriptor sets and buffers.
        let mut bound_pipeline: Option<usize> = None;
        let mut bound_sets: Option<BoundSets> = None;
        // Vertex and index binds judge apart: an index
        // placement moves `firstIndex`, not the bind,
        // and a vertex placement moves `vertexOffset`
        // past its bound remainder. Both stand across
        // a destination copy, which binds nothing, and
        // a self refill, whose conversion binds only
        // the pipeline, sets, viewport and scissor
        // reset below; stencil stands with them.
        let mut bound_vertex: Option<BoundVertex> = None;
        let mut bound_index: Option<BoundIndex> = None;
        let mut bound_viewport: Option<[u32; 6]> = None;
        let mut bound_scissor: Option<vk::Rect2D> = None;
        let mut bound_stencil: Option<StencilRefs> = None;
        for ((draw, sets), offsets) in
            planned.draws.iter().zip(draw_sets).zip(draw_offsets)
        {
            if !draw.self_refills.is_empty() {
                // A live self window refills from the
                // attachment as the earlier draws left
                // it: cut the pass, convert, resume
                // loading colour and depth whole.
                let resume = resume_pass.expect("planned with a self refill");
                d.cmd_end_render_pass(command);
                record_colour_barrier(d, command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    colour_attachment,
                );
                for &index in &draw.self_refills {
                    record_self_convert(
                        renderer, d, command, planned, res, convert_sets, index,
                    );
                }
                record_colour_barrier(d, command,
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
                // sets and dynamic viewport and scissor.
                bound_pipeline = None;
                bound_sets = None;
                bound_viewport = None;
                bound_scissor = None;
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
            let cached = &renderer.state.pipelines[draw.pipeline];
            if bound_pipeline != Some(draw.pipeline) {
                d.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    cached.pipeline
                );
                bound_pipeline = Some(draw.pipeline);
                binds.pipeline += 1;
            }
            // Shared sets rebind only where a handle or
            // a dynamic offset moved; a lone texture-set
            // change binds set 2 alone.
            let bound = BoundSets {
                layout: cached.layout,
                sets: *sets,
                offsets: *offsets,
            };
            if bound_sets != Some(bound) {
                let texture_only = bound_sets.is_some_and(|held| {
                    held.layout == bound.layout
                        && held.sets[0] == bound.sets[0]
                        && held.sets[1] == bound.sets[1]
                        && held.sets[3] == bound.sets[3]
                        && held.offsets == bound.offsets
                });
                if texture_only {
                    d.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        cached.layout,
                        2,
                        &sets[2..3],
                        &[],
                    );
                    binds.descriptor_texture += 1;
                } else {
                    d.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::GRAPHICS,
                        cached.layout,
                        0,
                        sets,
                        &offsets.values[..offsets.count],
                    );
                    binds.descriptor_full += 1;
                }
                bound_sets = Some(bound);
            }
            let viewport = [
                draw.viewport.x.to_bits(),
                draw.viewport.y.to_bits(),
                draw.viewport.width.to_bits(),
                draw.viewport.height.to_bits(),
                draw.viewport.min_depth.to_bits(),
                draw.viewport.max_depth.to_bits(),
            ];
            if bound_viewport != Some(viewport) {
                d.cmd_set_viewport(command, 0, &[draw.viewport]);
                bound_viewport = Some(viewport);
                binds.viewport += 1;
            }
            if bound_scissor != Some(draw.scissor) {
                d.cmd_set_scissor(command, 0, &[draw.scissor]);
                bound_scissor = Some(draw.scissor);
                binds.scissor += 1;
            }
            if bound_stencil != Some(draw.stencil_refs) {
                d.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::FRONT,
                    draw.stencil_refs.front,
                );
                d.cmd_set_stencil_reference(
                    command,
                    vk::StencilFaceFlags::BACK,
                    draw.stencil_refs.back,
                );
                bound_stencil = Some(draw.stencil_refs);
                binds.stencil += 1;
            }
            let vertex_buffer = draw.vertex_buffer.unwrap_or(res.ring.arena_buffer());
            let (vertex_bound, vertex_offset) =
                vertex_bind(draw.vertex_offset, draw.packed_stride);
            let vertex = BoundVertex {
                buffer: vertex_buffer,
                offset: vertex_bound,
            };
            if bound_vertex != Some(vertex) {
                d.cmd_bind_vertex_buffers(command, 0, &[vertex_buffer], &[vertex_bound]);
                bound_vertex = Some(vertex);
                binds.vertex += 1;
            }
            let index_buffer = draw.index_buffer.unwrap_or(res.ring.arena_buffer());
            let (index_bound, first_index) =
                index_bind(draw.index_offset, draw.index_type);
            let index = BoundIndex {
                buffer: index_buffer,
                offset: index_bound,
                ty: draw.index_type,
            };
            if bound_index != Some(index) {
                d.cmd_bind_index_buffer(
                    command,
                    index_buffer,
                    index_bound,
                    draw.index_type,
                );
                bound_index = Some(index);
                binds.index += 1;
            }
            d.cmd_draw_indexed(
                command,
                draw.index_count,
                1,
                first_index,
                vertex_offset,
                0,
            );
            dest_dirty = true;
        }
    }
    binds
}
