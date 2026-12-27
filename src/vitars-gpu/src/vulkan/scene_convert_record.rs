//! Recording the texture conversions: byte, shader and
//! depth samples of retained surfaces made shader-readable
//! for the pass, their sources restored to rest after.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_convert_finish::finish_converted_image;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_texture::ColourSamplePlan;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_barriers::record_depth_barrier;
use super::scene_record_barriers::record_memory_barrier;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use super::scene_resources::SceneTexture;
use super::scene_scratch_record::record_scratch_copies;
use super::scene_scratch_record::record_scratch_write_barrier;
use super::translate::depth_aspect;
use ash::vk;

/// Convert every planned colour and depth sample, in that
/// order, and say whether the scratch buffer was used, so
/// the seed and the readback order against its last read.
/// The caller is recording on the live command buffer
/// inside `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_conversions(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    convert_sets: &[Option<(vk::DescriptorSet, vk::Framebuffer)>],
    patch_sets: &[Vec<vk::DescriptorSet>],
    encode_sets: &[Vec<Option<vk::DescriptorSet>>],
) -> bool {
    let mut scratch_used = false;
    // Colour conversions first, as depth conversions
    // below: the retained surface is read from its
    // resting transfer-source layout and restored
    // there, so composition, a direct bind and every
    // later scene find it where they expect. The
    // converted image is made shader-readable for
    // the pass, vertex samplers included.
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Byte conversions first, while every source
        // still rests in transfer-source layout; shader
        // conversions then move each distinct source to
        // shader-read once for all its conversions and
        // restore it once, instead of a layout
        // round-trip a conversion. The two kinds write
        // distinct converted images and only read the
        // retained sources, so their order against each
        // other spells nothing.
        for ((((texture, SceneTexture { image, .. }), convert_set), patch_sets), encode_sets) in
            planned
                .textures
                .iter()
                .zip(&res.textures)
                .zip(convert_sets)
                .zip(patch_sets)
                .zip(encode_sets)
        {
            let Some(
                sample @ ColourSamplePlan::Byte {
                    copies,
                    row_bytes,
                    offset,
                    texel_bytes,
                    patch,
                    decode,
                    encodes,
                    ..
                },
            ) = &texture.colour_sample
            else {
                continue;
            };
            // The byte view through the scratch
            // buffer, cleared first so bytes only
            // the zero grace covers read zero,
            // unless the copies write every tight
            // row the upload reads: each surface's
            // tight rows land at its own guest
            // pitch in pass order, as the overlay
            // paints them, then the buffer uploads
            // as the descriptor image. An encode
            // source returns to its resting layout
            // before its dispatch ends.
            if scratch_used {
                // The last conversion read the scratch
                // by transfer or by decode fragment,
                // and its encodes wrote it by compute.
                record_memory_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                );
            }
            scratch_used = true;
            let part_encodes: Vec<Option<(usize, vk::DescriptorSet)>> = encodes
                .iter()
                .zip(encode_sets)
                .map(|(pipeline, set)| match (pipeline, set) {
                    (Some(pipeline), Some(set)) => Some((*pipeline, *set)),
                    _ => None,
                })
                .collect();
            record_scratch_copies(
                host,
                d,
                command,
                res,
                copies,
                &part_encodes,
                (!sample.byte_rows_covered(texture.width, texture.height))
                    .then(|| sample.scratch_bytes(texture.width, texture.height)),
            );
            if patch.is_empty() {
                if decode.is_some() {
                    record_scratch_write_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::SHADER_READ,
                    );
                } else {
                    record_scratch_write_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
            } else {
                // The mixed patch: the copies' scratch
                // writes and the host-written entries
                // become visible to compute, each plane
                // source moves to read-only for its
                // dispatch and back to its resting
                // layout after, and the patched scratch
                // becomes visible to the upload. The
                // sources queue behind their writers on
                // this queue, so no fence stands between
                // the plane and the patch.
                d.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::HOST
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(
                            vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::HOST_WRITE
                                | vk::AccessFlags::SHADER_WRITE,
                        )
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        )],
                    &[],
                    &[],
                );
                let mut patch_sources: Vec<(vk::Image, vk::Format)> = Vec::new();
                for group in patch {
                    let source = (group.group.source.image, group.group.source.format);
                    if !patch_sources.contains(&source) {
                        patch_sources.push(source);
                        record_depth_barrier(
                            d,
                            command,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_READ,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                            source.0,
                            depth_aspect(source.1),
                        );
                    }
                }
                for (group, set) in patch.iter().zip(patch_sets) {
                    let held = &host.plane_patches()[group.pipeline];
                    d.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, held.pipeline);
                    d.cmd_bind_descriptor_sets(
                        command,
                        vk::PipelineBindPoint::COMPUTE,
                        held.layout,
                        0,
                        &[*set],
                        &[],
                    );
                    d.cmd_dispatch(command, (group.group.bytes.len() as u32).div_ceil(64), 1, 1);
                }
                for source in patch_sources {
                    record_depth_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_READ,
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        source.0,
                        depth_aspect(source.1),
                    );
                }
                if decode.is_some() {
                    record_memory_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    );
                } else {
                    record_memory_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
            }
            if let Some(decode) = decode {
                // The guest decode pass: the scratch
                // byte space decoded per texel into
                // the reconstruction's image, in
                // place of the upload below.
                let Some((set, framebuffer)) = convert_set else {
                    continue;
                };
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    *image,
                );
                let held = &host.guest_decodes()[decode.pipeline];
                let pass_begin = vk::RenderPassBeginInfo::default()
                    .render_pass(held.render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: texture.width,
                            height: texture.height,
                        },
                    });
                d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, held.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::GRAPHICS,
                    held.layout,
                    0,
                    &[*set],
                    &[],
                );
                let mut push = [0u8; 16];
                for (slot, value) in push.chunks_exact_mut(4).zip([
                    u32::try_from(*offset).unwrap_or(u32::MAX),
                    *row_bytes,
                    *texel_bytes,
                    0,
                ]) {
                    slot.copy_from_slice(&value.to_le_bytes());
                }
                d.cmd_push_constants(
                    command,
                    held.layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    &push,
                );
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
                finish_converted_image(
                    d,
                    command,
                    *image,
                    texture.width,
                    texture.height,
                    texture.levels,
                    texture.layers,
                    texture.cube,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                );
                continue;
            }
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                *image,
            );
            d.cmd_copy_buffer_to_image(
                command,
                res.ring.readback_buffer(),
                *image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .buffer_offset(*offset)
                    .buffer_row_length(row_bytes / texel_bytes)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: texture.width,
                        height: texture.height,
                        depth: 1,
                    })],
            );
            finish_converted_image(
                d,
                command,
                *image,
                texture.width,
                texture.height,
                texture.levels,
                texture.layers,
                texture.cube,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
        }
        let mut shader_sources: Vec<vk::Image> = Vec::new();
        for (texture, convert_set) in planned.textures.iter().zip(convert_sets) {
            if let (Some(ColourSamplePlan::Shader { source, .. }), Some(_)) =
                (&texture.colour_sample, convert_set)
                && !shader_sources.contains(&source.image)
            {
                shader_sources.push(source.image);
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    source.image,
                );
            }
        }
        for ((texture, SceneTexture { image, .. }), convert_set) in
            planned.textures.iter().zip(&res.textures).zip(convert_sets)
        {
            let Some(ColourSamplePlan::Shader { spec, convert, .. }) = &texture.colour_sample
            else {
                continue;
            };
            let Some((set, framebuffer)) = convert_set else {
                continue;
            };
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::empty(),
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                *image,
            );
            let convert = &host.colour_converts()[*convert];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(convert.render_pass)
                .framebuffer(*framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: texture.width,
                        height: texture.height,
                    },
                });
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                convert.layout,
                0,
                &[*set],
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
            finish_converted_image(
                d,
                command,
                *image,
                texture.width,
                texture.height,
                texture.levels,
                texture.layers,
                texture.cube,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            );
        }
        for source in shader_sources {
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                source,
            );
        }
        // Depth conversions first: the retained surface is
        // read in read-only layout and restored to its
        // resting transfer-source layout, so a depth load
        // later in this command buffer and every later
        // scene find it where they expect. The converted
        // image is made shader-readable for the pass.
        for ((texture, SceneTexture { image, .. }), convert_set) in
            planned.textures.iter().zip(&res.textures).zip(convert_sets)
        {
            let (Some(sample), Some((set, framebuffer))) = (&texture.depth_sample, convert_set)
            else {
                continue;
            };
            let convert = &host.depth_converts()[sample.convert];
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                sample.source,
                depth_aspect(sample.source_format),
            );
            let colour_range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(*image)
                    .subresource_range(colour_range)],
            );
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(convert.render_pass)
                .framebuffer(*framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: texture.width,
                        height: texture.height,
                    },
                });
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, convert.pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                convert.layout,
                0,
                &[*set],
                &[],
            );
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
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(*image)
                    .subresource_range(colour_range)],
            );
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                sample.source,
                depth_aspect(sample.source_format),
            );
        }
    }
    scratch_used
}

/// Push one conversion's window geometry: the source
/// offset and, byte-mapped, the row texels, surface
/// stride and extent the load divides by and the
/// stride's reciprocal it divides with, in the
/// shader's `ConvertPush` order. The caller is
/// recording inside its safety contract, the pipeline
/// and its layout already bound.
pub(crate) unsafe fn record_convert_push(
    d: &ash::Device,
    command: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    spec: ColourConvertSpec,
) {
    let mut push = [0u8; 28];
    for (slot, value) in push.chunks_exact_mut(4).zip([
        spec.src_offset.0,
        spec.src_offset.1,
        spec.byte_map[0],
        spec.byte_map[1],
        spec.byte_map[2],
        spec.byte_map[3],
        if spec.byte_map[1] == 0 {
            0
        } else {
            (1.0f32 / spec.byte_map[1] as f32).to_bits()
        },
    ]) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    // SAFETY: as the caller's recording contract.
    unsafe {
        d.cmd_push_constants(command, layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
    }
}
