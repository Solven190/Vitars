//! Recording the composition seed: the target's earlier
//! image landed in the attachment or the seed texture
//! before the pass composes onto it.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_convert_record::record_convert_push;
use super::scene_plan::ColourStart;
use super::scene_plan::SeedPlan;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_barriers::record_memory_barrier;
use super::scene_resources::SceneResources;
use super::scene_scratch_record::record_scratch_copies;
use super::scene_scratch_record::record_scratch_write_barrier;
use super::scene_state::GxmState;
use ash::vk;

/// Seed the pass from the planned start - adopted in
/// place, bound direct, decoded or converted on the GPU,
/// or copied from the retained image or staging - and say
/// whether the scratch buffer was used, so the readback
/// orders against its last read. The caller is recording
/// on the live command buffer inside `record`'s safety
/// contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_seed(
    state: &GxmState,
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    colour_attachment: vk::Image,
    seed_encode_sets: &[Option<vk::DescriptorSet>],
    seed_offset: u64,
    gpu_seed_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    mut scratch_used: bool,
) -> bool {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Composition seed: the target's earlier image,
        // copied in whole before the pass, from its
        // retained GPU image or, for an F11F11F10 alpha
        // lane, from materialised bytes in staging. At
        // one sample it lands in the colour attachment
        // the load pass reads; under multisampling it
        // lands in the seed texture the seed draw writes
        // into every sample inside the pass.
        if planned.adopt_colour {
            // In place: the retained image rests in
            // transfer-source layout and the load pass
            // reads it as the attachment directly.
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                colour_attachment,
            );
        } else if planned.start.seed_direct(planned.samples) {
            // The retained image binds as the seed
            // texture itself: shader-readable for the
            // seed draw, returned after the pass below.
            if let ColourStart::LoadGpu(colour) = &planned.start {
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    colour.image,
                );
            }
        } else if let ColourStart::LoadSeed(plan) = &planned.start {
            // The standing overlay composed into the
            // attachment whole, in place of the CPU
            // seed's materialisation, reconstruction
            // and upload: surfaces copied and encoded
            // into scratch in pass order and decoded
            // under the target's descriptor, or the
            // one surface converted through its guest
            // encode and that decode. The attachment
            // rests in attachment layout after, as a
            // copied seed leaves it, for the load
            // pass and any self window to read.
            let (pipeline, set, framebuffer) = gpu_seed_set.expect("gpu seed set planned");
            let (render_pass, pipeline, layout) = match plan {
                SeedPlan::Decode { copies, .. } => {
                    if scratch_used {
                        record_memory_barrier(
                            d,
                            command,
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::FRAGMENT_SHADER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER
                                | vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::AccessFlags::TRANSFER_READ
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE
                                | vk::AccessFlags::SHADER_READ
                                | vk::AccessFlags::SHADER_WRITE,
                        );
                    }
                    scratch_used = true;
                    let part_encodes: Vec<Option<(usize, vk::DescriptorSet)>> = copies
                        .iter()
                        .zip(seed_encode_sets)
                        .map(|(copy, set)| match (copy.encode, set) {
                            (Some(spec), Some(set)) => Some((
                                state
                                    .guest_encodes
                                    .iter()
                                    .position(|held| held.spec == spec)
                                    .expect("seed encode probed at chain start"),
                                *set,
                            )),
                            _ => None,
                        })
                        .collect();
                    record_scratch_copies(
                        state,
                        d,
                        command,
                        res,
                        copies,
                        &part_encodes,
                        Some(plan.scratch_bytes(planned.stored_width, planned.stored_height)),
                    );
                    record_scratch_write_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::AccessFlags::SHADER_READ,
                    );
                    let held = &state.guest_decodes[pipeline];
                    (held.render_pass, held.pipeline, held.layout)
                }
                SeedPlan::Convert { source, .. } => {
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
                    let held = &state.colour_converts[pipeline];
                    (held.render_pass, held.pipeline, held.layout)
                }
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
                colour_attachment,
            );
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: planned.width,
                        height: planned.height,
                    },
                });
            d.cmd_begin_render_pass(command, &pass_begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[set],
                &[],
            );
            if let SeedPlan::Convert { spec, .. } = plan {
                record_convert_push(d, command, layout, *spec);
            }
            if let SeedPlan::Decode {
                row_bytes,
                offset,
                texel_bytes,
                ..
            } = plan
            {
                let mut push = [0u8; 16];
                for (slot, value) in push.chunks_exact_mut(4).zip([
                    u32::try_from(*offset).unwrap_or(u32::MAX),
                    *row_bytes,
                    *texel_bytes,
                    0,
                ]) {
                    slot.copy_from_slice(&value.to_le_bytes());
                }
                d.cmd_push_constants(command, layout, vk::ShaderStageFlags::FRAGMENT, 0, &push);
            }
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
            if let SeedPlan::Convert { source, .. } = plan {
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    source.image,
                );
            }
        } else if planned.start.loads() {
            let multisampled = planned.samples > 1;
            let image = if multisampled {
                res.seed_image
            } else {
                colour_attachment
            };
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                image,
            );
            match &planned.start {
                ColourStart::LoadGpu(colour) if planned.scale > 1 => {
                    // The retained guest surface blits
                    // upscaled into the scaled attachment
                    // in exact nearest blocks, as the CPU
                    // seed upscales: the load is the
                    // surface the guest left, and a linear
                    // blit would blur its texel edges into
                    // values no pass wrote, which the box
                    // resolve then keeps.
                    d.cmd_blit_image(
                        command,
                        colour.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageBlit::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .src_offsets([
                                vk::Offset3D { x: 0, y: 0, z: 0 },
                                vk::Offset3D {
                                    x: planned.stored_width as i32,
                                    y: planned.stored_height as i32,
                                    z: 1,
                                },
                            ])
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .dst_offsets([
                                vk::Offset3D { x: 0, y: 0, z: 0 },
                                vk::Offset3D {
                                    x: planned.width as i32,
                                    y: planned.height as i32,
                                    z: 1,
                                },
                            ])],
                        vk::Filter::NEAREST,
                    );
                }
                ColourStart::LoadGpu(colour) => {
                    // The retained image rests in
                    // transfer-source layout, its store
                    // barrier having made the write
                    // visible to this read.
                    d.cmd_copy_image(
                        command,
                        colour.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        image,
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
                                width: planned.stored_width,
                                height: planned.stored_height,
                                depth: 1,
                            })],
                    );
                }
                _ => {
                    d.cmd_copy_buffer_to_image(
                        command,
                        res.ring.staging_buffer(),
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::BufferImageCopy::default()
                            .buffer_offset(seed_offset)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                // A scaled pass seeds at its
                                // raster extent; a raw pass
                                // seeds its stored sample grid.
                                width: if planned.scale > 1 {
                                    planned.width
                                } else {
                                    planned.stored_width
                                },
                                height: if planned.scale > 1 {
                                    planned.height
                                } else {
                                    planned.stored_height
                                },
                                depth: 1,
                            })],
                    );
                }
            }
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                if multisampled {
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                } else {
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                },
                vk::AccessFlags::TRANSFER_WRITE,
                if multisampled {
                    vk::AccessFlags::SHADER_READ
                } else {
                    vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                },
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                if multisampled {
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                } else {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                },
                image,
            );
        }
    }
    scratch_used
}
