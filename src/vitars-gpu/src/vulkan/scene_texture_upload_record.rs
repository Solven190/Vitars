//! Recording the scene's texture uploads: cached images
//! made shader-readable where they rest, fresh images
//! copied from staging and handed to the shader.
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

/// Host staging to transfer, copy every level of every
/// layer, then make them shader-readable. The caller is
/// recording on the live command buffer inside `record`'s
/// safety contract, after the seed copy.
pub(crate) unsafe fn record_texture_uploads(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
) {
    let mut transitioned: Vec<vk::Image> = Vec::new();
    for (texture, SceneTexture { image, .. }) in planned.textures.iter().zip(&res.textures) {
        if texture.depth_sample.is_some() || texture.colour_sample.is_some() {
            continue;
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: texture.levels,
            base_array_layer: 0,
            layer_count: texture.layers,
        };
        if texture.cached.is_some() {
            if texture.direct {
                // A retained colour image rests in
                // transfer-source layout; make it
                // shader-readable for this pass. The
                // writer's store barrier states the
                // write against this read across
                // submissions on the same queue. A
                // directly bound seed image is already
                // shader-readable from its seed barrier.
                // One image bound through two views
                // (gamma and its opposite) transitions
                // once; the second barrier would name
                // a layout it no longer rests in.
                if transitioned.contains(image) {
                    continue;
                }
                transitioned.push(*image);
                let seeded = planned.start.seed_direct(planned.samples)
                    && matches!(&planned.start,
                        ColourStart::LoadGpu(colour) if colour.image == *image);
                // SAFETY: as the caller's recording contract.
                unsafe {
                    record_colour_barrier(
                        d,
                        command,
                        if seeded {
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                        } else {
                            vk::PipelineStageFlags::TRANSFER
                        },
                        vk::PipelineStageFlags::VERTEX_SHADER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER,
                        if seeded {
                            vk::AccessFlags::SHADER_READ
                        } else {
                            vk::AccessFlags::TRANSFER_READ
                        },
                        vk::AccessFlags::SHADER_READ,
                        if seeded {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                        },
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        *image,
                    );
                }
                continue;
            }
            // A retained image rests shader-readable
            // from its upload submission: it entered
            // the cache only at that scene's waited
            // fence, and nothing writes it again, so
            // this scene's reads need no barrier
            // against the upload or each other.
            continue;
        }
        // SAFETY: as the caller's recording contract.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::HOST_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(*image)
                    .subresource_range(range)],
            );
        }
        let copies: Vec<vk::BufferImageCopy> = texture
            .copies
            .iter()
            .map(|copy| {
                vk::BufferImageCopy::default()
                    .buffer_offset(copy.offset)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: copy.level,
                        base_array_layer: copy.layer,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: copy.width,
                        height: copy.height,
                        depth: 1,
                    })
            })
            .collect();
        // SAFETY: as the caller's recording contract.
        unsafe {
            d.cmd_copy_buffer_to_image(
                command,
                res.ring.staging_buffer(),
                *image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copies,
            );
        }
        if texture.generate_mips {
            // Level 0 is staged; every level above it
            // is blitted down from the one below, in
            // order, each source level handed to the
            // shader once its blit has read it. The
            // last level was only ever a destination.
            let level_range = |level: u32| vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: level,
                level_count: 1,
                base_array_layer: 0,
                layer_count: texture.layers,
            };
            let level_barrier = |level: u32,
                                 src_access: vk::AccessFlags,
                                 dst_access: vk::AccessFlags,
                                 old_layout: vk::ImageLayout,
                                 new_layout: vk::ImageLayout| {
                // SAFETY: as the caller's recording contract.
                unsafe {
                    d.cmd_pipeline_barrier(
                        command,
                        vk::PipelineStageFlags::TRANSFER,
                        if new_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                            vk::PipelineStageFlags::FRAGMENT_SHADER
                        } else {
                            vk::PipelineStageFlags::TRANSFER
                        },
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
                            .image(*image)
                            .subresource_range(level_range(level))],
                    );
                }
            };
            for level in 1..texture.levels {
                let (src_w, src_h) = (
                    (texture.width >> (level - 1)).max(1) as i32,
                    (texture.height >> (level - 1)).max(1) as i32,
                );
                let (dst_w, dst_h) = (
                    (texture.width >> level).max(1) as i32,
                    (texture.height >> level).max(1) as i32,
                );
                level_barrier(
                    level - 1,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                );
                // SAFETY: as the caller's recording contract.
                unsafe {
                    d.cmd_blit_image(
                        command,
                        *image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        *image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::ImageBlit::default()
                            .src_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: level - 1,
                                base_array_layer: 0,
                                layer_count: texture.layers,
                            })
                            .src_offsets([
                                vk::Offset3D::default(),
                                vk::Offset3D {
                                    x: src_w,
                                    y: src_h,
                                    z: 1,
                                },
                            ])
                            .dst_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: level,
                                base_array_layer: 0,
                                layer_count: texture.layers,
                            })
                            .dst_offsets([
                                vk::Offset3D::default(),
                                vk::Offset3D {
                                    x: dst_w,
                                    y: dst_h,
                                    z: 1,
                                },
                            ])],
                        vk::Filter::LINEAR,
                    );
                }
                level_barrier(
                    level - 1,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
            level_barrier(
                texture.levels - 1,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            continue;
        }
        // SAFETY: as the caller's recording contract.
        unsafe {
            d.cmd_pipeline_barrier(
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(*image)
                    .subresource_range(range)],
            );
        }
    }
}
