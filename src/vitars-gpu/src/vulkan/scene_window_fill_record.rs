//! Recording the GPU window fills into the packed window
//! arena, before the conversions that read the same sources.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_scene::PlannedScene;
use super::scene_resources::SceneResources;
use ash::vk;

/// Copy every planned window fill from its retained source
/// into the arena block its descriptors name. The caller is
/// recording on the live command buffer inside `record`'s
/// safety contract.
pub(crate) unsafe fn record_window_fills(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
) {
    // GPU window fills first: the host bytes they
    // overwrite are already in the arena, the
    // sources rest in transfer-source layout, and
    // the shaders read the filled blocks through
    // the same descriptors as every packed window.
    // Overlapping destinations keep pass order at
    // a barrier between them, so the latest writer
    // wins only where it covers.
    if !planned.window_fills.is_empty() {
        let arena_barrier = |src_stage, dst_stage, src_access, dst_access| {
            // SAFETY: as the caller's recording contract.
            unsafe {
                d.cmd_pipeline_barrier(
                    command,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[vk::BufferMemoryBarrier::default()
                        .buffer(res.ring.arena_buffer())
                        .offset(0)
                        .size(vk::WHOLE_SIZE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)],
                    &[],
                );
            }
        };
        arena_barrier(
            vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::HOST_WRITE,
            vk::AccessFlags::TRANSFER_WRITE,
        );
        let mut written: Vec<(u64, u64)> = Vec::new();
        for fill in &planned.window_fills {
            let span = (
                fill.dst,
                fill.dst
                    + u64::from(fill.rows - 1)
                        * u64::from(fill.row_pitch_px)
                        * u64::from(fill.texel_bytes)
                    + u64::from(fill.width) * u64::from(fill.texel_bytes),
            );
            if written
                .iter()
                .any(|&(start, end)| start < span.1 && span.0 < end)
            {
                arena_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                written.clear();
            }
            written.push(span);
            let region = vk::BufferImageCopy::default()
                .buffer_offset(fill.dst)
                .buffer_row_length(fill.row_pitch_px)
                .buffer_image_height(fill.rows)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D {
                    x: fill.x as i32,
                    y: fill.y as i32,
                    z: 0,
                })
                .image_extent(vk::Extent3D {
                    width: fill.width,
                    height: fill.rows,
                    depth: 1,
                });
            // SAFETY: as the caller's recording contract.
            unsafe {
                d.cmd_copy_image_to_buffer(
                    command,
                    fill.source.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.ring.arena_buffer(),
                    &[region],
                );
            }
        }
        arena_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ,
        );
    }
}
