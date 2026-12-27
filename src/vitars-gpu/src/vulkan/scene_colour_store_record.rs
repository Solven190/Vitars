//! Recording the colour store: the attachment rested in
//! transfer-source layout, copied out and read back
//! only where the plan names a reader for the bytes.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_barriers::record_memory_barrier;
use super::scene_resources::SceneResources;
use ash::vk;

/// Rest the colour attachment in transfer-source layout
/// where the pass read back or retained, copy it whole
/// into a retained image that is not itself where no
/// expand already wrote that grid, and copy it to the
/// readback buffer where the final picture or a small
/// writeback needs the bytes, ordering against the
/// scratch buffer's last read. The caller is recording
/// on the live command buffer inside `record`'s safety
/// contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_colour_store(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    res: &SceneResources,
    colour_attachment: vk::Image,
    store_colour: Option<(vk::Image, bool)>,
    expand_set: Option<(usize, vk::DescriptorSet, vk::Framebuffer)>,
    scratch_used: bool,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // The colour attachment rests in transfer-source
        // layout for composition, sampling or the next
        // frame: it is the retained image itself where the
        // pass retained, so nothing copies out whole; to
        // the CPU only where the final picture or a small
        // writeback needs the bytes. A pass neither
        // retains nor reads back copies nothing.
        if planned.readback || store_colour.is_some() {
            record_colour_barrier(
                d,
                command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                colour_attachment,
            );
            if let Some((retained, initialized)) = store_colour
                && retained != colour_attachment
                && expand_set.is_none()
            {
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    if initialized {
                        vk::AccessFlags::TRANSFER_READ
                    } else {
                        vk::AccessFlags::empty()
                    },
                    vk::AccessFlags::TRANSFER_WRITE,
                    if initialized {
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    retained,
                );
                d.cmd_copy_image(
                    command,
                    colour_attachment,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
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
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                );
            }
            if planned.readback {
                // The scratch buffer's last byte-view read
                // orders before this write reuses it.
                if scratch_used {
                    record_memory_barrier(
                        d,
                        command,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::FRAGMENT_SHADER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_WRITE,
                    );
                }
                d.cmd_copy_image_to_buffer(
                    command,
                    colour_attachment,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    res.ring.readback_buffer(),
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: planned.width,
                            height: planned.height,
                            depth: 1,
                        })],
                );
            }
        }
    }
}
