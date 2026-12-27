//! Recording the depth store: the attachment rested in
//! transfer-source layout for a later load, copied out
//! only where it was not itself retained.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_draw_shape::depth_copy_regions;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_depth_barrier;
use super::translate::depth_aspect;
use ash::vk;

/// Rest the depth attachment in transfer-source layout
/// where the pass stored depth, carrying the fragment
/// tests' writes to the transfer read, and copy it whole
/// into a retained image that is not itself. The caller
/// is recording on the live command buffer inside
/// `record`'s safety contract.
pub(crate) unsafe fn record_depth_store(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    depth_attachment: vk::Image,
    store_image: Option<vk::Image>,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Depth store: the attachment is the retained image
        // itself, resting in transfer-source layout for a
        // later load after this barrier; the copy below is
        // only for a pass whose attachment was not retained.
        // The barrier carries the fragment tests' writes to
        // the transfer read.
        if let Some(retained) = store_image {
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_attachment,
                depth_aspect(planned.depth_format),
            );
            if retained == depth_attachment {
                // Already resting where a later load expects.
            } else {
                record_depth_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
                d.cmd_copy_image(
                    command,
                    depth_attachment,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &depth_copy_regions(planned.depth_format, planned.width, planned.height),
                );
                record_depth_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    retained,
                    depth_aspect(planned.depth_format),
                );
            }
        }
    }
}
