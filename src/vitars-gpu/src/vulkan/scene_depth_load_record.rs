//! Recording the depth load: the retained surface handed
//! to the pass in attachment layout, in place or copied.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_draw_shape::depth_copy_regions;
use super::scene_plan_scene::PlannedScene;
use super::scene_record_barriers::record_depth_barrier;
use super::translate::depth_aspect;
use ash::vk;

/// Load the retained depth into the attachment whole, or
/// hand the adopted attachment over in place, for the
/// pass's LOAD operations. The caller is recording on the
/// live command buffer inside `record`'s safety contract.
pub(crate) unsafe fn record_depth_load(
    d: &ash::Device,
    command: vk::CommandBuffer,
    planned: &PlannedScene,
    depth_attachment: vk::Image,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        // Depth load: the retained surface copied into the
        // attachment whole, then handed to the pass in
        // attachment layout for its LOAD operations. The
        // retained image itself stays in transfer-source
        // layout for the next load.
        if planned.adopt_depth {
            // In place, as colour: resting layout to
            // attachment layout, LOAD reads it there.
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                depth_attachment,
                depth_aspect(planned.depth_format),
            );
        } else if let Some((_, source, _)) = planned.depth_load {
            // The retained image rests in transfer-source
            // layout; this states the store copy's write
            // against the load copy's read across submissions.
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                source,
                depth_aspect(planned.depth_format),
            );
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                depth_attachment,
                depth_aspect(planned.depth_format),
            );
            d.cmd_copy_image(
                command,
                source,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_attachment,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &depth_copy_regions(planned.depth_format, planned.width, planned.height),
            );
            record_depth_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                depth_attachment,
                depth_aspect(planned.depth_format),
            );
        }
    }
}
