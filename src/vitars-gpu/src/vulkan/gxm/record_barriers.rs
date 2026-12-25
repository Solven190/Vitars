//! The pipeline barriers `record` transitions images and
//! memory with, widening transfer scopes to the attachment
//! and shader scopes the tiler actually wrote and reads
//! through.

use super::*;

/// One depth-stencil layout transition, both aspects of
/// the named format. The caller is recording on the live
/// command buffer inside `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn record_depth_barrier(
    d: &ash::Device,
    command: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
) {
    // A retained depth surface was written by the
    // fragment tests, not by a transfer: name that
    // write, and both shader stages as readers, so
    // the dependency chain never narrows to a
    // transfer scope a tiler may not flush from.
    let (src_stage, src_access) =
        if src_access.contains(vk::AccessFlags::TRANSFER_READ)
            || src_access.contains(vk::AccessFlags::TRANSFER_WRITE)
        {
            (
                src_stage
                    | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                src_access
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            )
        } else {
            (src_stage, src_access)
        };
    let dst_stage = if dst_access.contains(vk::AccessFlags::SHADER_READ) {
        dst_stage
            | vk::PipelineStageFlags::VERTEX_SHADER
            | vk::PipelineStageFlags::FRAGMENT_SHADER
    } else {
        dst_stage
    };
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
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })],
        );
    }
}

/// One colour layout transition, for retained images
/// resting in transfer-source layout. The caller is
/// recording on the live command buffer inside `record`'s
/// safety contract.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn record_colour_barrier(
    d: &ash::Device,
    command: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    image: vk::Image,
) {
    // A retained colour surface was written as
    // an attachment, not by a transfer: name
    // that write wherever a later consumer
    // leaves the resting transfer layout, and
    // name both shader stages wherever the
    // consumer samples. A chain narrowed to
    // transfer scopes alone left fullscreen
    // passes sampling zero on the tiler while
    // transfer readback held the picture.
    let (src_stage, src_access) =
        if src_access.contains(vk::AccessFlags::TRANSFER_READ) {
            (
                src_stage
                    | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                src_access
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            )
        } else {
            (src_stage, src_access)
        };
    let (dst_stage, dst_access) =
        if dst_access.contains(vk::AccessFlags::SHADER_READ) {
            (
                dst_stage
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                dst_access,
            )
        } else if src_access
            .contains(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            && dst_access.contains(vk::AccessFlags::TRANSFER_READ)
        {
            (
                dst_stage
                    | vk::PipelineStageFlags::VERTEX_SHADER
                    | vk::PipelineStageFlags::FRAGMENT_SHADER,
                dst_access | vk::AccessFlags::SHADER_READ,
            )
        } else {
            (dst_stage, dst_access)
        };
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
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })],
        );
    }
}

/// One global memory barrier between the named stages
/// and accesses. The caller is recording on the live
/// command buffer inside `record`'s safety contract.
pub(super) unsafe fn record_memory_barrier(
    d: &ash::Device,
    command: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags,
    dst_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        d.cmd_pipeline_barrier(
            command,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)],
            &[],
            &[],
        );
    }
}
