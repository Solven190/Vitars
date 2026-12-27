//! Finishing a converted image recording wrote: cube
//! replication, mip generation and the shader-readable
//! transition. Recorded split of `scene.rs` (the
//! restructure's record-sequencing slice,
//! `docs/vulkan-restructure.md`, gate 3), split from
//! `scene_convert_record` so each file stays inside
//! its budget.

use ash::vk;

/// Finish a converted image whose level 0 layer 0 the
/// conversion just wrote in `src_layout`: a cube
/// conversion's layer 0 replicated over the other five,
/// as the reconstructed upload staged it, a declared
/// mip chain generated level by level from the one
/// below, as the upload generated it, and every level
/// of every layer made shader-readable for the pass,
/// vertex samplers included.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_converted_image(
    d: &ash::Device,
    command: vk::CommandBuffer,
    image: vk::Image,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    cube: bool,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    src_layout: vk::ImageLayout,
) {
    let shader_stage =
        vk::PipelineStageFlags::VERTEX_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER;
    let barrier = |base_level: u32,
                   level_count: u32,
                   base_layer: u32,
                   layer_count: u32,
                   src_stage: vk::PipelineStageFlags,
                   dst_stage: vk::PipelineStageFlags,
                   src_access: vk::AccessFlags,
                   dst_access: vk::AccessFlags,
                   old_layout: vk::ImageLayout,
                   new_layout: vk::ImageLayout| {
        // SAFETY: command is recording on this device and
        // image is the converted image it just wrote.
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
                        base_mip_level: base_level,
                        level_count,
                        base_array_layer: base_layer,
                        layer_count,
                    })],
            );
        }
    };
    if cube {
        barrier(
            0,
            1,
            0,
            1,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
            src_access,
            vk::AccessFlags::TRANSFER_READ,
            src_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier(
            0,
            1,
            1,
            5,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        // One region a destination layer: a copy's source
        // and destination layer counts match.
        let copies: Vec<vk::ImageCopy> = (1..6)
            .map(|layer| {
                vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: layer,
                        layer_count: 1,
                    })
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
            })
            .collect();
        // SAFETY: both layouts were just transitioned.
        unsafe {
            d.cmd_copy_image(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copies,
            );
        }
        if levels <= 1 {
            barrier(
                0,
                1,
                0,
                1,
                vk::PipelineStageFlags::TRANSFER,
                shader_stage,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            barrier(
                0,
                1,
                1,
                5,
                vk::PipelineStageFlags::TRANSFER,
                shader_stage,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            return;
        }
        // Level 0 whole to transfer-source for the first
        // blit: layer 0 rests there from the replication
        // read, the copies' layers move across.
        barrier(
            0,
            1,
            0,
            1,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
        barrier(
            0,
            1,
            1,
            5,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    } else if levels <= 1 {
        barrier(
            0,
            1,
            0,
            1,
            src_stage,
            shader_stage,
            src_access,
            vk::AccessFlags::SHADER_READ,
            src_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        return;
    } else {
        barrier(
            0,
            1,
            0,
            layers,
            src_stage,
            vk::PipelineStageFlags::TRANSFER,
            src_access,
            vk::AccessFlags::TRANSFER_READ,
            src_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        );
    }
    // Each level blitted down from the one below, in
    // order, each source level handed to the shader once
    // its blit has read it; the last level was only ever
    // a destination.
    for level in 1..levels {
        barrier(
            level,
            1,
            0,
            layers,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::empty(),
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let (src_w, src_h) = (
            (width >> (level - 1)).max(1) as i32,
            (height >> (level - 1)).max(1) as i32,
        );
        let (dst_w, dst_h) = (
            (width >> level).max(1) as i32,
            (height >> level).max(1) as i32,
        );
        // SAFETY: the source level rests in
        // transfer-source and the destination in
        // transfer-destination, both just transitioned.
        unsafe {
            d.cmd_blit_image(
                command,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::ImageBlit::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level - 1,
                        base_array_layer: 0,
                        layer_count: layers,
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
                        layer_count: layers,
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
        barrier(
            level - 1,
            1,
            0,
            layers,
            vk::PipelineStageFlags::TRANSFER,
            shader_stage,
            vk::AccessFlags::TRANSFER_READ,
            vk::AccessFlags::SHADER_READ,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        if level + 1 < levels {
            barrier(
                level,
                1,
                0,
                layers,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
        } else {
            barrier(
                level,
                1,
                0,
                layers,
                vk::PipelineStageFlags::TRANSFER,
                shader_stage,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
    }
}
