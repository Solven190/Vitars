//! Recording surfaces into the scratch byte space a byte
//! conversion or a GPU seed then reads whole.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_surface::ByteCopy;
use super::scene_plan_texture::scratch_fill_bytes;
use super::scene_plan_texture::scratch_spans_race;
use super::scene_record_barriers::record_colour_barrier;
use super::scene_record_barriers::record_memory_barrier;
use super::scene_record_host::RecordHost;
use super::scene_resources::SceneResources;
use ash::vk;

/// Land every part in the scratch buffer in pass order,
/// copying or encoding each, clearing first where `fill`
/// names it. The caller is recording on the live command
/// buffer inside `record`'s safety contract.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_scratch_copies(
    host: &impl RecordHost,
    d: &ash::Device,
    command: vk::CommandBuffer,
    res: &SceneResources,
    copies: &[ByteCopy],
    encodes: &[Option<(usize, vk::DescriptorSet)>],
    fill: Option<u64>,
) {
    // Surfaces' tight rows landed in the scratch
    // byte space in pass order, each at its own
    // guest pitch and address, as the overlay
    // paints them: a byte conversion's descriptor
    // space and a GPU seed's alike. An identity
    // writer copies whole; a packed writer encodes
    // through its guest encode dispatch, its
    // source moved to shader-readable for the
    // dispatch and restored to its resting
    // transfer-source layout after, so composition,
    // a direct bind and every later scene find it
    // where they expect. The scratch clears first
    // where `fill` names it, so bytes only the
    // zero grace covers read zero. Sources rest in
    // transfer-source layout, their writes made
    // visible by the writer's store barrier: reads
    // here need no barrier against each other.
    // Parts paint in pass order where their
    // scratch spans race - overlap, or share a
    // word an encode rewrites whole; writes in
    // disjoint words commute, and the caller's
    // write-to-read barrier subsumes the last
    // part's ordering.
    // `encodes` aligns with `copies`: the encode
    // pipeline and set each part dispatches
    // through, `None` where it copies.
    // SAFETY: as the caller's recording contract.
    unsafe {
        if let Some(scratch) = fill {
            // A fill size is a multiple of four
            // or it is invalid: both scratch
            // spellings already round their byte
            // space up and the buffer is sized
            // from that rounded count, so this
            // rounding names the same fill.
            d.cmd_fill_buffer(
                command,
                res.ring.readback_buffer(),
                0,
                scratch_fill_bytes(scratch),
                0,
            );
            record_memory_barrier(
                d,
                command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE,
            );
        }
        let mut written: Vec<(u64, u64)> = Vec::new();
        for (copy, encode) in copies.iter().zip(encodes) {
            let span = (
                copy.shift,
                copy.shift
                    + u64::from(copy.rows) * u64::from(copy.pitch_px) * u64::from(copy.guest_bpp),
            );
            if written.iter().any(|held| scratch_spans_race(span, *held)) {
                record_memory_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                );
            }
            written.push(span);
            if let Some((pipeline, set)) = encode {
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    copy.source.image,
                );
                let held = &host.guest_encodes()[*pipeline];
                d.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, held.pipeline);
                d.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    held.layout,
                    0,
                    &[*set],
                    &[],
                );
                let mut push = [0u8; 24];
                for (slot, value) in push.chunks_exact_mut(4).zip([
                    u32::try_from(copy.shift).unwrap_or(u32::MAX),
                    copy.pitch_px * copy.guest_bpp,
                    copy.source.width,
                    copy.rows,
                    copy.guest_bpp,
                    0,
                ]) {
                    slot.copy_from_slice(&value.to_le_bytes());
                }
                d.cmd_push_constants(
                    command,
                    held.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                let (dispatch_x, dispatch_y) =
                    guest_encode_dispatch(copy.source.width, copy.rows, copy.guest_bpp);
                d.cmd_dispatch(command, dispatch_x, dispatch_y, 1);
                record_colour_barrier(
                    d,
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    copy.source.image,
                );
                continue;
            }
            d.cmd_copy_image_to_buffer(
                command,
                copy.source.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                res.ring.readback_buffer(),
                &[vk::BufferImageCopy::default()
                    .buffer_offset(copy.shift)
                    .buffer_row_length(copy.pitch_px)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: copy.source.width,
                        height: copy.rows,
                        depth: 1,
                    })],
            );
        }
    }
}

/// The scratch parts' writes made visible to their reader:
/// a copy's transfer write and an encode's compute write
/// alike. The caller is recording on the live command
/// buffer inside `record`'s safety contract.
pub(crate) unsafe fn record_scratch_write_barrier(
    d: &ash::Device,
    command: vk::CommandBuffer,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
) {
    // SAFETY: as the caller's recording contract.
    unsafe {
        record_memory_barrier(
            d,
            command,
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
            dst_stage,
            vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
            dst_access,
        );
    }
}

/// two spellings of the count must agree.
pub(crate) fn guest_encode_dispatch(width: u32, rows: u32, guest_bpp: u32) -> (u32, u32) {
    let group = match guest_bpp {
        1 => 4,
        2 => 2,
        _ => 1,
    };
    (width.div_ceil(group).div_ceil(64), rows)
}
