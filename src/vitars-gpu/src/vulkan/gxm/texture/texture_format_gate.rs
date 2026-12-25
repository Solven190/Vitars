//! The format gate of texture planning: whether the
//! device can create and sample the planned shape's
//! image at all, judged before the cache and miss.

use super::super::*;

/// Whether `shape`'s format is usable as `linear` asks
/// and its image answer carries the shape's extent,
/// layers and levels, refusing whole where either
/// fails.
pub(in super::super) fn judge_texture_format(
    device: &Device,
    texture: &GxmTexture,
    shape: &TextureShape,
    linear: bool,
    generate_mips: bool,
) -> PlanResult<()> {
    if !texture_format_usable(device.format_features(shape.format), linear) {
        note_texture_refusal(format!(
            "format {:?} not usable linear {linear}",
            shape.format
        ));
        return Err(IneligibleReason::Texture.into());
    }
    // Generating the chain on the GPU, where the
    // device blits it, is what keeps planning cheap:
    // building it on the CPU in planning was the
    // chain's whole plan cost on a title whose declared
    // levels had just started reaching this backend
    // (22 misses a chain, 158ms of texture plan, 32MB
    // staged, against 6 misses and 8MB before the
    // declaration arrived). The blit filters linearly
    // in the format's own space - sRGB levels average
    // in linear light, as the CPU chain's gamma table
    // did, and float levels average in float - and an
    // RGBA8 format the device cannot blit linearly
    // keeps the CPU chain whole.
    // The format's own image answer: a cube or float shape the
    // device cannot create refuses here, not at upload.
    let flags = if shape.cube {
        vk::ImageCreateFlags::CUBE_COMPATIBLE
    } else {
        vk::ImageCreateFlags::empty()
    };
    let fits = device
        .image_format_properties(
            shape.format,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | if generate_mips {
                    vk::ImageUsageFlags::TRANSFER_SRC
                } else {
                    vk::ImageUsageFlags::empty()
                },
            flags,
        )
        .is_some_and(|properties| texture_format_fits(&properties, texture, shape));
    if !fits {
        note_texture_refusal(format!(
            "format {:?} cannot carry {}x{} layers {} levels {}",
            shape.format, texture.width, texture.height, shape.layers, shape.levels
        ));
        return Err(IneligibleReason::Texture.into());
    }
    Ok(())
}
