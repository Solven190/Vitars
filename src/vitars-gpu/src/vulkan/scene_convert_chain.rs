//! The converted chain's levels and the linear proof a sampled surface answers through. Recorded split of `scene.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::Device;
use super::scene_convert_support::ConvertSupport;
use super::scene_draw_gate::linear_filter_supported;
use super::scene_plan_texture::PlannedTexture;
use super::scene_target_spelling::descriptor_is_wide;
use crate::gxm::guest_chain_selected;
use crate::gxm::guest_levels_rule;
use crate::gxm::guest_mip_bytes;
use crate::gxm::mip_chain_cap;
use crate::gxm::mips_for_texture;
use ash::vk;
use vitars_platform::gpu::GxmTexture;

/// The mip levels a conversion writing `image_format`
/// generates for `texture`, or `None` where the CPU
/// reconstruction keeps it whole. A descriptor declaring
/// no chain converts at one level, as always. A declared
/// chain converts only where generating it on the
/// converted image spells the chain the reconstructed
/// upload generated: the image format is the upload's
/// own - half for a wide descriptor, sRGB under gamma,
/// UNORM otherwise, so a gamma conversion writing UNORM
/// under an sRGB view keeps the CPU path, its blit
/// averaging encoded bytes where the upload's averaged
/// in linear light - the device blits that format
/// linearly, and no guest-authored chain stands below
/// level 0 for the upload to sample instead. The level
/// count stops at the guest's declared levels, as the
/// upload shape's does.
pub(crate) fn convert_chain_levels(
    texture: &GxmTexture,
    image_format: ash::vk::Format,
    support: ConvertSupport,
) -> Option<u32> {
    if !mips_for_texture(texture) {
        return Some(1);
    }
    let levels =
        (32 - texture.width.max(texture.height).max(1).leading_zeros()).min(mip_chain_cap(texture));
    if levels <= 1 {
        return Some(1);
    }
    let wide = descriptor_is_wide(texture.base_format);
    let upload_format = if wide {
        ash::vk::Format::R16G16B16A16_SFLOAT
    } else if texture.gamma {
        ash::vk::Format::R8G8B8A8_SRGB
    } else {
        ash::vk::Format::R8G8B8A8_UNORM
    };
    if image_format != upload_format {
        return None;
    }
    let blits = match image_format {
        ash::vk::Format::R8G8B8A8_UNORM => support.mip_unorm,
        ash::vk::Format::R8G8B8A8_SRGB => support.mip_srgb,
        ash::vk::Format::R16G16B16A16_SFLOAT => support.mip_half,
        _ => false,
    };
    if !blits {
        return None;
    }
    // The reconstruction's seam: a wide descriptor's
    // texels land as halves, eight bytes a texel, and
    // the guest chain is priced in that seam, one face
    // as every overlay spelling carries.
    let bytes_per_texel = if wide { 8 } else { 4 };
    if guest_chain_selected(
        guest_levels_rule(),
        levels,
        texture
            .guest_mips
            .as_ref()
            .map(|mips| (mips.levels, mips.bytes)),
        guest_mip_bytes(texture.width, texture.height, levels, bytes_per_texel, 1),
    ) {
        return None;
    }
    Some(levels)
}

/// Whether a deduped planned texture may serve a binding
/// filtering as `linear` asks: a nearest binding, or one
/// whose linear proof already ran, needs no device query;
/// a linear binding against an unproven entry runs that
/// one check and records it for the next repeat.
pub(crate) fn linear_proof_holds(
    device: &Device,
    planned: &mut PlannedTexture,
    format: vk::Format,
    linear: bool,
) -> bool {
    if !linear || planned.linear_proven {
        return true;
    }
    if !linear_filter_supported(device, format) {
        return false;
    }
    planned.linear_proven = true;
    true
}
