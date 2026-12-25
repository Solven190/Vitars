//! Judging a planned texture's mip chain: the RG32
//! respelling its linear ask needs, the guest's own
//! levels where the snapshot held them, and GPU
//! generation where the device can blit the chain.

use super::super::*;

/// The guest chain and GPU generation verdicts for
/// `shape`, respelling and downgrading it in place
/// where the format or the device cannot carry the
/// chain as declared.
pub(in super::super) fn judge_texture_mips(
    device: &Device,
    texture: &GxmTexture,
    shape: &mut TextureShape,
) -> (bool, bool) {
    // An RG32F binding respells as half float where
    // its linear ask needs it, the ask judged at the
    // declared levels: a mip-linear ask over a chain
    // the half lanes can generate and filter takes
    // them, where the exact lanes would keep one
    // level and step. The format keys the dedup and
    // the retained cache below, so a point binding of
    // the same texels keeps its own exact image beside
    // the half one.
    if texture.texel == TexelSeam::Rg32Float {
        (shape.format, shape.half_convert) =
            rg32_upload_format(texture_filter_linear(texture, shape.levels), |format| {
                device.format_features(format)
            });
    }
    // The guest's own levels, where the snapshot held
    // the whole declared chain, upload as written:
    // generating over them samples a chain the guest
    // never authored. Judged by level count and byte
    // length alone, so a cache hit never forces the
    // lazy decode to prove it.
    let guest_chain = guest_chain_selected(
        guest_levels_rule(),
        shape.levels,
        texture
            .guest_mips
            .as_ref()
            .map(|mips| (mips.levels, mips.bytes)),
        guest_mip_bytes(
            texture.width,
            texture.height,
            shape.levels,
            shape.bytes_per_texel,
            shape.faces,
        ),
    );
    // A chain the guest did not author is generated
    // on the GPU from level 0 where the device can
    // blit it. A float chain exists only that way or
    // as the guest's own - the CPU chain spells RGBA8
    // alone - so where neither holds, or the format's
    // image answer cannot carry the chain's levels
    // and layers, the float image keeps the one level
    // it always had instead of refusing a scene that
    // drew before the declaration was honoured.
    // Judged here, before the identity and cache keys
    // name the level count, so a downgraded binding
    // keys as the one-level image it uploads. RGBA8
    // keeps its CPU chain where the blit is missing.
    let mut generate_mips = shape.levels > 1
        && !guest_chain
        && mip_generation_supported(device.format_features(shape.format));
    if shape.levels > 1 && texture.texel != TexelSeam::Rgba8 {
        let flags = if shape.cube {
            vk::ImageCreateFlags::CUBE_COMPATIBLE
        } else {
            vk::ImageCreateFlags::empty()
        };
        let fits = (generate_mips || guest_chain)
            && device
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
            shape.levels = 1;
            generate_mips = false;
            // A half respelling the mip ask alone
            // forced buys nothing once the chain is
            // gone: the exact lanes stand again, rather
            // than point sampling narrower ones.
            if shape.half_convert && !texture_filter_linear(texture, 1) {
                shape.format = vk::Format::R32G32_SFLOAT;
                shape.half_convert = false;
            }
        }
    }
    (guest_chain, generate_mips)
}
