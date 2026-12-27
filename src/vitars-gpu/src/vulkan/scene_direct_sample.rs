//! Whether a descriptor names a retained surface so
//! exactly that its GPU image binds as the texture
//! whole, with no conversion or reconstruction.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_draw_shape::encode_is_identity;
use super::scene_draw_shape::surface_kind;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::surface_pitch_px;
use super::scene_target_encode::decode_is_identity;
use super::scene_target_encode::raw_payload_is_identity;
use super::scene_target_spelling::descriptor_supported;
use super::scene_target_spelling::guest_bytes_per_pixel;
use super::scene_target_spelling::selector;
use super::translate::ColourKind;
use crate::gxm::float_guest_chain_present;
use crate::gxm::mips_for_texture;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::TexelSeam;

/// Whether `texture` names `surface` so exactly that the
/// retained GPU image binds as the texture whole: same
/// base, extent and pitch, one face and no generated mip
/// chain, and a spelling whose lanes are the
/// attachment's own. That is the surface sampled in its
/// own texture form under the selector it was written
/// with - encode and decode cancel lane for lane - for
/// the four-lane byte and raw64 identities and for the
/// packed-float surfaces the RGBA16F attachment holds:
/// U2F10F10F10, F11F11F10 and SE5M9M9M9, the last two
/// through the alpha-one view their missing lane owes.
/// It is also the byte reinterpretation the identity
/// encode/decode pair spells. Anything else - a crossed
/// spelling, a selector the surface was not written
/// under, gamma on a float surface, a signed or
/// fewer-lane form whose routing no view here spells -
/// keeps the exact conversion or reconstruction
/// fallback, named in the surface diagnostic, rather
/// than binding a texel the guest would not read.
pub(crate) fn direct_sample(texture: &GxmTexture, surface: &TargetSurface) -> bool {
    let kind = surface_kind(surface);
    let (own_format, own_exact) =
        vitars_platform::gpu::color_format_to_texture_format(surface.format);
    let own_spelling = own_exact
        && own_format >> 24 == texture.base_format
        && (own_format >> 12) & 0x7 == selector(texture);
    let lanes_are_the_attachments = match kind {
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            (own_spelling && surface.format & 0xF180_0000 == 0)
                || (decode_is_identity(texture) && encode_is_identity(kind, surface.format))
        }
        ColourKind::Float16 => {
            own_spelling
                && !texture.gamma
                && !surface.gamma
                && matches!(
                    (surface.format & 0xff80_0000, texture.base_format),
                    (0x4100_0000, 0x9a) | (0x2100_0000, 0x1a) | (0x3100_0000, 0x19)
                )
        }
        // A raw64 surface sampled in its own word spelling
        // binds through a reinterpretation view of the same
        // texels: four halves for F16F16F16F16, two floats
        // for F32F32.
        ColourKind::Raw64 => {
            own_spelling
                && texture.gamma == surface.gamma
                && matches!(
                    (
                        surface.format & 0xff80_0000,
                        texture.base_format,
                        texture.texel
                    ),
                    (0x0100_0000, 0x1b, TexelSeam::Rgba16Float)
                        | (0x1100_0000, 0x1e, TexelSeam::Rg32Float)
                )
        }
    };
    lanes_are_the_attachments
        && texture.data_addr == surface.addr
        && texture.width == surface.width
        && texture.height == surface.height
        && texture.faces == 1
        && texture.compressed.is_none()
        && texture.planar_yuv.is_none()
        && raw_payload_is_identity(texture)
        && descriptor_supported(texture)
        // A byte surface sampled across gamma binds the
        // opposite view of the same texels, so gamma alone
        // never forces a materialisation.
        && (matches!(kind, ColourKind::Unorm8 | ColourKind::Srgb8)
            || texture.gamma == surface.gamma)
        && !mips_for_texture(texture)
        && !float_guest_chain_present(texture)
        && guest_bytes_per_pixel(surface.format).is_some_and(|bpp| {
            texture.row_bytes as u64
                == surface_pitch_px(surface) as u64 * bpp as u64
        })
}
