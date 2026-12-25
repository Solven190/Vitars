//! Sampling earlier targets under another descriptor, by
//! reconstructing the guest byte space they left behind.
//!
//! Each attachment readback is first encoded into its guest
//! format's own bytes at its guest pitch - the bytes the
//! hardware store would have left in memory - and the
//! surfaces are overlaid in pass order: a later surface
//! overwrites the tight-row bytes it wrote, and earlier
//! bytes remain everywhere else, in its pitch padding and
//! past its end alike. Each descriptor texel is then
//! decoded from the overlaid bytes under its own base
//! format and channel swizzle. Any spelling whose tight
//! rows the overlay covers is therefore exact: another
//! texel width, a byte offset into a surface, a swizzle, a
//! pitch of its own, the old view of an address a later
//! pass reformatted over only part of. A descriptor
//! starting at a surface's base or within the alias slack
//! past it keeps the spelling a single surface has always
//! had: bytes no surface wrote read zero where a surface's
//! pitch padding or the one guest row past its end puts
//! them. A descriptor starting further into a surface -
//! a sub-rectangle deep inside a large target - is exact
//! only where every tight row is a live surface's tight
//! row, with no zero grace: coverage itself is then the
//! witness that it names those surfaces and not a
//! recycled allocation beside them. A descriptor crossing
//! from the colour overlay into an earlier depth or
//! stencil plane reconstructs from the mixed byte space
//! instead: every writer in pass order, the latest write
//! of each byte answering it, plane guest bytes injected
//! where the plane wrote last within a small cap. What
//! refuses is a spelling the byte space cannot honour: a
//! compressed, planar or paletted payload, a cube, a
//! non-identity raw plan, a tight row the applicable
//! coverage does not cover, or a format at either end
//! with no established layout.
//!
//! The encode mirrors the core writeback's row encoders
//! where they exist and is the inverse of the core texture
//! decoder elsewhere, so a target sampled through the
//! texture form of its own colour format reads back the
//! colour that was rendered, quantised to that format.

use vitars_platform::gpu::{GxmTexture, TexelSeam};

use super::overlay_rows::overlay_guest_rows;
use super::target_encode::decode_is_identity;
use super::target_spelling::*;
use super::target_texel_decode::{decode_snorm8_rows, decode_wide_descriptor_texel};
use super::texel_decode::*;

/// How far past a target's base a sampled texture may start
/// and still take the zero grace, matching the wgpu chain's
/// alias slack: one row of the widest panel, far short of
/// the next surface a title allocates. Past it, tight-row
/// coverage alone answers.
pub(super) const TARGET_SAMPLE_SLACK: u32 = 4096;

/// The largest descriptor image reconstruction will build,
/// the planning arena's own budget: past it the scene
/// refuses whole rather than allocating first.
pub(super) const TARGET_SAMPLE_MAX_BYTES: u64 = 512 * 1024 * 1024;

/// A zeroed buffer of `bytes`, or `None` when the
/// allocation cannot be made: a descriptor at the byte
/// budget refuses whole rather than aborting the process.
pub(super) fn zeroed(bytes: usize) -> Option<Vec<u8>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(bytes).ok()?;
    buffer.resize(bytes, 0);
    Some(buffer)
}

/// The descriptor's image reconstructed from the overlay of
/// the surfaces' readbacks, in pass order: the guest rows
/// decoded under the descriptor's own format and swizzle.
/// A float descriptor on the byte seam decodes to half
/// texels instead (eight bytes a texel, the
/// `Rgba16Float` seam the caller substitutes), so HDR
/// and small lanes survive; gamma is a byte spelling and
/// does not darken them.
pub(super) fn overlay_sample_bytes(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<Vec<u8>> {
    let (guest_rows, desc_bpp) = overlay_guest_rows(texture, surfaces)?;
    decode_guest_rows(texture, guest_rows, desc_bpp)
}

/// Guest rows decoded under the descriptor's own format
/// and swizzle, to the seam the caller substitutes.
pub(super) fn decode_guest_rows(
    texture: &GxmTexture,
    guest_rows: Vec<u8>,
    desc_bpp: usize,
) -> Option<Vec<u8>> {
    if decode_is_identity(texture) {
        return Some(guest_rows);
    }
    let sel = selector(texture);
    // A wide descriptor spells half texels on either
    // seam: the byte seam substitutes them, the half
    // seam already holds them.
    if descriptor_is_wide(texture.base_format)
        && matches!(texture.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
    {
        let mut out = zeroed(texture.width as usize * texture.height as usize * 8)?;
        if !decode_snorm8_rows(texture.base_format, sel, &guest_rows, desc_bpp, &mut out) {
            for (texel, dst) in guest_rows
                .chunks_exact(desc_bpp)
                .zip(out.chunks_exact_mut(8))
            {
                let lanes = decode_wide_descriptor_texel(texture.base_format, sel, texel);
                for (lane, dst) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
                    dst.copy_from_slice(&lane.to_le_bytes());
                }
            }
        }
        return Some(out);
    }
    let seam_bpp = texture.texel.bytes_per_texel();
    let mut out = zeroed(texture.width as usize * texture.height as usize * seam_bpp)?;
    for (texel, dst) in guest_rows
        .chunks_exact(desc_bpp)
        .zip(out.chunks_exact_mut(seam_bpp))
    {
        decode_texel(texture.base_format, sel, texture.texel, texel, dst);
    }
    Some(out)
}

/// The descriptor's image reconstructed from one target's
/// rendered readback: the overlay of one surface.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn target_sample_bytes(
    texture: &GxmTexture,
    addr: u32,
    width: u32,
    height: u32,
    stride_px: u32,
    format: u32,
    gamma: bool,
    readback: &[u8],
) -> Option<Vec<u8>> {
    overlay_sample_bytes(
        texture,
        &[(
            TargetSurface {
                addr,
                width,
                height,
                stride_px,
                format,
                gamma,
            },
            readback,
        )],
    )
}
