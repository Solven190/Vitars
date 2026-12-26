//! Guest rows decoded under a descriptor's own format
//! and swizzle, to the seam the caller substitutes.

use vitars_platform::gpu::{GxmTexture, TexelSeam};

use super::target_encode::decode_is_identity;
use super::target_sample_budget::filled;
use super::target_spelling::{descriptor_is_wide, selector};
use super::target_texel_decode::{
    decode_float_rows, decode_snorm8_rows, decode_wide_descriptor_texel,
};
use super::texture::texel_decode::decode_texel;

/// Guest rows decoded under the descriptor's own format
/// and swizzle, to the seam the caller substitutes. The
/// overlay paint sizes the guest rows to the descriptor
/// whole, so the decode writes every output texel and
/// the surface lands in a filled buffer with no zero
/// pass under bytes it replaces; a row set short of the
/// descriptor still reads its missing texels as zero,
/// as the zeroed buffer spelled them. The extent
/// multiply is plain: the overlay judgement already
/// bounded the descriptor's seam bytes to the
/// reconstruction budget, and the wide spelling at
/// eight bytes a texel sits within twice it.
pub(super) fn decode_guest_rows(
    texture: &GxmTexture,
    guest_rows: Vec<u8>,
    desc_bpp: usize,
) -> Option<Vec<u8>> {
    if decode_is_identity(texture) {
        return Some(guest_rows);
    }
    let sel = selector(texture);
    let texels = texture.width as usize * texture.height as usize;
    let written = (guest_rows.len() / desc_bpp).min(texels);
    // A wide descriptor spells half texels on either
    // seam: the byte seam substitutes them, the half
    // seam already holds them.
    if descriptor_is_wide(texture.base_format)
        && matches!(texture.texel, TexelSeam::Rgba8 | TexelSeam::Rgba16Float)
    {
        // SAFETY: the row and texel decodes write each
        // written texel whole and read none of `out`;
        // the tail past them is zeroed in the fill.
        return unsafe {
            filled(texels * 8, |out| {
                // The packed-float bases decode a row set
                // at a time, as the seed beside this path
                // spells them: the texel decode re-judged
                // the base and fetched the S8 table a
                // texel, pricing every texel of a float
                // surface's reconstruction.
                if !decode_float_rows(texture.base_format, sel, &guest_rows, desc_bpp, out)
                    && !decode_snorm8_rows(texture.base_format, sel, &guest_rows, desc_bpp, out)
                {
                    for (texel, dst) in guest_rows
                        .chunks_exact(desc_bpp)
                        .zip(out.chunks_exact_mut(8))
                    {
                        let lanes =
                            decode_wide_descriptor_texel(texture.base_format, sel, texel);
                        let packed = u64::from(lanes[0])
                            | u64::from(lanes[1]) << 16
                            | u64::from(lanes[2]) << 32
                            | u64::from(lanes[3]) << 48;
                        dst.copy_from_slice(&packed.to_le_bytes());
                    }
                }
                out[written * 8..].fill(0);
            })
        };
    }
    let seam_bpp = texture.texel.bytes_per_texel();
    // SAFETY: `decode_texel` writes each written texel
    // whole and reads none of `out`; the tail past them
    // is zeroed in the fill.
    unsafe {
        filled(texels * seam_bpp, |out| {
            for (texel, dst) in guest_rows
                .chunks_exact(desc_bpp)
                .zip(out.chunks_exact_mut(seam_bpp))
            {
                decode_texel(texture.base_format, sel, texture.texel, texel, dst);
            }
            out[written * seam_bpp..].fill(0);
        })
    }
}
