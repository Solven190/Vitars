//! Seeding a target's starting attachment bytes from the
//! overlay of the standing surfaces' readbacks.

use vitars_platform::gpu::{GxmTexture, RttTarget};

use super::draw_state::ColourKind;
use super::msaa_raw::stored_extent;
use super::overlay_cover::OverlayVerdict;
use super::overlay_rows::overlay_guest_rows_judged;
#[cfg(test)]
use super::target_descriptor::target_descriptor;
use super::target_sample::overlay_sample_bytes_judged;
use super::target_sample_budget::filled;
use super::target_spelling::{TargetSurface, descriptor_is_wide, selector};
use super::target_texel_decode::{decode_float_rows, decode_float_texel};
use super::texture::texel_decode::decode_rgba8;

/// `target`'s starting attachment bytes reconstructed
/// from the overlay of the standing surfaces' readbacks:
/// what the tiler's load of the surface contents holds,
/// in the attachment layout a CPU seed uploads. Byte and
/// raw64 targets take the overlay decode whole - a raw64
/// seed is the guest words themselves, unpermuted, as
/// its encode spells them. A float target decodes its
/// guest texels to halves instead of through the byte
/// seam, so HDR lanes survive the seed and an unstored
/// alpha lane carries one, as a CPU readback does; the
/// GPU alpha fix only fires on a GPU seed. The overlay
/// paint sizes the guest rows to the stored extent
/// whole, so each seed decode writes every attachment
/// texel and lands in a filled buffer with no zero pass
/// under bytes it replaces; a row set short of the
/// extent still reads its missing texels as zero, as
/// the zeroed buffer spelled them. The extent multiply
/// is plain: the overlay judgement already bounded the
/// descriptor's seam bytes to the reconstruction
/// budget, and the float seed at eight bytes a texel
/// sits within twice it.
#[cfg(test)]
pub(super) fn overlay_seed_bytes(
    target: &RttTarget,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<Vec<u8>> {
    let descriptor = target_descriptor(target)?;
    overlay_seed_bytes_judged(
        target,
        &descriptor,
        surfaces,
        &mut OverlayVerdict::default(),
    )
}

/// The seed bytes painting under the pass start's
/// carried verdict and descriptor: the shape its
/// exact judgement spelled over that descriptor and
/// these surfaces in this order, where a seed stage
/// spelled it. The raw64 swizzle zeroing below
/// names no shape field a spelled verdict read -
/// past the exact judgement that admitted the seed,
/// its selector is already the one the shape judged
/// - so the judged shape stands whole, and the
/// zeroing rides a copy of the carried descriptor
/// rather than a fresh derivation of it.
pub(super) fn overlay_seed_bytes_judged(
    target: &RttTarget,
    descriptor: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    verdict: &mut OverlayVerdict,
) -> Option<Vec<u8>> {
    let kind = ColourKind::of(target);
    let raw_descriptor;
    let descriptor = if kind == ColourKind::Raw64 {
        raw_descriptor = GxmTexture {
            swizzle: 0,
            ..descriptor.clone()
        };
        &raw_descriptor
    } else {
        descriptor
    };
    let (stored_width, stored_height) = stored_extent(target);
    if kind != ColourKind::Float16 {
        // A wide descriptor over a byte attachment seeds
        // the attachment's bytes, not the half texels a
        // sample of it reads: decode the guest rows to
        // the byte seam the attachment holds.
        if descriptor_is_wide(descriptor.base_format) {
            let (guest_rows, desc_bpp) = overlay_guest_rows_judged(descriptor, surfaces, verdict)?;
            let texels = stored_width as usize * stored_height as usize;
            let written = (guest_rows.len() / desc_bpp).min(texels);
            // SAFETY: the decode writes each written
            // texel whole and reads none of `out`; the
            // tail past them is zeroed in the fill.
            let out = unsafe {
                filled(texels * 4, |out| {
                    for (guest, at) in guest_rows
                        .chunks_exact(desc_bpp)
                        .zip(out.chunks_exact_mut(4))
                    {
                        at.copy_from_slice(&decode_rgba8(
                            descriptor.base_format,
                            selector(descriptor),
                            guest,
                        ));
                    }
                    out[written * 4..].fill(0);
                })?
            };
            return (out.len() as u64 == kind.readback_size(stored_width, stored_height))
                .then_some(out);
        }
        let bytes = overlay_sample_bytes_judged(descriptor, surfaces, verdict)?;
        return (bytes.len() as u64 == kind.readback_size(stored_width, stored_height))
            .then_some(bytes);
    }
    let (guest_rows, desc_bpp) = overlay_guest_rows_judged(descriptor, surfaces, verdict)?;
    let texels = stored_width as usize * stored_height as usize;
    let written = (guest_rows.len() / desc_bpp).min(texels);
    let mut refused = false;
    // SAFETY: the row and texel decodes write each
    // written texel whole and read none of `out`; a
    // texel no float base spells is zeroed and refused
    // below, and the tail past them is zeroed in the
    // fill.
    let mut out = unsafe {
        filled(texels * kind.bytes_per_texel(), |out| {
            if !decode_float_rows(
                descriptor.base_format,
                selector(descriptor),
                &guest_rows,
                desc_bpp,
                out,
            ) {
                for (guest, at) in guest_rows
                    .chunks_exact(desc_bpp)
                    .zip(out.chunks_exact_mut(kind.bytes_per_texel()))
                {
                    match decode_float_texel(descriptor.base_format, selector(descriptor), guest)
                    {
                        Some(lanes) => {
                            let packed = u64::from(lanes[0])
                                | u64::from(lanes[1]) << 16
                                | u64::from(lanes[2]) << 32
                                | u64::from(lanes[3]) << 48;
                            at.copy_from_slice(&packed.to_le_bytes());
                        }
                        None => {
                            refused = true;
                            at.fill(0);
                        }
                    }
                }
            }
            out[written * kind.bytes_per_texel()..].fill(0);
        })?
    };
    if refused {
        return None;
    }
    super::retained_colour::fix_alpha_not_stored(target.format, &mut out);
    Some(out)
}
