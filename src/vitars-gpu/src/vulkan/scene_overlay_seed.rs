//! The CPU seed bytes an overlay of earlier surfaces spells. Recorded split of `scene.rs` (the restructure's seed sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_draw_shape::encode_is_identity;
use super::scene_overlay_cover::OverlayShape;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::TARGET_SAMPLE_MAX_INTERVALS;
use super::scene_overlay_cover::intervals_intersect;
use super::scene_overlay_cover::tight_intervals;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::stored_extent;
use super::scene_target_encode::encode_guest_rows;
use super::scene_target_encode::encode_guest_texels;
use super::scene_target_spelling::descriptor_is_wide;
use super::scene_target_spelling::fill_scratch;
use super::scene_target_spelling::filled;
use super::scene_target_spelling::selector;
use super::scene_target_spelling::target_descriptor;
use super::scene_target_spelling::zeroed;
use super::scene_target_texel_decode::decode_float_rows;
use super::scene_target_texel_decode::decode_float_texel;
use super::scene_texel_spelling::decode_guest_rows;
use super::scene_texel_spelling::decode_rgba8;
use super::translate::ColourKind;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RttTarget;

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
pub(crate) fn overlay_seed_bytes(
    target: &RttTarget,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<Vec<u8>> {
    overlay_seed_bytes_judged(target, surfaces, &mut OverlayVerdict::default())
}

/// The seed bytes painting under the pass start's
/// carried verdict: the shape its exact judgement
/// spelled over the target descriptor and these
/// surfaces in this order, where a seed stage spelled
/// it. The raw64 swizzle zeroing below names no shape
/// field a spelled verdict read - past the exact
/// judgement that admitted the seed, its selector is
/// already the one the shape judged - so the judged
/// shape stands whole.
pub(crate) fn overlay_seed_bytes_judged(
    target: &RttTarget,
    surfaces: &[(TargetSurface, &[u8])],
    verdict: &mut OverlayVerdict,
) -> Option<Vec<u8>> {
    let mut descriptor = target_descriptor(target)?;
    let kind = ColourKind::of(target);
    if kind == ColourKind::Raw64 {
        descriptor.swizzle = 0;
    }
    let (stored_width, stored_height) = stored_extent(target);
    if kind != ColourKind::Float16 {
        // A wide descriptor over a byte attachment seeds
        // the attachment's bytes, not the half texels a
        // sample of it reads: decode the guest rows to
        // the byte seam the attachment holds.
        if descriptor_is_wide(descriptor.base_format) {
            let (guest_rows, desc_bpp) = overlay_guest_rows_judged(&descriptor, surfaces, verdict)?;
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
                            selector(&descriptor),
                            guest,
                        ));
                    }
                    out[written * 4..].fill(0);
                })?
            };
            return (out.len() as u64 == kind.readback_size(stored_width, stored_height))
                .then_some(out);
        }
        let bytes = overlay_sample_bytes_judged(&descriptor, surfaces, verdict)?;
        return (bytes.len() as u64 == kind.readback_size(stored_width, stored_height))
            .then_some(bytes);
    }
    let (guest_rows, desc_bpp) = overlay_guest_rows_judged(&descriptor, surfaces, verdict)?;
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
                selector(&descriptor),
                &guest_rows,
                desc_bpp,
                out,
            ) {
                for (guest, at) in guest_rows
                    .chunks_exact(desc_bpp)
                    .zip(out.chunks_exact_mut(kind.bytes_per_texel()))
                {
                    match decode_float_texel(descriptor.base_format, selector(&descriptor), guest) {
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
    crate::vulkan::scene_plan_surface::fix_alpha_not_stored(target.format, &mut out);
    Some(out)
}

/// The descriptor's tight guest rows reconstructed from
/// the overlay of the surfaces' readbacks, in pass order,
/// with the descriptor's guest bytes a texel, painting
/// under the judgement's carried verdict: the shape its
/// covers judgement spelled, where an earlier stage
/// spelled it, and the one spelling where none did. The
/// surfaces stand in the order the verdict judged.
/// `None` when the spelling is not exact or a readback
/// a tight row touches is not its surface's tight image.
/// The shared judgement decides exactness, as everywhere.
pub(crate) fn overlay_guest_rows_judged(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    verdict: &mut OverlayVerdict,
) -> Option<(Vec<u8>, usize)> {
    let geometries: Vec<TargetSurface> = surfaces.iter().map(|(surface, _)| *surface).collect();
    let shape = verdict.judged_shape(texture, &geometries)?;
    paint_guest_rows(texture, surfaces, shape)
}

/// The descriptor's guest rows painted from the
/// surfaces' readbacks in pass order under a judged
/// shape: tight rows land where they sit in guest
/// memory, and bytes no surface wrote stay zero, as the
/// grace spells them.
pub(crate) fn paint_guest_rows(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    shape: &OverlayShape,
) -> Option<(Vec<u8>, usize)> {
    let desc_tight = texture.width as usize * shape.desc_bpp;
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    // One surface whose tight rows are the descriptor's
    // rows byte for byte: its encoded rows are the guest
    // rows whole, with no zeroed buffer or paint copy
    // between them. The interval equality is the proof;
    // any grace byte or drift keeps the paint below.
    if let [(surface, readback)] = surfaces
        && let [Some(geometry)] = &shape.geometries[..]
        && desc_tight == surface.width as usize * geometry.guest_bpp
        && surface.height == texture.height
        && readback.len() as u128
            == surface.width as u128
                * surface.height as u128
                * geometry.kind.bytes_per_texel() as u128
        && tight_intervals(surface, Some(geometry), lo, hi, &mut budget)
            .is_some_and(|tight| tight == shape.rows)
    {
        let guest_rows = if encode_is_identity(geometry.kind, surface.format) {
            readback.to_vec()
        } else {
            encode_guest_rows(
                geometry.kind,
                surface.format,
                surface.width,
                surface.height,
                readback,
            )?
        };
        return Some((guest_rows, shape.desc_bpp));
    }
    let mut guest_rows = zeroed(desc_tight.checked_mul(texture.height as usize)?)?;
    // The encoded span scratch, reused a span at a time.
    let mut scratch: Vec<u8> = Vec::new();
    // Paint in pass order: each surface's tight rows land
    // where they sit in guest memory, overwriting what an
    // earlier surface left there and nothing else.
    for ((surface, readback), geometry) in surfaces.iter().zip(&shape.geometries) {
        let tight = tight_intervals(surface, geometry.as_ref(), lo, hi, &mut budget)?;
        if !intervals_intersect(&tight, &shape.rows) {
            continue;
        }
        let geometry = geometry.as_ref()?;
        if readback.len() as u128
            != surface.width as u128
                * surface.height as u128
                * geometry.kind.bytes_per_texel() as u128
        {
            return None;
        }
        // Where the encode is the identity byte layout the
        // readback already is the guest tight rows.
        let identity = encode_is_identity(geometry.kind, surface.format);
        let guest_tight = surface.width as usize * geometry.guest_bpp;
        let (mut i, mut j) = (0, 0);
        while i < tight.len() && j < shape.rows.len() {
            let (start, end) = (
                tight[i].0.max(shape.rows[j].0),
                tight[i].1.min(shape.rows[j].1),
            );
            if start < end {
                let len = usize::try_from(end - start).ok()?;
                let src =
                    tight[i].2 as usize * guest_tight + usize::try_from(start - tight[i].0).ok()?;
                let dst = shape.rows[j].2 as usize * desc_tight
                    + usize::try_from(start - shape.rows[j].0).ok()?;
                if identity {
                    guest_rows[dst..dst + len].copy_from_slice(&readback[src..src + len]);
                } else {
                    // Encode only the texels this span
                    // touches, edge texels whole into the
                    // scratch so bytes outside the span keep
                    // what an earlier surface painted: a
                    // window of a surface paid the whole
                    // surface's encode before, however
                    // little of it the descriptor read.
                    let first = src / geometry.guest_bpp;
                    let last = (src + len - 1) / geometry.guest_bpp;
                    let texels = last - first + 1;
                    let seam = geometry.kind.bytes_per_texel();
                    // The geometry judgement admitted only
                    // a supported spelling, the readback
                    // judgement above sized it whole, and
                    // the span names whole texels of it:
                    // the encode writes every scratch byte
                    // and reads none, so the scratch fills
                    // unzeroed and keeps its widest span.
                    // SAFETY: that whole-chunk write, as
                    // the filled guest rows spell it.
                    unsafe {
                        fill_scratch(
                            &mut scratch,
                            texels.checked_mul(geometry.guest_bpp)?,
                            |out| {
                                encode_guest_texels(
                                    geometry.kind,
                                    surface.format,
                                    geometry.guest_bpp,
                                    &readback[first * seam..(last + 1) * seam],
                                    out,
                                );
                            },
                        )?;
                    }
                    let at = src - first * geometry.guest_bpp;
                    guest_rows[dst..dst + len].copy_from_slice(&scratch[at..at + len]);
                }
            }
            if tight[i].1 <= shape.rows[j].1 {
                i += 1;
            } else {
                j += 1;
            }
        }
    }
    Some((guest_rows, shape.desc_bpp))
}

/// The descriptor's image reconstructed from the overlay of
/// the surfaces' readbacks, in pass order: the guest rows
/// decoded under the descriptor's own format and swizzle.
/// A float descriptor on the byte seam decodes to half
/// texels instead (eight bytes a texel, the
/// `Rgba16Float` seam the caller substitutes), so HDR
/// and small lanes survive; gamma is a byte spelling and
/// does not darken them.
#[cfg(test)]
pub(crate) fn overlay_sample_bytes(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
) -> Option<Vec<u8>> {
    overlay_sample_bytes_judged(texture, surfaces, &mut OverlayVerdict::default())
}

/// The sample bytes under the judgement's
/// carried verdict, as [`overlay_guest_rows_judged`]
/// spells it.
pub(crate) fn overlay_sample_bytes_judged(
    texture: &GxmTexture,
    surfaces: &[(TargetSurface, &[u8])],
    verdict: &mut OverlayVerdict,
) -> Option<Vec<u8>> {
    let (guest_rows, desc_bpp) = overlay_guest_rows_judged(texture, surfaces, verdict)?;
    decode_guest_rows(texture, guest_rows, desc_bpp)
}

/// The descriptor's image reconstructed from one target's
/// rendered readback: the overlay of one surface.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn target_sample_bytes(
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
