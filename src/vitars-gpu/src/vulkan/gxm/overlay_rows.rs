//! Painting a descriptor's tight guest rows from the
//! overlay of earlier surfaces' readbacks, in pass
//! order: each surface's encoded tight rows land where
//! they sit in guest memory, and bytes no surface wrote
//! stay zero, as the grace spells them.

use vitars_platform::gpu::GxmTexture;

use super::overlay_cover::*;
use super::target_encode::{encode_guest_rows, encode_guest_texels};
use crate::vulkan::scene_draw_shape::encode_is_identity;
use super::target_sample_budget::{fill_scratch, zeroed};
use crate::vulkan::scene_plan_shape::TargetSurface;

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
pub(super) fn overlay_guest_rows_judged(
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
pub(super) fn paint_guest_rows(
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
            let (start, end) = (tight[i].0.max(shape.rows[j].0), tight[i].1.min(shape.rows[j].1));
            if start < end {
                let len = usize::try_from(end - start).ok()?;
                let src = tight[i].2 as usize * guest_tight
                    + usize::try_from(start - tight[i].0).ok()?;
                let dst = shape.rows[j].2 as usize * desc_tight
                    + usize::try_from(start - shape.rows[j].0).ok()?;
                if identity {
                    guest_rows[dst..dst + len]
                        .copy_from_slice(&readback[src..src + len]);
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
                    guest_rows[dst..dst + len]
                        .copy_from_slice(&scratch[at..at + len]);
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
