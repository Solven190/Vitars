//! Whether the overlay of earlier surfaces covers a
//! descriptor exactly: its shape, row intervals and the
//! one coverage judgement every consumer shares.

use super::*;

/// The most row intervals one reconstruction will walk,
/// descriptor and surfaces together: past it the scene
/// refuses whole rather than enumerating first, as past
/// the byte budget above.
pub(super) const TARGET_SAMPLE_MAX_INTERVALS: usize = 1 << 20;

/// A surface's guest geometry, when its format has an
/// established layout the attachment encodes into.
pub(super) struct SurfaceGeometry {
    pub(super) surface: TargetSurface,
    pub(super) kind: ColourKind,
    pub(super) guest_bpp: usize,
    pub(super) pitch: u128,
    pub(super) tight: u128,
}

impl SurfaceGeometry {
    pub(super) fn new(surface: TargetSurface) -> Option<Self> {
        let kind = kind_of(
            surface.addr,
            surface.width,
            surface.height,
            surface.stride_px,
            surface.format,
            surface.gamma,
        );
        let guest_bpp = guest_bytes_per_pixel(surface.format)?;
        if surface.width == 0 || surface.height == 0 || !encode_supported(kind, surface.format) {
            return None;
        }
        Some(Self {
            surface,
            kind,
            guest_bpp,
            pitch: surface.stride_px.max(surface.width) as u128 * guest_bpp as u128,
            tight: surface.width as u128 * guest_bpp as u128,
        })
    }

    pub(super) fn span(&self) -> u128 {
        self.pitch * self.surface.height as u128
    }
}

/// The descriptor's tight rows and the surfaces' geometry,
/// when the descriptor is a spelling reconstruction can
/// honour at all. Coverage is judged separately. Written
/// guest bytes do not refuse: the surfaces are ones an
/// earlier pass in this chain rendered, so the chain
/// proves which surface the address names and the guest
/// bytes are a previous frame's writeback, stale by
/// construction. A sample only a retained surface answers
/// still needs the unwritten witness, and its caller
/// enforces it, so a recycled allocation the guest wrote
/// is never claimed for that surface.
pub(super) struct OverlayShape {
    pub(super) desc_bpp: usize,
    pub(super) rows: Vec<(u128, u128, u32)>,
    pub(super) geometries: Vec<Option<SurfaceGeometry>>,
    /// Starts at a surface's base or within the alias
    /// slack past it, so the zero grace applies. Past the
    /// slack only tight-row coverage answers.
    pub(super) anchored: bool,
}

pub(super) fn overlay_shape(texture: &GxmTexture, surfaces: &[TargetSurface]) -> Option<OverlayShape> {
    let desc_bpp = descriptor_bytes(texture.base_format)?;
    let tight_row = texture.width as u128 * desc_bpp as u128;
    if texture.width == 0
        || texture.height == 0
        || texture.faces != 1
        || texture.compressed.is_some()
        || texture.planar_yuv.is_some()
        || !raw_payload_is_identity(texture)
        || !descriptor_supported(texture)
        || (texture.row_bytes as u128) < tight_row
        || texture.width as u128 * texture.height as u128 * texture.texel.bytes_per_texel() as u128
            > TARGET_SAMPLE_MAX_BYTES as u128
        || texture.height as usize > TARGET_SAMPLE_MAX_INTERVALS
    {
        return None;
    }
    let geometries: Vec<Option<SurfaceGeometry>> =
        surfaces.iter().map(|surface| SurfaceGeometry::new(*surface)).collect();
    // The descriptor starts at a surface's base or within
    // the alias slack past it, the witness that it names
    // that allocation and not a recycled one beside it.
    // Further in, tight-row coverage is the witness, and
    // the coverage judgement applies no zero grace.
    let anchored = geometries.iter().flatten().any(|geometry| {
        texture.data_addr >= geometry.surface.addr
            && texture.data_addr - geometry.surface.addr <= TARGET_SAMPLE_SLACK
    });
    let rows = (0..texture.height)
        .map(|y| {
            let start = texture.data_addr as u128 + y as u128 * texture.row_bytes as u128;
            (start, start + tight_row, y)
        })
        .collect();
    Some(OverlayShape {
        desc_bpp,
        rows,
        geometries,
        anchored,
    })
}

/// The row intervals of one pitched surface intersecting
/// `[lo, hi)`, as `(start, end, row)`, or `None` past the
/// interval budget. Only rows the span can touch are
/// enumerated, however tall the surface declares itself.
pub(super) fn row_intervals(
    base: u128,
    pitch: u128,
    width: u128,
    height: u32,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<Vec<(u128, u128, u32)>> {
    if width == 0 || pitch == 0 || height == 0 || hi <= base {
        return Some(Vec::new());
    }
    let first = lo.saturating_sub(base + width - 1) / pitch;
    let end = (((hi - 1 - base) / pitch) + 1).min(height as u128);
    if end <= first {
        return Some(Vec::new());
    }
    let count = usize::try_from(end - first).ok()?;
    *budget = budget.checked_sub(count)?;
    let mut intervals = Vec::with_capacity(count);
    for y in first..end {
        let start = base + y * pitch;
        if start < hi && start + width > lo {
            intervals.push((start, start + width, y as u32));
        }
    }
    Some(intervals)
}

/// Whether two sorted row-interval lists share a byte.
pub(super) fn intervals_intersect(a: &[(u128, u128, u32)], b: &[(u128, u128, u32)]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].0 < b[j].1 && b[j].0 < a[i].1 {
            return true;
        }
        if a[i].1 <= b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// One surface's tight-row intervals over the descriptor's
/// span. A surface with no established layout is priced at
/// four bytes a pixel, as the chain prices its range, so
/// its rows still claim the bytes it may have written.
pub(super) fn tight_intervals(
    surface: &TargetSurface,
    geometry: Option<&SurfaceGeometry>,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<Vec<(u128, u128, u32)>> {
    let (pitch, tight) = match geometry {
        Some(geometry) => (geometry.pitch, geometry.tight),
        None => {
            let bpp = guest_bytes_per_pixel(surface.format).unwrap_or(4) as u128;
            (
                surface.stride_px.max(surface.width) as u128 * bpp,
                surface.width as u128 * bpp,
            )
        }
    };
    row_intervals(surface.addr as u128, pitch, tight, surface.height, lo, hi, budget)
}

/// Whether the overlay of `surfaces`, in pass order, covers
/// every tight row of `texture`: each byte is a surface's
/// tight-row byte, or - only for a slack-anchored
/// descriptor - zero in a surface's pitch padding or the
/// one guest row past its end. A surface whose layout
/// reconstruction cannot encode refuses the spelling when
/// its rows touch the descriptor's, whatever covers the
/// rest: those bytes are its, in a form nothing here reads.
pub(super) fn overlay_covers(
    shape: &OverlayShape,
    surfaces: &[TargetSurface],
    extra: &[(u128, u128)],
) -> bool {
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    let mut covered: Vec<(u128, u128)> = Vec::new();
    for (surface, geometry) in surfaces.iter().zip(&shape.geometries) {
        let Some(tight) = tight_intervals(surface, geometry.as_ref(), lo, hi, &mut budget) else {
            return false;
        };
        if geometry.is_none() {
            if intervals_intersect(&tight, &shape.rows) {
                return false;
            }
            continue;
        }
        let geometry = geometry.as_ref().expect("checked");
        covered.extend(tight.iter().map(|&(start, end, _)| (start, end)));
        if !shape.anchored {
            continue;
        }
        // The zero grace: pitch padding, and one guest row
        // past the surface's end.
        if geometry.pitch > geometry.tight {
            let Some(padding) = row_intervals(
                surface.addr as u128 + geometry.tight,
                geometry.pitch,
                geometry.pitch - geometry.tight,
                surface.height,
                lo,
                hi,
                &mut budget,
            ) else {
                return false;
            };
            covered.extend(padding.iter().map(|&(start, end, _)| (start, end)));
        }
        let past_end = surface.addr as u128 + geometry.span();
        if past_end < hi && past_end + geometry.pitch > lo {
            covered.push((past_end, past_end + geometry.pitch));
        }
    }
    // Bytes a plane writer wrote last and the mixed
    // reconstruction injects cover as tight rows do.
    covered.extend_from_slice(extra);
    covered.sort_unstable();
    let mut merged: Vec<(u128, u128)> = Vec::with_capacity(covered.len());
    for interval in covered {
        match merged.last_mut() {
            Some(last) if interval.0 <= last.1 => last.1 = last.1.max(interval.1),
            _ => merged.push(interval),
        }
    }
    let mut at = 0;
    shape.rows.iter().all(|&(start, end, _)| {
        while at < merged.len() && merged[at].1 <= start {
            at += 1;
        }
        at < merged.len() && merged[at].0 <= start && merged[at].1 >= end
    })
}

/// The descriptor's tight-row shape - tight width and
/// pitch - when its format is a byte space at all; a
/// format reconstruction cannot honour is priced at its
/// seam width, so a claim on its bytes is never
/// understated. Rows are spelled a row at a time by
/// [`descriptor_row`]: collecting them allocated a
/// vector sized by the descriptor's height a judgement,
/// and the judgements below walk them in order anyway.
fn descriptor_row_shape(texture: &GxmTexture) -> Option<(u128, u128)> {
    if texture.width == 0
        || texture.height == 0
        || texture.height as usize > TARGET_SAMPLE_MAX_INTERVALS
    {
        return None;
    }
    let tight = texture.width as u128
        * descriptor_bytes(texture.base_format).unwrap_or_else(|| texture.texel.bytes_per_texel())
            as u128;
    // The rows sit at the descriptor's own pitch, even a
    // pitch under the tight row: those are the bytes it
    // reads, overlapping or not.
    Some((tight, texture.row_bytes as u128))
}

/// Row `y` of the descriptor's tight rows, as
/// `(start, end, y)`.
fn descriptor_row(texture: &GxmTexture, tight: u128, pitch: u128, y: u32) -> (u128, u128, u32) {
    let start = texture.data_addr as u128 + y as u128 * pitch;
    (start, start + tight, y)
}

/// Whether the descriptor's tight rows share a byte with
/// `[addr, addr + bytes)`. A descriptor too tall to walk
/// answers yes: a claim is never waved through on size.
pub(super) fn descriptor_tight_intersects_range(
    texture: &GxmTexture,
    addr: u32,
    bytes: u64,
) -> bool {
    if addr == 0 || bytes == 0 {
        return false;
    }
    let Some((tight, pitch)) = descriptor_row_shape(texture) else {
        return texture.width > 0 && texture.height > 0;
    };
    let (lo, hi) = (addr as u128, addr as u128 + bytes as u128);
    (0..texture.height).any(|y| {
        let (start, end, _) = descriptor_row(texture, tight, pitch, y);
        start < hi && lo < end
    })
}

/// Whether a surface's tight rows share a byte with the
/// descriptor's tight rows. Both row lists are spelled
/// in order and merged a row at a time, as
/// [`intervals_intersect`] merges the collected lists:
/// neither side allocates a vector sized by its height.
pub(super) fn surface_tight_intersects_descriptor(
    texture: &GxmTexture,
    surface: &TargetSurface,
) -> bool {
    let Some((tight, pitch)) = descriptor_row_shape(texture) else {
        return texture.width > 0 && texture.height > 0;
    };
    let lo = descriptor_row(texture, tight, pitch, 0).0;
    let hi = descriptor_row(texture, tight, pitch, texture.height - 1).1;
    let geometry = SurfaceGeometry::new(*surface);
    // The surface's tight rows over the descriptor's
    // span, priced as `tight_intervals` prices them: a
    // surface with no established layout at four bytes a
    // pixel, and the same interval budget, past which
    // the answer is yes rather than a walk.
    let (surface_pitch, surface_tight) = match &geometry {
        Some(geometry) => (geometry.pitch, geometry.tight),
        None => {
            let bpp = guest_bytes_per_pixel(surface.format).unwrap_or(4) as u128;
            (
                surface.stride_px.max(surface.width) as u128 * bpp,
                surface.width as u128 * bpp,
            )
        }
    };
    let base = surface.addr as u128;
    if surface_tight == 0 || surface_pitch == 0 || surface.height == 0 || hi <= base {
        return false;
    }
    let first = lo.saturating_sub(base + surface_tight - 1) / surface_pitch;
    let end = (((hi - 1 - base) / surface_pitch) + 1).min(surface.height as u128);
    if end <= first {
        return false;
    }
    if end - first > TARGET_SAMPLE_MAX_INTERVALS as u128 {
        return true;
    }
    // The next surface row the span can touch, as
    // `row_intervals` filters them.
    let mut surface_y = first;
    let mut surface_row = loop {
        if surface_y >= end {
            return false;
        }
        let start = base + surface_y * surface_pitch;
        if start < hi && start + surface_tight > lo {
            break (start, start + surface_tight);
        }
        surface_y += 1;
    };
    let mut y = 0;
    loop {
        let (start, end_row, _) = descriptor_row(texture, tight, pitch, y);
        if surface_row.0 < end_row && start < surface_row.1 {
            return true;
        }
        if surface_row.1 <= end_row {
            surface_y += 1;
            surface_row = loop {
                if surface_y >= end {
                    return false;
                }
                let start = base + surface_y * surface_pitch;
                if start < hi && start + surface_tight > lo {
                    break (start, start + surface_tight);
                }
                surface_y += 1;
            };
        } else {
            y += 1;
            if y >= texture.height {
                return false;
            }
        }
    }
}

/// The one overlay judgement every consumer shares: the
/// descriptor's shape where the overlay of `surfaces`
/// covers it exactly - slack-anchored with the zero
/// grace, or far with tight rows alone - and `None`
/// where it does not. The exact predicate, the byte
/// reconstruction and the byte-view copies all answer
/// through here, so no path can claim a spelling another
/// refuses.
pub(super) fn overlay_judged(texture: &GxmTexture, surfaces: &[TargetSurface]) -> Option<OverlayShape> {
    let shape = overlay_shape(texture, surfaces)?;
    overlay_covers(&shape, surfaces, &[]).then_some(shape)
}

/// Whether a texture naming earlier targets' bytes reads
/// them exactly under its own descriptor, by the overlay
/// above. Levels and gamma are the binding's sampler state
/// and stay the binding's, as they do for an ordinary
/// texture here.
pub(super) fn exact_overlay_sample(texture: &GxmTexture, surfaces: &[TargetSurface]) -> bool {
    overlay_judged(texture, surfaces).is_some()
}
