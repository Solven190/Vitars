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
        let kind = surface_kind(&surface);
        let guest_bpp = guest_bytes_per_pixel(surface.format)?;
        if surface.width == 0 || surface.height == 0 || !encode_supported(kind, surface.format) {
            return None;
        }
        Some(Self {
            surface,
            kind,
            guest_bpp,
            pitch: surface_pitch_px(&surface) as u128 * guest_bpp as u128,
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

/// The rows of one pitched surface the span `[lo, hi)`
/// can touch, as a row range, or `None` where no row
/// can touch it.
fn row_interval_range(
    base: u128,
    pitch: u128,
    width: u128,
    height: u32,
    lo: u128,
    hi: u128,
) -> Option<(u128, u128)> {
    if width == 0 || pitch == 0 || height == 0 || hi <= base {
        return None;
    }
    let first = lo.saturating_sub(base + width - 1) / pitch;
    let end = (((hi - 1 - base) / pitch) + 1).min(height as u128);
    (end > first).then_some((first, end))
}

/// Price the rows [`row_intervals`] would enumerate
/// against the interval budget, enumerating none of
/// them: the same count charged in the same order,
/// and the same refusal past the budget, for a caller
/// whose rows stand as the interval they tile.
fn charge_row_intervals(
    base: u128,
    pitch: u128,
    width: u128,
    height: u32,
    lo: u128,
    hi: u128,
    budget: &mut usize,
) -> Option<()> {
    if let Some((first, end)) = row_interval_range(base, pitch, width, height, lo, hi) {
        let count = usize::try_from(end - first).ok()?;
        *budget = budget.checked_sub(count)?;
    }
    Some(())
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
    charge_row_intervals(base, pitch, width, height, lo, hi, budget)?;
    let Some((first, end)) = row_interval_range(base, pitch, width, height, lo, hi) else {
        return Some(Vec::new());
    };
    let count = usize::try_from(end - first).ok()?;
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
                surface_pitch_px(surface) as u128 * bpp,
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
    note_covers_judged();
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    let mut covered: Vec<(u128, u128)> = Vec::new();
    for (surface, geometry) in surfaces.iter().zip(&shape.geometries) {
        let Some(geometry) = geometry else {
            let Some(tight) = tight_intervals(surface, None, lo, hi, &mut budget) else {
                return false;
            };
            if intervals_intersect(&tight, &shape.rows) {
                return false;
            }
            continue;
        };
        if shape.anchored || geometry.pitch == geometry.tight {
            // The rows tile the span whole: an anchored
            // surface's tight rows meet its pitch
            // padding row to row and the zero grace's
            // row past its end meets them, and a
            // surface pitched at its tight width tiles
            // with tight rows alone. The one interval
            // they tile covers a descriptor row exactly
            // where the enumerated rows did - a row
            // byte in it lies in the tiling row that
            // holds it, and that row meets the
            // descriptor's span - so the surface stands
            // as that interval, its rows priced against
            // the budget as enumerating them priced
            // them, in the same order.
            if charge_row_intervals(
                surface.addr as u128,
                geometry.pitch,
                geometry.tight,
                surface.height,
                lo,
                hi,
                &mut budget,
            )
            .is_none()
            {
                return false;
            }
            if shape.anchored && geometry.pitch > geometry.tight {
                // The zero grace's pitch padding.
                if charge_row_intervals(
                    surface.addr as u128 + geometry.tight,
                    geometry.pitch,
                    geometry.pitch - geometry.tight,
                    surface.height,
                    lo,
                    hi,
                    &mut budget,
                )
                .is_none()
                {
                    return false;
                }
            }
            let start = surface.addr as u128;
            let end = start
                + geometry.span()
                + if shape.anchored { geometry.pitch } else { 0 };
            if start < hi && end > lo {
                covered.push((start, end));
            }
            continue;
        }
        // Unanchored and pitched past the tight width:
        // the padding gaps refuse, so the tight rows
        // stand enumerated as they stood.
        let Some(tight) = tight_intervals(surface, Some(geometry), lo, hi, &mut budget) else {
            return false;
        };
        covered.extend(tight.iter().map(|&(start, end, _)| (start, end)));
    }
    // Bytes a plane writer wrote last and the mixed
    // reconstruction injects cover as tight rows do.
    covered.extend_from_slice(extra);
    note_covered_sorted(covered.len());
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
/// The rows are an arithmetic progression - row `y`
/// starts at the base plus `y` pitches and ends a tight
/// row later - so the rows meeting the range are one
/// row interval, priced whole: the first row ending
/// past the range's start and the last row starting
/// before its end, and no row is walked however tall
/// the descriptor or however many plane ranges a
/// judgement prices it against.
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
    let base = texture.data_addr as u128;
    if pitch == 0 {
        // Every row is the one row at the base.
        return base < hi && lo < base + tight;
    }
    // The last row starting before the range ends, and
    // the first row ending past the range starts: a row
    // meets the range exactly where the two bounds
    // leave a row between them, inside the height.
    if hi <= base {
        return false;
    }
    let last = ((hi - 1 - base) / pitch).min(texture.height as u128 - 1);
    let first = if lo < base + tight {
        0
    } else {
        (lo - tight - base) / pitch + 1
    };
    first <= last
}

// Descriptor tight rows a range judgement walked, for
// the count test: the rows are an arithmetic
// progression, so the judgement above prices the row
// range whole and walks none of them.
#[cfg(test)]
thread_local! {
    static TIGHT_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// The walk this counted is priced whole above; the
// counter stands so a walk returning fails the count
// test instead of re-pricing every plane range a row
// at a time.
#[cfg(test)]
#[allow(dead_code)]
fn note_tight_row_walked() {
    TIGHT_ROWS_WALKED.with(|walked| walked.set(walked.get() + 1));
}

#[cfg(test)]
pub(super) fn tight_rows_walked() -> usize {
    TIGHT_ROWS_WALKED.with(|walked| walked.get())
}

#[cfg(test)]
pub(super) fn reset_tight_rows_walked() {
    TIGHT_ROWS_WALKED.with(|walked| walked.set(0));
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
                surface_pitch_px(surface) as u128 * bpp,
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

// Covers judgements spelled, for the count test: one
// distinct judgement's stages - byte parts, decode
// parts, the exact overlay, the reconstruction -
// share one verdict, so the count a stage sequence
// spells is one, however many stages answer from it.
#[cfg(test)]
thread_local! {
    static COVERS_JUDGED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_covers_judged() {
    COVERS_JUDGED.with(|judged| judged.set(judged.get() + 1));
}

#[cfg(not(test))]
fn note_covers_judged() {}

#[cfg(test)]
pub(super) fn covers_judged() -> usize {
    COVERS_JUDGED.with(|judged| judged.get())
}

#[cfg(test)]
pub(super) fn reset_covers_judged() {
    COVERS_JUDGED.with(|judged| judged.set(0));
}

// Covered-set sorts a covers judgement ran, and the
// intervals they sorted, for the count test: a
// surface whose tight rows and anchored padding tile
// its span whole stands as the one interval they
// tile, so the sort and the merged vector behind it
// are sized by the surfaces and the injected set,
// not by every row of every surface.
#[cfg(test)]
thread_local! {
    static COVERED_SORTED: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
fn note_covered_sorted(intervals: usize) {
    COVERED_SORTED.with(|sorted| {
        let (sorts, total) = sorted.get();
        sorted.set((sorts + 1, total + intervals));
    });
}

#[cfg(not(test))]
fn note_covered_sorted(_intervals: usize) {}

#[cfg(test)]
pub(super) fn covered_sorted() -> (usize, usize) {
    COVERED_SORTED.with(|sorted| sorted.get())
}

#[cfg(test)]
pub(super) fn reset_covered_sorted() {
    COVERED_SORTED.with(|sorted| sorted.set((0, 0)));
}

/// One distinct judgement's overlay verdict, carried
/// through its stages: the byte parts, the decode
/// parts behind them, the exact overlay behind a
/// conversion that fell through and the reconstruction
/// behind that all answer from the one covers
/// judgement spelled here, shape included, instead of
/// each spelling it again; a pass start's seed stages
/// - the GPU seed's exact judgement and decode parts,
/// the CPU seed's exact judgement and seed bytes
/// behind a miss - carry theirs the same way. Judged
/// lazily, so a stage refusing before coverage - no
/// routing, no decode spelling, a shader conversion
/// answering first - pays nothing. One verdict names
/// one descriptor, one surface list in pass order and
/// one injected set: the plain stages inject nothing
/// and the mixed byte and decode parts inject the
/// same plan's intervals, and no stage answers a
/// different
/// question from a verdict another spelled. The mixed
/// plan ahead of those parts spells the same
/// judgement to prove itself, so its shape seeds the
/// verdict rather than the parts spelling it again.
#[derive(Default)]
pub(super) struct OverlayVerdict {
    judged: Option<Option<OverlayShape>>,
}

impl OverlayVerdict {
    /// A verdict the mixed plan already spelled: its
    /// covers judgement over the plan's injected
    /// intervals proved the shape, so the mixed parts
    /// behind it answer from the shape instead of
    /// spelling shape and coverage a second time. A
    /// plan injecting nothing proved the plain
    /// judgement, and seeds the plain parts the same
    /// way; a plan injecting bytes seeds only the
    /// mixed parts naming those same intervals, never
    /// a plain answer.
    pub(super) fn seeded(shape: OverlayShape) -> Self {
        Self {
            judged: Some(Some(shape)),
        }
    }

    /// The shape a spelled verdict holds, where one
    /// stands: the mixed reconstruction paints under
    /// the plan's shape instead of spelling it again.
    pub(super) fn spelled_shape(&self) -> Option<&OverlayShape> {
        self.judged.as_ref().and_then(|judged| judged.as_ref())
    }

    /// Whether the overlay of `surfaces` plus the
    /// injected intervals covers the descriptor,
    /// spelling the judgement where no stage has yet.
    pub(super) fn covers(
        &mut self,
        texture: &GxmTexture,
        surfaces: &[TargetSurface],
        extra: &[(u128, u128)],
    ) -> bool {
        if self.judged.is_none() {
            self.judged = Some(
                overlay_shape(texture, surfaces)
                    .filter(|shape| overlay_covers(shape, surfaces, extra)),
            );
        }
        self.judged.as_ref().expect("judged above").is_some()
    }

    /// The judged shape where the overlay covers the
    /// descriptor exactly, for the reconstruction
    /// painting under it: the shape the covers
    /// judgement spelled, never a second spelling.
    pub(super) fn judged_shape(
        &mut self,
        texture: &GxmTexture,
        surfaces: &[TargetSurface],
    ) -> Option<&OverlayShape> {
        self.covers(texture, surfaces, &[])
            .then(|| self.judged.as_ref().expect("judged above").as_ref())
            .flatten()
    }
}

/// The one overlay judgement every consumer shares,
/// spelled fresh: the descriptor's shape where the
/// overlay of `surfaces` covers it exactly -
/// slack-anchored with the zero grace, or far with
/// tight rows alone - and `None` where it does not.
/// Consumers answer through a carried verdict spelling
/// the same shape and coverage, so no path can claim a
/// spelling another refuses.
#[cfg(test)]
pub(super) fn overlay_judged(texture: &GxmTexture, surfaces: &[TargetSurface]) -> Option<OverlayShape> {
    let shape = overlay_shape(texture, surfaces)?;
    overlay_covers(&shape, surfaces, &[]).then_some(shape)
}

/// Whether a texture naming earlier targets' bytes reads
/// them exactly under its own descriptor, by the overlay
/// above. Levels and gamma are the binding's sampler state
/// and stay the binding's, as they do for an ordinary
/// texture here.
#[cfg(test)]
pub(super) fn exact_overlay_sample(texture: &GxmTexture, surfaces: &[TargetSurface]) -> bool {
    overlay_judged(texture, surfaces).is_some()
}
