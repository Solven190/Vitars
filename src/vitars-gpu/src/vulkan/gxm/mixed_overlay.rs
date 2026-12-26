//! The mixed byte space: colour surfaces and depth or
//! stencil planes as writers in pass order, and the plan
//! injecting plane bytes over the colour overlay.

use super::*;

/// One writer of the guest byte space, in pass order: a
/// standing colour surface by its index among the
/// overlay's surfaces, or a drawn pass's planes. A plane
/// writer is injectable only where it carries its
/// [`PlaneWriter`] - known guest form, retained in the
/// chain - and otherwise stands by its spans alone: a
/// byte it wrote last refuses, however exactly colour
/// covers the rest, as the overlay alone always has.
pub(super) enum ByteWriter {
    Colour(usize),
    Plane {
        ranges: [(u32, u64); 2],
        writer: Option<PlaneWriter>,
    },
}

/// The most plane bytes one descriptor's reconstruction
/// injects. The measured intersection is a four-byte
/// allocation-boundary sliver; 64 KiB covers a tail
/// crossing many rows while bounding the per-binding
/// sweep and copy, and a descriptor reading more of a
/// plane than that is a plane sample in disguise, which
/// the exact depth spelling serves or the chain refuses.
const MIXED_PLANE_MAX_BYTES: usize = 64 * 1024;

/// The most injection segments one reconstruction walks,
/// on the same bound.
const MIXED_PLANE_MAX_SEGMENTS: usize = 16 * 1024;

// Claimed-interval sorts a mixed plan ran, and the
// intervals they sorted, for the count test: the
// claimed set stands sorted and merged between
// writers and a writer's segments stand in start
// order, so claiming a writer merges the two
// ordered lists and sorts nothing.
#[cfg(test)]
thread_local! {
    static CLAIMED_SORTED: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
#[allow(dead_code)]
fn note_claimed_sorted(intervals: usize) {
    CLAIMED_SORTED.with(|sorted| {
        let (sorts, total) = sorted.get();
        sorted.set((sorts + 1, total + intervals));
    });
}

#[cfg(test)]
pub(super) fn claimed_sorted() -> (usize, usize) {
    CLAIMED_SORTED.with(|sorted| sorted.get())
}

#[cfg(test)]
pub(super) fn reset_claimed_sorted() {
    CLAIMED_SORTED.with(|sorted| sorted.set((0, 0)));
}

// Claimed intervals a mixed plan's pieces computation
// examined, for the count test: a writer's segments
// and the claimed set both stand in start order, so
// one cursor carried across a writer's segments
// examines each claimed interval a writer a bounded
// number of times instead of rescanning the claimed
// prefix a segment.
#[cfg(test)]
thread_local! {
    static PIECE_CLAIMED_VISITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_piece_claimed_visit() {
    PIECE_CLAIMED_VISITS.with(|visits| visits.set(visits.get() + 1));
}

#[cfg(not(test))]
fn note_piece_claimed_visit() {}

#[cfg(test)]
pub(super) fn piece_claimed_visits() -> usize {
    PIECE_CLAIMED_VISITS.with(|visits| visits.get())
}

#[cfg(test)]
pub(super) fn reset_piece_claimed_visits() {
    PIECE_CLAIMED_VISITS.with(|visits| visits.set(0));
}

// Intervals a mixed plan's claiming examined, claimed
// and segment alike, for the count test: once the
// claimed set covers the descriptor's rows whole, an
// earlier writer's pieces are empty and its claim
// adds nothing, so the walk stops instead of
// re-merging the whole claimed set a writer.
#[cfg(test)]
thread_local! {
    static CLAIM_VISITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_claim_visit() {
    CLAIM_VISITS.with(|visits| visits.set(visits.get() + 1));
}

#[cfg(not(test))]
fn note_claim_visit() {}

#[cfg(test)]
pub(super) fn claim_visits() -> usize {
    CLAIM_VISITS.with(|visits| visits.get())
}

#[cfg(test)]
pub(super) fn reset_claim_visits() {
    CLAIM_VISITS.with(|visits| visits.set(0));
}

/// One plane's bytes landing in the descriptor's guest
/// rows: `(row offset, plane tight offset, length)`
/// segments, in the order the reverse walk found them.
pub(super) struct PlaneInjection {
    pub(super) writer: PlaneWriter,
    pub(super) stencil: bool,
    pub(super) segments: Vec<(usize, usize, usize)>,
}

/// A descriptor's mixed reconstruction, judged whole:
/// the plane bytes to inject over the colour overlay.
/// Empty where the overlay alone is exact and every
/// plane byte a later colour write overwrote.
pub(super) struct MixedPlan {
    pub(super) injections: Vec<PlaneInjection>,
}

/// A descriptor judged against the mixed byte space:
/// whether an earlier plane's bytes intersect its tight
/// rows, the mixed plan spelling them where one does,
/// whether that plan injects, and the judgement's
/// overlay verdict seeded with the plan's covers
/// spelling where a plan stands. A plane byte no plan
/// spells refuses here, before any colour answer.
pub(super) fn judge_mixed_plane(
    tex: &GxmTexture,
    range: u64,
    plane_shaped: bool,
    at_live_base: bool,
    standing_surfaces: &[TargetSurface],
    writers: &[ByteWriter],
) -> PlanResult<(bool, Option<MixedPlan>, bool, OverlayVerdict)> {
    // A descriptor crossing into an earlier
    // plane is judged against the mixed byte
    // space whole: where a plane byte wrote last
    // and the plan injects it, no direct bind
    // or GPU conversion of the colour surfaces
    // spells those bytes, so the mixed
    // reconstruction - patched byte view where
    // one spells it, CPU below otherwise - is
    // the one answer.
    // Where no plan spells it, the refusal
    // below names it rather than leaving stale
    // guest bytes standing.
    let plane_intersects = writers.iter().any(|writer| match writer {
        ByteWriter::Plane { ranges, .. } => ranges.iter().any(|&(addr, bytes)| {
            ranges_overlap(tex.data_addr, range, addr, bytes)
                && descriptor_tight_intersects_range(tex, addr, bytes)
        }),
        ByteWriter::Colour(_) => false,
    });
    // The plan proves itself by the covers judgement
    // over its injected intervals, the same judgement
    // the mixed byte and decode parts behind it ask:
    // its shape seeds the verdict those parts and the
    // reconstruction answer from, instead of each
    // spelling shape and coverage again. A plan
    // injecting nothing proved the plain judgement and
    // seeds the plain stages; no plan seeds nothing.
    let (mixed, verdict) = if plane_intersects && (!plane_shaped || at_live_base) {
        match mixed_overlay_plan(tex, standing_surfaces, writers) {
            Some((plan, shape)) => (Some(plan), OverlayVerdict::seeded(shape)),
            None => (None, OverlayVerdict::default()),
        }
    } else {
        (None, OverlayVerdict::default())
    };
    let mixed_injects = mixed
        .as_ref()
        .is_some_and(|plan| !plan.injections.is_empty());
    // A plane byte in the descriptor's tight
    // rows that no mixed plan spells refuses
    // before any colour answer: a direct bind,
    // conversion or overlay of the colour
    // surfaces alone would ignore the byte the
    // plane wrote last.
    if plane_intersects && mixed.is_none() && (!plane_shaped || at_live_base) {
        note_mixed_depth_overlap(tex, range, writers);
        return refuse(IneligibleReason::Texture);
    }
    Ok((plane_intersects, mixed, mixed_injects, verdict))
}

/// Claim one writer's segments into the claimed set:
/// the set stands sorted and merged between writers
/// and the segments stand in start order, as
/// `clip_to_rows` spells them, so the two ordered
/// lists merge whole into `scratch`, whose buffer
/// the set's old buffer then replaces for the next
/// writer. A writer clipping to nothing claims
/// nothing and leaves the set standing. Touching
/// intervals merge, as the sorted spelling merged
/// them. The set's byte total stands beside it:
/// `claimed_bytes` is the total before this writer
/// and the return the total after, priced as the
/// merge spells each interval, so the walk knows
/// when the set covers the descriptor's rows whole
/// without re-walking it to ask.
pub(super) fn claim_segments(
    claimed: &mut Vec<(u128, u128)>,
    scratch: &mut Vec<(u128, u128)>,
    segments: &[WriterSegment],
    claimed_bytes: u128,
) -> u128 {
    if segments.is_empty() {
        return claimed_bytes;
    }
    scratch.clear();
    let mut total = 0;
    let (mut held, mut next) = (0, 0);
    while held < claimed.len() || next < segments.len() {
        note_claim_visit();
        let interval = if next == segments.len()
            || (held < claimed.len() && claimed[held].0 <= segments[next].start)
        {
            let interval = claimed[held];
            held += 1;
            interval
        } else {
            let segment = &segments[next];
            next += 1;
            (segment.start, segment.end)
        };
        match scratch.last_mut() {
            Some(last) if interval.0 <= last.1 => {
                total += interval.1.saturating_sub(last.1);
                last.1 = last.1.max(interval.1);
            }
            _ => {
                total += interval.1.saturating_sub(interval.0);
                scratch.push(interval);
            }
        }
    }
    std::mem::swap(claimed, scratch);
    total
}

/// The pieces of one writer segment no later writer
/// claimed: the segment minus the claimed intervals
/// meeting it. `first` is the writer's cursor into
/// the claimed set, carried across its segments:
/// the segments `clip_to_rows` spells and the
/// claimed intervals both stand in start order, so
/// an interval ending at or before this segment's
/// start meets no later segment either and the
/// cursor steps over it for good, where the
/// spelling before rescanned that dead prefix a
/// segment. The cursor never steps over an interval
/// meeting this segment, so a later segment
/// overlapping it - a writer pitched under its
/// tight width - meets it again. The claimed set
/// stands merged, its intervals disjoint, so past
/// the dead prefix no interval ends at or before
/// the walk's place: the next interval starts past
/// the last one's end.
pub(super) fn unclaimed_pieces(
    segment: &WriterSegment,
    claimed: &[(u128, u128)],
    first: &mut usize,
) -> Vec<(u128, u128)> {
    let mut pieces = Vec::new();
    let mut at = segment.start;
    let mut index = *first;
    while index < claimed.len() {
        let (start, end) = claimed[index];
        note_piece_claimed_visit();
        if end <= segment.start {
            index += 1;
            *first = index;
            continue;
        }
        if start >= segment.end {
            break;
        }
        if start > at {
            pieces.push((at, start.min(segment.end)));
        }
        at = at.max(end);
        if at >= segment.end {
            break;
        }
        index += 1;
    }
    if at < segment.end {
        pieces.push((at, segment.end));
    }
    pieces
}

/// Judge `texture` against the mixed byte space
/// `writers` left in pass order over the overlay's
/// `surfaces`: exact where every tight byte is covered
/// by a colour tight row, the anchored zero grace, or a
/// plane byte the plan injects, and the latest writer
/// of every byte is one the reconstruction can spell -
/// colour, or an injectable plane within the byte cap.
/// A byte a non-injectable plane wrote last, a byte
/// nothing covers, a descriptor no colour byte touches
/// (a plane reinterpretation, not a mixed tail), and an
/// intersection past the cap all refuse. A linear
/// plane's stride padding is no writer's byte: the
/// store lands tight rows there, so a descriptor byte
/// in the padding keeps the earlier writer or grace it
/// already had. A tiled plane injects its origin
/// segment alone and blocks the rest of its span,
/// padding included: which texel a byte past the
/// segment holds is not established. The shape its
/// covers judgement proved stands beside the plan, to
/// seed the verdict the stages behind it answer from.
pub(super) fn mixed_overlay_plan(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    writers: &[ByteWriter],
) -> Option<(MixedPlan, OverlayShape)> {
    let shape = overlay_shape(texture, surfaces)?;
    let desc_tight = texture.width as usize * shape.desc_bpp;
    let lo = shape.rows.first().map_or(0, |row| row.0);
    let hi = shape.rows.last().map_or(0, |row| row.1);
    let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
    enum Kind {
        Colour,
        Inject(PlaneWriter, bool),
        Blocked,
    }
    let mut ordered: Vec<(Kind, Vec<WriterSegment>)> = Vec::new();
    let mut colour_touches = false;
    for writer in writers {
        match writer {
            ByteWriter::Colour(index) => {
                let surface = surfaces.get(*index)?;
                let geometry = shape.geometries.get(*index)?;
                let tight = tight_intervals(surface, geometry.as_ref(), lo, hi, &mut budget)?;
                if geometry.is_none() {
                    // As the overlay judgement: a surface
                    // whose layout nothing encodes refuses
                    // where its rows touch the descriptor.
                    if intervals_intersect(&tight, &shape.rows) {
                        return None;
                    }
                    continue;
                }
                let geometry = geometry.as_ref().expect("checked");
                let segments = clip_to_rows(&tight, geometry.tight, &shape.rows, desc_tight)?;
                colour_touches |= !segments.is_empty();
                ordered.push((Kind::Colour, segments));
            }
            ByteWriter::Plane {
                writer: Some(plane),
                ..
            } => {
                for (stencil, addr, sample) in [
                    (false, plane.depth_addr, plane.depth_sample_bytes()),
                    (
                        true,
                        plane.stencil_addr,
                        usize::from(plane.has_stencil_plane()),
                    ),
                ] {
                    if addr == 0 || sample == 0 {
                        continue;
                    }
                    if let Some(origin) = plane.tiled_origin_bytes(stencil) {
                        // A tiled writer injects its origin
                        // segment alone, guest offset and
                        // tight offset the same bytes; the
                        // rest of its span stands blocked
                        // as a non-injectable plane's does,
                        // padding included, so a byte past
                        // the segment it wrote last refuses
                        // and only a later colour write
                        // over it answers instead.
                        let base = addr as u128;
                        let span = plane.ranges()[usize::from(stencil)].1 as u128;
                        let inject = [(base, base + origin as u128, 0)];
                        let segments =
                            clip_to_rows(&inject, origin as u128, &shape.rows, desc_tight)?;
                        if !segments.is_empty() {
                            ordered.push((Kind::Inject(*plane, stencil), segments));
                        }
                        if span > origin as u128 {
                            let blocked = [(base + origin as u128, base + span, 0)];
                            let segments =
                                clip_to_rows(&blocked, 0, &shape.rows, desc_tight)?;
                            if !segments.is_empty() {
                                ordered.push((Kind::Blocked, segments));
                            }
                        }
                        continue;
                    }
                    let tight = plane.width as u128 * sample as u128;
                    let intervals = row_intervals(
                        addr as u128,
                        plane.stride_samples as u128 * sample as u128,
                        tight,
                        plane.height,
                        lo,
                        hi,
                        &mut budget,
                    )?;
                    let segments = clip_to_rows(&intervals, tight, &shape.rows, desc_tight)?;
                    if !segments.is_empty() {
                        ordered.push((Kind::Inject(*plane, stencil), segments));
                    }
                }
            }
            ByteWriter::Plane {
                ranges,
                writer: None,
            } => {
                // No guest form or no retained surface:
                // the whole span stands as the writer, as
                // the plane claim prices it, padding and
                // all.
                let mut spans: Vec<(u128, u128, u32)> = ranges
                    .iter()
                    .filter(|&&(addr, bytes)| addr != 0 && bytes > 0)
                    .map(|&(addr, bytes)| (addr as u128, addr as u128 + bytes as u128, 0))
                    .collect();
                spans.sort_unstable();
                let segments = clip_to_rows(&spans, 0, &shape.rows, desc_tight)?;
                if !segments.is_empty() {
                    ordered.push((Kind::Blocked, segments));
                }
            }
        }
    }
    if !colour_touches {
        return None;
    }
    // Latest writer wins, walked in reverse: a writer's
    // segments minus the bytes a later writer already
    // claimed are the bytes it wrote last.
    let mut claimed: Vec<(u128, u128)> = Vec::new();
    let mut claimed_scratch: Vec<(u128, u128)> = Vec::new();
    let mut claimed_bytes = 0;
    // Every segment clips to the descriptor's tight
    // rows, so the claimed set stands inside them
    // and its byte total meets the rows' exactly
    // where it covers them whole.
    let row_bytes = desc_tight as u128 * shape.rows.len() as u128;
    let mut injections: Vec<PlaneInjection> = Vec::new();
    let mut injected: Vec<(u128, u128)> = Vec::new();
    let mut total = 0usize;
    let mut segment_count = 0usize;
    for (kind, segments) in ordered.iter().rev() {
        // A colour writer's pieces answer nothing: the
        // claim below merges its segments themselves,
        // and only a plane writer's pieces inject or
        // refuse, so colour is claimed without
        // spelling the pieces it would discard.
        if !matches!(kind, Kind::Colour) {
            // One cursor into the claimed set a writer,
            // carried across its start-ordered segments.
            let mut first = 0;
            for segment in segments {
                // The pieces of this segment no later
                // writer claimed.
                let pieces = unclaimed_pieces(segment, &claimed, &mut first);
                if matches!(kind, Kind::Blocked) {
                    if !pieces.is_empty() {
                        return None;
                    }
                } else if let Kind::Inject(plane, stencil) = kind {
                    for (start, end) in pieces {
                        let len = usize::try_from(end - start).ok()?;
                        total = total.checked_add(len)?;
                        segment_count += 1;
                        if total > MIXED_PLANE_MAX_BYTES
                            || segment_count > MIXED_PLANE_MAX_SEGMENTS
                        {
                            return None;
                        }
                        let offset = usize::try_from(start - segment.start).ok()?;
                        injected.push((start, end));
                        let entry = match injections
                            .iter_mut()
                            .find(|held| held.writer == *plane && held.stencil == *stencil)
                        {
                            Some(entry) => entry,
                            None => {
                                injections.push(PlaneInjection {
                                    writer: *plane,
                                    stencil: *stencil,
                                    segments: Vec::new(),
                                });
                                injections.last_mut().expect("pushed")
                            }
                        };
                        entry
                            .segments
                            .push((segment.dst + offset, segment.src + offset, len));
                    }
                }
            }
        }
        // This writer's bytes stand claimed for every
        // earlier writer, merged into the sorted set.
        claimed_bytes =
            claim_segments(&mut claimed, &mut claimed_scratch, segments, claimed_bytes);
        // The rows stand covered whole: an earlier
        // writer's segments clip to them, so its
        // pieces are empty - a plane injects nothing,
        // a blocked writer refuses nothing - and its
        // claim adds nothing. The walk stops instead
        // of re-merging the whole claimed set a
        // colour writer at a time.
        if claimed_bytes == row_bytes {
            break;
        }
    }
    overlay_covers(&shape, surfaces, &injected).then_some((MixedPlan { injections }, shape))
}
