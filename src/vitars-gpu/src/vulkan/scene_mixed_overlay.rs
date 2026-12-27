//! The mixed overlay plan: byte and decode parts over earlier surfaces. Recorded split of `scene.rs` (the restructure's convert sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::refusal::IneligibleReason;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_overlay_cover::OverlayShape;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::TARGET_SAMPLE_MAX_INTERVALS;
use super::scene_overlay_cover::descriptor_tight_intersects_range;
use super::scene_overlay_cover::intervals_intersect;
use super::scene_overlay_cover::overlay_covers;
use super::scene_overlay_cover::overlay_shape;
use super::scene_overlay_cover::row_intervals;
use super::scene_overlay_cover::tight_intervals;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_shape::TargetSurface;
use super::scene_shape_detail::note_mixed_depth_overlap;
use super::surface_cache::ranges_overlap;
use vitars_platform::gpu::GxmTexture;

/// One writer of the guest byte space, in pass order: a
/// standing colour surface by its index among the
/// overlay's surfaces, or a drawn pass's planes. A plane
/// writer is injectable only where it carries its
/// [`PlaneWriter`] - known guest form, retained in the
/// chain - and otherwise stands by its spans alone: a
/// byte it wrote last refuses, however exactly colour
/// covers the rest, as the overlay alone always has.
pub(crate) enum ByteWriter {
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

/// One plane's bytes landing in the descriptor's guest
/// rows: `(row offset, plane tight offset, length)`
/// segments, in the order the reverse walk found them.
pub(crate) struct PlaneInjection {
    pub(crate) writer: PlaneWriter,
    pub(crate) stencil: bool,
    pub(crate) segments: Vec<(usize, usize, usize)>,
}

/// A descriptor's mixed reconstruction, judged whole:
/// the plane bytes to inject over the colour overlay.
/// Empty where the overlay alone is exact and every
/// plane byte a later colour write overwrote.
pub(crate) struct MixedPlan {
    pub(crate) injections: Vec<PlaneInjection>,
}

/// A descriptor judged against the mixed byte space:
/// whether an earlier plane's bytes intersect its tight
/// rows, the mixed plan spelling them where one does,
/// whether that plan injects, and the judgement's
/// overlay verdict seeded with the plan's covers
/// spelling where a plan stands. A plane byte no plan
/// spells refuses here, before any colour answer.
pub(crate) fn judge_mixed_plane(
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
pub(crate) fn mixed_overlay_plan(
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
                            let segments = clip_to_rows(&blocked, 0, &shape.rows, desc_tight)?;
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
    let mut injections: Vec<PlaneInjection> = Vec::new();
    let mut injected: Vec<(u128, u128)> = Vec::new();
    let mut total = 0usize;
    let mut segment_count = 0usize;
    for (kind, segments) in ordered.iter().rev() {
        for segment in segments {
            // The pieces of this segment no later writer
            // claimed.
            let mut pieces: Vec<(u128, u128)> = Vec::new();
            let mut at = segment.start;
            for &(start, end) in &claimed {
                if end <= at {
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
            }
            if at < segment.end {
                pieces.push((at, segment.end));
            }
            match kind {
                Kind::Colour => {}
                Kind::Blocked => {
                    if !pieces.is_empty() {
                        return None;
                    }
                }
                Kind::Inject(plane, stencil) => {
                    for (start, end) in pieces {
                        let len = usize::try_from(end - start).ok()?;
                        total = total.checked_add(len)?;
                        segment_count += 1;
                        if total > MIXED_PLANE_MAX_BYTES || segment_count > MIXED_PLANE_MAX_SEGMENTS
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
        for segment in segments {
            claimed.push((segment.start, segment.end));
        }
        claimed.sort_unstable();
        let mut merged: Vec<(u128, u128)> = Vec::with_capacity(claimed.len());
        for interval in claimed.drain(..) {
            match merged.last_mut() {
                Some(last) if interval.0 <= last.1 => last.1 = last.1.max(interval.1),
                _ => merged.push(interval),
            }
        }
        claimed = merged;
    }
    overlay_covers(&shape, surfaces, &injected).then_some((MixedPlan { injections }, shape))
}

/// One writer's bytes clipped to the descriptor's tight
/// rows: guest interval, offset in the descriptor's
/// guest rows, offset in the writer's tight rows.
pub(crate) struct WriterSegment {
    pub(crate) start: u128,
    pub(crate) end: u128,
    pub(crate) dst: usize,
    pub(crate) src: usize,
}

/// Clip sorted writer row intervals `(start, end, row)`
/// of tight width `tight` to the descriptor's rows.
pub(crate) fn clip_to_rows(
    intervals: &[(u128, u128, u32)],
    tight: u128,
    rows: &[(u128, u128, u32)],
    desc_tight: usize,
) -> Option<Vec<WriterSegment>> {
    let mut segments = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < intervals.len() && j < rows.len() {
        let (start, end) = (intervals[i].0.max(rows[j].0), intervals[i].1.min(rows[j].1));
        if start < end {
            segments.push(WriterSegment {
                start,
                end,
                dst: rows[j].2 as usize * desc_tight + usize::try_from(start - rows[j].0).ok()?,
                src: intervals[i].2 as usize * usize::try_from(tight).ok()?
                    + usize::try_from(start - intervals[i].0).ok()?,
            });
        }
        if intervals[i].1 <= rows[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    Some(segments)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(segments: &[WriterSegment]) -> Vec<(u128, u128, usize, usize)> {
        segments
            .iter()
            .map(|segment| (segment.start, segment.end, segment.dst, segment.src))
            .collect()
    }

    #[test]
    fn a_writer_clips_to_the_rows_it_touches() {
        // Writer rows of tight width 8 at guest 100 and 200;
        // descriptor rows of tight width 4 at 102 and 198.
        let writer = [(100, 108, 0), (200, 208, 1)];
        let rows = [(102, 106, 0), (198, 202, 1)];
        let segments = clip_to_rows(&writer, 8, &rows, 4).expect("clips");
        assert_eq!(
            shape(&segments),
            [(102, 106, 0, 2), (200, 202, 6, 8)],
            "dst follows the descriptor row, src the writer row"
        );
    }

    #[test]
    fn disjoint_and_touching_rows_clip_to_nothing() {
        let writer = [(100, 108, 0)];
        let rows = [(108, 112, 0), (200, 204, 1)];
        let segments = clip_to_rows(&writer, 8, &rows, 4).expect("clips");
        assert!(segments.is_empty(), "a shared edge is no overlap");
        assert!(clip_to_rows(&[], 8, &rows, 4).expect("clips").is_empty());
        assert!(clip_to_rows(&writer, 8, &[], 4).expect("clips").is_empty());
    }

    #[test]
    fn one_writer_row_spans_several_descriptor_rows() {
        let writer = [(100, 116, 3)];
        let rows = [(100, 104, 0), (108, 112, 1)];
        let segments = clip_to_rows(&writer, 16, &rows, 4).expect("clips");
        assert_eq!(shape(&segments), [(100, 104, 0, 48), (108, 112, 4, 56)]);
    }
}
