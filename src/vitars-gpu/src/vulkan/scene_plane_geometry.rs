//! Plane writer layouts and the guest byte ranges they cover.
//! The writer spelling itself lives in
//! `crate::vulkan::scene_plan_surface` (the
//! restructure's planned-types slice).
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_plan_plane::PlaneWriter;

/// One byte range of a plane's tight guest rows an
/// injection reads: `offset`/`len` in the named plane's
/// tight layout (depth samples at their guest width,
/// stencil a byte a sample), never the whole plane
/// unless the injection itself spans it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneRange {
    pub(crate) stencil: bool,
    pub(crate) offset: usize,
    pub(crate) len: usize,
}

/// One plane crossing asked of the retained surface:
/// the writer and exactly the tight byte ranges the
/// judged injections read, so the provider copies only
/// the texels covering them instead of reading the
/// whole retained plane back for a boundary sliver.
pub(crate) struct PlaneRequest<'a> {
    pub(crate) writer: &'a PlaneWriter,
    pub(crate) ranges: &'a [PlaneRange],
}

/// One crossed piece of a plane's guest bytes: tight
/// bytes starting at `offset` in the named plane, depth
/// in its guest sample form (D16 u16 quantised, DF32
/// f32, S8D24 packed over stencil), stencil a byte a
/// sample where a separate plane stands. A piece may
/// cover more than the range that asked for it - the
/// whole texels that range touched - and no more.
pub(crate) struct PlaneSegment {
    pub(crate) stencil: bool,
    pub(crate) offset: usize,
    pub(crate) bytes: Vec<u8>,
}

/// One plane writer's crossed guest bytes, sparse: the
/// pieces the injections asked for, and how many aspect
/// bytes the copy that produced them moved, so a log or
/// test can price the crossing against the whole plane
/// it replaces.
pub(crate) struct PlaneBytes {
    pub(crate) segments: Vec<PlaneSegment>,
    pub(crate) copied_bytes: u64,
}

impl PlaneBytes {
    /// The tight byte ranges of `wanted` no crossed
    /// piece covers yet, coalesced: what a second
    /// descriptor injecting the same writer still has
    /// to cross, and nothing it already holds.
    pub(crate) fn missing_ranges(&self, wanted: &[PlaneRange]) -> Vec<PlaneRange> {
        let mut missing = Vec::new();
        for range in coalesce_plane_ranges(wanted) {
            let mut pieces = vec![(range.offset, range.offset + range.len)];
            for segment in self
                .segments
                .iter()
                .filter(|segment| segment.stencil == range.stencil)
            {
                let (start, end) = (segment.offset, segment.offset + segment.bytes.len());
                let mut kept = Vec::new();
                for (at, until) in pieces {
                    if end <= at || start >= until {
                        kept.push((at, until));
                        continue;
                    }
                    if start > at {
                        kept.push((at, start));
                    }
                    if end < until {
                        kept.push((end, until));
                    }
                }
                pieces = kept;
            }
            missing.extend(pieces.into_iter().map(|(at, until)| PlaneRange {
                stencil: range.stencil,
                offset: at,
                len: until - at,
            }));
        }
        missing
    }
}

/// `ranges` sorted and merged where they overlap or
/// touch in one plane, empties dropped: the fewest
/// ranges spelling the same bytes.
pub(crate) fn coalesce_plane_ranges(ranges: &[PlaneRange]) -> Vec<PlaneRange> {
    let mut sorted: Vec<PlaneRange> = ranges
        .iter()
        .copied()
        .filter(|range| range.len > 0)
        .collect();
    sorted.sort_unstable_by_key(|range| (range.stencil, range.offset));
    let mut merged: Vec<PlaneRange> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match merged.last_mut() {
            Some(last)
                if last.stencil == range.stencil && range.offset <= last.offset + last.len =>
            {
                last.len = (last.offset + last.len).max(range.offset + range.len) - last.offset;
            }
            _ => merged.push(range),
        }
    }
    merged
}

/// One rectangle of plane texels a copy must move to
/// answer a range, in the named guest plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneRect {
    pub(crate) stencil: bool,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// The texel rectangles covering `ranges` of `writer`'s
/// planes, and nothing else: each range's texels row by
/// row, overlapping spans in a row merged, equal spans
/// in consecutive rows folded into one rectangle. A
/// four-byte intersection mid-plane is the two texels
/// it names, not the rows around them and not the
/// plane. `None` where a range names a plane the
/// writer does not write or runs past its tight rows,
/// so a malformed request refuses instead of copying
/// outside the retained image, and where a tiled
/// writer's range leaves its origin segment: past it
/// the guest offset of a texel is not established, so
/// no rectangle here could name it exactly. Within
/// the segment the tight offset is the guest offset
/// and row 0's texels answer it.
pub(crate) fn plane_copy_rects(
    writer: &PlaneWriter,
    ranges: &[PlaneRange],
) -> Option<Vec<PlaneRect>> {
    if writer.width == 0 || writer.height == 0 {
        return ranges.is_empty().then(Vec::new);
    }
    // (stencil, row, first texel, last texel) per row a
    // range touches.
    let mut spans: Vec<(bool, u32, u32, u32)> = Vec::new();
    for range in coalesce_plane_ranges(ranges) {
        let sample = if range.stencil {
            usize::from(writer.has_stencil_plane())
        } else {
            writer.depth_sample_bytes()
        };
        if sample == 0 {
            return None;
        }
        if let Some(origin) = writer.tiled_origin_bytes(range.stencil)
            && range.offset.checked_add(range.len)? > origin
        {
            return None;
        }
        let tight = (writer.width as usize)
            .checked_mul(writer.height as usize)?
            .checked_mul(sample)?;
        if range.offset.checked_add(range.len)? > tight {
            return None;
        }
        let first = range.offset / sample;
        let last = (range.offset + range.len - 1) / sample;
        let width = writer.width as usize;
        for row in first / width..=last / width {
            let lo = first.max(row * width) - row * width;
            let hi = last.min(row * width + width - 1) - row * width;
            spans.push((range.stencil, row as u32, lo as u32, hi as u32));
        }
    }
    spans.sort_unstable();
    let mut rects: Vec<PlaneRect> = Vec::new();
    for (stencil, y, lo, hi) in spans {
        // Merge into the open rectangle where this span
        // continues it: same plane and texel span on the
        // next row down, or an overlapping span in the
        // row it already covers.
        if let Some(rect) = rects.last_mut()
            && rect.stencil == stencil
            && rect.x <= hi + 1
            && lo <= rect.x + rect.width
            && (y == rect.y + rect.height - 1
                || (y == rect.y + rect.height && rect.x == lo && rect.x + rect.width - 1 == hi))
        {
            if y == rect.y + rect.height {
                rect.height += 1;
            } else {
                let end = (rect.x + rect.width).max(hi + 1);
                rect.x = rect.x.min(lo);
                rect.width = end - rect.x;
            }
            continue;
        }
        rects.push(PlaneRect {
            stencil,
            x: lo,
            y,
            width: hi - lo + 1,
            height: 1,
        });
    }
    Some(rects)
}
