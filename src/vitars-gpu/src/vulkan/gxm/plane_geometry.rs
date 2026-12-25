//! Plane writer layouts and the guest byte ranges they cover.


/// How a plane writer's guest bytes are laid out, by
/// the `zlsControl` type field: `LINEAR` (0) rows at
/// the stride, or `TILED` (0x11000). The tiled layout
/// past its first tile is not established in this tree
/// - the stencil mirror and the transfer path both
/// refuse it by that name, and no colour or texture
/// tiled decode here spells it - so a tiled writer is
/// injectable only over the one segment every tiled
/// spelling shares with linear: the first tile stands
/// at the plane base and its first row begins
/// left-to-right as row 0 does, samples (0,0), (1,0),
/// ... up to the tile width. Tiled is its own type
/// beside the Morton swizzled layout, not that layout.
/// Every guest byte past that segment keeps the
/// refusal a non-injectable plane has always had,
/// however small the crossing; a later colour write
/// over it still wins, as over any plane byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PlaneLayout {
    Linear,
    Tiled,
}

/// Samples in a tiled plane's first tile row: the
/// segment above, and the whole of what a tiled
/// writer injects.
const TILED_ORIGIN_SAMPLES: u32 = 32;

/// One earlier pass's depth and stencil planes in the
/// guest byte space, where their guest form is known
/// exactly: the plane addresses, the stored extent, the
/// row stride in samples and the `zlsControl` format
/// field. A descriptor the colour overlay covers except
/// where it crosses into such a plane - the measured
/// chain's last texel is the first two D16 samples of
/// the plane allocated where the colour surface ends -
/// reconstructs from both: colour bytes where colour
/// wrote last, plane guest bytes where the plane did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct PlaneWriter {
    pub(super) depth_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_samples: u32,
    pub(super) guest_format: u32,
    pub(super) layout: PlaneLayout,
}

impl PlaneWriter {
    /// Guest bytes a depth sample holds, zero where the
    /// surface is stencil alone.
    pub(super) fn depth_sample_bytes(&self) -> usize {
        match self.guest_format {
            // S8: no depth plane.
            0x0002_2000 => 0,
            // D16.
            0x0244_4000 => 2,
            // DF32/DF32M and their _S8 pair, packed S8D24.
            _ => 4,
        }
    }

    /// Whether a separate stencil plane stands beside
    /// the depth plane (packed S8D24 holds its stencil
    /// in the depth word, DF32/D16 write none).
    pub(super) fn has_stencil_plane(&self) -> bool {
        matches!(self.guest_format, 0x0002_2000 | 0x0006_6000 | 0x000E_E000)
    }

    /// Whether the depth aspect holds guest bytes the
    /// reconstruction injects.
    pub(super) fn writes_depth(&self) -> bool {
        self.depth_sample_bytes() > 0
    }

    /// Whether the stencil aspect holds guest bytes,
    /// packed into the depth word or in its own plane.
    pub(super) fn writes_stencil(&self) -> bool {
        self.has_stencil_plane() || self.guest_format == 0x0126_6000
    }

    /// Guest bytes at the named plane's base a tiled
    /// writer injects: its first tile row, at the
    /// plane's sample width, where guest offset, tight
    /// offset and row 0 all spell the same bytes. A
    /// linear writer injects its whole tight rows and
    /// answers `None` here.
    pub(super) fn tiled_origin_bytes(&self, stencil: bool) -> Option<usize> {
        if self.layout != PlaneLayout::Tiled {
            return None;
        }
        let sample = if stencil {
            usize::from(self.has_stencil_plane())
        } else {
            self.depth_sample_bytes()
        };
        Some(self.width.min(TILED_ORIGIN_SAMPLES) as usize * sample)
    }

    /// The planes' guest spans, depth then stencil, at
    /// the row stride: what a descriptor crossing either
    /// intersects, padding included. A tiled plane
    /// claims the same span; only its origin segment
    /// above is injectable, the rest stands blocked.
    pub(super) fn ranges(&self) -> [(u32, u64); 2] {
        let rows = |sample: usize| {
            (self.stride_samples as u64)
                .saturating_mul(sample as u64)
                .saturating_mul(self.height as u64)
        };
        [
            (self.depth_addr, rows(self.depth_sample_bytes())),
            (
                if self.has_stencil_plane() {
                    self.stencil_addr
                } else {
                    0
                },
                if self.has_stencil_plane() {
                    rows(1)
                } else {
                    0
                },
            ),
        ]
    }
}

/// One byte range of a plane's tight guest rows an
/// injection reads: `offset`/`len` in the named plane's
/// tight layout (depth samples at their guest width,
/// stencil a byte a sample), never the whole plane
/// unless the injection itself spans it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlaneRange {
    pub(super) stencil: bool,
    pub(super) offset: usize,
    pub(super) len: usize,
}

/// One plane crossing asked of the retained surface:
/// the writer and exactly the tight byte ranges the
/// judged injections read, so the provider copies only
/// the texels covering them instead of reading the
/// whole retained plane back for a boundary sliver.
pub(super) struct PlaneRequest<'a> {
    pub(super) writer: &'a PlaneWriter,
    pub(super) ranges: &'a [PlaneRange],
}

/// One crossed piece of a plane's guest bytes: tight
/// bytes starting at `offset` in the named plane, depth
/// in its guest sample form (D16 u16 quantised, DF32
/// f32, S8D24 packed over stencil), stencil a byte a
/// sample where a separate plane stands. A piece may
/// cover more than the range that asked for it - the
/// whole texels that range touched - and no more.
pub(super) struct PlaneSegment {
    pub(super) stencil: bool,
    pub(super) offset: usize,
    pub(super) bytes: Vec<u8>,
}

/// One plane writer's crossed guest bytes, sparse: the
/// pieces the injections asked for, and how many aspect
/// bytes the copy that produced them moved, so a log or
/// test can price the crossing against the whole plane
/// it replaces.
pub(super) struct PlaneBytes {
    pub(super) segments: Vec<PlaneSegment>,
    pub(super) copied_bytes: u64,
}

impl PlaneBytes {
    /// The tight byte ranges of `wanted` no crossed
    /// piece covers yet, coalesced: what a second
    /// descriptor injecting the same writer still has
    /// to cross, and nothing it already holds.
    pub(super) fn missing_ranges(&self, wanted: &[PlaneRange]) -> Vec<PlaneRange> {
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
pub(super) fn coalesce_plane_ranges(ranges: &[PlaneRange]) -> Vec<PlaneRange> {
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
pub(super) struct PlaneRect {
    pub(super) stencil: bool,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) width: u32,
    pub(super) height: u32,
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
pub(super) fn plane_copy_rects(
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
