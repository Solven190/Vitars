//! Clipping one mixed writer's row intervals to a
//! descriptor's tight rows: the segment arithmetic the
//! mixed overlay plan walks its writers with.

/// One writer's bytes clipped to the descriptor's tight
/// rows: guest interval, offset in the descriptor's
/// guest rows, offset in the writer's tight rows.
pub(super) struct WriterSegment {
    pub(super) start: u128,
    pub(super) end: u128,
    pub(super) dst: usize,
    pub(super) src: usize,
}

/// Clip sorted writer row intervals `(start, end, row)`
/// of tight width `tight` to the descriptor's rows.
pub(super) fn clip_to_rows(
    intervals: &[(u128, u128, u32)],
    tight: u128,
    rows: &[(u128, u128, u32)],
    desc_tight: usize,
) -> Option<Vec<WriterSegment>> {
    let mut segments = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < intervals.len() && j < rows.len() {
        let (start, end) = (
            intervals[i].0.max(rows[j].0),
            intervals[i].1.min(rows[j].1),
        );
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
