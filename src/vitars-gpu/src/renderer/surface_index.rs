//! Retained surfaces indexed by guest address range, written
//! from zero for the refounded renderer
//! (`docs/vulkan-restructure.md`, restart 2026-12-27).
//!
//! The guest names a render target by the address range it
//! occupies, so the surface cache keys on that range and answers
//! three questions on the frame path: what overlaps this range,
//! what is the latest surface overlapping it, and what must die
//! because the guest wrote over it. The old shape answered each
//! by walking every retained surface; the phone ledger prices
//! that family of walks inside the compare and substitute-scan
//! costs (12.9 to 13.6 ms and 6.8 to 8.4 ms in the heavy
//! Uncharted scene). This index buckets entries by the 64 KiB
//! guest pages they span, so a query only visits entries
//! sharing a page with the range, and invalidation removes
//! exactly the entries a guest write overwrote. The first
//! spelling ordered entries by start address instead; a bench
//! measured it slower than the walk it replaced, which is why
//! the bucket shape stands. That bench, and the one below, are
//! synthetic best cases (the probe shares a page with one
//! entry, the flat vector is not the old walk): they price the
//! index shape, they are not old-against-new evidence. The
//! honest comparison is the dual-run and speed gates.
//!
//! Semantics preserved from the proven behaviour: address zero
//! names no surface and overlaps nothing; a zero-byte range
//! overlaps nothing and invalidates nothing; range ends
//! saturate instead of wrapping; record order decides which
//! overlapping surface is latest; a surface is invalidated only
//! by an observed guest write, never by age alone (ageing stays
//! with the cache that owns the surfaces).
//!
//! Identity and replacement, named plainly: inserting never
//! replaces. Several identities may share one range (an overlay
//! and the surface under it, the same range at another format
//! or sample count) and each stays distinguishable by its
//! [`SurfaceIdentity`]. A caller that means replacement says so
//! through [`SurfaceIndex::replace`], which retires the old
//! identity and records the new one latest.
//!
//! Graveyard rule: this index owns no Vulkan objects and
//! destroys nothing. Every identity it hands back from
//! invalidation, replacement or removal is for the owning
//! cache's graveyard: the surface behind it may still be read
//! by submitted work, so destruction waits for the fence of
//! the frame that last used it, never for this call.
//!
//! Bounds: an extent spanning more than [`MAX_BUCKET_PAGES`]
//! guest pages (including a saturating extent) is never
//! bucketed page by page, which would loop over an unbounded
//! page count. It stands in the overflow list, visited by
//! every query, so correctness holds and the cost is visible
//! in the visit count instead of a hang.

use std::collections::BTreeMap;

/// One guest byte range: start address and extent. The extent
/// is priced by the kind that owns the surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GuestRange {
    pub addr: u32,
    pub bytes: u64,
}

impl GuestRange {
    pub fn new(addr: u32, bytes: u64) -> Self {
        Self { addr, bytes }
    }

    fn end(self) -> u64 {
        (self.addr as u64).saturating_add(self.bytes)
    }

    /// Whether the two ranges share a byte. Address zero names
    /// no surface, and a zero-byte range is empty: both overlap
    /// nothing, including each other.
    pub fn overlaps(self, other: GuestRange) -> bool {
        if self.addr == 0 || other.addr == 0 || self.bytes == 0 || other.bytes == 0 {
            return false;
        }
        (self.addr as u64) < other.end() && (other.addr as u64) < self.end()
    }

    /// Whether this range can name a surface at all.
    pub fn names_surface(self) -> bool {
        self.addr != 0 && self.bytes != 0
    }
}

/// Which retained kind an entry is. Colour and depth share the
/// index because a guest write invalidates both, and a sampled
/// surface may name either.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SurfaceKind {
    Colour,
    Depth,
}

/// What one retained surface is, beyond where it lives: the
/// translated format word, the sample count and the stored
/// extent. Two surfaces at one range with different identities
/// are different surfaces; a load that needs one shape must not
/// be answered by the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SurfaceIdentity {
    pub format: u32,
    pub samples: u32,
    pub width: u32,
    pub height: u32,
}

impl SurfaceIdentity {
    pub fn new(format: u32, samples: u32, width: u32, height: u32) -> Self {
        Self {
            format,
            samples,
            width,
            height,
        }
    }
}

/// Identity of one indexed surface, issued in record order.
/// Opaque: callers keep it beside the surface it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SurfaceId(u64);

impl SurfaceId {
    /// Record sequence, for ordering and log spelling only.
    pub fn sequence(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    range: GuestRange,
    kind: SurfaceKind,
    identity: SurfaceIdentity,
    seq: u64,
    overflow: bool,
}

/// Guest page the buckets key on. A display surface spans a
/// few dozen pages; a query touches only its own pages.
const PAGE_BYTES: u64 = 64 * 1024;

/// An entry or probe spanning more pages than this is not
/// bucketed or bucket-walked: entries stand in the overflow
/// list and probes walk the entries, because visiting that
/// many buckets costs more than the walk it avoids, and an
/// unbounded extent must never drive the loop.
const MAX_BUCKET_PAGES: u64 = 4096;

fn page_of(addr: u64) -> u64 {
    addr / PAGE_BYTES
}

/// First and last guest page a range touches, and whether the
/// span is too wide to bucket. The caller has already refused
/// ranges that name no surface.
fn page_span(range: GuestRange) -> (u64, u64, bool) {
    let first = page_of(range.addr as u64);
    let last = page_of(range.end().saturating_sub(1).max(range.addr as u64));
    (first, last, last - first >= MAX_BUCKET_PAGES)
}

/// Surfaces bucketed by guest page, so several identities may
/// share one address without either hiding the other, and a
/// query visits only the entries sharing a page with its
/// range, plus the overflow list.
#[derive(Debug, Default)]
pub struct SurfaceIndex {
    entries: BTreeMap<u64, Entry>,
    buckets: BTreeMap<u64, Vec<u64>>,
    overflow: Vec<u64>,
    next_seq: u64,
    queries: u64,
    visited: u64,
}

impl SurfaceIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entries standing in the overflow list. A number that
    /// grows means extents are being priced wrong upstream.
    pub fn overflow_len(&self) -> usize {
        self.overflow.len()
    }

    /// Index one retained surface. A range naming no surface
    /// (address zero or zero bytes) is refused: indexing it
    /// would let a null or empty target answer a load.
    /// Inserting never replaces an existing identity.
    pub fn insert(
        &mut self,
        range: GuestRange,
        kind: SurfaceKind,
        identity: SurfaceIdentity,
    ) -> Option<SurfaceId> {
        if !range.names_surface() {
            return None;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        let (first_page, last_page, overflow) = page_span(range);
        if overflow {
            self.overflow.push(seq);
        } else {
            for page in first_page..=last_page {
                self.buckets.entry(page).or_default().push(seq);
            }
        }
        self.entries.insert(
            seq,
            Entry {
                range,
                kind,
                identity,
                seq,
                overflow,
            },
        );
        Some(SurfaceId(seq))
    }

    /// Replace one identity with a newly recorded surface: the
    /// old identity is retired (its surface goes to the owner's
    /// graveyard) and the new one records latest, so overlap
    /// answers name it after everything recorded before. A
    /// replacement range naming no surface changes nothing.
    pub fn replace(
        &mut self,
        old: SurfaceId,
        range: GuestRange,
        kind: SurfaceKind,
        identity: SurfaceIdentity,
    ) -> Option<SurfaceId> {
        if !range.names_surface() || !self.entries.contains_key(&old.0) {
            return None;
        }
        self.remove(old);
        self.insert(range, kind, identity)
    }

    /// Retire one identity. The surface behind it is the
    /// owner's to destroy after its fence (graveyard rule);
    /// emptied buckets are deleted so the bucket map cannot
    /// grow with dead pages.
    pub fn remove(&mut self, id: SurfaceId) -> bool {
        let Some(entry) = self.entries.remove(&id.0) else {
            return false;
        };
        if entry.overflow {
            self.overflow.retain(|seq| *seq != id.0);
        } else {
            let (first_page, last_page, _) = page_span(entry.range);
            for page in first_page..=last_page {
                if let std::collections::btree_map::Entry::Occupied(mut bucket) =
                    self.buckets.entry(page)
                {
                    bucket.get_mut().retain(|seq| *seq != id.0);
                    if bucket.get().is_empty() {
                        bucket.remove();
                    }
                }
            }
        }
        true
    }

    /// What one identity names, for identity proof by the
    /// owning cache.
    pub fn describe(&self, id: SurfaceId) -> Option<(GuestRange, SurfaceKind, SurfaceIdentity)> {
        self.entries
            .get(&id.0)
            .map(|entry| (entry.range, entry.kind, entry.identity))
    }

    /// Every surface overlapping `range`, in record order. Only
    /// entries sharing a guest page with the range, plus the
    /// overflow list, are visited; the visit count is kept so
    /// the ledger can price the query.
    pub fn overlapping(&mut self, range: GuestRange) -> Vec<(SurfaceId, SurfaceKind)> {
        self.queries += 1;
        if !range.names_surface() {
            return Vec::new();
        }
        let (first_page, last_page, wide) = page_span(range);
        let mut candidates: Vec<u64> = Vec::new();
        if wide {
            candidates.extend(self.entries.keys().copied());
        } else {
            for page in first_page..=last_page {
                if let Some(bucket) = self.buckets.get(&page) {
                    candidates.extend_from_slice(bucket);
                }
            }
            candidates.extend_from_slice(&self.overflow);
            candidates.sort_unstable();
            candidates.dedup();
        }
        let mut found = Vec::new();
        for seq in candidates {
            self.visited += 1;
            if let Some(entry) = self.entries.get(&seq)
                && entry.range.overlaps(range)
            {
                found.push((SurfaceId(entry.seq), entry.kind));
            }
        }
        found
    }

    /// The latest recorded surface overlapping `range`: whether
    /// a pass loads its own image or a reformatted neighbour's
    /// is this answer.
    pub fn latest_overlapping(&mut self, range: GuestRange) -> Option<(SurfaceId, SurfaceKind)> {
        self.overlapping(range).into_iter().last()
    }

    /// The latest recorded surface of one kind overlapping
    /// `range`. Loads judge within their kind: a depth surface
    /// never answers a colour load, however recent it is.
    pub fn latest_overlapping_kind(
        &mut self,
        range: GuestRange,
        kind: SurfaceKind,
    ) -> Option<SurfaceId> {
        self.overlapping(range)
            .into_iter()
            .rev()
            .find(|(_, entry_kind)| *entry_kind == kind)
            .map(|(id, _)| id)
    }

    /// The latest recorded surface of one kind and identity
    /// overlapping `range`: the same range at another format or
    /// sample count does not answer.
    pub fn latest_overlapping_identity(
        &mut self,
        range: GuestRange,
        kind: SurfaceKind,
        identity: SurfaceIdentity,
    ) -> Option<SurfaceId> {
        self.overlapping(range)
            .into_iter()
            .rev()
            .find(|(id, entry_kind)| {
                *entry_kind == kind
                    && self
                        .entries
                        .get(&id.0)
                        .is_some_and(|entry| entry.identity == identity)
            })
            .map(|(id, _)| id)
    }

    /// The guest CPU wrote `range`: every surface it overwrote
    /// dies now, colour and depth alike, and their identities
    /// are returned for the owner's graveyard, to be destroyed
    /// only after the fence of the frame that last used them.
    /// Nothing else is invalidated, and a zero-byte or
    /// address-zero write invalidates nothing. This is not
    /// scene-store retirement: whether a new colour store keeps
    /// an overlapping identity for the overlay, and a depth
    /// store retires what it overlaps, stays the owning cache's
    /// judgement, made before it records.
    pub fn invalidate_guest_write(&mut self, range: GuestRange) -> Vec<SurfaceId> {
        let doomed: Vec<SurfaceId> = self
            .overlapping(range)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        for id in &doomed {
            self.remove(*id);
        }
        doomed
    }

    pub fn queries(&self) -> u64 {
        self.queries
    }

    /// Entries a query had to look at, summed over all queries.
    /// Against the old whole-store walk this is the number that
    /// must fall; the bench below prices the shape only.
    pub fn visited(&self) -> u64 {
        self.visited
    }

    /// Live bucket count, so a test can pin that removal
    /// deletes emptied buckets instead of leaking pages.
    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(addr: u32, bytes: u64) -> GuestRange {
        GuestRange::new(addr, bytes)
    }

    fn ident(format: u32, samples: u32) -> SurfaceIdentity {
        SurfaceIdentity::new(format, samples, 960, 544)
    }

    #[test]
    fn address_zero_and_zero_bytes_name_no_surface() {
        let mut index = SurfaceIndex::new();
        assert!(
            index
                .insert(range(0, 4096), SurfaceKind::Colour, ident(37, 1))
                .is_none()
        );
        assert!(
            index
                .insert(range(0x1000, 0), SurfaceKind::Colour, ident(37, 1))
                .is_none()
        );
        let id = index
            .insert(range(0x1000, 4096), SurfaceKind::Colour, ident(37, 1))
            .expect("real surface");
        assert!(index.overlapping(range(0, 1 << 20)).is_empty());
        assert!(index.overlapping(range(0x1000, 0)).is_empty());
        assert!(!range(0x1000, 0).overlaps(range(0x1000, 4096)));
        assert!(!range(0x1000, 4096).overlaps(range(0x1000, 0)));
        // A zero-byte guest write invalidates nothing.
        assert!(index.invalidate_guest_write(range(0x1000, 0)).is_empty());
        assert_eq!(index.len(), 1);
        assert!(index.remove(id));
        assert!(index.is_empty());
        assert_eq!(index.bucket_count(), 0, "emptied buckets are deleted");
    }

    #[test]
    fn a_huge_extent_stands_in_overflow_instead_of_bucketing_forever() {
        let mut index = SurfaceIndex::new();
        // Saturating extent: bucketing it page by page would
        // loop over an unbounded page count.
        let huge = index
            .insert(range(0x1000, u64::MAX), SurfaceKind::Colour, ident(37, 1))
            .expect("huge surface indexes");
        assert_eq!(index.overflow_len(), 1);
        assert_eq!(index.bucket_count(), 0);
        let small = index
            .insert(
                range(0x9000_0000, 0x1000),
                SurfaceKind::Depth,
                ident(124, 1),
            )
            .expect("small surface");
        // The overflow entry answers every query it overlaps,
        // in record order, and removal clears it.
        assert_eq!(
            index.overlapping(range(0x9000_0000, 0x1000)),
            vec![(huge, SurfaceKind::Colour), (small, SurfaceKind::Depth)]
        );
        assert!(index.remove(huge));
        assert_eq!(index.overflow_len(), 0);
        assert_eq!(
            index.overlapping(range(0x9000_0000, 0x1000)),
            vec![(small, SurfaceKind::Depth)]
        );
    }

    #[test]
    fn overlap_answers_in_record_order_and_latest_wins() {
        let mut index = SurfaceIndex::new();
        let under = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("under");
        let over = index
            .insert(range(0x1000, 0x800), SurfaceKind::Colour, ident(37, 1))
            .expect("overlay at same address");
        let depth = index
            .insert(range(0x1800, 0x1000), SurfaceKind::Depth, ident(124, 1))
            .expect("depth");
        index
            .insert(range(0x9000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("far away");

        let found = index.overlapping(range(0x1400, 0x800));
        assert_eq!(
            found,
            vec![
                (under, SurfaceKind::Colour),
                (over, SurfaceKind::Colour),
                (depth, SurfaceKind::Depth),
            ]
        );
        assert_eq!(
            index.latest_overlapping(range(0x1400, 0x800)),
            Some((depth, SurfaceKind::Depth))
        );
    }

    #[test]
    fn same_range_at_another_format_or_samples_stays_distinguishable() {
        let mut index = SurfaceIndex::new();
        let plain = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("plain");
        let msaa = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 4))
            .expect("same range, four samples");
        let other_format = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(44, 1))
            .expect("same range, other format");
        // Inserting replaced nothing: all three stand, latest
        // overall is the last recorded, and identity lookup
        // answers each shape with its own surface.
        assert_eq!(index.len(), 3);
        assert_eq!(
            index.latest_overlapping_kind(range(0x1000, 0x1000), SurfaceKind::Colour),
            Some(other_format)
        );
        assert_eq!(
            index.latest_overlapping_identity(
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1)
            ),
            Some(plain)
        );
        assert_eq!(
            index.latest_overlapping_identity(
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 4)
            ),
            Some(msaa)
        );
        assert_eq!(
            index.describe(msaa),
            Some((range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 4)))
        );
    }

    #[test]
    fn replace_retires_the_old_identity_and_records_latest() {
        let mut index = SurfaceIndex::new();
        let first = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("first");
        let neighbour = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("neighbour");
        let renewed = index
            .replace(
                first,
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1),
            )
            .expect("replace");
        assert_eq!(index.len(), 2);
        assert!(index.describe(first).is_none(), "old identity retired");
        assert_eq!(
            index.overlapping(range(0x1000, 0x1000)),
            vec![
                (neighbour, SurfaceKind::Colour),
                (renewed, SurfaceKind::Colour)
            ]
        );
        // A replacement naming no surface, or of a dead
        // identity, changes nothing.
        assert!(
            index
                .replace(renewed, range(0, 0x1000), SurfaceKind::Colour, ident(37, 1))
                .is_none()
        );
        assert!(
            index
                .replace(
                    first,
                    range(0x1000, 0x1000),
                    SurfaceKind::Colour,
                    ident(37, 1)
                )
                .is_none()
        );
        assert_eq!(index.len(), 2);
    }

    #[test]
    fn a_guest_write_invalidates_exactly_what_it_overwrote() {
        let mut index = SurfaceIndex::new();
        let a = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("a");
        let b = index
            .insert(range(0x2000, 0x1000), SurfaceKind::Depth, ident(124, 1))
            .expect("b");
        let c = index
            .insert(range(0x3000, 0x1000), SurfaceKind::Colour, ident(37, 1))
            .expect("c");

        // A write ending exactly where b starts overwrites a only:
        // touching ranges share no byte.
        assert_eq!(index.invalidate_guest_write(range(0x1800, 0x800)), vec![a]);
        assert_eq!(index.len(), 2);
        assert_eq!(
            index.overlapping(range(0x2000, 0x2000)),
            vec![(b, SurfaceKind::Depth), (c, SurfaceKind::Colour)]
        );
    }

    #[test]
    fn range_ends_saturate_instead_of_wrapping() {
        let top = range(u32::MAX - 0x100, 0x1_0000);
        assert!(top.overlaps(range(u32::MAX - 0x80, 0x40)));
        assert!(!top.overlaps(range(0x1000, 0x1000)));
    }

    /// Speed shape, run explicitly. Synthetic best case, not
    /// old-against-new evidence: the probe shares a page with
    /// one of 512 entries and the flat vector is not the old
    /// renderer's walk. It prices the bucket shape on this
    /// host only; it says nothing about Mali, phone frame
    /// times, or the speed gate.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_index_against_flat_walk_synthetic_best_case() {
        let mut index = SurfaceIndex::new();
        let mut flat: Vec<GuestRange> = Vec::new();
        for i in 0..512u32 {
            let r = range(0x1000_0000 + i * 0x2_0000, 0x1_0000);
            index
                .insert(r, SurfaceKind::Colour, ident(37, 1))
                .expect("insert");
            flat.push(r);
        }
        let probe = range(0x1000_0000 + 400 * 0x2_0000, 0x8000);
        let rounds = 20_000;

        let start = std::time::Instant::now();
        let mut hits = 0usize;
        for _ in 0..rounds {
            hits += flat.iter().filter(|r| r.overlaps(probe)).count();
        }
        let walk = start.elapsed();

        let start = std::time::Instant::now();
        let mut indexed_hits = 0usize;
        for _ in 0..rounds {
            indexed_hits += index.overlapping(probe).len();
        }
        let indexed = start.elapsed();

        assert_eq!(hits, indexed_hits);
        eprintln!(
            "surface overlap x{rounds} (synthetic best case): flat walk {walk:?}, index {indexed:?}, visited/query {}",
            index.visited() / index.queries().max(1)
        );
    }
}
