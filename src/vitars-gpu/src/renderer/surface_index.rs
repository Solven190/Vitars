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
//! spelling ordered entries by start address instead; the
//! bench below measured it slower than the walk it replaced
//! (2.72 s against 0.93 s over 20,000 queries, debug host),
//! which is why the bucket shape stands.
//!
//! Semantics preserved from the proven behaviour: address zero
//! names no surface and overlaps nothing; range ends saturate
//! instead of wrapping; record order decides which overlapping
//! surface is latest; a surface is invalidated only by an
//! observed guest write, never by age alone (ageing stays with
//! the cache that owns the surfaces).

use std::collections::BTreeMap;

/// One guest byte range: start address and extent. The extent
/// is priced by the kind that owns the surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

    pub fn overlaps(self, other: GuestRange) -> bool {
        if self.addr == 0 || other.addr == 0 {
            return false;
        }
        (self.addr as u64) < other.end() && (other.addr as u64) < self.end()
    }
}

/// Which retained kind an entry is. Colour and depth share the
/// index because a guest write invalidates both, and a sampled
/// surface may name either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    Colour,
    Depth,
}

/// Identity of one indexed surface, issued in record order.
/// Opaque: callers keep it beside the surface it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SurfaceId(u64);

#[derive(Clone, Copy, Debug)]
struct Entry {
    range: GuestRange,
    kind: SurfaceKind,
    seq: u64,
}

/// Guest page the buckets key on. A display surface spans a
/// few dozen pages; a query touches only its own pages.
const PAGE_BYTES: u64 = 64 * 1024;

/// A probe spanning more pages than this falls back to walking
/// the entries: bucketing a whole-address-space query would
/// visit every bucket anyway.
const MAX_BUCKET_PAGES: u64 = 4096;

fn page_of(addr: u64) -> u64 {
    addr / PAGE_BYTES
}

/// Surfaces bucketed by guest page, so several identities may
/// share one address (an overlay and the surface under it)
/// without either hiding the other, and a query visits only
/// the entries sharing a page with its range.
#[derive(Debug, Default)]
pub struct SurfaceIndex {
    entries: BTreeMap<u64, Entry>,
    buckets: BTreeMap<u64, Vec<u64>>,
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

    /// Index one retained surface. Address zero is refused: it
    /// names no surface, and indexing it would let a null target
    /// answer a load.
    pub fn insert(&mut self, range: GuestRange, kind: SurfaceKind) -> Option<SurfaceId> {
        if range.addr == 0 {
            return None;
        }
        let seq = self.next_seq;
        self.next_seq += 1;
        let first_page = page_of(range.addr as u64);
        let last_page = page_of(range.end().saturating_sub(1).max(range.addr as u64));
        for page in first_page..=last_page {
            self.buckets.entry(page).or_default().push(seq);
        }
        self.entries.insert(seq, Entry { range, kind, seq });
        Some(SurfaceId(seq))
    }

    pub fn remove(&mut self, id: SurfaceId) -> bool {
        let Some(entry) = self.entries.remove(&id.0) else {
            return false;
        };
        let first_page = page_of(entry.range.addr as u64);
        let last_page = page_of(
            entry
                .range
                .end()
                .saturating_sub(1)
                .max(entry.range.addr as u64),
        );
        for page in first_page..=last_page {
            if let Some(bucket) = self.buckets.get_mut(&page) {
                bucket.retain(|seq| *seq != id.0);
            }
        }
        true
    }

    /// Every surface overlapping `range`, in record order. Only
    /// entries sharing a guest page with the range are visited;
    /// the visit count is kept so the ledger can price the query.
    pub fn overlapping(&mut self, range: GuestRange) -> Vec<(SurfaceId, SurfaceKind)> {
        self.queries += 1;
        if range.addr == 0 {
            return Vec::new();
        }
        let first_page = page_of(range.addr as u64);
        let last_page = page_of(range.end().saturating_sub(1).max(range.addr as u64));
        let mut candidates: Vec<u64> = Vec::new();
        if last_page - first_page < MAX_BUCKET_PAGES {
            for page in first_page..=last_page {
                if let Some(bucket) = self.buckets.get(&page) {
                    candidates.extend_from_slice(bucket);
                }
            }
            candidates.sort_unstable();
            candidates.dedup();
        } else {
            candidates.extend(self.entries.keys().copied());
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
    pub fn latest_overlapping(
        &mut self,
        range: GuestRange,
    ) -> Option<(SurfaceId, SurfaceKind)> {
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

    /// The guest CPU wrote `range`: every surface it overwrote
    /// dies now, colour and depth alike, and their identities
    /// are returned so the owner destroys or recycles them.
    /// Nothing else is invalidated. This is not scene-store
    /// retirement: whether a new colour store keeps an
    /// overlapping identity for the overlay, and a depth store
    /// retires what it overlaps, stays the owning cache's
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
    /// must fall; the bench below measures the same claim.
    pub fn visited(&self) -> u64 {
        self.visited
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(addr: u32, bytes: u64) -> GuestRange {
        GuestRange::new(addr, bytes)
    }

    #[test]
    fn address_zero_names_no_surface() {
        let mut index = SurfaceIndex::new();
        assert!(index.insert(range(0, 4096), SurfaceKind::Colour).is_none());
        let id = index
            .insert(range(0x1000, 4096), SurfaceKind::Colour)
            .expect("real surface");
        assert!(index.overlapping(range(0, 1 << 20)).is_empty());
        assert_eq!(index.len(), 1);
        assert!(index.remove(id));
        assert!(index.is_empty());
    }

    #[test]
    fn overlap_answers_in_record_order_and_latest_wins() {
        let mut index = SurfaceIndex::new();
        let under = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour)
            .expect("under");
        let over = index
            .insert(range(0x1000, 0x800), SurfaceKind::Colour)
            .expect("overlay at same address");
        let depth = index
            .insert(range(0x1800, 0x1000), SurfaceKind::Depth)
            .expect("depth");
        index
            .insert(range(0x9000, 0x1000), SurfaceKind::Colour)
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
    fn a_guest_write_invalidates_exactly_what_it_overwrote() {
        let mut index = SurfaceIndex::new();
        let a = index
            .insert(range(0x1000, 0x1000), SurfaceKind::Colour)
            .expect("a");
        let b = index
            .insert(range(0x2000, 0x1000), SurfaceKind::Depth)
            .expect("b");
        let c = index
            .insert(range(0x3000, 0x1000), SurfaceKind::Colour)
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

    /// Speed evidence, run explicitly: the index against the old
    /// whole-store walk on the same retained set. Host numbers
    /// only; they say nothing about Mali or phone frame times.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_index_against_whole_store_walk() {
        let mut index = SurfaceIndex::new();
        let mut flat: Vec<GuestRange> = Vec::new();
        for i in 0..512u32 {
            let r = range(0x1000_0000 + i * 0x2_0000, 0x1_0000);
            index.insert(r, SurfaceKind::Colour).expect("insert");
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
            "surface overlap x{rounds}: whole-store walk {walk:?}, index {indexed:?}, visited/query {}",
            index.visited() / index.queries().max(1)
        );
    }
}
