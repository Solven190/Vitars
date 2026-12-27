//! Retained surface cache bookkeeping, written from zero for
//! the refounded renderer (`docs/vulkan-restructure.md`,
//! restart 2026-12-27).
//!
//! Colour and depth surfaces survive between scenes exactly
//! as the guest semantics say: retained contents are loaded,
//! not cleared, and a surface dies only for a named reason.
//! This file owns that bookkeeping over [`SurfaceIndex`], with
//! no Vulkan handles: the images, views and framebuffers join
//! it when recording lands, keyed by the identities issued
//! here. What it decides today:
//!
//! - identity proof. A retained surface answers a load only
//!   when range, kind and identity all prove it is the surface
//!   asked for. A failed proof is a named verdict, never a
//!   guess and never a silent miss;
//! - retention under a byte cap. Recording past the cap
//!   retires the least recently used surfaces that are neither
//!   pinned nor staged, in that order, until the cap holds.
//!   The current chain's surfaces are pinned by the caller and
//!   are never retired under it; if everything standing is
//!   pinned, the cap is exceeded and said so in the counters
//!   instead of destroying live work;
//! - ageing by frame. A surface unused past its time-to-live
//!   retires at the sweep the caller runs per frame. Age alone
//!   never invalidates contents the guest still names: expiry
//!   only retires surfaces no scene has touched within the
//!   horizon, and a guest write invalidates immediately,
//!   whatever the age;
//! - record order. Overlapping identities keep the order they
//!   recorded in, so the latest surface overlapping a range is
//!   the load answer and an overlay never hides the surface
//!   under it.
//!
//! Graveyard rule, as in the index: every identity this cache
//! hands back retired (cap, expiry, guest write, replacement)
//! is for the owner's graveyard. The surface behind it may
//! still be read by submitted work, so destruction waits for
//! the fence of the frame that last used it.

use std::collections::BTreeMap;

use super::surface_index::{GuestRange, SurfaceId, SurfaceIdentity, SurfaceIndex, SurfaceKind};

/// Default retained byte cap. A starting value for phone
/// measurement to move, not a proven limit.
pub const DEFAULT_CAP_BYTES: u64 = 128 * 1024 * 1024;

/// Default frames a surface may stand untouched before the
/// sweep retires it.
pub const DEFAULT_TTL_FRAMES: u64 = 240;

/// One retained surface as the cache knows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceRecord {
    pub range: GuestRange,
    pub kind: SurfaceKind,
    pub identity: SurfaceIdentity,
    /// Bytes the surface occupies, priced by the caller that
    /// knows the stored grid.
    pub bytes: u64,
    /// Record sequence: the order overlap answers follow.
    pub recorded_seq: u64,
    pub last_used_frame: u64,
    /// Pinned surfaces (the current chain's) never retire for
    /// cap or age.
    pub pinned: bool,
    /// Staged surfaces stand outside the cap until committed:
    /// work in progress is not retention.
    pub staged: bool,
}

/// Whether a retained surface proves it is the one asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityProof {
    Exact,
    /// No surface stands under that identity.
    Missing,
    RangeMismatch,
    KindMismatch,
    /// Same range and kind, another format, sample count or
    /// stored extent.
    IdentityMismatch,
}

/// What recording one surface retired to hold the cap, in
/// retirement order, for the owner's graveyard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Retired {
    pub ids: Vec<SurfaceId>,
    pub bytes: u64,
}

/// Retained colour and depth surfaces: the index, the records
/// behind its identities, and the counters a frame log reads.
#[derive(Debug)]
pub struct SurfaceCache {
    index: SurfaceIndex,
    records: BTreeMap<SurfaceId, SurfaceRecord>,
    cap_bytes: u64,
    ttl_frames: u64,
    retained_bytes: u64,
    next_seq: u64,
    proofs_exact: u64,
    proofs_failed: u64,
    retired_for_cap: u64,
    retired_for_age: u64,
    cap_exceeded: u64,
}

impl SurfaceCache {
    pub fn new(cap_bytes: u64, ttl_frames: u64) -> Self {
        Self {
            index: SurfaceIndex::new(),
            records: BTreeMap::new(),
            cap_bytes,
            ttl_frames,
            retained_bytes: 0,
            next_seq: 0,
            proofs_exact: 0,
            proofs_failed: 0,
            retired_for_cap: 0,
            retired_for_age: 0,
            cap_exceeded: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    pub fn record(&self, id: SurfaceId) -> Option<&SurfaceRecord> {
        self.records.get(&id)
    }

    /// Record one retained surface at `frame`. A range naming
    /// no surface records nothing. Past the cap, least
    /// recently used unpinned, unstaged surfaces retire (never
    /// the one just recorded) and their identities return for
    /// the graveyard.
    pub fn record_surface(
        &mut self,
        range: GuestRange,
        kind: SurfaceKind,
        identity: SurfaceIdentity,
        bytes: u64,
        frame: u64,
        staged: bool,
    ) -> Option<(SurfaceId, Retired)> {
        let id = self.index.insert(range, kind, identity)?;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.records.insert(
            id,
            SurfaceRecord {
                range,
                kind,
                identity,
                bytes,
                recorded_seq: seq,
                last_used_frame: frame,
                pinned: false,
                staged,
            },
        );
        if !staged {
            self.retained_bytes = self.retained_bytes.saturating_add(bytes);
        }
        let retired = self.enforce_cap(Some(id));
        Some((id, retired))
    }

    /// Commit a staged surface into retention: its bytes join
    /// the cap accounting and the cap is enforced.
    pub fn commit_staged(&mut self, id: SurfaceId, frame: u64) -> Retired {
        match self.records.get_mut(&id) {
            Some(record) if record.staged => {
                record.staged = false;
                record.last_used_frame = frame;
                self.retained_bytes = self.retained_bytes.saturating_add(record.bytes);
            }
            _ => return Retired::default(),
        }
        self.enforce_cap(Some(id))
    }

    /// Pin or unpin one surface. The current chain pins what
    /// it reads and writes; pinned surfaces retire for neither
    /// cap nor age, only for a guest write or replacement.
    pub fn set_pinned(&mut self, id: SurfaceId, pinned: bool) -> bool {
        match self.records.get_mut(&id) {
            Some(record) => {
                record.pinned = pinned;
                true
            }
            None => false,
        }
    }

    /// Mark one surface used at `frame`, renewing its age.
    pub fn touch(&mut self, id: SurfaceId, frame: u64) -> bool {
        match self.records.get_mut(&id) {
            Some(record) => {
                record.last_used_frame = frame;
                true
            }
            None => false,
        }
    }

    /// Prove a retained surface is the one a load asks for.
    /// Exact proof touches the surface at `frame`; a failed
    /// proof is counted and named, and touches nothing.
    pub fn prove(
        &mut self,
        id: SurfaceId,
        range: GuestRange,
        kind: SurfaceKind,
        identity: SurfaceIdentity,
        frame: u64,
    ) -> IdentityProof {
        let proof = match self.records.get(&id) {
            None => IdentityProof::Missing,
            Some(record) if record.range != range => IdentityProof::RangeMismatch,
            Some(record) if record.kind != kind => IdentityProof::KindMismatch,
            Some(record) if record.identity != identity => IdentityProof::IdentityMismatch,
            Some(_) => IdentityProof::Exact,
        };
        match proof {
            IdentityProof::Exact => {
                self.proofs_exact += 1;
                self.touch(id, frame);
            }
            _ => self.proofs_failed += 1,
        }
        proof
    }

    /// The latest surface of one kind and identity overlapping
    /// `range`, proved exact before it answers: the load path.
    /// Overlapping identities answer in record order, latest
    /// last, through [`SurfaceCache::overlapping`].
    pub fn latest_proved(
        &mut self,
        range: GuestRange,
        kind: SurfaceKind,
        identity: SurfaceIdentity,
        frame: u64,
    ) -> Option<SurfaceId> {
        let id = self
            .index
            .latest_overlapping_identity(range, kind, identity)?;
        let record = self.records.get(&id)?;
        // The index answered by identity; the record must agree
        // on kind and identity, and overlap the range. Anything
        // else is a bookkeeping bug, answered as no surface
        // rather than a wrong load.
        if record.kind != kind || record.identity != identity || !record.range.overlaps(range) {
            self.proofs_failed += 1;
            return None;
        }
        self.proofs_exact += 1;
        self.touch(id, frame);
        Some(id)
    }

    /// Every retained surface overlapping `range`, in record
    /// order.
    pub fn overlapping(&mut self, range: GuestRange) -> Vec<SurfaceId> {
        self.index
            .overlapping(range)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    /// The guest CPU wrote `range`: every surface it overwrote
    /// retires now, pinned or not, and the identities return
    /// for the graveyard.
    pub fn invalidate_guest_write(&mut self, range: GuestRange) -> Retired {
        let ids = self.index.invalidate_guest_write(range);
        let mut retired = Retired::default();
        for id in ids {
            if let Some(record) = self.records.remove(&id) {
                if !record.staged {
                    self.retained_bytes = self.retained_bytes.saturating_sub(record.bytes);
                    retired.bytes += record.bytes;
                }
                retired.ids.push(id);
            }
        }
        retired
    }

    /// Retire one surface by identity, for replacement. The
    /// identity returns in the retired set for the graveyard.
    pub fn retire(&mut self, id: SurfaceId) -> Retired {
        let mut retired = Retired::default();
        if self.index.remove(id)
            && let Some(record) = self.records.remove(&id)
        {
            if !record.staged {
                self.retained_bytes = self.retained_bytes.saturating_sub(record.bytes);
                retired.bytes = record.bytes;
            }
            retired.ids.push(id);
        }
        retired
    }

    /// Age sweep at `frame`: unpinned, unstaged surfaces
    /// untouched for more than the time-to-live retire, oldest
    /// use first. Pinned and staged surfaces stand.
    pub fn sweep(&mut self, frame: u64) -> Retired {
        let mut doomed: Vec<(u64, SurfaceId)> = self
            .records
            .iter()
            .filter(|(_, record)| {
                !record.pinned
                    && !record.staged
                    && frame.saturating_sub(record.last_used_frame) > self.ttl_frames
            })
            .map(|(id, record)| (record.last_used_frame, *id))
            .collect();
        doomed.sort();
        let mut retired = Retired::default();
        for (_, id) in doomed {
            let one = self.retire(id);
            retired.bytes += one.bytes;
            retired.ids.extend(one.ids);
            self.retired_for_age += 1;
        }
        retired
    }

    /// Hold the byte cap by retiring least recently used
    /// unpinned, unstaged surfaces, sparing `keep`. When
    /// nothing retireable stands and the cap still does not
    /// hold, the excess is counted, not hidden: live work is
    /// never destroyed to satisfy accounting.
    fn enforce_cap(&mut self, keep: Option<SurfaceId>) -> Retired {
        let mut retired = Retired::default();
        while self.retained_bytes > self.cap_bytes {
            let victim = self
                .records
                .iter()
                .filter(|(id, record)| Some(**id) != keep && !record.pinned && !record.staged)
                .min_by_key(|(_, record)| (record.last_used_frame, record.recorded_seq))
                .map(|(id, _)| *id);
            let Some(victim) = victim else {
                self.cap_exceeded += 1;
                break;
            };
            let one = self.retire(victim);
            retired.bytes += one.bytes;
            retired.ids.extend(one.ids);
            self.retired_for_cap += 1;
        }
        retired
    }

    pub fn proofs_exact(&self) -> u64 {
        self.proofs_exact
    }

    pub fn proofs_failed(&self) -> u64 {
        self.proofs_failed
    }

    pub fn retired_for_cap(&self) -> u64 {
        self.retired_for_cap
    }

    pub fn retired_for_age(&self) -> u64 {
        self.retired_for_age
    }

    pub fn cap_exceeded(&self) -> u64 {
        self.cap_exceeded
    }

    /// Index queries and visits, for the frame ledger.
    pub fn index_queries(&self) -> u64 {
        self.index.queries()
    }

    pub fn index_visited(&self) -> u64 {
        self.index.visited()
    }
}

impl Default for SurfaceCache {
    fn default() -> Self {
        Self::new(DEFAULT_CAP_BYTES, DEFAULT_TTL_FRAMES)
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

    fn record(cache: &mut SurfaceCache, addr: u32, bytes: u64, frame: u64) -> (SurfaceId, Retired) {
        cache
            .record_surface(
                range(addr, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1),
                bytes,
                frame,
                false,
            )
            .expect("record")
    }

    #[test]
    fn identity_proof_names_every_failure() {
        let mut cache = SurfaceCache::new(1 << 20, 100);
        let (id, _) = record(&mut cache, 0x1000, 4096, 1);
        assert_eq!(
            cache.prove(
                id,
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1),
                2
            ),
            IdentityProof::Exact
        );
        assert_eq!(
            cache.prove(
                id,
                range(0x2000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1),
                3
            ),
            IdentityProof::RangeMismatch
        );
        assert_eq!(
            cache.prove(
                id,
                range(0x1000, 0x1000),
                SurfaceKind::Depth,
                ident(37, 1),
                3
            ),
            IdentityProof::KindMismatch
        );
        assert_eq!(
            cache.prove(
                id,
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 4),
                3
            ),
            IdentityProof::IdentityMismatch
        );
        cache.retire(id);
        assert_eq!(
            cache.prove(
                id,
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1),
                4
            ),
            IdentityProof::Missing
        );
        assert_eq!(cache.proofs_exact(), 1);
        assert_eq!(cache.proofs_failed(), 4);
    }

    #[test]
    fn the_cap_retires_least_recently_used_and_spares_pinned() {
        let mut cache = SurfaceCache::new(10_000, 1000);
        let (a, _) = record(&mut cache, 0x1000, 4000, 1);
        let (b, _) = record(&mut cache, 0x2000, 4000, 2);
        cache.touch(a, 5);
        // Recording c passes the cap: b is least recently used.
        let (c, retired) = record(&mut cache, 0x3000, 4000, 6);
        assert_eq!(retired.ids, vec![b]);
        assert_eq!(cache.retained_bytes(), 8000);
        assert_eq!(cache.retired_for_cap(), 1);

        cache.set_pinned(a, true);
        cache.touch(c, 7);
        // a is pinned and oldest; c retires instead when d lands.
        let (_d, retired) = record(&mut cache, 0x4000, 4000, 8);
        assert_eq!(retired.ids, vec![c]);
        assert!(cache.record(a).is_some(), "pinned stands");
    }

    #[test]
    fn a_cap_that_cannot_hold_is_counted_not_forced() {
        let mut cache = SurfaceCache::new(1000, 1000);
        let (a, _) = record(&mut cache, 0x1000, 800, 1);
        cache.set_pinned(a, true);
        // b alone passes the cap and a is pinned: nothing
        // retireable stands, the excess is counted.
        let (_b, retired) = record(&mut cache, 0x2000, 800, 2);
        assert!(retired.ids.is_empty());
        assert_eq!(cache.retained_bytes(), 1600);
        assert_eq!(cache.cap_exceeded(), 1);
    }

    #[test]
    fn staged_surfaces_stand_outside_the_cap_until_committed() {
        let mut cache = SurfaceCache::new(1000, 1000);
        let (staged, retired) = cache
            .record_surface(
                range(0x1000, 0x1000),
                SurfaceKind::Colour,
                ident(37, 1),
                5000,
                1,
                true,
            )
            .expect("staged");
        assert!(retired.ids.is_empty());
        assert_eq!(cache.retained_bytes(), 0);
        // Committing joins the cap accounting; the surface
        // itself is kept, the excess counted.
        let retired = cache.commit_staged(staged, 2);
        assert!(retired.ids.is_empty());
        assert_eq!(cache.retained_bytes(), 5000);
        assert_eq!(cache.cap_exceeded(), 1);
    }

    #[test]
    fn the_sweep_retires_only_untouched_unpinned_surfaces() {
        let mut cache = SurfaceCache::new(1 << 20, 10);
        let (old, _) = record(&mut cache, 0x1000, 100, 1);
        let (pinned, _) = record(&mut cache, 0x2000, 100, 1);
        let (fresh, _) = record(&mut cache, 0x3000, 100, 1);
        cache.set_pinned(pinned, true);
        cache.touch(fresh, 15);
        // At frame 16, old and pinned are 15 frames untouched:
        // past the horizon of 10, but pinned stands.
        let retired = cache.sweep(16);
        assert_eq!(retired.ids, vec![old]);
        assert_eq!(cache.retired_for_age(), 1);
        assert!(cache.record(pinned).is_some());
        assert!(cache.record(fresh).is_some());
        // Exactly at the horizon nothing retires.
        assert!(cache.sweep(25).ids.is_empty());
    }

    #[test]
    fn record_order_and_guest_write_invalidation_hold() {
        let mut cache = SurfaceCache::new(1 << 20, 1000);
        let (under, _) = record(&mut cache, 0x1000, 100, 1);
        let (over, _) = cache
            .record_surface(
                range(0x1000, 0x800),
                SurfaceKind::Colour,
                ident(37, 4),
                100,
                2,
                false,
            )
            .expect("overlay");
        assert_eq!(
            cache.overlapping(range(0x1000, 0x1000)),
            vec![under, over],
            "record order, overlay last"
        );
        assert_eq!(
            cache.latest_proved(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 1), 3),
            Some(under),
            "identity lookup answers its own shape"
        );
        assert_eq!(
            cache.latest_proved(range(0x1000, 0x1000), SurfaceKind::Colour, ident(37, 4), 3),
            Some(over)
        );
        cache.set_pinned(under, true);
        // A guest write retires pinned surfaces too.
        let retired = cache.invalidate_guest_write(range(0x1000, 0x1000));
        assert_eq!(retired.ids, vec![under, over]);
        assert!(cache.is_empty());
        assert_eq!(cache.retained_bytes(), 0);
    }

    /// Synthetic speed shape, run explicitly: prices the
    /// proved-lookup path on this host only.
    #[test]
    #[ignore = "bench: run with --ignored"]
    fn bench_latest_proved_synthetic() {
        let mut cache = SurfaceCache::new(1 << 30, u64::MAX);
        for i in 0..512u32 {
            cache
                .record_surface(
                    range(0x1000_0000 + i * 0x2_0000, 0x1_0000),
                    SurfaceKind::Colour,
                    ident(37, 1),
                    0x1_0000,
                    1,
                    false,
                )
                .expect("record");
        }
        let probe = range(0x1000_0000 + 400 * 0x2_0000, 0x1_0000);
        let rounds = 20_000;
        let start = std::time::Instant::now();
        let mut hits = 0usize;
        for frame in 0..rounds {
            if cache
                .latest_proved(probe, SurfaceKind::Colour, ident(37, 1), frame)
                .is_some()
            {
                hits += 1;
            }
        }
        eprintln!(
            "surface latest_proved x{rounds} (synthetic): {:?}, hits {hits}, visited/query {}",
            start.elapsed(),
            cache.index_visited() / cache.index_queries().max(1)
        );
        assert_eq!(hits, rounds as usize);
    }
}
