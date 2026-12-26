use super::*;

/// The `[start, end)` byte ranges of a `len`-byte window that `cover` (sorted, disjoint, relative
/// to the window) leaves out.
fn uncovered(len: usize, cover: &[(u32, u32)]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut from = 0usize;
    cover
        .iter()
        .map(move |&(s, t)| ((s as usize).min(len), (t as usize).min(len)))
        .chain(std::iter::once((len, len)))
        .filter_map(move |(s, t)| {
            let gap = (s > from).then_some((from, s));
            from = from.max(t);
            gap
        })
}

/// A [`GuestCtx`]'s stamp operations as a [`StampMap`], for the
/// engines whose map is not lendable: the proof code runs one
/// form, and only a lent map may leave the guest thread. Its
/// landing accounting forwards the memory's own: under
/// parallel resumes a peer core's stamper overlaps a proof
/// inside a host call exactly as it overlaps a worker's, and
/// the trait default's claim that none can was the hole that
/// let the guest-thread proof record a stamp over a landing
/// still in flight.
struct CtxStampMap<'a, 'b>(&'a GuestCtx<'b>);

impl StampMap for CtxStampMap<'_, '_> {
    fn dirty_since(&self, off: usize, len: usize, stamp: u8) -> Option<bool> {
        self.0
            .dirty_since(self.0.base.wrapping_add(off as u32), len, stamp)
    }
    fn bump_epoch(&self) -> Option<(u8, bool)> {
        self.0.bump_dirty_epoch()
    }
    fn epoch(&self) -> Option<u8> {
        self.0.dirty_epoch()
    }
    fn rebase_epoch(&self, floor: u8) -> Option<u8> {
        self.0.rebase_dirty_epoch(floor)
    }
    fn note_stack_range(&self, off: usize, len: usize) {
        self.0
            .note_stack_range(self.0.base.wrapping_add(off as u32), len);
    }
    fn stamp_activity_range(&self, off: usize, len: usize) -> StampActivity {
        self.0
            .stamp_activity_range(self.0.base.wrapping_add(off as u32), len)
    }
}

/// A 128-bit hash of a whole snapshot buffer, for
/// [`TextureSnapshots::record_identity`]: eight word-wise
/// accumulators over strided words, cross-mixed at the end,
/// so a return is proven over every byte at memory bandwidth
/// rather than sampled. Eight independent lanes, not two:
/// each lane is a multiply-rotate dependency chain, and two
/// chains leave a wide core waiting on multiply latency -
/// measured locally at 31 MB, 5.6 GB/s for two lanes against
/// 15.8 GB/s for eight. Identity restoration is the one
/// place a collision would serve stale texels, so it does
/// not rest on a single 64-bit fold.
pub(super) fn snapshot_content_hash(bytes: &[u8]) -> [u64; 2] {
    let mut hash = [
        0xcbf2_9ce4_8422_2325u64,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x85eb_ca77_c2b2_ae63,
        0x27d4_eb2f_1656_67c5,
        0x9fb2_1c65_1e98_df25,
    ];
    let mut chunks = bytes.chunks_exact(64);
    for chunk in &mut chunks {
        for (lane, word) in hash.iter_mut().zip(chunk.chunks_exact(8)) {
            let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
            *lane = (*lane ^ word)
                .wrapping_mul(0x0000_0100_0000_01b3)
                .rotate_left(13);
        }
    }
    let mut words = chunks.remainder().chunks_exact(8);
    for (lane, word) in hash.iter_mut().zip(&mut words) {
        let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
        *lane = (*lane ^ word)
            .wrapping_mul(0x0000_0100_0000_01b3)
            .rotate_left(13);
    }
    let tail = words.remainder();
    if !tail.is_empty() {
        let mut word = bytes.len() as u64;
        for &byte in tail {
            word = (word << 8) | byte as u64;
        }
        hash[0] = (hash[0] ^ word).wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut a =
        hash[0] ^ hash[2].rotate_left(17) ^ hash[4].rotate_left(29) ^ hash[6].rotate_left(41);
    let mut b =
        hash[1] ^ hash[3].rotate_left(23) ^ hash[5].rotate_left(37) ^ hash[7].rotate_left(53);
    a = a.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    b = b.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    a ^= b.rotate_left(29);
    b ^= a.rotate_left(31);
    [a, b]
}

/// Identity hashing is skipped for a large range streaming
/// through never-held contents: at this size the hash is a
/// flip-time tax, below it reclaim is worth more.
const IDENTITY_STREAM_MIN_BYTES: usize = 256 * 1024;
/// Changed inserts with no reclaim before a large range is
/// streaming. History keeps a range's last four contents,
/// so any cycle that could reclaim would have hit by then.
const IDENTITY_STREAM_MISSES: u8 = 8;
/// Suppressed inserts before hashing reprobes for a window:
/// a range that stops streaming gets its reclaim back.
const IDENTITY_STREAM_REPROBE: u8 = 72;

/// One guest range a compare proof checks against the
/// buffer the kept set holds for it.
pub(super) struct CompareRange {
    pub(super) addr: u32,
    pub(super) held: Arc<[u8]>,
    /// The recorded stamp translated to the current
    /// generation, where one translates: only its dirty
    /// runs need comparing. `None` compares the whole range.
    pub(super) recorded: Option<u8>,
    /// Which of the set's deps this range belongs to, and
    /// whether it is that dep's palette range rather than
    /// its snapshot range: where a compare hit records the
    /// stamp it earned. A paletted dep names two ranges, so
    /// the flattened list cannot recover this from order
    /// alone once the lock has been released and re-taken.
    pub(super) dep: usize,
    pub(super) palette: bool,
    /// The verify's recording verdicts for this range,
    /// decided while it re-checks the entry under the lock
    /// and spent by its recording pass: the resident
    /// snapshot is the held buffer, and the dep's and the
    /// decode's stamps are older than the plan's. Riding
    /// the plan, they cost no per-set allocation and no
    /// second hash probe to re-derive.
    pub(super) resident: bool,
    pub(super) record_range: bool,
    pub(super) advance_dep: bool,
    pub(super) advance_decoded: bool,
    /// Whether a changed verdict's carried copy should
    /// carry its identity hash too: the range is resident
    /// and not streaming, so the build's insert will hash
    /// the carried bytes whole to settle their identity -
    /// bytes the prover has just copied and holds hot,
    /// against the build reading them cold inside the
    /// flip settle. Decided here, under the lock, where
    /// residency and the miss streak are known; a verdict
    /// the build declines or a streak that moved since
    /// wastes at most the one prover hash.
    pub(super) carry_hash: bool,
    /// Whether the held buffer's identity hash is still
    /// unpaid, so its departure at that insert would hash
    /// it whole on the guest thread too and the prover
    /// pays it beside the copy instead.
    pub(super) carry_held_hash: bool,
}

/// A stamp miss's compare plan, taken under the snapshot
/// lock and checked with it released.
pub(super) struct ComparePlan {
    pub(super) list: Arc<[crate::capture::BoundTexture]>,
    pub(super) drop_codes: Arc<[u8]>,
    pub(super) ranges: Vec<CompareRange>,
    pub(super) dep_keys: Vec<(u32, [u32; 4])>,
    pub(super) generation: u64,
    /// The scene stamp armed when the plan was taken: the
    /// stamp a compare hit records, where it records one.
    /// The plan arms the epoch itself where none was armed,
    /// so a first compare has a stamp to record; zero then
    /// means the backing tracks no stores and nothing
    /// records. Captured here, under the lock, because the
    /// compare runs with the lock released and a guest scene
    /// may arm a newer stamp meanwhile; the verify records
    /// this stamp still, on the terms there.
    pub(super) scene_stamp: u8,
}

/// Why a stamp proof declined, named so the prover's miss
/// count splits by cause in the log instead of being guessed
/// at from a total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StampDecline {
    /// No kept set under the key.
    NoEntry,
    /// The key's bindings do not match: a fold collision.
    Collision,
    /// A per-scene set, with no dependencies to prove from.
    DepsNone,
    /// A dependency recorded no stamp.
    NoStamp,
    /// The stamp's generation does not translate to the
    /// current one: a wrap, a below-floor stamp, or a rebase
    /// older than the recorded translations.
    Generation,
    /// A resident snapshot entry holds a different buffer
    /// than the memo does.
    ResidentDiffers,
    /// The map says written, or will not answer.
    Dirty,
    /// Stamps are being falsified (bytes check, stamp
    /// verify), so no stamp proof may answer.
    CheckMode,
    /// The snapshot range sits below the map's base.
    Range,
}

/// What a stamp-only proof made of a set: proven, declined for
/// the guest ladder, or declined because a stamp landing
/// overlapped the scan - the one decline a bounded retry can
/// turn into a proof, since the landing itself is brief.
pub(super) enum StampSetOutcome {
    /// The kept list and its dropped units' codes, so a
    /// repeat answered from a job dedup re-notes the drops
    /// on the same cadence a re-proof would have.
    Hit(Arc<[crate::capture::BoundTexture]>, Arc<[u8]>),
    Miss(StampDecline),
    Activity,
}

/// One dependency's stamp proof, in the same three forms.
/// A proof carries the landing accounting's completed count
/// from its own after-scan read beside the stamp it earned:
/// the compare a sibling dependency falls to may skip
/// re-scanning this range only while that count stands, so
/// the count it checks against is the proof's, not a later
/// read a landing could have completed inside.
pub(super) enum StampProof {
    Proven((u8, u64), u64),
    Declined(StampDecline),
    Activity,
}

/// One range verdict a prover job's stamp proof remembers,
/// keyed by base, range and held buffer: distinct sets
/// sharing a dependency - alternating materials over one
/// texture - take the first set's scan verdict on that
/// range instead of rescanning its pages, re-reading the
/// landing accounting either side and re-inserting its
/// stamps per set. The held buffer rides the verdict so
/// its address cannot be reused by another buffer while
/// the job remembers it, and a repeat checks the pointer,
/// not the key alone.
///
/// A clean verdict transfers only in its own generation
/// and scene stamp, to a dep recorded at or after the
/// epoch it proved clean since: no page stamped at or
/// after the earlier epoch is stamped at or after a later
/// one either. A dirty verdict transfers only in its own
/// generation, to a dep recorded at or under the epoch it
/// declined at, by the same comparison read the other
/// way. Every other decline is re-derived, and an
/// activity decline is never remembered: its retry is
/// the point. The transfer rests on the job's terms, as
/// the set and compare-range dedups do: one deferred
/// scene, whose sync points bar a rewrite landing before
/// the apply installs the lists, so a landing after the
/// first scan is the next scene's write, not this one's.
/// The resident entry is re-checked on a hit, so a range
/// re-established over another buffer between chunks
/// declines exactly as a rescan would.
#[derive(Default)]
pub(super) struct StampDepDedup {
    verdicts: FxHashMap<(u32, u32, usize, usize), StampDepVerdict>,
    /// Ranges answered from a remembered verdict.
    pub(super) hits: u64,
}

enum StampDepVerdict {
    Proven {
        held: Arc<[u8]>,
        recorded: u8,
        scene_stamp: u8,
        generation: u64,
        /// Landings completed over the range at the proof's
        /// after-scan accounting read - see [`StampProof`].
        completed: u64,
    },
    Dirty {
        held: Arc<[u8]>,
        recorded: u8,
        generation: u64,
    },
}

impl StampDepDedup {
    /// The completed count a clean verdict for this range
    /// proved under, where one transfers to a compare naming
    /// its dirty runs since `recorded`: same range and held
    /// buffer, same generation, and the verdict proved clean
    /// since an epoch at or under `recorded`, so no page the
    /// compare would name is dirty. The caller still checks
    /// the landing accounting against the count returned -
    /// a landing completing after the proof may have written
    /// the range, and only an unchanged count says none did.
    pub(super) fn proven_clean_completed(
        &self,
        base: u32,
        addr: u32,
        len: usize,
        held: &Arc<[u8]>,
        recorded: u8,
        generation: u64,
    ) -> Option<u64> {
        match self.verdicts.get(&(base, addr, len, held.as_ptr() as usize)) {
            Some(StampDepVerdict::Proven {
                held: proven,
                recorded: since,
                generation: proven_generation,
                completed,
                ..
            }) if Arc::ptr_eq(proven, held)
                && *proven_generation == generation
                && *since <= recorded =>
            {
                Some(*completed)
            }
            _ => None,
        }
    }
}

/// Epoch arms that offered the stacks, and stack pages offered
/// across them, cumulative: their ratio is the stack span each
/// arm used to restamp, read off the stamp-prover line instead
/// of inferred from thread counts.
static STACK_ARMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STACK_PAGES_OFFERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Memo sweeps run, and sets they deleted, cumulative: the
/// no-entry decline's suspected source, counted instead of
/// inferred from the miss total.
static MEMO_SWEEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SETS_SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`STACK_ARMS`] and [`STACK_PAGES_OFFERED`] so far.
pub(super) fn stack_offer_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (STACK_ARMS.load(Relaxed), STACK_PAGES_OFFERED.load(Relaxed))
}

/// [`MEMO_SWEEPS`] and [`SETS_SWEPT`] so far.
pub(super) fn memo_sweep_stats() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (MEMO_SWEEPS.load(Relaxed), SETS_SWEPT.load(Relaxed))
}

/// Texture snapshot reads by exit, cumulative: which arm of
/// `get_or_read` answered, and the bytes offered to its
/// compare - dirty-run bytes whole, though the in-place
/// compare early-exits, so an upper bound on compared bytes. The compare phase total cannot say whether it
/// is dirty runs of written-but-unchanged textures, whole
/// textures a missing stamp forced, or establishments that
/// copied changed bytes anyway - each has a different fix,
/// so the exits are counted instead of inferred. Process
/// wide like the stack and memo counts above, and read off
/// the stamp-prover line.
static TEX_CHECKED_SCENE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_FRAME_CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_STAMP_CLEAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_DIRTY_RUNS_UNCHANGED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_DIRTY_RUNS_UNCHANGED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_DIRTY_RUNS_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_DIRTY_RUNS_CHANGED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_WHOLE_UNCHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_WHOLE_UNCHANGED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_WHOLE_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_WHOLE_CHANGED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_UNLENT_UNCHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_UNLENT_UNCHANGED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_FRESH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Re-reads a compare's changed verdict decided, taken
/// without a second compare on this thread.
static TEX_COMPARE_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_COMPARE_CHANGED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Compare-changed establishments spent from the prover's
/// carried copy, and carries the build declined back to
/// its own copy - the split that says whether moving the
/// establishment copy to the prover pays beside a guest
/// rewriting the range between the two. Subsets of the
/// compare-changed exits above, bytes likewise.
static TEX_COMPARE_CARRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_COMPARE_CARRIED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_COMPARE_CARRY_DECLINED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static TEX_COMPARE_CARRY_DECLINED_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Stamp recordings declined because a landing overlapped
/// the establishment, over every recording decision (texture,
/// vertex, index and window alike): a decline is paid back
/// as one compare on the next use, so its rate is the price
/// of landing overlap, read off the same line.
static STAMP_RECORD_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STAMP_RECORD_DECLINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One read of the texture-exit counters above.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TexReadStats {
    pub(super) checked_scene: u64,
    pub(super) frame_checked: u64,
    pub(super) stamp_clean: u64,
    pub(super) dirty_runs_unchanged: u64,
    pub(super) dirty_runs_unchanged_bytes: u64,
    pub(super) dirty_runs_changed: u64,
    pub(super) dirty_runs_changed_bytes: u64,
    pub(super) whole_unchanged: u64,
    pub(super) whole_unchanged_bytes: u64,
    pub(super) whole_changed: u64,
    pub(super) whole_changed_bytes: u64,
    pub(super) unlent_unchanged: u64,
    pub(super) unlent_unchanged_bytes: u64,
    pub(super) fresh: u64,
    pub(super) compare_changed: u64,
    pub(super) compare_changed_bytes: u64,
    pub(super) compare_carried: u64,
    pub(super) compare_carried_bytes: u64,
    pub(super) compare_carry_declined: u64,
    pub(super) compare_carry_declined_bytes: u64,
    pub(super) stamp_record_calls: u64,
    pub(super) stamp_record_declined: u64,
}

/// The texture-exit counters so far.
pub(super) fn tex_read_stats() -> TexReadStats {
    use std::sync::atomic::Ordering::Relaxed;
    TexReadStats {
        checked_scene: TEX_CHECKED_SCENE.load(Relaxed),
        frame_checked: TEX_FRAME_CHECKED.load(Relaxed),
        stamp_clean: TEX_STAMP_CLEAN.load(Relaxed),
        dirty_runs_unchanged: TEX_DIRTY_RUNS_UNCHANGED.load(Relaxed),
        dirty_runs_unchanged_bytes: TEX_DIRTY_RUNS_UNCHANGED_BYTES.load(Relaxed),
        dirty_runs_changed: TEX_DIRTY_RUNS_CHANGED.load(Relaxed),
        dirty_runs_changed_bytes: TEX_DIRTY_RUNS_CHANGED_BYTES.load(Relaxed),
        whole_unchanged: TEX_WHOLE_UNCHANGED.load(Relaxed),
        whole_unchanged_bytes: TEX_WHOLE_UNCHANGED_BYTES.load(Relaxed),
        whole_changed: TEX_WHOLE_CHANGED.load(Relaxed),
        whole_changed_bytes: TEX_WHOLE_CHANGED_BYTES.load(Relaxed),
        unlent_unchanged: TEX_UNLENT_UNCHANGED.load(Relaxed),
        unlent_unchanged_bytes: TEX_UNLENT_UNCHANGED_BYTES.load(Relaxed),
        fresh: TEX_FRESH.load(Relaxed),
        compare_changed: TEX_COMPARE_CHANGED.load(Relaxed),
        compare_changed_bytes: TEX_COMPARE_CHANGED_BYTES.load(Relaxed),
        compare_carried: TEX_COMPARE_CARRIED.load(Relaxed),
        compare_carried_bytes: TEX_COMPARE_CARRIED_BYTES.load(Relaxed),
        compare_carry_declined: TEX_COMPARE_CARRY_DECLINED.load(Relaxed),
        compare_carry_declined_bytes: TEX_COMPARE_CARRY_DECLINED_BYTES.load(Relaxed),
        stamp_record_calls: STAMP_RECORD_CALLS.load(Relaxed),
        stamp_record_declined: STAMP_RECORD_DECLINED.load(Relaxed),
    }
}

fn note_tex_exit(
    counter: &std::sync::atomic::AtomicU64,
    bytes: Option<(&std::sync::atomic::AtomicU64, u64)>,
) {
    use std::sync::atomic::Ordering::Relaxed;
    counter.fetch_add(1, Relaxed);
    if let Some((bytes_counter, n)) = bytes {
        bytes_counter.fetch_add(n, Relaxed);
    }
}

impl TextureSnapshots {
    /// A cache that knows no stacks - the unit tests' form; the engine builds one with its
    /// stacks ([`Self::with_stacks`]).
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// A cache that registers `stacks` - the engine's own list, shared with [`VitaState`].
    pub(super) fn with_stacks(stacks: GuestStacks) -> Self {
        TextureSnapshots {
            stacks,
            ..Self::default()
        }
    }

    /// Offer every known stack to the map, so a stack page reads as stored-into for every
    /// stamp held - see [`GuestMemory::note_stack_range`]. Called after EVERY successful
    /// [`GuestCtx::bump_dirty_epoch`] in this cache, wrapped or not: registration is
    /// permanent and idempotent, so a repeat offer costs a range check, and a stack noted
    /// since the last arm is registered before any proof this arm records.
    pub(super) fn register_stacks(&self, ctx: &GuestCtx) {
        self.register_stacks_map(&CtxStampMap(ctx), ctx.base);
    }

    /// [`Self::register_stacks`] over a lent stamp map - see
    /// [`StampMap`]. A stack below the region base registers
    /// nothing, as the ctx form's offset check did.
    pub(super) fn register_stacks_map(&self, map: &dyn StampMap, base: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let stacks = self.stacks.snapshot();
        STACK_ARMS.fetch_add(1, Relaxed);
        for (lo, hi) in stacks {
            if let Some(off) = lo.checked_sub(base) {
                // Pages offered, for the stamp-prover line: the
                // span each arm used to restamp whole.
                STACK_PAGES_OFFERED.fetch_add(
                    ((hi - lo) as u64).div_ceil(1 << DIRTY_SHIFT),
                    Relaxed,
                );
                map.note_stack_range(off as usize, (hi - lo) as usize);
            }
        }
    }

    /// Record whether guest threads are being resumed in
    /// parallel - see `parallel_resumes_live`.
    pub(super) fn set_parallel_resumes_live(&mut self, live: bool) {
        self.parallel_resumes_live = live;
    }

    /// May a stamp be recorded for `[addr, addr + len)` against
    /// bytes just read or proved, given the landing accounting
    /// captured before the read? Only when no stamper overlapped
    /// it: a writer that loaded the epoch before the scene armed
    /// its stamp stamps that old epoch under the recorded one,
    /// and the range then reads clean over changed bytes for
    /// ever. A stamper starting after this check loads an epoch
    /// at or after the recorded stamp, so its stamp reads dirty.
    /// Declining costs one compare on the next use, never an
    /// answer. See `StampMap`'s landing contract.
    fn stamp_recordable(
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
        before: StampActivity,
    ) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        STAMP_RECORD_CALLS.fetch_add(1, Relaxed);
        let recordable = before.quiescent() && ctx.stamp_activity_range(addr, len) == before;
        if !recordable {
            STAMP_RECORD_DECLINED.fetch_add(1, Relaxed);
        }
        recordable
    }

    /// Note ranges a compare proved changed, for the rebuild
    /// that follows: see [`Self::compare_changed`].
    pub(super) fn note_compare_changed(&mut self, ranges: &[ChangedRange]) {
        for changed in ranges {
            self.compare_changed
                .insert(changed.range, changed.carry.clone());
        }
    }

    /// Drop notes the rebuild did not consume.
    pub(super) fn clear_compare_changed(&mut self, ranges: &[ChangedRange]) {
        for changed in ranges {
            self.compare_changed.remove(&changed.range);
        }
    }

    /// Whether a noted changed range is one this decode is a
    /// function of, so no scene or stamp shortcut may answer
    /// for it ahead of the re-read.
    fn decoded_compare_changed(&self, e: &DecodedEntry) -> bool {
        !self.compare_changed.is_empty()
            && (e.snap.is_some_and(|s| self.compare_changed.contains_key(&s))
                || e.palette
                    .as_ref()
                    .is_some_and(|p| self.compare_changed.contains_key(&p.snap)))
    }

    /// The current bytes of the texture of `len` bytes at guest address `addr`,
    /// reusing the retained snapshot when guest memory still holds the same bytes.
    pub(super) fn get_or_read(&mut self, ctx: &GuestCtx, addr: u32, len: usize) -> Arc<[u8]> {
        self.get_or_read_known(ctx, addr, len, false)
    }

    /// [`Self::get_or_read`] where a stamp proof has just
    /// declined this decode's inputs dirty: the untouched
    /// scan below would only repeat that verdict, so the
    /// re-read goes straight to naming the dirty runs -
    /// the scan that decides the bytes, empty where a
    /// newer recorded stamp already covers the store.
    /// The falsifier modes keep their scan: a dirty
    /// decline never arises there, and their whole point
    /// is comparing where the stamps say untouched.
    fn get_or_read_known(
        &mut self,
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
        known_dirty: bool,
    ) -> Arc<[u8]> {
        let known_dirty =
            known_dirty && texture_check() != TextureCheck::Bytes && !stamp_verify();
        let _owner = vitars_platform::heap::owner_scope(vitars_platform::heap::Owner::TextureSnapshot);
        // One epoch per scene, taken at the scene's first snapshot - see `restamp` for why this
        // is not per texture, and what it cost when it was.
        self.arm_scene_stamp(ctx);
        // The landing accounting before any read or proof below:
        // a stamp is recorded only if no stamper overlapped it.
        let activity = ctx.stamp_activity_range(addr, len);
        // A USE, RECORDED BEFORE ANY OF THE LADDER BELOW. This is what makes eviction
        // possible at all: without it the only orders available are insertion and hash order,
        // and neither says which textures the title is still drawing. Every exit from this
        // function is a use of `(addr, len)` - the shortcut returns as much as the re-read - so
        // the stamp goes at the top rather than being repeated down each of the six paths.
        self.used.insert((addr, len), self.frame_seq);
        // The retained buffer, kept past the borrow below so the re-read at the bottom can
        // hand back the SAME `Arc` when the bytes turn out to be identical - see there.
        let mut retained: Option<Arc<[u8]>> = None;
        // Whether this call already armed the whole range
        // before an establishment read of it.
        let mut establishment_armed = false;
        // The unlent compare below already proved a change:
        // the establishment copy owes no second compare.
        let mut unlent_changed = false;
        // The whole compare proved a change: the establishment
        // below is a changed exit, not a fresh one.
        let mut whole_changed = false;
        // The held buffer a compare already proved the
        // establishment bytes differ from, for the insert to
        // spend instead of re-scanning old against new to the
        // first difference that compare already found. The
        // whole and unlent verdicts name live bytes the copy
        // below has yet to take, so they ride only on the
        // baton, where no guest runs between the two; under
        // parallel resumes a peer could store the held bytes
        // back in between, and the insert compares as before.
        let mut changed_from: Option<Arc<[u8]>> = None;
        // CLONED out of the map rather than borrowed from it: the page-granular re-read below
        // needs `&mut self` (it keeps a scratch buffer and re-stamps), and an `Arc` clone is a
        // refcount where holding the borrow is a restructuring of everything under it.
        let existing = self.entries.get(&(addr, len)).cloned();
        // A compare already proved this range changed against
        // the resident buffer: establish it whole, with no
        // second compare of bytes already decided. Where the
        // prover carried its copy beside the verdict and the
        // carry's terms still stand - see [`CarriedBytes`] -
        // that buffer establishes here and this thread copies
        // nothing; a declined or absent carry copies live
        // bytes exactly as the bare verdict always did.
        // Consumed here even where a scene shortcut would
        // have answered, so a stale checked mark cannot serve
        // the held bytes over the verdict. The whole range
        // arms before either establishment, as it armed
        // before the copy: a store after it traps and stamps
        // at or after the stamp recorded below, and an access
        // between the prover's arm and this one completed a
        // landing the carry's accounting check declines on.
        if let Some(existing) = &existing
            && let Some(carry) = self.compare_changed.remove(&(addr, len))
        {
            self.checked_this_scene.insert((addr, len));
            self.mutable.insert((addr, len));
            self.arm_range(ctx, addr, len);
            let had_carry = carry.is_some();
            let carried = carry.filter(|carry| {
                self.scene_stamp != 0
                    && ctx.dirty_epoch().is_some()
                    && carry.base == ctx.base
                    && carry.generation == self.stamp_generation
                    && (Arc::ptr_eq(existing, &carry.held)
                        || Arc::ptr_eq(existing, &carry.bytes))
                    && carry.activity.quiescent()
                    && ctx.stamp_activity_range(addr, len) == carry.activity
            });
            note_tex_exit(
                &TEX_COMPARE_CHANGED,
                Some((&TEX_COMPARE_CHANGED_BYTES, len as u64)),
            );
            let bytes = match carried {
                Some(carry) => {
                    note_tex_exit(
                        &TEX_COMPARE_CARRIED,
                        Some((&TEX_COMPARE_CARRIED_BYTES, len as u64)),
                    );
                    // An earlier build already established the
                    // carried buffer resident: its identity
                    // stands, and re-inserting it would only
                    // compare it against itself whole.
                    if !Arc::ptr_eq(existing, &carry.bytes) {
                        self.insert_inner(
                            addr,
                            len,
                            carry.bytes.clone(),
                            None,
                            Some(&carry),
                            Some(&carry.held),
                        );
                    }
                    carry.bytes
                }
                None => {
                    if had_carry {
                        note_tex_exit(
                            &TEX_COMPARE_CARRY_DECLINED,
                            Some((&TEX_COMPARE_CARRY_DECLINED_BYTES, len as u64)),
                        );
                    }
                    let bytes = ctx.read_bytes_arc(addr, len);
                    crate::perf::note_bytes(crate::perf::Phase::DrawTextures, bytes.len());
                    self.insert_inner(addr, len, bytes.clone(), None, None, None);
                    bytes
                }
            };
            if Self::stamp_recordable(ctx, addr, len, activity) {
                self.restamp(ctx, addr, len);
            }
            return bytes;
        }
        if let Some(p) = existing {
            let p = &p;
            retained = Some(p.clone());
            // Already compared this scene: on the baton the guest
            // cannot have run since, so nothing can have changed.
            // Under parallel resumes a peer core may have stored
            // since - or be storing now - so the shortcut is not
            // taken and the repeat drops to the stamp proof below.
            if !self.checked_this_scene.insert((addr, len)) && !self.parallel_resumes_live {
                note_tex_exit(&TEX_CHECKED_SCENE, None);
                return p.clone();
            }
            // OPT-IN ONLY (`VITARS_TEXTURE_CHECK=frame`): compare a texture never
            // seen to change once per FRAME instead of once per SCENE.
            //
            // MEASURED on a live race with `bench --at`: the compare below is 40.2% of the
            // whole frame - 1332 ms of a 3.31 s window - moving 116.8 MB per frame at
            // 10.5 GB/s. It already runs at memory bandwidth, so the only thing left to
            // change is how often it runs, and a frame here is eleven scenes. Doing it per
            // frame took the title from 36.8 to 47.8 fps.
            //
            // It is NOT the default, because it is not exact and this emulator's job is to
            // be exact. A texture that changes mid-frame for the FIRST time is seen one
            // scene late (per-scene from then on, since a change puts it in `mutable`
            // permanently) - one wrong frame, which is a visible artefact and not a
            // rounding error. The strict cadence is what a claim of hardware accuracy
            // rests on, so the fast path has to be asked for, and says so when taken.
            if texture_check_per_frame()
                && !self.parallel_resumes_live
                && !self.mutable.contains(&(addr, len))
                && !self.checked_this_frame.insert((addr, len))
            {
                report_texture_check_per_frame();
                note_tex_exit(&TEX_FRAME_CHECKED, None);
                return p.clone();
            }
            // THE EXACT SHORTCUT: ask the engine whether the guest stored here at all.
            //
            // On an engine that stamps its stores ([`GuestMemory::dirty_since`]), a
            // texture no store has touched since these bytes were read CANNOT have
            // changed. That is a proof, not a sample - the same guarantee the memcmp
            // below gives - for the cost of reading one byte per 4 KB page instead of
            // every byte of the texture twice. A missing stamp or a `None` answer is
            // NOT "clean": both fall through to the compare.
            //
            // Charged to the compare phase, because it IS the compare on that engine -
            // filing it elsewhere would make the phase look solved rather than moved.
            let untouched = !known_dirty && texture_check() != TextureCheck::Bytes && {
                let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
                match self.stamps.get(&(addr, len)) {
                    Some(&s) => ctx.dirty_since(addr, len, s) == Some(false),
                    None => false,
                }
            };
            // `VITARS_STAMP_VERIFY=1`: the stamps' FALSIFIER, naming what they missed. When the
            // stamps say "untouched", compare anyway and report - once per range - every range
            // whose bytes changed regardless: a guest store that carried no mark.
            if untouched
                && stamp_verify()
                && let Some(p) = retained.as_ref()
                && ctx
                    .borrow_bytes(addr, len)
                    .is_some_and(|live| live != &p[..])
            {
                report_unstamped_change(ctx, addr, len, p);
            }
            if untouched {
                // RE-STAMP, EVEN THOUGH NOTHING WAS READ. The stamps have just PROVED
                // these bytes current as of this scene, so recording that costs a hash write
                // and makes the entry's stamp track the epoch instead of standing still at
                // whatever it was established at.
                //
                // Without it a texture that is never written keeps its original stamp for the
                // life of the run, which is what made `rebase_epoch_if_exhausted` find a floor
                // of 1 and decline to renumber every time - MEASURED: 3 wraps and 0
                // renumberings per 30-present window, with the whole mechanism inert.
                //
                // Stamp only, no re-arm: the clean scan also proves every page is
                // still armed, since the first access to an armed page stamps it
                // at or after the recorded stamp and would have read dirty here.
                // The same argument `prove_stamp_clean_map` already rests on.
                let current = retained.clone().expect("set whenever an entry exists");
                if Self::stamp_recordable(ctx, addr, len, activity) {
                    self.record_stamp(addr, len);
                }
                note_tex_exit(&TEX_STAMP_CLEAN, None);
                return current;
            }
            dirty_page_census(ctx, addr, len, &self.stamps);
            // RE-READ ONLY THE PAGES THE GUEST WROTE, when the engine can name them.
            //
            // The map has just said this range was written; it can also say WHERE, and the
            // pages it does not name provably still hold the bytes in `retained`. CENSUSED
            // in a browser over 1,600 re-read ranges: 7.1% of their pages were dirty, under
            // 2% for the large textures. So the whole-texture copy below was re-establishing
            // bytes the map already knew, and in a browser that copy crosses the guest
            // boundary.
            //
            // The answer is the same answer: pages outside the runs cannot have changed, so
            // comparing the runs decides the whole texture, and a texture that HAS changed is
            // rebuilt as `retained` with those runs overwritten - which is what guest memory
            // now holds, byte for byte.
            if let Some((current, runs)) = self.reread_dirty_runs(ctx, addr, len, retained.as_ref())
            {
                // The dirty runs were armed before the re-read
                // read them; a page outside them read clean, so
                // it was never accessed and is still armed - see
                // the untouched branch above.
                let dirty_bytes: u64 = runs.iter().map(|&(a, b)| (b - a) as u64).sum();
                match current {
                    Reread::Unchanged(p) => {
                        note_tex_exit(
                            &TEX_DIRTY_RUNS_UNCHANGED,
                            Some((&TEX_DIRTY_RUNS_UNCHANGED_BYTES, dirty_bytes)),
                        );
                        if Self::stamp_recordable(ctx, addr, len, activity) {
                            self.restamp_runs(ctx, addr, len, &runs);
                        }
                        self.run_scratch = runs;
                        return p;
                    }
                    Reread::Changed(bytes) => {
                        note_tex_exit(
                            &TEX_DIRTY_RUNS_CHANGED,
                            Some((&TEX_DIRTY_RUNS_CHANGED_BYTES, dirty_bytes)),
                        );
                        self.mutable.insert((addr, len));
                        crate::perf::note_bytes(crate::perf::Phase::DrawTextures, bytes.len());
                        self.insert_inner(
                            addr,
                            len,
                            bytes.clone(),
                            None,
                            None,
                            retained.as_ref(),
                        );
                        if Self::stamp_recordable(ctx, addr, len, activity) {
                            self.restamp_runs(ctx, addr, len, &runs);
                        }
                        self.run_scratch = runs;
                        return bytes;
                    }
                }
            }
            // Whole-range establishment follows: arm before it
            // compares or reads.
            self.arm_range(ctx, addr, len);
            establishment_armed = true;
            // Timed and COUNTED separately (see `Phase::DrawTextureCompare`): this is a
            // memcmp of the whole texture, and it is charged to the snapshot phase while
            // moving no bytes through `note_bytes` - so the phase reported "0.0 MB/frame"
            // and read as pure per-draw overhead. The bytes compared are the size of the
            // problem; the bytes re-read are only what actually changed.
            // `Some(false)` unchanged, `Some(true)` changed, `None` a backing that cannot
            // lend its bytes - which is not evidence either way, so it falls through to the
            // re-read without being recorded as mutable.
            let changed = {
                let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
                ctx.borrow_bytes(addr, len).map(|live| {
                    crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, len);
                    live != &p[..]
                })
            };
            match changed {
                Some(false) => {
                    // Through `retained`, not `p`: stamping needs `&mut self` and `p`
                    // borrows the entry table. They are the same `Arc`.
                    let current = retained.clone().expect("set whenever an entry exists");
                    // The compare has just re-established that these bytes are current,
                    // so stamp them: without this the shortcut above could never take
                    // hold for a texture whose stamp was dropped (a wrapped epoch, a
                    // cleared cache), and it would pay the full compare for ever.
                    if Self::stamp_recordable(ctx, addr, len, activity) {
                        self.restamp(ctx, addr, len);
                    }
                    note_tex_exit(
                        &TEX_WHOLE_UNCHANGED,
                        Some((&TEX_WHOLE_UNCHANGED_BYTES, len as u64)),
                    );
                    return current;
                }
                // Seen to change ONCE is enough to keep it on the per-scene cadence for
                // the rest of the run. This is the set the frame-cadence shortcut above
                // deliberately does not apply to.
                Some(true) => {
                    whole_changed = true;
                    self.mutable.insert((addr, len));
                    if !self.parallel_resumes_live {
                        changed_from = Some(p.clone());
                    }
                    // Already proved different - the re-read below must not compare again.
                    retained = None;
                }
                // Unlent whole: decide without materialising
                // the range - see [`Self::unlent_unchanged`].
                // Where it cannot decide, the copy below
                // decides exactly as before.
                None => match self.unlent_unchanged(ctx, addr, len, p) {
                    Some(true) => {
                        let current = retained.clone().expect("set whenever an entry exists");
                        if Self::stamp_recordable(ctx, addr, len, activity) {
                            self.restamp(ctx, addr, len);
                        }
                        note_tex_exit(
                            &TEX_UNLENT_UNCHANGED,
                            Some((&TEX_UNLENT_UNCHANGED_BYTES, len as u64)),
                        );
                        return current;
                    }
                    Some(false) => {
                        unlent_changed = true;
                        if !self.parallel_resumes_live {
                            changed_from = Some(p.clone());
                        }
                    }
                    None => {}
                },
            }
        }
        // COUNTED, BECAUSE ON THE BROWSER THIS *IS* THE COMPARE AND IT LOOKED FREE.
        //
        // An engine that can LEND its bytes compares them in place above and charges the
        // volume to `DrawTextureCompare`. An engine that cannot - the browser, permanently -
        // reaches here every scene a texture is not proven clean, copies the whole texture
        // across the guest boundary purely to find out whether it changed, and then usually
        // hands the retained buffer back. That copy was charged to NOTHING unless the bytes
        // had actually changed, so the one engine that pays it reported 0.0 MB for it.
        // [[vitars-count-bytes-when-there-is-no-clock]]: a volume only one engine pays is
        // exactly the volume that needs a counter.
        // Straight into an `Arc` - see `read_bytes_arc` for the pass this saves on a path
        // that, on the browser, copies whole textures across the guest boundary every scene.
        if !establishment_armed {
            // Fresh establishment read: arm before it.
            self.arm_range(ctx, addr, len);
        }
        let raw = ctx.read_bytes_arc(addr, len);
        if retained.is_some() && !unlent_changed {
            crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, raw.len());
        }
        // A resident range the unlent compare above could
        // not decide reaches here, and the copy is its
        // compare: consumers key their decode and upload
        // caches on this buffer's IDENTITY, so handing back
        // a fresh `Arc` holding byte-identical pixels would
        // re-decode and re-upload an unchanged texture every
        // scene. Same answer, same bytes, one buffer.
        let was_resident = retained.is_some();
        if let Some(p) = &retained
            && !unlent_changed
        {
            if bytes_eq(&raw, p) {
                let current = p.clone();
                if Self::stamp_recordable(ctx, addr, len, activity) {
                    self.restamp(ctx, addr, len);
                }
                note_tex_exit(
                    &TEX_UNLENT_UNCHANGED,
                    Some((&TEX_UNLENT_UNCHANGED_BYTES, len as u64)),
                );
                return current;
            }
            // The copy itself just proved the change against
            // this held buffer, both immutable now: the
            // insert spends that verdict at any cadence.
            changed_from = Some(p.clone());
        }
        // A resident entry the copy proved different, or a
        // whole compare that already did, is a changed
        // establishment; no resident entry is a fresh one
        // (an evicted return included - it establishes again).
        if whole_changed || was_resident {
            note_tex_exit(
                &TEX_WHOLE_CHANGED,
                Some((&TEX_WHOLE_CHANGED_BYTES, len as u64)),
            );
        } else {
            note_tex_exit(&TEX_FRESH, None);
        }
        let bytes: Arc<[u8]> = raw;
        crate::perf::note_bytes(crate::perf::Phase::DrawTextures, bytes.len());
        // No resident entry: an evicted identity the stamp map
        // still proves clean restores without hashing the
        // return (see `stamp_restored_identity`). Checked
        // after the read, so a write landing during it stamps
        // its pages first and the scan sees them dirty.
        let proven = (!was_resident)
            .then(|| self.stamp_restored_identity(ctx, addr, len))
            .flatten();
        self.insert_inner(
            addr,
            len,
            bytes.clone(),
            proven,
            None,
            changed_from.as_ref(),
        );
        if Self::stamp_recordable(ctx, addr, len, activity) {
            self.restamp(ctx, addr, len);
        }
        bytes
    }

    /// Whether guest memory still holds `retained` over
    /// `[addr, addr + len)`, where borrowing the whole range
    /// was refused: `Some` where the compare decides without
    /// materialising the range, `None` where it cannot and
    /// the establishment copy decides as before. The caller
    /// has already armed the whole range, as it arms before
    /// the lent compare.
    ///
    /// A retained buffer shorter than the range is the
    /// clamped prefix an establishment past the region end
    /// copied; that prefix is exactly what a re-read would
    /// copy again, and a backing that lends it - while
    /// refusing one byte more, so the prefix is the whole
    /// resident part - compares it in place. A retained
    /// buffer of the range's own length over a range the
    /// region wholly maps is a backing that cannot lend:
    /// read it through the reused scratch in chunks and
    /// stop at the first difference, where the whole copy
    /// allocated, zeroed and copied every byte to learn
    /// the same verdict. Every other shape - a range below
    /// the region, a buffer longer than its range, a
    /// prefix no backing lends - declines whole.
    fn unlent_unchanged(
        &mut self,
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
        retained: &Arc<[u8]>,
    ) -> Option<bool> {
        let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
        if retained.len() < len {
            let live = ctx.borrow_bytes(addr, retained.len())?;
            if ctx.borrow_bytes(addr, retained.len() + 1).is_some() {
                return None;
            }
            crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, retained.len());
            return Some(live == &retained[..]);
        }
        if retained.len() != len || !ctx.maps_range(addr, len) {
            return None;
        }
        const CHUNK: usize = 256 * 1024;
        if self.compare_scratch.len() < CHUNK {
            self.compare_scratch.resize(CHUNK, 0);
        }
        let mut at = 0;
        while at < len {
            let n = (len - at).min(CHUNK);
            crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, n);
            ctx.read_into(addr + at as u32, &mut self.compare_scratch[..n]);
            if self.compare_scratch[..n] != retained[at..at + n] {
                return Some(false);
            }
            at += n;
        }
        Some(true)
    }

    /// Record that this entry's bytes are current as of THIS SCENE, so a later
    /// [`GuestMemory::dirty_since`] can prove nothing has touched them.
    ///
    /// # THE EPOCH IS ONE BYTE, AND ADVANCING IT PER SNAPSHOT SPENT IT IN HALF A FRAME
    /// This used to call [`GuestCtx::bump_dirty_epoch`] itself, once per re-stamped texture.
    /// The epoch is a single byte, compared with `>=`, so it may not wrap silently - on wrap the
    /// whole dirty map is zeroed and every stamp taken before it is dropped as a lie.
    ///
    /// MEASURED on a live race with `bench --at 7400`: hundreds of re-stamps a frame against
    /// **254** usable epoch values. The map was therefore wiped repeatedly and almost no stamp
    /// survived long enough to prove anything, so the shortcut this mechanism exists for barely
    /// fired and nearly every texture fell through to the full memcmp. Half the guest CPU was
    /// spent proving, the hard way, something the stamps already knew.
    ///
    /// **The A/B, same build, same window, dirty map ON in both arms** - which was the retired
    /// BROWSER's configuration, and it was the only engine that ran with it:
    ///
    /// | arm | `texture snapshot compare` | bytes/frame | frame |
    /// |---|---|---|---|
    /// | epoch per snapshot | 35.9% of the window | 76.2 MB | ~22.2 ms (45 fps) |
    /// | one epoch per scene | **2.8%** | **2.9 MB** | **10.9 ms (92 fps)** |
    ///
    /// A 26x cut in bytes moved and 2.05x on guest CPU, from advancing a counter less often.
    ///
    /// The epoch does not need to advance per texture. It needs to advance whenever the GUEST
    /// may have run since the last batch of stamps, and within a scene every snapshot is taken
    /// from host calls that cannot be preempted. So it advances ONCE per scene ([`Self::
    /// scene_stamp`]), which is eleven times a frame on this title instead of five hundred, and
    /// the byte now lasts about twenty-three frames rather than half of one.
    ///
    /// A store made during this scene writes the current epoch, which EQUALS the stamp recorded
    /// here, and `>=` reports it dirty - so sharing one stamp across a scene stays exact in the
    /// direction that matters. It is conservative only for a page written earlier in the same
    /// scene, which costs one compare and then re-stamps clean.
    /// Re-establish a retained texture by reading only the pages the guest stored into.
    /// `None` when the engine cannot name them (no dirty map, or a range it will not answer
    /// for), which leaves the caller on the whole-texture path exactly as before.
    ///
    /// See the call site for the census that motivates it. The bytes charged to
    /// `DrawTextureCompare` are the dirty bytes compared, which is the point.
    ///
    /// The dirty runs come back with the answer: they are the pages the
    /// caller must re-arm, and the caller hands the buffer back as
    /// `run_scratch` once it has.
    pub(super) fn reread_dirty_runs(
        &mut self,
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
        retained: Option<&Arc<[u8]>>,
    ) -> Option<(Reread, Vec<(usize, usize)>)> {
        let retained = retained?;
        if retained.len() != len {
            return None;
        }
        // THE A/B ARM. `VITARS_TEX_PAGE_READ=0` puts every re-read back on the whole-
        // texture path, which is the one thing that can separate "the picture is wrong because
        // a page was believed clean" from any other cause - on a device, where a bisect costs a
        // run each. The exactness argument is a proof and there is a test for it, so this is
        // not a default anyone is expected to change; it is the falsifier.
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| {
            !matches!(
                crate::knobs::var("VITARS_TEX_PAGE_READ").as_deref(),
                Ok("0")
            )
        }) {
            return None;
        }
        let mut runs = std::mem::take(&mut self.run_scratch);
        runs.clear();
        let answered = {
            let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
            ctx.dirty_runs_since(addr, len, *self.stamps.get(&(addr, len))?, &mut runs)
        };
        if answered.is_none() {
            self.run_scratch = runs;
            return None;
        }
        // A RANGE THE GUEST WROTE ALMOST ALL OF GOES BACK ON THE WHOLE-TEXTURE PATH.
        //
        // When the content HAS changed, this path owes a copy of the retained buffer to build
        // the new one on, so a texture that is dirty end to end would read everything AND
        // clone it - more traffic than the plain re-read, not less. The census says that is
        // rare (large textures came back under 2% dirty), and this makes it cost nothing when
        // it happens instead of costing double.
        let dirty_bytes: usize = runs.iter().map(|&(a, b)| b - a).sum();
        if dirty_bytes * 4 > len * 3 {
            self.run_scratch = runs;
            return None;
        }
        // COMPARE THE RUNS IN PLACE when the backing can lend the range.
        //
        // The read loop below copies every dirty run out of guest memory to
        // compare it - an allocation, a copy and a memcmp per run, and for a
        // changed texture a second copy of each piece into the rebuilt
        // buffer. On a device log that was the compare phase: 8.7 ms over
        // 777 entries and 4 MB a present, traffic the whole-texture compare
        // below already avoids by borrowing. One borrow of the range, the
        // runs compared where they lie, and a copy only when a run actually
        // changed - of the live bytes whole, which the clean pages already
        // proved equal to `retained`, so it is the same buffer the read
        // loop builds with one pass instead of two. A backing that cannot
        // lend, or the `VITARS_INPLACE_COMPARE=0` control, keeps the read
        // loop exactly as it was.
        if runs.is_empty() {
            // Every page clean: the shortcut above should have caught this,
            // but a map that says so here says the same thing, and the
            // answer is the retained buffer.
            return Some((Reread::Unchanged(retained.clone()), runs));
        }
        // Arm the dirty runs before reading them: the pages
        // outside them are still armed, and a store racing
        // this re-read must stamp whichever page it lands on.
        for &(start, end) in &runs {
            self.arm_range(ctx, addr + start as u32, end - start);
        }
        if inplace_compare() {
            let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
            if let Some(live) = ctx.borrow_bytes(addr, len) {
                crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, dirty_bytes);
                let changed = runs
                    .iter()
                    .any(|&(start, end)| live[start..end] != retained[start..end]);
                return Some((
                    if changed {
                        Reread::Changed(live.to_vec().into())
                    } else {
                        Reread::Unchanged(retained.clone())
                    },
                    runs,
                ));
            }
        }
        let mut changed = false;
        let mut fresh: Vec<u8> = Vec::new();
        for &(start, end) in runs.iter() {
            let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
            let piece = ctx.read_bytes(addr + start as u32, end - start);
            crate::perf::note_bytes(crate::perf::Phase::DrawTextureCompare, piece.len());
            if piece.len() != end - start {
                // A short read means the range is not fully backed; fall back to the whole
                // path rather than inventing the tail.
                self.run_scratch = runs;
                return None;
            }
            if !changed && piece[..] != retained[start..end] {
                changed = true;
                fresh = retained.to_vec();
            }
            if changed {
                fresh[start..end].copy_from_slice(&piece);
            }
        }
        Some((
            if changed {
                Reread::Changed(fresh.into())
            } else {
                Reread::Unchanged(retained.clone())
            },
            runs,
        ))
    }

    /// Arm store trapping over `[addr, addr + len)` BEFORE
    /// reading the bytes a stamp will certify.
    ///
    /// The stamp recorded after an establishment says no store
    /// landed since the bytes were read, and arming only after
    /// the read cannot say that once guest threads run
    /// concurrently: a store landing between the read and the
    /// arm reaches an unprotected page direct, stamps nothing,
    /// and every later proof calls the stale bytes clean. Armed
    /// first, the same store traps and stamps its page at or
    /// after the scene stamp, so the next proof re-reads; a
    /// store before the arm is in the bytes the read returns.
    /// Under the baton no store can land either way, so this
    /// only moves the arm the establishment already paid for.
    fn arm_range(&self, ctx: &GuestCtx, addr: u32, len: usize) {
        if self.scene_stamp != 0 {
            ctx.protect_range(addr, len);
        }
    }

    /// Record the scene stamp for an establishment whose
    /// range was armed before it read - see [`Self::arm_range`].
    /// Recording never arms: an arm here would be after the
    /// read it certifies.
    pub(super) fn restamp(&mut self, _ctx: &GuestCtx, addr: u32, len: usize) {
        if self.scene_stamp != 0 {
            self.stamps.insert((addr, len), self.scene_stamp);
        }
    }

    /// [`Self::restamp`] without the re-arm, for a proof whose clean scan
    /// already showed every page still armed.
    fn record_stamp(&mut self, addr: u32, len: usize) {
        if self.scene_stamp != 0 {
            self.stamps.insert((addr, len), self.scene_stamp);
        }
    }

    /// [`Self::restamp`] for a dirty re-read, whose runs were
    /// armed before it read them.
    fn restamp_runs(&mut self, _ctx: &GuestCtx, addr: u32, len: usize, _runs: &[(usize, usize)]) {
        if self.scene_stamp != 0 {
            self.stamps.insert((addr, len), self.scene_stamp);
        }
    }

    /// The stamp recorded for `snap`, with its generation, for a memo
    /// entry to carry - see [`DecodedEntry::stamp`].
    pub(super) fn proof_stamp(&self, snap: (u32, usize)) -> Option<(u8, u64)> {
        self.stamps
            .get(&snap)
            .map(|&s| (s, self.stamp_generation))
    }

    /// RE-PROVE A SNAPSHOT FROM THE DIRTY MAP ALONE, or decline.
    ///
    /// The cross-scene re-proof of a kept set or decode used to run
    /// the whole [`Self::get_or_read`] ladder per dependency: recency
    /// and cadence inserts, the entry clone, the stamp lookup, the
    /// dirty scan, then [`Self::restamp`] - a stamp insert plus
    /// `protect_range` re-arming store trapping over every page of
    /// the texture, every scene. None of that past the scan decides
    /// anything: the pages were armed when the snapshot was
    /// established, and a clean scan says nothing accessed them
    /// since (an access stamps its page at the then-current epoch,
    /// which is at or after the recorded stamp), so they are still
    /// armed and the retained bytes are still guest memory's.
    ///
    /// What remains is the scan itself, charged to the compare
    /// phase as the ladder charged it, plus the recency record
    /// eviction orders by, once per frame. Declining is always
    /// safe: the caller runs the full ladder, which re-establishes
    /// every fact this shortcut skipped. It declines when the
    /// stamps are being falsified (`bytes` check, stamp verify),
    /// when the copied stamp does not translate to the current
    /// generation (a wrap, or below a rebase floor), when a
    /// resident snapshot entry is
    /// not the very buffer the memo holds (for a paletted
    /// expansion that buffer is the INDEX buffer it was built
    /// from, and its palette is proved beside it - see
    /// [`Self::prove_inputs_clean_map`]), when
    /// the map says written or will not answer, and when a stamp
    /// landing overlapped the scan (see [`StampMap`]'s landing
    /// accounting - the guest-thread form never sees one, the
    /// lent form declines and leaves the set to the ladder).
    ///
    /// This is also the half of texture proving that needs no guest
    /// BYTES - only the stamp map and the retained buffers - which
    /// is what a resolver worker needs lent to it; see
    /// `set_resolver_attached` for the edges that remain.
    ///
    /// Returns the stamp to store in place of `stamp`.
    /// Over a lent stamp map: no
    /// guest bytes, no guest-memory lock - the form a proving
    /// worker off the guest thread runs. See [`StampMap`] for
    /// the landing accounting this validates before recording.
    ///
    /// `scene_scoped` is the guest thread's form: the proof is
    /// for the live scene, so it also marks the snapshot checked
    /// for that scene. The worker form passes `false` - its
    /// scene is a deferred one, not the guest's live scene, and
    /// the scene-scoped marks (`checked_this_scene`, an entry's
    /// `valid_scene`) belong to the guest thread alone: a worker
    /// writing them would let a later guest draw skip its dirty
    /// check on the strength of a proof made for another scene,
    /// over bytes the guest may have written since.
    pub(super) fn prove_stamp_clean_map(
        &mut self,
        map: &dyn StampMap,
        base: u32,
        snap: (u32, usize),
        stamp: Option<(u8, u64)>,
        used_frame: &mut u64,
        held: &Arc<[u8]>,
        scene_scoped: bool,
    ) -> StampProof {
        if texture_check() == TextureCheck::Bytes || stamp_verify() {
            return StampProof::Declined(StampDecline::CheckMode);
        }
        let Some(stamp) = stamp else {
            return StampProof::Declined(StampDecline::NoStamp);
        };
        // Arming first: a wrap or rebase here renumbers the
        // epoch, and the translation below then answers for
        // the renumbering it just made - a rebase translates,
        // a wrap declines.
        self.arm_scene_stamp_map(map, base);
        if self.scene_stamp == 0 {
            return StampProof::Declined(StampDecline::Generation);
        }
        let Some(recorded) = self.translate_stamp(stamp) else {
            return StampProof::Declined(StampDecline::Generation);
        };
        // A resident entry holding a different buffer declines:
        // the range was re-established over the memo's bytes. An
        // EVICTED entry does not: the memo holds the buffer and
        // a clean scan proves guest memory still holds those
        // bytes, so residency decided nothing - it only turned
        // every evicted dep into a miss whose ladder re-read and
        // hashed the texture to rediscover it unchanged.
        let resident = match self.entries.get(&snap) {
            Some(entry) if Arc::ptr_eq(entry, held) => true,
            Some(_) => return StampProof::Declined(StampDecline::ResidentDiffers),
            None => false,
        };
        let Some(off) = snap.0.checked_sub(base) else {
            return StampProof::Declined(StampDecline::Range);
        };
        // The landing accounting over this range, read either
        // side of the scan: a stamper overlapping it - still
        // in flight, or completed during it - declines the
        // proof instead of letting it record the armed stamp
        // over a stamp that lands underneath it; a stamper
        // landing elsewhere cannot fool this scan and does
        // not decline it. See `StampMap`. Arming above is
        // outside the window on purpose: a stamper that
        // completed before the first read has landed its stamp
        // where the scan sees it, and the arm's own stack
        // registration is not a writer racing the proof.
        let activity = map.stamp_activity_range(off as usize, snap.1);
        if !activity.quiescent() {
            // A landing in flight declines whatever the scan
            // would say; do not spend the scan to learn it.
            return StampProof::Activity;
        }
        let clean = {
            let _t = crate::perf::scope(crate::perf::Phase::DrawTextureCompare);
            map.dirty_since(off as usize, snap.1, recorded) == Some(false)
        };
        let after = map.stamp_activity_range(off as usize, snap.1);
        if after != activity {
            return StampProof::Activity;
        }
        if !clean {
            return StampProof::Declined(StampDecline::Dirty);
        }
        if *used_frame != self.frame_seq {
            if resident {
                self.used.insert(snap, self.frame_seq);
            }
            *used_frame = self.frame_seq;
        }
        // Keep the map stamp fresh, or the rebase retain
        // ages a memo-proven entry out and the next proof
        // pays the full ladder. No re-arm: see above. The stamp
        // recorded here is safe to share with the guest thread's
        // ladder - a later write stamps at or after it - unlike
        // the scene-scoped mark below. An evicted entry gets no
        // orphan stamp or checked mark: the dep carries the
        // returned stamp, and a later re-read must still run
        // its own ladder.
        if resident {
            self.stamps.insert(snap, self.scene_stamp);
            if scene_scoped {
                self.checked_this_scene.insert(snap);
            }
        }
        StampProof::Proven((self.scene_stamp, self.stamp_generation), after.completed)
    }

    /// A copied stamp in the current generation's numbering,
    /// translated across each recorded rebase since it was
    /// taken, or `None` where no translation reaches it: a
    /// wrap cleared the record, the stamp sat below a
    /// rebase floor, or it predates the oldest translation
    /// kept. See [`RebaseTranslation`] for why the shifted
    /// stamp proves exactly what the original did.
    fn translate_stamp(&self, stamp: (u8, u64)) -> Option<u8> {
        let (mut epoch, mut generation) = stamp;
        while generation != self.stamp_generation {
            let t = self
                .rebase_translations
                .iter()
                .find(|t| t.old_generation == generation)?;
            if epoch < t.floor {
                return None;
            }
            epoch -= t.shift;
            generation += 1;
        }
        Some(epoch)
    }

    /// [`Self::prove_stamp_clean_map`] through a job's
    /// [`StampDepDedup`]: a range an earlier set of the job
    /// decided takes that verdict on the terms the dedup
    /// states, with the recency and stamp inserts a clean
    /// proof owes replicated, and every other range proves
    /// whole and is remembered where its verdict transfers.
    #[allow(clippy::too_many_arguments)]
    fn prove_range_deduped(
        &mut self,
        dedup: &mut StampDepDedup,
        map: &dyn StampMap,
        base: u32,
        snap: (u32, usize),
        stamp: Option<(u8, u64)>,
        used_frame: &mut u64,
        held: &Arc<[u8]>,
        scene_scoped: bool,
    ) -> StampProof {
        // The declines no verdict transfers over, derived
        // exactly as the whole proof derives them, before
        // any remembered verdict is consulted.
        if texture_check() == TextureCheck::Bytes || stamp_verify() || stamp.is_none() {
            return self.prove_stamp_clean_map(
                map, base, snap, stamp, used_frame, held, scene_scoped,
            );
        }
        self.arm_scene_stamp_map(map, base);
        let Some(recorded) = stamp.and_then(|stamp| self.translate_stamp(stamp)) else {
            return self.prove_stamp_clean_map(
                map, base, snap, stamp, used_frame, held, scene_scoped,
            );
        };
        if self.scene_stamp == 0 {
            return StampProof::Declined(StampDecline::Generation);
        }
        let resident = match self.entries.get(&snap) {
            Some(entry) if Arc::ptr_eq(entry, held) => true,
            Some(_) => return StampProof::Declined(StampDecline::ResidentDiffers),
            None => false,
        };
        if snap.0.checked_sub(base).is_none() {
            return StampProof::Declined(StampDecline::Range);
        }
        let key = (base, snap.0, snap.1, held.as_ptr() as usize);
        match dedup.verdicts.get(&key) {
            Some(StampDepVerdict::Proven {
                held: proven,
                recorded: since,
                scene_stamp,
                generation,
                completed,
            }) if Arc::ptr_eq(proven, held)
                && *generation == self.stamp_generation
                && *scene_stamp == self.scene_stamp
                && recorded >= *since =>
            {
                dedup.hits += 1;
                if *used_frame != self.frame_seq {
                    if resident {
                        self.used.insert(snap, self.frame_seq);
                    }
                    *used_frame = self.frame_seq;
                }
                if resident {
                    self.stamps.insert(snap, self.scene_stamp);
                    if scene_scoped {
                        self.checked_this_scene.insert(snap);
                    }
                }
                return StampProof::Proven(
                    (self.scene_stamp, self.stamp_generation),
                    *completed,
                );
            }
            Some(StampDepVerdict::Dirty {
                held: declined,
                recorded: since,
                generation,
            }) if Arc::ptr_eq(declined, held)
                && *generation == self.stamp_generation
                && recorded <= *since =>
            {
                dedup.hits += 1;
                return StampProof::Declined(StampDecline::Dirty);
            }
            _ => {}
        }
        let proof = self.prove_stamp_clean_map(
            map, base, snap, stamp, used_frame, held, scene_scoped,
        );
        match &proof {
            StampProof::Proven((scene_stamp, generation), completed) => {
                dedup.verdicts.insert(
                    key,
                    StampDepVerdict::Proven {
                        held: held.clone(),
                        recorded,
                        scene_stamp: *scene_stamp,
                        generation: *generation,
                        completed: *completed,
                    },
                );
            }
            StampProof::Declined(StampDecline::Dirty) => {
                dedup.verdicts.insert(
                    key,
                    StampDepVerdict::Dirty {
                        held: held.clone(),
                        recorded,
                        generation: self.stamp_generation,
                    },
                );
            }
            _ => {}
        }
        proof
    }

    /// [`Self::prove_stamp_clean_map`] for a decode's whole input: the
    /// snapshot range, and - for a paletted texture - the colour table
    /// beside it ([`PaletteDep`]). The buffer the memo holds for a
    /// paletted unit is the host-built expansion, which no snapshot entry
    /// can pointer-match, so the index range is proved against the index
    /// buffer that was expanded and the palette range against the table
    /// that was expanded through. Both must prove; a stamp refreshed on
    /// the first range before the second declines is one a clean scan
    /// earned, exactly as in the set proof. Returns the stamp to store
    /// for the snapshot range; the palette's is written back into `palette`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prove_inputs_clean_map(
        &mut self,
        mut dedup: Option<&mut StampDepDedup>,
        map: &dyn StampMap,
        base: u32,
        snap: (u32, usize),
        stamp: Option<(u8, u64)>,
        used_frame: &mut u64,
        held: &Arc<[u8]>,
        palette: Option<&mut PaletteDep>,
        scene_scoped: bool,
    ) -> StampProof {
        let index_held = match &palette {
            Some(p) => p.indices.clone(),
            None => held.clone(),
        };
        let (stamp, completed) = match match &mut dedup {
            Some(dedup) => self.prove_range_deduped(
                dedup,
                map,
                base,
                snap,
                stamp,
                used_frame,
                &index_held,
                scene_scoped,
            ),
            None => self.prove_stamp_clean_map(
                map,
                base,
                snap,
                stamp,
                used_frame,
                &index_held,
                scene_scoped,
            ),
        } {
            StampProof::Proven(stamp, completed) => (stamp, completed),
            declined => return declined,
        };
        if let Some(p) = palette {
            match match &mut dedup {
                Some(dedup) => self.prove_range_deduped(
                    dedup,
                    map,
                    base,
                    p.snap,
                    p.stamp,
                    &mut p.used_frame,
                    &p.palette,
                    scene_scoped,
                ),
                None => self.prove_stamp_clean_map(
                    map,
                    base,
                    p.snap,
                    p.stamp,
                    &mut p.used_frame,
                    &p.palette,
                    scene_scoped,
                ),
            } {
                StampProof::Proven(stamp, _) => p.stamp = Some(stamp),
                declined => return declined,
            }
        }
        StampProof::Proven(stamp, completed)
    }

    /// [`Self::prove_inputs_clean_map`] on the guest thread,
    /// with the decline's reason kept: a dirty decline is
    /// the verdict the ladder below stands on instead of
    /// rescanning for it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prove_inputs_clean(
        &mut self,
        ctx: &GuestCtx,
        snap: (u32, usize),
        stamp: Option<(u8, u64)>,
        used_frame: &mut u64,
        held: &Arc<[u8]>,
        palette: Option<&mut PaletteDep>,
    ) -> StampProof {
        self.prove_inputs_clean_map(
            None,
            &CtxStampMap(ctx),
            ctx.base,
            snap,
            stamp,
            used_frame,
            held,
            palette,
            true,
        )
    }

    /// THE HOST WRITES THIS TEXTURE, SO NOBODY HAS TO FIND OUT WHETHER IT CHANGED.
    ///
    /// A decoded video picture is the one texture in a frame whose bytes are authored by the
    /// ENGINE rather than by the guest: [`crate::vita::avcdec`] converts a decoder's output
    /// into the layout the title asked for and hands the surface here to write into the
    /// title's own buffer. Without this the draw that binds it then goes the whole way round
    /// the ordinary ladder to rediscover what the engine already knows - the dirty map says
    /// "written", the compare runs over the whole picture, the browser (which cannot lend its
    /// bytes) copies the picture across the guest boundary purely to compare it, and a third
    /// buffer is allocated to hold the answer.
    ///
    /// MEASURED on a phone during the movie: `draw: snapshot textures (miss path) 0.82 MB` +
    /// `draw: texture snapshot compare 2.24 MB` per frame, or ~3 MB/frame of memory traffic
    /// spent establishing that a video frame changed.
    ///
    /// So the writer hands the bytes straight to the cache, and the cache writes them: the
    /// armed pages are stamped at the current epoch, the epoch is then spent and the range
    /// armed BEFORE the write, the stamp recorded is that spent epoch, and the write itself
    /// does not stamp
    /// ([`GuestMemory::write_authored`](crate::memory::GuestMemory::write_authored)). The
    /// pre-bump stamp is what the old write-then-author sequence landed as a side effect,
    /// and it is owed to every OTHER proof covering these bytes - an overlapping snapshot
    /// under a subrange or different-length key, a vertex, index, gather, window or
    /// identity stamp - whose recorded stamp sits at or below it and which would otherwise
    /// serve the pre-picture bytes as clean for ever; the authored entry's own stamp sits
    /// above it and still proves clean. A guest store landing before the arm is overwritten
    /// by the picture; one landing after it stamps the recorded epoch and the next proof
    /// re-reads. Arming after the write, as this once did, lost the second kind whole: it
    /// landed direct on an unprotected page, stamped nothing, and every later proof called
    /// the authored bytes clean. The one epoch spent here is per PICTURE (~30 a second)
    /// against the one per scene the ordinary path spends (~330 a second). The caller holds
    /// the snapshot lock across this, so no proof can observe the entry before the bytes
    /// land.
    pub(super) fn author(&mut self, ctx: &mut GuestCtx, addr: u32, bytes: Arc<[u8]>) {
        let len = bytes.len();
        if len == 0 {
            return;
        }
        // Before the bump, so overlapping proofs dirty and
        // the authored stamp below stays above the stamp.
        ctx.stamp_authored_range(addr, len);
        // Captured after our own pre-stamp landed: a peer stamper
        // overlapping the bump, arm and write below loaded the
        // pre-bump epoch and would stamp under the authored one.
        let activity = ctx.stamp_activity_range(addr, len);
        // `None` is an engine that tracks no stores: it has no fast path to arm, the entry is
        // still the right bytes, and the ordinary compare will confirm it and cost one pass.
        let Some((stamp, wrapped)) = ctx.bump_dirty_epoch() else {
            ctx.write_bytes_authored(addr, &bytes);
            self.insert(addr, len, bytes);
            self.mutable.insert((addr, len));
            return;
        };
        self.register_stacks(ctx);
        if wrapped {
            crate::perf::note_epoch_wrap();
            self.stamps.clear();
            self.stamp_generation += 1;
            self.rebase_translations.clear();
            self.vertex_stamps.clear();
            self.index_stamps.clear();
            self.gather_memo.clear();
            self.gather_memo_bytes = 0;
            self.instanced_memo.clear();
            self.instanced_memo_bytes = 0;
            self.window_entries.clear();
            self.window_bytes = 0;
            // The scene's armed stamp predates the wrap:
            // recording it again would name an epoch no
            // later store can reach. Re-arm on next use.
            self.scene_stamp = 0;
        }
        self.insert(addr, len, bytes.clone());
        // It demonstrably changes, so it must stay on the per-scene cadence: the opt-in
        // per-FRAME shortcut in `get_or_read` deliberately does not apply to a mutable
        // texture, and a video picture is the definition of one.
        self.mutable.insert((addr, len));
        // The set and per-binding memos hold the PREVIOUS picture and are re-proven by
        // pointer identity against `entries`, so they reject themselves on their next use.
        // Nothing to clear here.
        self.stamps.insert((addr, len), stamp);
        ctx.protect_range(addr, len);
        ctx.write_bytes_authored(addr, &bytes);
        if !Self::stamp_recordable(ctx, addr, len, activity) {
            // A landing overlapped the authoring: the bytes are
            // the picture, but no stamp may certify them.
            self.stamps.remove(&(addr, len));
        }
    }

    /// The current bytes of the VERTEX buffer of `len` bytes at guest address `addr`, reusing
    /// the retained snapshot when the guest provably has not stored there since.
    ///
    /// # This is the texture shortcut, aimed at the next biggest thing the capture moves
    /// Every draw used to `read_bytes` its whole vertex range - one allocation and one full copy
    /// out of guest memory - and then convert that `Vec` into an `Arc`, which is a SECOND
    /// allocation and copy. Twice the buffer, twice, per draw. In the browser each read is also a
    /// crossing into JS.
    ///
    /// The dirty map answers "has the guest written here since I read it?" for the cost of one
    /// page-range read, and static geometry answers no for the whole run. When it answers yes the
    /// bytes are re-read, which is exactly the old behaviour, so dynamic geometry is unaffected.
    ///
    /// Returning the SAME `Arc` matters beyond the copy: the renderer's packed-vertex cache keys
    /// on this buffer's identity, so an equal-but-different buffer misses it
    /// ([[vitars-content-hash-cache-must-verify]]).
    /// The shared buffer holding exactly `bytes`, for a vertex stream this engine BUILT rather
    /// than read - the interleave of a multi-stream draw.
    ///
    /// # Why the built buffer needs an identity too
    /// `get_or_read_vertices` gives a single-stream draw a stable `Arc` across frames, and every
    /// cache downstream keys on that identity. A MULTI-stream draw had none: its rows are
    /// gathered from several guest buffers into a fresh allocation, so byte-identical geometry
    /// arrived as a different buffer every frame.
    ///
    /// MEASURED on a golf title, whose vertex programs are multi-stream throughout: the
    /// renderer's allocation-keyed packed-vertex cache missed on essentially every draw and fell
    /// through to hashing each stream in full - **7.03 MB hashed per frame**, then a full memcmp
    /// to verify the hit, together 8.9% of all busy time in a V8 profile of the worker. The
    /// hashes were finding what this interning establishes once: 463 of 671 streams were
    /// byte-identical to one already held.
    ///
    /// The comparison is what decides, exactly as everywhere else here - the fingerprint only
    /// picks the candidate ([[vitars-content-hash-cache-must-verify]]). A miss costs one
    /// allocation, which is what the caller would have paid unconditionally before.
    /// Unused today - every caller wants [`Self::intern_vertices_noting_hit`], because the HIT
    /// is what admits geometry to the gather memo. Kept as the plain question's name.
    #[allow(dead_code)]
    pub(super) fn intern_vertices(&mut self, bytes: &[u8]) -> Arc<[u8]> {
        self.intern_vertices_noting_hit(bytes).0
    }

    /// [`Self::intern_vertices`], also saying whether the bytes were ALREADY held: a hit is
    /// the second sighting of this geometry, which is what admits it to the gather memo.
    pub(super) fn intern_vertices_noting_hit(&mut self, bytes: &[u8]) -> (Arc<[u8]>, bool) {
        // `VITARS_VERTEX_INTERN=0` is the NEGATIVE CONTROL: a fresh buffer per draw, which is
        // what this path did before. An A/B arm rather than a mode - the two arms must differ in
        // one thing and be reachable from ONE build, or the comparison is between two binaries
        // ([[vitars-browser-ab-needs-a-negative-control]]).
        if !vertex_intern_enabled() {
            return (Arc::from(bytes), false);
        }
        let fp = vertex_fingerprint(bytes);
        if let Some(p) = self.vertex_by_content.get(&(bytes.len(), fp))
            && bytes_eq(bytes, p)
        {
            // A HIT pays a comparison; a MISS pays a copy. See `Phase::DrawVertexInternHit`.
            crate::perf::note_hit(crate::perf::Phase::DrawVertexInternHit);
            let p = p.clone();
            // A hit is a use - it is what keeps this entry out of the eviction below.
            self.vertex_content_used
                .insert((bytes.len(), fp), self.frame_seq);
            return (p, true);
        }
        // A MISS on a key the index already holds is a fingerprint collision, not new
        // geometry, and it costs both meshes their identity every frame. See
        // `Phase::DrawVertexInternCollide`.
        if self.vertex_by_content.contains_key(&(bytes.len(), fp)) {
            crate::perf::note_hit(crate::perf::Phase::DrawVertexInternCollide);
        }
        let made: Arc<[u8]> = Arc::from(bytes);
        // Bounded by BYTES as well as entries: an interned buffer is held by this map alone,
        // where an entry that is also in `vertex_entries` is covered by that map's budget.
        if self.vertex_content_bytes + made.len() > vertex_snapshot_budget()
            || self.vertex_by_content.len() >= VERTEX_CONTENT_INDEX_CAP
        {
            self.evict_interned_vertices(made.len());
        }
        self.vertex_content_used
            .insert((made.len(), fp), self.frame_seq);
        if let Some(old) = self
            .vertex_by_content
            .insert((made.len(), fp), made.clone())
        {
            self.vertex_content_bytes = self.vertex_content_bytes.saturating_sub(old.len());
        }
        self.vertex_content_bytes += made.len();
        (made, false)
    }

    /// The spans a gather reads, for the memo key and its stamps: each per-vertex stream's
    /// `[first row .. last row + column]`, and each per-instance or stride-0 stream's single
    /// row. `None` for a draw that reads nothing.
    ///
    /// FILLS THE CALLER'S VEC RATHER THAN RETURNING ONE. The only callers build a
    /// [`GatherKey`] to PROBE the gather memo with, and the probe is the common outcome: a
    /// returned `Vec` is an allocation and a free for every multi-stream draw (422 a frame on a
    /// baseball title's gameplay) to ask a question, not to keep an answer. The key is filed
    /// only on the rarer path that actually memoises, and clones itself there.
    pub(super) fn gather_spans_into(
        out: &mut Vec<(u32, usize, u32, u32)>,
        layout: &RowLayout,
        streams: &[VertexStreamInfo],
        bound_streams: &[u32],
        base: &[u32],
        rows: (u32, u32),
    ) {
        let (first, last) = rows;
        out.clear();
        out.extend(
            streams
                .iter()
                .enumerate()
                .filter(|(_, st)| st.column != 0)
                .map(|(si, st)| {
                    let buf = bound_streams.get(si).copied().unwrap_or(0);
                    let dst = base.get(si).copied().unwrap_or(0);
                    // A row read covers the attribute extent, which
                    // can pass the stride and the column.
                    let row_len = Self::pieces_of(layout.pieces(), si)
                        .iter()
                        .map(|p| p.src as usize + p.len as usize)
                        .max()
                        .unwrap_or(0)
                        .max(st.column as usize);
                    if st.per_instance || st.stride == 0 {
                        (buf, row_len, dst, st.column)
                    } else {
                        (
                            buf.wrapping_add(first.wrapping_mul(st.stride)),
                            (last - first) as usize * st.stride as usize + row_len,
                            dst,
                            st.column,
                        )
                    }
                }),
        );
    }

    /// The bytes of the uniform-buffer window at `addr`, from the snapshot when the dirty map
    /// proves the guest has not written it since, else re-read - handing back the SAME buffer
    /// when the bytes are unchanged, so everything keyed on the window's identity downstream
    /// (the renderer's per-pass push memo) keeps hitting.
    pub(super) fn get_or_read_window(
        &mut self, ctx: &GuestCtx, addr: u32, len: usize,
    ) -> Arc<[u8]> {
        self.get_or_read_bank(
            ctx,
            addr,
            len,
            (
                crate::perf::Phase::WindowHitStamp,
                crate::perf::Phase::WindowHitCompare,
                crate::perf::Phase::WindowMiss,
            ),
            false,
        )
    }

    /// One draw's default uniform (SA) bank at `addr`, on the
    /// window snapshot's exact proof: the dirty map, else an
    /// in-place compare, else a fresh read. A bank the guest
    /// did not rewrite since the last draw hands back the SAME
    /// allocation, so the capture stops allocating and copying
    /// both stages' banks on every draw and the identity the
    /// renderer's arena dedup keys on stands still. Counted
    /// apart from the windows, hit bytes being the copy not
    /// made, so a device log says whether a title's banks are
    /// stable enough for this to fire at all.
    pub(super) fn get_or_read_sa_bank(
        &mut self, ctx: &GuestCtx, addr: u32, len: usize,
    ) -> Arc<[u8]> {
        self.get_or_read_bank(
            ctx,
            addr,
            len,
            (
                crate::perf::Phase::SaBankHitStamp,
                crate::perf::Phase::SaBankHitCompare,
                crate::perf::Phase::SaBankMiss,
            ),
            true,
        )
    }

    fn get_or_read_bank(
        &mut self,
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
        phases: (crate::perf::Phase, crate::perf::Phase, crate::perf::Phase),
        count_hit_bytes: bool,
    ) -> Arc<[u8]> {
        if len == 0 {
            return Arc::from(&[][..]);
        }
        self.arm_scene_stamp(ctx);
        let activity = ctx.stamp_activity_range(addr, len);
        let key = (addr, len);
        if let Some((bytes, stamp)) = self.window_entries.get(&key)
            && *stamp != 0
            && ctx.dirty_since(addr, len, *stamp) == Some(false)
        {
            crate::perf::note_hit(phases.0);
            if count_hit_bytes {
                crate::perf::note_bytes(phases.0, len);
            }
            return bytes.clone();
        }
        // Establishment follows: arm before it reads.
        self.arm_range(ctx, addr, len);
        // Compared in place first - see the same step in `get_or_read_vertices`.
        if inplace_compare()
            && let Some((held, st)) = self.window_entries.get_mut(&key)
            && let Some(live) = ctx.borrow_bytes(addr, len)
            && live.len() == held.len()
            && bytes_eq(live, held)
        {
            *st = if Self::stamp_recordable(ctx, addr, len, activity) {
                self.scene_stamp
            } else {
                0
            };
            crate::perf::note_hit(phases.1);
            if count_hit_bytes {
                crate::perf::note_bytes(phases.1, len);
            }
            return held.clone();
        }
        crate::perf::note_hit(phases.2);
        crate::perf::note_bytes(phases.2, len);
        let raw = ctx.read_bytes_arc(addr, len);
        let stamp = if Self::stamp_recordable(ctx, addr, len, activity) {
            self.scene_stamp
        } else {
            0
        };
        if let Some((held, st)) = self.window_entries.get_mut(&key) {
            if bytes_eq(&raw, held) {
                *st = stamp;
                if count_hit_bytes {
                    // Proven by the compare after the read: the
                    // allocation is saved, the copy was not, so
                    // this counts as a compare hit with no bytes.
                    crate::perf::note_hit(phases.1);
                }
                return held.clone();
            }
            *held = raw.clone();
            *st = stamp;
            return raw;
        }
        // Bounded by the vertex budget, shed whole: windows are kilobytes and a clear costs
        // one re-read per window, never an answer.
        if self.window_bytes + len > vertex_snapshot_budget() {
            self.window_entries.clear();
            self.window_bytes = 0;
        }
        self.window_bytes += len;
        self.window_entries.insert(key, (raw.clone(), stamp));
        raw
    }

    /// Whether `bytes` IS the shared placeholder [`deferred_window_placeholder`] handed out for
    /// its length - by pointer, so a placeholder is recognised as blank WITHOUT scanning it.
    pub(super) fn is_window_placeholder(&self, bytes: &Arc<[u8]>) -> bool {
        self.window_placeholders
            .get(&bytes.len())
            .is_some_and(|p| Arc::ptr_eq(p, bytes))
    }

    /// A stand-in for a guest-memory WINDOW that is going to be re-snapshotted at the end of
    /// this scene anyway - see [`VitaState::capture_mem_windows`]. Carries the right LENGTH and
    /// nothing else; one allocation per distinct length for the life of the run, an `Arc` clone
    /// thereafter.
    pub(super) fn deferred_window_placeholder(&mut self, len: usize) -> Arc<[u8]> {
        // A handful of distinct window sizes per title; the cap is there so a title that sizes
        // a window per draw cannot grow this without bound, and losing an entry costs one
        // allocation.
        const CAP: usize = 256;
        if let Some(a) = self.window_placeholders.get(&len) {
            return a.clone();
        }
        if self.window_placeholders.len() >= CAP {
            self.window_placeholders.clear();
        }
        let a: Arc<[u8]> = vec![0u8; len].into();
        self.window_placeholders.insert(len, a.clone());
        a
    }

    /// A WINDOW OVER A RAW TARGET THIS FRAME RENDERED: ONLY THE BYTES THE GPU FILL LEAVES.
    ///
    /// The renderer copies a raw 64-bit target's texels over every byte of a window that lies
    /// on it (`fill_windows_from_raw_targets`), so the guest's bytes there are read, compared,
    /// carried and uploaded only to be overwritten. `cover` is those bytes, relative to `addr`
    /// (`vitars_platform::gpu::raw_window_fill_cover`, the fill's own plan over the span the
    /// renderer places); they are ZERO here and everything else is the guest's. MEASURED on a
    /// shooter's stairwell: four ~4 MiB windows over its G-buffer, read, scanned and compared at
    /// every draw and again at the resolve, were ~9 s of a 68 s phase.
    ///
    /// Held per `(addr, len)` and handed back as the SAME buffer while the cover and the
    /// uncovered bytes are unchanged, so a repeat costs a compare of the uncovered bytes - none,
    /// for a window wholly on the target.
    pub(super) fn get_or_read_covered_window(
        &mut self, ctx: &GuestCtx, addr: u32, len: usize, cover: &[(u32, u32)],
    ) -> Arc<[u8]> {
        if len == 0 {
            return Arc::from(&[][..]);
        }
        if let Some(e) = self.covered_windows.get(&(addr, len))
            && e.cover == cover
            && uncovered(len, cover).all(|(s, t)| {
                match ctx.borrow_bytes(addr.wrapping_add(s as u32), t - s) {
                Some(live) => live == &e.bytes[s..t],
                None => ctx.read_bytes(addr.wrapping_add(s as u32), t - s) == e.bytes[s..t],
                }
            })
        {
            return e.bytes.clone();
        }
        let bytes = Self::read_covered_window(ctx, addr, len, cover);
        let mut first: Option<[u8; 4]> = None;
        let blank = uncovered(len, cover).all(|(s, t)| {
            bytes[s..t].chunks(4).all(|w| {
                let mut word = [0u8; 4];
                word[..w.len()].copy_from_slice(w);
                *first.get_or_insert(word) == word
            })
        }) && first.is_some();
        // Bounded and shed whole: a handful of these a frame, and losing one costs a read.
        if self.covered_windows.len() >= 64 {
            self.covered_windows.clear();
            self.covered_by_ptr.clear();
        }
        if let Some(old) = self.covered_windows.insert(
            (addr, len),
            CoveredWindow { cover: cover.to_vec(), bytes: bytes.clone(), blank,
            },
        ) {
            self.covered_by_ptr.remove(&(old.bytes.as_ptr() as usize));
        }
        self.covered_by_ptr
            .insert(bytes.as_ptr() as usize, (addr, len));
        bytes
    }

    /// [`Self::get_or_read_covered_window`]'s read, without the memo: `cover` zero, the rest
    /// read from guest memory.
    pub(super) fn read_covered_window(
        ctx: &GuestCtx, addr: u32, len: usize, cover: &[(u32, u32)],
    ) -> Arc<[u8]> {
        let mut arc = unsafe {
            // SAFETY: a zeroed byte is an initialised byte.
            Arc::<[std::mem::MaybeUninit<u8>]>::assume_init(Arc::new_zeroed_slice(len))
        };
        let buf = Arc::get_mut(&mut arc).expect("freshly created, uniquely owned");
        for (s, t) in uncovered(len, cover) {
            ctx.read_into(addr.wrapping_add(s as u32), &mut buf[s..t]);
        }
        arc
    }

    /// Whether `bytes` came from [`Self::get_or_read_covered_window`] - by address, no scan.
    pub(super) fn is_covered_window(&self, bytes: &Arc<[u8]>) -> bool {
        self.covered_window_entry(bytes).is_some()
    }

    fn covered_window_entry(&self, bytes: &Arc<[u8]>) -> Option<(u32, usize)> {
        let key = *self.covered_by_ptr.get(&(bytes.as_ptr() as usize))?;
        self.covered_windows
            .get(&key)
            .is_some_and(|e| Arc::ptr_eq(&e.bytes, bytes))
            .then_some(key)
    }

    /// The resolve's re-read of a covered window: its uncovered bytes again when they were
    /// blank at the draw (the rule [`window_wants_reread`] applies to every window), else the
    /// same buffer. `None` for a window that is not a covered one.
    pub(super) fn reread_covered_window(
        &mut self, ctx: &GuestCtx, bytes: &Arc<[u8]>,
    ) -> Option<Arc<[u8]>> {
        let (addr, len) = self.covered_window_entry(bytes)?;
        let e = self.covered_windows.get(&(addr, len))?;
        if !e.blank {
            return Some(bytes.clone());
        }
        let cover = e.cover.clone();
        Some(self.get_or_read_covered_window(ctx, addr, len, &cover))
    }

    /// The memoised gather for `key`, if every span it read is provably unwritten since.
    pub(super) fn gather_memo_hit(&mut self, ctx: &GuestCtx, key: &GatherKey) -> Option<Arc<[u8]>> {
        let e = self.gather_memo.get_mut(key)?;
        let clean = e
            .stamps
            .iter()
            .all(|&(addr, len, stamp)| ctx.dirty_since(addr, len, stamp) == Some(false));
        if !clean {
            let old = self.gather_memo.remove(key).map_or(0, |e| e.result.len());
            self.gather_memo_bytes = self.gather_memo_bytes.saturating_sub(old);
            return None;
        }
        e.used = self.frame_seq;
        crate::perf::note_hit(crate::perf::Phase::DrawVertexGatherMemoHit);
        Some(e.result.clone())
    }

    /// File a gather under `key`, stamped with the current scene epoch, evicting the coldest
    /// entries past the vertex budget. Nothing is filed without a scene stamp: without the
    /// dirty map there is no proof to offer later.
    pub(super) fn gather_memo_file(
        &mut self,
        ctx: &GuestCtx,
        key: GatherKey, gather: Option<Arc<[u32]>>, result: Arc<[u8]>,
        activity: &[StampActivity],
    ) {
        if self.scene_stamp == 0 {
            return;
        }
        debug_assert_eq!(activity.len(), key.spans.len());
        // Landing window: a stamper overlapping the gather read
        // stamps below the scene stamp, so filing over it would
        // prove stale rows clean for ever. Declining re-gathers.
        let recordable = key
            .spans
            .iter()
            .zip(activity)
            .all(|(&(a, l, _, _), &before)| Self::stamp_recordable(ctx, a, l, before));
        if !recordable {
            return;
        }
        let budget = vertex_snapshot_budget();
        if self.gather_memo_bytes + result.len() > budget {
            let target = budget.saturating_sub(result.len() + budget / 8);
            let mut by_age: Vec<(u64, GatherKey, usize)> = self
                .gather_memo
                .iter()
                .filter(|(_, e)| e.used != self.frame_seq)
                .map(|(k, e)| (e.used, k.clone(), e.result.len()))
                .collect();
            by_age.sort_by_key(|(u, ..)| *u);
            for (_, k, n) in by_age {
                if self.gather_memo_bytes <= target {
                    break;
                }
                self.gather_memo.remove(&k);
                self.gather_memo_bytes = self.gather_memo_bytes.saturating_sub(n);
            }
        }
        // The spans were armed before the gather read them.
        let stamp = self.scene_stamp;
        let stamps = key
            .spans
            .iter()
            .map(|&(a, l, _, _)| (a, l, stamp))
            .collect();
        if let Some(old) = self.gather_memo.insert(
            key,
            GatherMemo {
                result: result.clone(),
                stamps,
                used: self.frame_seq,
                gather,
            },
        ) {
            self.gather_memo_bytes = self.gather_memo_bytes.saturating_sub(old.result.len());
        }
        self.gather_memo_bytes += result.len();
    }

    /// The most [`Self::gather_src`] keeps between draws.
    ///
    /// A single draw's stream is kilobytes; this is generous by orders of magnitude so a steady
    /// frame never reallocates, and small enough that a one-off giant read cannot leave
    /// megabytes pinned in a heap that has no way to return them.
    pub(super) const GATHER_SCRATCH_CAP: usize = 1 << 20;

    /// How many bytes the union of a draw's bound streams may exceed their sum by before the
    /// merged read stops being worth the crossing it saves.
    ///
    /// A boundary crossing is on the order of a microsecond; a `Uint8Array.set` moves several
    /// gigabytes a second, so a microsecond buys a few kilobytes. This is that break-even,
    /// rounded down - the merge exists to avoid a CALL, not to read a megabyte to save one.
    pub(super) const GATHER_SPAN_SLACK: usize = 4096;

    /// The single guest range covering every bound stream of a draw, when reading it whole
    /// beats reading the streams one at a time. `None` = read them separately.
    ///
    /// See the call site in [`Self::gather_into_scratch`] for why this is exactly equivalent
    /// and what the two guards are for.
    pub(super) fn gather_span(
        &self,
        ctx: &GuestCtx,
        streams: &[VertexStreamInfo],
        bound_streams: &[u32],
        first_vertex: u32,
        vertex_count: u32,
    ) -> Option<(u32, usize)> {
        let (mut lo, mut hi, mut sum) = (u32::MAX, 0u32, 0usize);
        let mut live = 0usize;
        for (si, st) in streams.iter().enumerate() {
            // The same rule the scatter uses: an empty COLUMN is nothing to read, and a
            // stride-0 stream is one row repeated - see `VertexStreamInfo::column`. These two
            // must agree, or a stream the scatter reads is missing from the span it slices
            // from and its offset underflows.
            if st.column == 0 {
                continue;
            }
            let buf = bound_streams.get(si).copied().unwrap_or(0);
            let (addr, want) = if st.per_instance || st.stride == 0 {
                (buf, st.column as usize)
            } else {
                (
                    buf.checked_add(first_vertex.checked_mul(st.stride)?)?,
                    (vertex_count as usize - 1)
                        .checked_mul(st.stride as usize)?
                        .checked_add(st.column as usize)?,
                )
            };
            let end = addr.checked_add(u32::try_from(want).ok()?)?;
            lo = lo.min(addr);
            hi = hi.max(end);
            sum = sum.checked_add(want)?;
            live += 1;
        }
        // One stream is already one read, and none is no read at all.
        if live < 2 {
            return None;
        }
        let span = (hi - lo) as usize;
        // The union has to be worth it, and its base has to map - see the call site.
        (span <= sum + Self::GATHER_SPAN_SLACK && ctx.maps(lo)).then_some((lo, span))
    }

    /// Read every bound stream and scatter its rows into the interleaved scratch. Returns
    /// the scratch by value; the caller puts it back (see [`Self::interleave_scratch`]).
    #[allow(clippy::too_many_arguments)]
    /// A draw's vertex buffer, as its (already rewritten) indices address it - see
    /// [`DrawIndices`]. One implementation for the draw-time and the end-of-scene read.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_draw_vertices(
        &mut self,
        ctx: &GuestCtx,
        idx: &DrawIndices,
        single_stream: bool,
        streams: &[VertexStreamInfo],
        bound_streams: &[u32],
        base: &[u32],
        layout: &RowLayout,
        stride: u32,
    ) -> Arc<[u8]> {
        let _owner = vitars_platform::heap::owner_scope(vitars_platform::heap::Owner::GeometrySnapshot);
        // THE GATHER MEMO, in front of both multi-stream paths.
        //
        // A gather is guest reads (one wasm-boundary crossing per stream), a scatter into the
        // packed row, and a content intern that hashes and compares the whole result. MEASURED
        // in a browser on a baseball title's stadium: 2.42 ms of a 13 ms frame, over 420 draws
        // - and 409 of those 420 came back from the intern as bytes it ALREADY HELD. So 97%
        // of that work re-derived a buffer whose every input page was unwritten, which the
        // dirty map can say for the cost of a few page lookups.
        //
        // A memo over this gather was tried before and REFUTED on a title that rebuilds its
        // geometry into a rotating arena: it never hit and its misses cost 4 ms a window. The
        // gate that answers that: nothing is FILED until the content intern has hit - the
        // geometry's second sighting at the same spans. An arena title never hits the intern,
        // never files, and pays one failed map probe per draw; a stable-address title files
        // on its second frame and skips the gather from its third.
        // The memo's proofs are dirty-map stamps, which need this scene's epoch armed - the
        // index read normally did that already; a draw reaching here first arms it now.
        self.arm_scene_stamp(ctx);
        if let Some(gather) = idx.gather.as_ref() {
            let _gather = crate::perf::scope(crate::perf::Phase::DrawVertexGather);
            let rows = (gather[0], gather[gather.len() - 1]);
            // The probe key is a SCRATCH key held across draws - see `gather_spans_into`. Taken
            // out of `self` and put back because the memo probe below borrows `self` mutably;
            // the guest cannot run inside a host call, so nothing can observe the gap.
            let mut key = std::mem::take(&mut self.gather_key_scratch);
            Self::gather_spans_into(&mut key.spans, layout, streams, bound_streams, base, rows);
            key.stride = stride;
            key.layout = layout.key;
            key.gather = (gather.as_ptr() as usize, gather.len());
            let hit = self.gather_memo_hit(ctx, &key);
            if let Some(hit) = hit {
                self.gather_key_scratch = key;
                crate::perf::note_bytes(crate::perf::Phase::DrawVertices, hit.len());
                return hit;
            }
            let activity: Vec<StampActivity> = key
                .spans
                .iter()
                .map(|&(a, l, _, _)| ctx.stamp_activity_range(a, l))
                .collect();
            for &(a, l, _, _) in &key.spans {
                self.arm_range(ctx, a, l);
            }
            let vertices =
                self.gather_rows_into_scratch(ctx, streams, bound_streams, layout, stride, gather);
            crate::perf::note_bytes(crate::perf::Phase::DrawVertices, vertices.len());
            let (interned, seen_before) =
                crate::perf::time(crate::perf::Phase::DrawVertexGatherIntern, || {
                    self.intern_vertices_noting_hit(&vertices)
                });
            self.interleave_scratch = vertices;
            if seen_before {
                self.gather_memo_file(ctx, key.clone(), Some(gather.clone()), interned.clone(), &activity);
            }
            self.gather_key_scratch = key;
            return interned;
        }
        if single_stream {
            // The overwhelmingly common case is one per-vertex stream, whose rows are already
            // contiguous: take them in one read rather than one per vertex (this path runs for
            // every draw of every frame, over meshes of thousands of vertices).
            //
            // ...and better than one read: a SNAPSHOT, so a mesh the guest has not touched
            // since the last draw is not read at all. See `get_or_read_vertices`.
            return self.get_or_read_vertices(
                ctx,
                bound_streams[0].wrapping_add(idx.first_vertex * stride),
                (idx.vertex_count * stride) as usize,
            );
        }
        let _gather = crate::perf::scope(crate::perf::Phase::DrawVertexGather);
        if idx.vertex_count == 0 {
            return Arc::from(&[][..]);
        }
        let rows = (idx.first_vertex, idx.first_vertex + idx.vertex_count - 1);
        let mut key = std::mem::take(&mut self.gather_key_scratch);
        Self::gather_spans_into(&mut key.spans, layout, streams, bound_streams, base, rows);
        key.stride = stride;
        key.layout = layout.key;
        key.gather = (0, 0);
        let hit = self.gather_memo_hit(ctx, &key);
        if let Some(hit) = hit {
            self.gather_key_scratch = key;
            crate::perf::note_bytes(crate::perf::Phase::DrawVertices, hit.len());
            return hit;
        }
        let activity: Vec<StampActivity> = key
            .spans
            .iter()
            .map(|&(a, l, _, _)| ctx.stamp_activity_range(a, l))
            .collect();
        for &(a, l, _, _) in &key.spans {
            self.arm_range(ctx, a, l);
        }
        let vertices = self.gather_into_scratch(
            ctx,
            streams,
            bound_streams,
            layout,
            stride,
            idx.first_vertex,
            idx.vertex_count,
        );
        crate::perf::note_bytes(crate::perf::Phase::DrawVertices, vertices.len());
        // Only the RESULT's identity is shared with the byte-identical buffer already held,
        // so the caches downstream that key on identity can hit. See `intern_vertices`.
        //
        // TIMED SEPARATELY from the gather that produced the bytes: this is a content
        // fingerprint plus a full comparison, and the gather is guest reads plus a scatter.
        // See `Phase::DrawVertexGatherRead`.
        let (interned, seen_before) =
            crate::perf::time(crate::perf::Phase::DrawVertexGatherIntern, || {
                self.intern_vertices_noting_hit(&vertices)
            });
        self.interleave_scratch = vertices;
        if seen_before {
            self.gather_memo_file(ctx, key.clone(), None, interned.clone(), &activity);
        }
        self.gather_key_scratch = key;
        interned
    }

    /// AN INSTANCED DRAW IS EXPANDED ON THE CPU, ONE ROW PER (INSTANCE, VERTEX).
    ///
    /// `sceGxmDrawInstanced(.., indexCount, indexWrap)`: the hardware reads the FIRST
    /// `indexWrap` indices of the buffer and replays them `indexCount / indexWrap` times,
    /// stepping the instance index once per replay. A stream declared with an INSTANCE index
    /// source (`VertexStreamInfo::per_instance`) is fetched at the instance index; every
    /// other stream at the index value. MEASURED on a baseball title's crowd (capsule caps35b):
    /// `indexCount` 846, `indexWrap` 6, and the index buffer holds `0 1 2 2 3 0` followed by
    /// 840 entries of whatever the arena held before - so a read of all 846 indices, which is
    /// what this engine did, drew 141 quads out of stale rows 4..587 of a FOUR-row quad
    /// buffer, and three of those "sections" tiled the whole frame with the crowd atlas.
    ///
    /// The result is a plain interleaved mesh in the layout `set_vertex_program` packed
    /// (`base`/`stride`), which every consumer draws unchanged: row `k * V + v` is per-vertex
    /// row `min_index + v` beside per-instance row `k`, and the indices are the wrapped
    /// six rebased onto the window and offset by `k * V` per instance. `None` means the
    /// draw is not instanced (wrap 0, or fewer indices than one wrap) and the plain path
    /// applies. A draw whose expansion would not fit its 16-bit index format is reported and
    /// left to the plain path - visible as ONE instance, not silently wrong.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn read_instanced_draw(
        &mut self,
        ctx: &GuestCtx,
        index_addr: u32,
        index_len: usize,
        index_elem: usize,
        index_wrap: u32,
        streams: &[VertexStreamInfo],
        bound_streams: &[u32],
        layout: &RowLayout,
        stride: u32,
    ) -> Option<(DrawIndices, Arc<[u8]>)> {
        let n = index_len / index_elem.max(1);
        let wrap = index_wrap as usize;
        if wrap == 0 || n <= wrap || stride == 0 {
            return None;
        }
        let instances = n / wrap;
        // THE PARENT IS OPENED HERE, BESIDE ITS CHILD, AND NOT AT THE CALL SITE.
        //
        // This function charges `DrawVertexGather`, but both of its callers sit OUTSIDE the
        // `DrawVertices` timer the non-instanced vertex path is wrapped in - so an instanced
        // draw's gather was billed to the child and to nothing above it. MEASURED in the browser
        // on a baseball title, whose crowd is instanced: the gather read **1.06 ms/frame against its own
        // parent's 0.99**, which is impossible for a nested phase and is how much of that
        // subtree was unattributed.
        //
        // Opened HERE rather than around the call because every draw CALLS this and only an
        // instanced one does any work in it: wrapping the call added a scope to all 2.19 M
        // draws of a run, doubled the parent's entry count and put 12.5% on DRAW TOTAL in
        // timer overhead alone. Past the early returns, the entry count is the instanced-draw
        // count, which is what the row should say.
        let _vertices = crate::perf::scope(crate::perf::Phase::DrawVertices);
        let _gather = crate::perf::scope(crate::perf::Phase::DrawVertexGather);
        // THE MEMO, IN FRONT OF EVERY READ - see `instanced_memo`. The stamps it proves
        // cover the index words as well as the streams, because `min`/`per` and the rebased
        // index list are functions of those words too.
        self.arm_scene_stamp(ctx);
        let memo_on = instanced_memo_enabled();
        let mut key = std::mem::take(&mut self.instanced_key_scratch);
        key.index = (index_addr, wrap * index_elem, index_elem);
        key.wrap = index_wrap;
        key.instances = instances;
        key.stride = stride;
        key.layout = layout.key;
        key.streams.clear();
        key.streams
            .extend(streams.iter().enumerate().map(|(si, st)| {
                (
                    bound_streams.get(si).copied().unwrap_or(0),
                    st.stride,
                    st.column,
                    st.per_instance,
                )
            }));
        if memo_on && self.instanced_memo.contains_key(&key) {
            let clean = self.instanced_memo[&key]
                .stamps
                .iter()
                .all(|&(addr, len, stamp)| ctx.dirty_since(addr, len, stamp) == Some(false));
            if clean {
                let e = self.instanced_memo.get_mut(&key).expect("just probed");
                e.used = self.frame_seq;
                let out = (
                    DrawIndices {
                        bytes: e.indices.clone(),
                        first_vertex: 0,
                        vertex_count: e.rows,
                        gather: None,
                    },
                    e.vertices.clone(),
                );
                self.instanced_key_scratch = key;
                crate::perf::note_hit(crate::perf::Phase::DrawVertexGatherMemoHit);
                return Some(out);
            }
            let old = self
                .instanced_memo
                .remove(&key)
                .map_or(0, |e| e.vertices.len() + e.indices.len());
            self.instanced_memo_bytes = self.instanced_memo_bytes.saturating_sub(old);
        }
        // Every span this expansion reads, stamped at the scene epoch armed above, accumulated
        // as the reads happen so the memo can never claim a range it did not actually read.
        let stamp = self.scene_stamp;
        let mut stamps: Vec<(u32, usize, u8)> = vec![(index_addr, wrap * index_elem, stamp)];
        // Landing accounting per span, captured before its read:
        // filing validates it like every other establishment.
        let mut activity: Vec<StampActivity> =
            vec![ctx.stamp_activity_range(index_addr, wrap * index_elem)];
        self.arm_range(ctx, index_addr, wrap * index_elem);
        let raw = crate::perf::time(crate::perf::Phase::DrawIndices, || {
            ctx.read_bytes(index_addr, wrap * index_elem)
        });
        crate::perf::note_bytes(crate::perf::Phase::DrawIndices, raw.len());
        let index_of = |c: &[u8]| match index_elem {
            2 => u16::from_le_bytes([c[0], c[1]]) as u32,
            _ => u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
        };
        let wrapped: Vec<u32> = raw.chunks(index_elem).map(index_of).collect();
        let min = wrapped.iter().copied().min().unwrap_or(0);
        let max = wrapped.iter().copied().max().unwrap_or(0);
        let per = (max - min + 1) as usize;
        let rows = instances * per;
        if index_elem == 2 && rows > u16::MAX as usize + 1 {
            tracing::warn!(
                target: "vitars::gxm",
                instances, per_instance_vertices = per, index_wrap,
                "instanced draw: {rows} expanded rows do not fit a 16-bit index buffer - only its FIRST instance is drawn"
            );
            self.instanced_key_scratch = key;
            return None;
        }
        let stride_us = stride as usize;
        let mut vertices = vec![0u8; rows * stride_us];
        for (si, st) in streams.iter().enumerate() {
            if st.column == 0 {
                continue;
            }
            let buf = bound_streams.get(si).copied().unwrap_or(0);
            let src_step = st.stride as usize;
            let mine = Self::pieces_of(layout.pieces(), si);
            // WHAT A STREAM CONTRIBUTES TO THE ROW IS ITS PIECES, NOT ITS COLUMN.
            //
            // This used to skip the stream ENTIRELY when `base[si] + column` overflowed the
            // packed row. That is the COLUMN form's invariant - there every stream occupied a
            // column as wide as its stride, laid end to end, so the sum was the row. Under the
            // PER-ATTRIBUTE row the packed row holds only the bytes attributes NAME, so a
            // stream can contribute a 4-byte colour slot out of a 68-byte record, and
            // `base[si] + column` is not a bound on anything.
            //
            // That is golf's red trees. The background quad's only colour is byte 64 of a
            // 68-byte PER-INSTANCE record; `16 + 68 > 20` sent every draw of that shape down
            // the `continue`, so the colour slot kept the zeros this buffer is allocated with
            // and the quad painted with whatever the fragment made of (0,0,0). The pieces are
            // built by `set_vertex_program` to fit the row it also sizes - they are the bound,
            // and the source rows must be long enough to cover them.
            let row_len = mine
                .iter()
                .map(|p| p.src as usize + p.len as usize)
                .max()
                .unwrap_or(0)
                .max(st.column as usize);
            let put = |dst: &mut [u8], row: &[u8]| {
                for pc in mine {
                    let (d, sv, l) = (pc.dst as usize, pc.src as usize, pc.len as usize);
                    dst[d..d + l].copy_from_slice(&row[sv..sv + l]);
                }
            };
            if st.stride == 0 {
                stamps.push((buf, row_len, stamp));
                activity.push(ctx.stamp_activity_range(buf, row_len));
                self.arm_range(ctx, buf, row_len);
                let src = ctx.read_bytes(buf, row_len);
                for dst in vertices.chunks_exact_mut(stride_us) {
                    put(dst, &src);
                }
            } else if st.per_instance {
                let want = (instances - 1) * src_step + row_len;
                stamps.push((buf, want, stamp));
                activity.push(ctx.stamp_activity_range(buf, want));
                self.arm_range(ctx, buf, want);
                let src = ctx.read_bytes(buf, want);
                for (r, dst) in vertices.chunks_exact_mut(stride_us).enumerate() {
                    let k = r / per;
                    put(dst, &src[k * src_step..k * src_step + row_len]);
                }
            } else {
                let at = buf.wrapping_add(min.wrapping_mul(st.stride));
                let want = (per - 1) * src_step + row_len;
                stamps.push((at, want, stamp));
                activity.push(ctx.stamp_activity_range(at, want));
                self.arm_range(ctx, at, want);
                let src = ctx.read_bytes(at, want);
                for (r, dst) in vertices.chunks_exact_mut(stride_us).enumerate() {
                    let v = r % per;
                    put(dst, &src[v * src_step..v * src_step + row_len]);
                }
            }
        }
        crate::perf::note_bytes(crate::perf::Phase::DrawVertices, vertices.len());
        let mut indices = Vec::with_capacity(n * index_elem);
        for k in 0..instances {
            for &i in &wrapped {
                let e = (i - min) + (k * per) as u32;
                match index_elem {
                    2 => indices.extend_from_slice(&(e as u16).to_le_bytes()),
                    _ => indices.extend_from_slice(&e.to_le_bytes()),
                }
            }
        }
        let indices: Arc<[u8]> = Arc::from(indices);
        let idx = DrawIndices {
            bytes: indices.clone(),
            first_vertex: 0,
            vertex_count: rows as u32,
            gather: None,
        };
        // The identity share the plain path gets, so a static crowd section is one upload.
        let (interned, seen_before) = self.intern_vertices_noting_hit(&vertices);
        // FILED ONLY ON THE SECOND SIGHTING, which is the gate the gather memo rests its
        // whole cost argument on: a title that rebuilds its instances into a rotating arena
        // never interns the same bytes twice, so it never files and pays one failed probe a
        // draw rather than a memo that can never hit. Nothing is filed without a scene stamp
        // either - without the dirty map there is no proof to offer later.
        // Landing window, as the gather memo: no filing over a
        // stamper that overlapped the expansion reads.
        let recordable = memo_on
            && seen_before
            && stamp != 0
            && stamps
                .iter()
                .zip(&activity)
                .all(|(&(a, l, _), &before)| Self::stamp_recordable(ctx, a, l, before));
        if recordable {
            let cost = interned.len() + indices.len();
            // A QUARTER of the vertex snapshot budget, not the whole of it: this memo is a
            // SECOND hold on buffers the gather memo's budget already sized, and a frame's
            // instanced expansions are a handful of draws against its hundreds of gathers.
            // Sharing the full figure would let the two together take twice what either was
            // sized for, in a wasm heap that never gives a page back.
            let budget = vertex_snapshot_budget() / 4;
            if self.instanced_memo_bytes + cost > budget {
                let target = budget.saturating_sub(cost + budget / 8);
                let mut by_age: Vec<(u64, InstancedKey, usize)> = self
                    .instanced_memo
                    .iter()
                    .filter(|(_, e)| e.used != self.frame_seq)
                    .map(|(k, e)| (e.used, k.clone(), e.vertices.len() + e.indices.len()))
                    .collect();
                by_age.sort_by_key(|(u, ..)| *u);
                for (_, k, c) in by_age {
                    if self.instanced_memo_bytes <= target {
                        break;
                    }
                    self.instanced_memo.remove(&k);
                    self.instanced_memo_bytes = self.instanced_memo_bytes.saturating_sub(c);
                }
            }
            // The spans were armed before the expansion read them.
            let prev = self.instanced_memo.insert(
                key.clone(),
                InstancedMemo {
                    indices: indices.clone(),
                    rows: rows as u32,
                    vertices: interned.clone(),
                    stamps,
                    used: self.frame_seq,
                },
            );
            if let Some(old) = prev {
                self.instanced_memo_bytes = self
                    .instanced_memo_bytes
                    .saturating_sub(old.vertices.len() + old.indices.len());
            }
            self.instanced_memo_bytes += cost;
        }
        self.instanced_key_scratch = key;
        Some((idx, interned))
    }

    /// The compacted twin of [`Self::gather_into_scratch`]: packed row `i` is guest row
    /// `gather[i]` of every per-vertex stream (`gather` sorted ascending). Rows close together
    /// are read as one run (`GATHER_RUN_GAP_BYTES`); a per-instance or stride-0 stream is one
    /// row repeated, exactly as the window gather treats it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gather_rows_into_scratch(
        &mut self,
        ctx: &GuestCtx,
        streams: &[VertexStreamInfo],
        bound_streams: &[u32],
        layout: &RowLayout,
        stride: u32,
        gather: &[u32],
    ) -> Vec<u8> {
        let mut vertices = std::mem::take(&mut self.interleave_scratch);
        let stride_us = stride as usize;
        if stride_us == 0 || gather.is_empty() {
            vertices.clear();
            return vertices;
        }
        let need = gather.len() * stride_us;
        if vertices.len() < need {
            vertices.resize(need, 0);
        } else {
            vertices.truncate(need);
        }
        // The gaps the aligned pieces leave, zeroed before the scatter - see the same pass in
        // `gather_into_scratch` for why a pad byte nothing fetches still has to be defined.
        let pads = Self::row_pads(layout.pieces(), stride_us);
        if !pads.is_empty() {
            for dst in vertices.chunks_exact_mut(stride_us) {
                for &(a, b) in &pads {
                    dst[a..b].fill(0);
                }
            }
        }
        let mut src = std::mem::take(&mut self.gather_src);
        for (si, st) in streams.iter().enumerate() {
            if st.column == 0 {
                continue;
            }
            // The bound is this stream's PIECES, not its column - see `read_instanced_draw`,
            // where the column form of the same rule was a live `continue` that dropped a whole
            // per-instance stream under the per-attribute row. Here it was only ever an assert,
            // so the release path was already right and the debug one fired on a legal layout.
            let mine_pieces = Self::pieces_of(layout.pieces(), si);
            let row_len = mine_pieces
                .iter()
                .map(|p| p.src as usize + p.len as usize)
                .max()
                .unwrap_or(0)
                .max(st.column as usize);
            debug_assert!(
                mine_pieces
                    .iter()
                    .all(|p| p.dst as usize + p.len as usize <= stride_us),
                "stream {si} has a piece outside the packed row of {stride_us}"
            );
            let buf = bound_streams.get(si).copied().unwrap_or(0);
            let mine = Self::pieces_of(layout.pieces(), si);
            if st.per_instance || st.stride == 0 {
                if src.len() < row_len {
                    src.resize(row_len, 0);
                }
                crate::perf::time(crate::perf::Phase::DrawVertexGatherRead, || {
                    ctx.read_into(buf, &mut src[..row_len])
                });
                let row = &src[..row_len];
                for dst in vertices.chunks_exact_mut(stride_us) {
                    for pc in mine {
                        let (d, sv, l) = (pc.dst as usize, pc.src as usize, pc.len as usize);
                        dst[d..d + l].copy_from_slice(&row[sv..sv + l]);
                    }
                }
                continue;
            }
            let src_step = st.stride as usize;
            let mut k = 0usize;
            while k < gather.len() {
                // The run: consecutive referenced rows whose gaps are cheaper to read than
                // to skip with another crossing.
                let mut end = k;
                while end + 1 < gather.len()
                    && (gather[end + 1] - gather[end]) as usize * src_step <= GATHER_RUN_GAP_BYTES
                {
                    end += 1;
                }
                let first = gather[k];
                let addr = buf.wrapping_add(first.wrapping_mul(st.stride));
                let want = (gather[end] - first) as usize * src_step + row_len;
                if src.len() < want {
                    src.resize(want, 0);
                }
                crate::perf::time(crate::perf::Phase::DrawVertexGatherRead, || {
                    ctx.read_into(addr, &mut src[..want])
                });
                for j in k..=end {
                    let from = (gather[j] - first) as usize * src_step;
                    for pc in mine {
                        let (d, sv, l) = (pc.dst as usize, pc.src as usize, pc.len as usize);
                        let at = j * stride_us + d;
                        vertices[at..at + l].copy_from_slice(&src[from + sv..from + sv + l]);
                    }
                }
                k = end + 1;
            }
        }
        if src.len() > Self::GATHER_SCRATCH_CAP {
            src = Vec::new();
        }
        self.gather_src = src;
        vertices
    }

    /// The byte ranges of one packed row that NO stream column covers - see the call site.
    ///
    /// Returned by value and tiny: a row has at most one gap per stream plus a tail, and the
    /// list is built from the same `base`/`column` pair the scatter walks, so the two cannot
    /// disagree about where a column is. Empty for a tightly-tiled row, which is what the
    /// `VITARS_GXP_ALIGN_ROW=0` arm produces - so that arm pays nothing for this.
    /// The pieces belonging to stream `si`. The list is built in stream order, so this is a
    /// contiguous run - found by a linear scan over the handful of pieces a program has rather
    /// than by an index nothing else would use.
    pub(super) fn pieces_of(pieces: &[ScatterPiece], si: usize) -> &[ScatterPiece] {
        let start = pieces.iter().position(|p| p.stream as usize == si);
        match start {
            Some(a) => {
                let n = pieces[a..]
                    .iter()
                    .take_while(|p| p.stream as usize == si)
                    .count();
                &pieces[a..a + n]
            }
            None => &[],
        }
    }

    pub(super) fn row_pads(pieces: &[ScatterPiece], stride: usize) -> Vec<(usize, usize)> {
        let mut spans: Vec<(usize, usize)> = pieces
            .iter()
            .map(|p| {
                let b = p.dst as usize;
                (b, (b + p.len as usize).min(stride))
            })
            .collect();
        spans.sort_unstable();
        let mut pads = Vec::new();
        let mut at = 0usize;
        for (b, e) in spans {
            if b > at {
                pads.push((at, b));
            }
            at = at.max(e);
        }
        if at < stride {
            pads.push((at, stride));
        }
        pads
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gather_into_scratch(
        &mut self,
        ctx: &GuestCtx,
        streams: &[VertexStreamInfo],
        bound_streams: &[u32],
        layout: &RowLayout,
        stride: u32,
        first_vertex: u32,
        vertex_count: u32,
    ) -> Vec<u8> {
        let mut vertices = std::mem::take(&mut self.interleave_scratch);
        let stride_us = stride as usize;
        if stride_us == 0 {
            // Every used stream has stride 0, so there is nothing to gather and no row to
            // gather it into. Guarded because `chunks_exact_mut(0)` panics.
            vertices.clear();
            return vertices;
        }
        let need = vertex_count as usize * stride_us;
        // NO WHOLE-BUFFER MEMSET, AND THAT IS AN INVARIANT RATHER THAN A GAMBLE.
        //
        // This was `clear()` then `resize(need, 0)`, which zeroes EVERY byte - several
        // megabytes a frame on a title that gathers 671 draws - immediately before the scatter
        // below writes every one of them again. Two properties make the fill dead work, and
        // both are enforced elsewhere in this file rather than assumed here:
        //
        //   * the streams TILE the packed row exactly. `set_vertex_program` builds
        //     `stream_base` as the running sum of the used streams' strides and `packed_stride`
        //     as their total, so the columns abut with no gap and no overlap.
        //   * `read_into` DEFINES every byte of its buffer - what guest memory does not cover
        //     it zeroes - so a short (or entirely out-of-range) guest buffer scatters zeros
        //     rather than leaving its rows untouched. That is the same output the old
        //     whole-buffer fill produced for that case, which is why this is a rewrite of the
        //     cost and not of the answer.
        //
        // So growth is the only case that needs a fill, and `truncate` writes nothing at all.
        if vertices.len() < need {
            vertices.resize(need, 0);
        } else {
            vertices.truncate(need);
        }
        // THE PAD BYTES BETWEEN THE COLUMNS, WHICH NOTHING ELSE WRITES.
        //
        // The note above rests on the streams TILING the row exactly, and they no longer do:
        // `set_vertex_program` 4-aligns each column's base so the guest's own row can be BOUND
        // rather than copied, which leaves up to three bytes between columns and at the end.
        // Nothing FETCHES a pad byte - no attribute covers one - but everything downstream
        // HASHES the row and COMPARES it: the packed-vertex cache, the content intern, the
        // residency map and the determinism signature all read the whole buffer. Left at
        // whatever the reused scratch last held, they would differ frame to frame for geometry
        // that did not change, and every one of those caches would miss for ever.
        //
        // One pass, before the scatter, over the gaps only. A row has at most one gap per
        // stream and each is under four bytes, so this is single-digit bytes per vertex against
        // a scatter that moves the whole row.
        let pads = Self::row_pads(layout.pieces(), stride_us);
        if !pads.is_empty() {
            for dst in vertices.chunks_exact_mut(stride_us) {
                for &(a, b) in &pads {
                    dst[a..b].fill(0);
                }
            }
        }
        let mut src = std::mem::take(&mut self.gather_src);
        // ONE CROSSING FOR THE WHOLE DRAW WHEN THE STREAMS SIT TOGETHER.
        //
        // Every guest read here is a call OUT of wasm and into JS: the browser's guest memory
        // is a `SharedArrayBuffer` the module cannot borrow, so `read` is
        // `dst.set(guest.subarray(..))` across the boundary. The BYTES are a memcpy and cheap;
        // the CALL is not [[vitars-count-calls-not-bytes-across-the-guest-boundary]], and a
        // two- or three-stream draw paid one per stream - ~1,500 crossings a frame on a retail
        // sports title that gathers 671 draws.
        //
        // A title that rebuilds its geometry into a rotating arena writes those streams next to
        // each other, so their union is usually barely larger than their sum. Reading the union
        // ONCE and slicing each stream out of it is exactly equivalent - the guest address space
        // is one contiguous mapping (`GuestCtx::offset` is `addr - base`), so a byte at a given
        // address lands at the same relative place either way, and `read_into` zero-fills
        // whatever falls past the end for the span exactly as it would per stream.
        //
        // Guarded on both sides of the trade. It is only taken when the union costs less than
        // the crossing it saves (`GATHER_SPAN_SLACK`, a few KB - the point is to avoid a call,
        // never to read a megabyte to save one), and only when the LOWEST address actually
        // maps: below the base a merged read is all zeros where the per-stream reads would
        // have found data, which is the one way this could differ.
        let span = self.gather_span(ctx, streams, bound_streams, first_vertex, vertex_count);
        if let Some((span_start, span_len)) = span {
            // Counted, because a merge that never fires changes nothing observable and would
            // look exactly like one that always does. See `Phase::DrawVertexGatherMerged`.
            crate::perf::note_hit(crate::perf::Phase::DrawVertexGatherMerged);
            if src.len() < span_len {
                src.resize(span_len, 0);
            }
            // The merged crossing, charged to the same phase as the per-stream ones so the two
            // are comparable - see `Phase::DrawVertexGatherRead`.
            crate::perf::time(crate::perf::Phase::DrawVertexGatherRead, || {
                ctx.read_into(span_start, &mut src[..span_len])
            });
        }
        for (si, st) in streams.iter().enumerate() {
            // A COLUMN of zero is the empty stream; a STRIDE of zero is a stream every vertex
            // reads the same row of - see `VertexStreamInfo::column`.
            if st.column == 0 {
                continue;
            }
            // The bound is this stream's PIECES, not its column - see `read_instanced_draw`,
            // where the column form of the same rule was a live `continue` that dropped a whole
            // per-instance stream under the per-attribute row. Here it was only ever an assert,
            // so the release path was already right and the debug one fired on a legal layout.
            let mine_pieces = Self::pieces_of(layout.pieces(), si);
            let row_len = mine_pieces
                .iter()
                .map(|p| p.src as usize + p.len as usize)
                .max()
                .unwrap_or(0)
                .max(st.column as usize);
            debug_assert!(
                mine_pieces
                    .iter()
                    .all(|p| p.dst as usize + p.len as usize <= stride_us),
                "stream {si} has a piece outside the packed row of {stride_us}"
            );
            let buf = bound_streams.get(si).copied().unwrap_or(0);
            // A per-instance stream is stepped by instance, not by vertex, so instance 0
            // reads row 0 for every vertex; a per-vertex stream's rows are contiguous.
            // Either way this is ONE guest read, then a scatter into the interleaved buffer.
            // A per-instance stream is stepped by instance, and a stride-0 stream is not
            // stepped at all: both read ONE row and repeat it into every packed vertex.
            let (addr, want, repeat) = if st.per_instance || st.stride == 0 {
                (buf, row_len, true)
            } else {
                (
                    buf.wrapping_add(first_vertex * st.stride),
                    (vertex_count as usize - 1) * st.stride as usize + row_len,
                    false,
                )
            };
            let rows = match span {
                // Already in hand: this stream's bytes are at its offset within the span.
                Some((span_start, _)) => {
                    let at = addr.wrapping_sub(span_start) as usize;
                    &src[at..at + want]
                }
                None => {
                    // High-water: grown when a bigger stream turns up and never shrunk, so a
                    // steady frame reads into the same allocation every time.
                    if src.len() < want {
                        src.resize(want, 0);
                    }
                    // The CROSSING, timed on its own - see `Phase::DrawVertexGatherRead`. The
                    // scatter below is a plain memcpy loop inside wasm and is a different cost
                    // with a different fix.
                    crate::perf::time(crate::perf::Phase::DrawVertexGatherRead, || {
                        ctx.read_into(addr, &mut src[..want])
                    });
                    &src[..want]
                }
            };
            // The row index is walked by `chunks_exact_mut` rather than recomputed per
            // vertex, and the source bound is checked once (by `want`) rather than per row.
            //
            // ONE COPY PER PIECE, and under the column form there is exactly one piece per
            // stream, which is the copy this used to make - see [`ScatterPiece`].
            let mine = Self::pieces_of(layout.pieces(), si);
            if repeat {
                let row = &rows[..row_len];
                for dst in vertices.chunks_exact_mut(stride_us) {
                    for pc in mine {
                        let (d, sv, l) = (pc.dst as usize, pc.src as usize, pc.len as usize);
                        dst[d..d + l].copy_from_slice(&row[sv..sv + l]);
                    }
                }
            } else {
                // The SOURCE steps by the stream's own stride; each piece is a window inside
                // that row. The two are equal for an ordinary stream and differ whenever a
                // stream's attributes reach past its stride.
                let src_step = st.stride as usize;
                for (v, dst) in vertices.chunks_exact_mut(stride_us).enumerate() {
                    let from = v * src_step;
                    for pc in mine {
                        let (d, sv, l) = (pc.dst as usize, pc.src as usize, pc.len as usize);
                        dst[d..d + l].copy_from_slice(&rows[from + sv..from + sv + l]);
                    }
                }
            }
        }
        // Give an outsized read's buffer back rather than pinning it for the rest of the run -
        // see the field's own note. A steady frame's streams are far below the cap, so the
        // ordinary path keeps its allocation and this never fires.
        if src.capacity() > Self::GATHER_SCRATCH_CAP {
            src = Vec::new();
        }
        self.gather_src = src;
        vertices
    }

    pub(super) fn get_or_read_vertices(
        &mut self, ctx: &GuestCtx, addr: u32, len: usize,
    ) -> Arc<[u8]> {
        let _owner = vitars_platform::heap::owner_scope(vitars_platform::heap::Owner::GeometrySnapshot);
        if len == 0 {
            return Arc::from(&[][..]);
        }
        self.arm_scene_stamp(ctx);
        let activity = ctx.stamp_activity_range(addr, len);
        // A use - see the same stamp in `get_or_read`.
        self.vertex_used.insert((addr, len), self.frame_seq);
        // NO once-a-scene shortcut here - see `vertex_entries` for why geometry cannot take one.
        if let Some(p) = self.vertex_entries.get(&(addr, len)) {
            let clean = match self.vertex_stamps.get(&(addr, len)) {
                Some(&s) => ctx.dirty_since(addr, len, s) == Some(false),
                None => false,
            };
            if clean {
                return p.clone();
            }
        }
        // Establishment follows: arm before it reads.
        self.arm_range(ctx, addr, len);
        // COMPARED IN PLACE FIRST, where the memory can lend its bytes (the browser's
        // in-module region, the native engine). A dirty page is very often rewritten with the
        // SAME bytes (a static mesh rebuilt every frame), and the path below allocated and
        // copied the whole buffer only to find that out and throw the copy away. The answer is
        // the same buffer either way; this just skips the allocation and the copy when it is.
        // A baseball title moves ~4 MB/frame (desktop) - ~9 on a phone - through this read, on the game's
        // render thread, which is the phone's critical path (ovl26b).
        if inplace_compare()
            && let Some(p) = self.vertex_entries.get(&(addr, len))
            && let Some(live) = ctx.borrow_bytes(addr, len)
            && live.len() == p.len()
            && bytes_eq(live, p)
        {
            let same = p.clone();
            if Self::stamp_recordable(ctx, addr, len, activity) {
                self.stamp_vertices(ctx, addr, len);
            }
            return same;
        }
        // Straight into an `Arc` - see `read_bytes_arc` for the pass this saves on a path
        // that moves megabytes a frame.
        let raw = ctx.read_bytes_arc(addr, len);
        crate::perf::note_bytes(crate::perf::Phase::DrawVertices, raw.len());
        // Same bytes as last time? Hand back the SAME buffer. The guest may have rewritten the
        // page with identical contents (a rebuilt-every-frame buffer whose contents are static
        // is common), and a fresh `Arc` there would miss every downstream cache keyed on
        // identity while being byte-for-byte the thing they already hold.
        if let Some(p) = self.vertex_entries.get(&(addr, len))
            && bytes_eq(&raw, p)
        {
            let same = p.clone();
            if Self::stamp_recordable(ctx, addr, len, activity) {
                self.stamp_vertices(ctx, addr, len);
            }
            return same;
        }
        // ...and the same bytes held under a DIFFERENT address, which is what a title that
        // rebuilds its geometry into a rotating arena produces every frame. See
        // `vertex_by_content`. Proven by comparison, never by the fingerprint.
        //
        // BEHIND THE SAME ARM AS THE INTERNING, because it changes the same thing: whether
        // a buffer's IDENTITY may outlive the address it was read from. A freed range must not
        // keep its old identity - `a_freed_range_drops_its_vertex_snapshot` pins that, and it
        // is what stops a later allocation at the same address inheriting the previous
        // geometry's downstream cache entries. The content index is sound about CONTENT and
        // says nothing about that, so it is off with the rest of the feature.
        let fp = vertex_fingerprint(&raw);
        if vertex_intern_enabled()
            && let Some(p) = self.vertex_by_content.get(&(len, fp))
            && bytes_eq(&raw, p)
        {
            let same = p.clone();
            // A HIT IS A USE, AND THIS ONE WAS NOT RECORDED AS ONE.
            //
            // `vertex_content_used` is what `lru_victims` reads to decide which entries are
            // COLD, and only `intern_vertices_noting_hit` was stamping it. Every mesh
            // recognised through THIS path - the single-stream snapshot path, which is most
            // draws of most frames - was served from the index and then looked untouched to
            // the very next eviction. So the index evicted exactly the entries it was
            // answering from: MEASURED on one baseball-title run, **96,281 entries and 2,770 MB shed**,
            // ending at 485 entries against an 8,192 cap and 3 MB against a 64 MB budget,
            // while ~95 draws a frame arrived in a fresh allocation whose bytes the
            // renderer's packed cache still held. `VITARS_VERTEX_INTERN_USE=0` is the OFF
            // arm. [[vitars-an-intern-eviction-had-no-counter]]
            if vertex_intern_use_stamps() {
                self.vertex_content_used.insert((len, fp), self.frame_seq);
            }
            // NOT also recorded in `vertex_entries`: that map's byte accounting is per
            // ENTRY, and a rotating arena would file one shared buffer under a new address
            // every frame - counting the same megabytes N times and clearing the budget
            // early. The address entry buys nothing here anyway, because the next frame's
            // address is different again.
            //
            // AND AN ENTRY THIS ADDRESS ALREADY HAD IS NOW WRONG, so it goes - it is not
            // re-stamped. This branch is reached only when that entry did NOT match the bytes
            // just read (the comparisons above), so it holds what the address held BEFORE.
            // Stamping the address here used to certify those old bytes as current, and the
            // next read of the address with no store in between - the end-of-scene re-read of
            // the same draw, or the next draw through it - handed them back. MEASURED on a
            // beach title's title screen: its marquee quads are rewritten into one of three
            // rotating buffers after the draw, the draw-time bytes matched a buffer held
            // elsewhere, and on every third frame the marquee was drawn from that buffer's
            // previous quad - mirrored and stretched across the top of the screen.
            if let Some(old) = self.vertex_entries.remove(&(addr, len)) {
                self.vertex_bytes -= old.len();
            }
            self.vertex_stamps.remove(&(addr, len));
            return same;
        }
        let bytes: Arc<[u8]> = raw;
        // A budget, and past it the COLDEST meshes are shed rather than all of them. The keys
        // are (address, length) rather than content, so an eviction costs a re-read and never
        // correctness - and geometry does turn over with the level, which is exactly what an
        // eviction by last use sheds and what a wholesale clear could only approximate by
        // throwing away the current level too. See [`lru_victims`].
        if self.vertex_bytes + bytes.len() > vertex_snapshot_budget() {
            self.evict_vertices_to_budget(bytes.len());
        }
        if let Some(old) = self.vertex_entries.insert((addr, len), bytes.clone()) {
            self.vertex_bytes -= old.len();
        }
        self.vertex_bytes += bytes.len();
        // Index it by content as well, so the next frame recognises it wherever the guest
        // rebuilds it. The key is derived from the bytes and every hit is proven by
        // comparison, so an eviction costs a repack and can never change what is answered.
        //
        // COUNTED IN THE INDEX'S OWN BYTE BUDGET, exactly as `intern_vertices` counts what
        // it files. This used to file the buffer UNCOUNTED, on the reasoning that the address
        // map's budget covered it - but the address map evicts by ITS budget and leaves the
        // content entry behind, holding the buffer with no budget at all. On a title whose
        // gameplay writes ~36 MB of fresh geometry a frame the index reached its 8,192-entry
        // cap holding 2,049 MB of one-shot meshes (the heap ledger named the allocation site),
        // shed a quarter, and climbed again: the shape a device reports as a tab that dies.
        if vertex_intern_enabled() {
            if self.vertex_content_bytes + bytes.len() > vertex_snapshot_budget()
                || self.vertex_by_content.len() >= VERTEX_CONTENT_INDEX_CAP
            {
                self.evict_interned_vertices(bytes.len());
            }
            self.vertex_content_used.insert((len, fp), self.frame_seq);
            if let Some(old) = self.vertex_by_content.insert((len, fp), bytes.clone()) {
                self.vertex_content_bytes = self.vertex_content_bytes.saturating_sub(old.len());
            }
            self.vertex_content_bytes += bytes.len();
        }
        if Self::stamp_recordable(ctx, addr, len, activity) {
                self.stamp_vertices(ctx, addr, len);
            }
        bytes
    }

    /// The draw's index buffer, ALREADY scanned and rebased: `(indices, first_vertex,
    /// vertex_count)`.
    ///
    /// # What is cached is the answer, not the input
    /// A draw's index work is four passes: read the bytes out of guest memory, fold them for
    /// their min and max, rewrite every element to rebase it onto the `min..=max` vertex window,
    /// and convert the `Vec` into an `Arc` (a second allocation and a second full copy). All
    /// three outputs are a pure function of the source bytes, so a buffer the guest provably has
    /// not written since is worth exactly one dirty-map query and an `Arc` clone.
    ///
    /// Static geometry - a track, a hull, a UI mesh built once at load - answers "unchanged" for
    /// the whole run, which is the case this exists for. Dynamic geometry re-reads, which is
    /// precisely the old behaviour.
    ///
    /// # The window is part of the value, and it must be
    /// `first_vertex`/`vertex_count` are derived from the SAME bytes as the rebased buffer and
    /// are what the vertex read is sized from. Caching the buffer without them would hand a draw
    /// rebased indices alongside a freshly-computed window, and if those ever disagreed the mesh
    /// would index off the end of its own vertices - a prefix of the geometry, silently.
    pub(super) fn get_or_read_indices(
        &mut self,
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
        elem: usize,
    ) -> DrawIndices {
        let _owner = vitars_platform::heap::owner_scope(vitars_platform::heap::Owner::GeometrySnapshot);
        if len == 0 {
            return DrawIndices {
                bytes: Arc::from(&[][..]),
                first_vertex: 0,
                vertex_count: 0,
                gather: None,
            };
        }
        self.arm_scene_stamp(ctx);
        let activity = ctx.stamp_activity_range(addr, len);
        let key = (addr, len, elem);
        // A use - see the same stamp in `get_or_read`.
        self.index_used.insert(key, self.frame_seq);
        // NO once-a-scene shortcut, for the reason `vertex_entries` gives: an index buffer is
        // geometry, and write-then-draw inside one scene is how dynamic meshes work.
        let mut establishment_armed = false;
        if let Some(v) = self.index_entries.get(&key) {
            let clean = match self.index_stamps.get(&key) {
                Some(&s) => ctx.dirty_since(addr, len, s) == Some(false),
                None => false,
            };
            if clean {
                return v.clone();
            }
            // Establishment follows: arm before it reads.
            self.arm_range(ctx, addr, len);
            establishment_armed = true;
            // No dirty stamps on this engine: prove unchanged in place instead of
            // copying, scanning and rebasing again. The cached bytes are rebased
            // (or compacted through `gather`), so compare through that transform;
            // equality returns the same `Arc`, keeping downstream caches warm.
            let unchanged = ctx.borrow_bytes(addr, len).is_some_and(|live| {
                live.len() == v.bytes.len()
                    && live.chunks(elem).zip(v.bytes.chunks(elem)).all(|(g, c)| {
                        let read = |b: &[u8]| match elem {
                            2 => u16::from_le_bytes([b[0], b[1]]) as u32,
                            _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                        };
                        match &v.gather {
                            Some(rows) => rows
                                .binary_search(&read(g))
                                .is_ok_and(|pos| pos as u32 == read(c)),
                            None => read(g) == read(c) + v.first_vertex,
                        }
                    })
            });
            if unchanged {
                if self.scene_stamp != 0
                    && Self::stamp_recordable(ctx, addr, len, activity)
                {
                    self.index_stamps.insert(key, self.scene_stamp);
                }
                return v.clone();
            }
        }
        if !establishment_armed {
            // Fresh establishment read: arm before it.
            self.arm_range(ctx, addr, len);
        }
        let mut raw = crate::perf::time(crate::perf::Phase::DrawIndices, || {
            ctx.read_bytes(addr, len)
        });
        crate::perf::note_bytes(crate::perf::Phase::DrawIndices, raw.len());
        let index_of = |c: &[u8]| match elem {
            2 => u16::from_le_bytes([c[0], c[1]]) as u32,
            _ => u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
        };
        let (first_vertex, vertex_count, gather) =
            crate::perf::time(crate::perf::Phase::DrawIndexScan, || {
                let (min_index, max_index) =
                    raw.chunks(elem).fold((u32::MAX, 0u32), |(lo, hi), c| {
                        let i = index_of(c);
                        (lo.min(i), hi.max(i))
                    });
                let (first_vertex, vertex_count) = if min_index > max_index {
                    (0, 0) // no indices at all
                } else {
                    (min_index, max_index - min_index + 1)
                };
                let write = |c: &mut [u8], i: u32| match elem {
                    2 => c[..2].copy_from_slice(&(i as u16).to_le_bytes()),
                    _ => c[..4].copy_from_slice(&i.to_le_bytes()),
                };
                // A SPARSE DRAW IS COMPACTED: its vertices become the rows it references
                // and nothing else. The `min..=max` window is exact for a mesh drawn whole,
                // and it is the wrong shape for a draw that picks a few hundred vertices out
                // of a shared pool: MEASURED on a baseball title's stadium, ~30 draws a frame
                // with 18-1,700 indices each spanning 46K-65K rows of a 24-byte pool, 47 MB
                // of vertex bytes read, interleaved, hashed and uploaded per frame for well
                // under 1 MB of rows actually fetched. The renderer sees the same draw either
                // way - a vertex buffer and indices into it - so this changes no pixel.
                let n_idx = raw.len() / elem;
                if compact_sparse_draws()
                    && vertex_count as usize >= COMPACT_MIN_RANGE_ROWS
                    && vertex_count as usize > COMPACT_SPARSITY * n_idx
                {
                    let mut uniq: Vec<u32> = raw.chunks(elem).map(index_of).collect();
                    uniq.sort_unstable();
                    uniq.dedup();
                    for c in raw.chunks_mut(elem) {
                        let pos = uniq
                            .binary_search(&index_of(c))
                            .expect("every index is in its own unique set");
                        write(c, pos as u32);
                    }
                    let count = uniq.len() as u32;
                    return (0, count, Some(Arc::<[u32]>::from(uniq)));
                }
                if first_vertex > 0 {
                    for c in raw.chunks_mut(elem) {
                        let rebased = index_of(c) - first_vertex;
                        write(c, rebased);
                    }
                }
                (first_vertex, vertex_count, None)
            });
        let value = DrawIndices {
            bytes: Arc::<[u8]>::from(raw),
            first_vertex,
            vertex_count,
            gather,
        };
        // The same budget the vertex snapshots use, and shed the same way - coldest first. The
        // keys are (address, length, element size) rather than content, so an eviction costs a
        // re-read and can never cost correctness.
        if self.index_bytes + value.held_bytes() > vertex_snapshot_budget() {
            self.evict_indices_to_budget(value.held_bytes());
        }
        if let Some(old) = self.index_entries.insert(key, value.clone()) {
            self.index_bytes -= old.held_bytes();
        }
        self.index_bytes += value.held_bytes();
        if self.scene_stamp != 0 && Self::stamp_recordable(ctx, addr, len, activity) {
            self.index_stamps.insert(key, self.scene_stamp);
        }
        value
    }

    /// Would [`Self::get_or_read_indices`] answer this key from its cache without a read?
    /// The SAME test that function makes, with no side effect - so the flip-time prefetch can
    /// leave a range out of its table when the read it would feed is never going to happen.
    /// `ctx.dirty_since` here must be the OVERLAY's (answered from the stamp copy), or every
    /// probe is the crossing the table exists to avoid.
    pub(super) fn indices_cached(
        &self, ctx: &GuestCtx, addr: u32, len: usize, elem: usize,
    ) -> bool {
        let key = (addr, len, elem);
        self.index_entries.contains_key(&key)
            && matches!(self.index_stamps.get(&key), Some(&s) if ctx.dirty_since(addr, len, s) == Some(false))
    }

    /// The same for [`Self::get_or_read_vertices`].
    pub(super) fn vertices_cached(&self, ctx: &GuestCtx, addr: u32, len: usize) -> bool {
        self.vertex_entries.contains_key(&(addr, len))
            && matches!(self.vertex_stamps.get(&(addr, len)), Some(&s) if ctx.dirty_since(addr, len, s) == Some(false))
    }

    /// The same for [`Self::get_or_read_window`].
    pub(super) fn window_cached(&self, ctx: &GuestCtx, addr: u32, len: usize) -> bool {
        matches!(self.window_entries.get(&(addr, len)), Some((_, s)) if *s != 0 && ctx.dirty_since(addr, len, *s) == Some(false))
    }

    /// Would [`Self::gather_memo_hit`] answer `key`? The same proof, without the eviction a
    /// failed probe performs and without touching the use stamp - a probe, not a use.
    pub(super) fn gather_memo_cached(&self, ctx: &GuestCtx, key: &GatherKey) -> bool {
        self.gather_memo.get(key).is_some_and(|e| {
            e.stamps
                .iter()
                .all(|&(addr, len, stamp)| ctx.dirty_since(addr, len, stamp) == Some(false))
        })
    }

    /// Record that a vertex snapshot's bytes are current as of this scene. See [`Self::restamp`].
    pub(super) fn stamp_vertices(&mut self, _ctx: &GuestCtx, addr: u32, len: usize) {
        if self.scene_stamp != 0 {
            self.vertex_stamps.insert((addr, len), self.scene_stamp);
        }
    }

    /// Advance the guest-store epoch for a new scene, at the FIRST snapshot the scene takes.
    ///
    /// Done lazily here rather than in [`Self::begin_scene`] because that has no [`GuestCtx`] to
    /// reach the map through, and because a scene that snapshots nothing should not spend an
    /// epoch value at all - a title with many texture-free passes would otherwise burn the byte
    /// on scenes that never ask a question of it.
    pub(super) fn arm_scene_stamp(&mut self, ctx: &GuestCtx) {
        self.arm_scene_stamp_map(&CtxStampMap(ctx), ctx.base);
    }

    /// [`Self::arm_scene_stamp`] over a lent stamp map. Arming
    /// while a stamp landing is in flight is safe on its own -
    /// advancing the epoch records nothing against any bytes -
    /// because the proof that would record the armed stamp
    /// validates the landing accounting across its scan and
    /// declines; see [`StampMap`].
    pub(super) fn arm_scene_stamp_map(&mut self, map: &dyn StampMap, base: u32) {
        if self.scene_stamp != 0 {
            return;
        }
        // Reclaim the epoch range before spending the last of it, rather than letting the
        // wrap disown every snapshot this cache holds. See `Self::rebase_epoch_if_exhausted`.
        self.rebase_epoch_if_exhausted_map(map);
        let Some((stamp, wrapped)) = map.bump_epoch() else {
            return;
        };
        self.register_stacks_map(map, base);
        // A wrapped epoch zeroed the map, so every stamp taken before it describes a page whose
        // record is gone. They are dropped, and each entry pays one compare to earn a new one.
        // BOTH sets of stamps, because both rest on the same map.
        if wrapped {
            crate::perf::note_epoch_wrap();
            self.stamps.clear();
            self.stamp_generation += 1;
            self.rebase_translations.clear();
            self.vertex_stamps.clear();
            self.gather_memo.clear();
            self.gather_memo_bytes = 0;
            // The instanced expansion memo rests on the SAME map and the same stamps - see
            // `instanced_memo`. Left behind here it would answer from stamps describing pages
            // whose record is gone, which is a stale mesh with nothing to say why.
            self.instanced_memo.clear();
            self.instanced_memo_bytes = 0;
            self.window_entries.clear();
            self.window_bytes = 0;
            self.index_stamps.clear();
        }
        self.scene_stamp = stamp;
    }

    /// RENUMBER THE EPOCH RATHER THAN WRAP IT, when there is room to.
    ///
    /// The epoch is one byte and this cache spends one per SCENE, so a race frame burns
    /// eleven and the 253 usable values are gone in about ten presented frames. A wrap zeroes
    /// the map and drops every stamp, and the next use of each retained snapshot then copies
    /// the whole texture across the guest boundary to compare it - MEASURED at **5.40 MB per
    /// presented frame** on a racing title's on-track frame in the browser, every byte of it
    /// identical.
    ///
    /// The live stamps are not spread across the range: every snapshot proved current is
    /// re-stamped, so they cluster just under the epoch. Everything below the lowest live one
    /// is free, and [`GuestMemory::rebase_dirty_epoch`] hands it back - the map, the epoch and
    /// the stamps here all shift down by the same amount, which leaves the `page >= stamp`
    /// predicate exactly as it was.
    ///
    /// Not attempted when there is little to reclaim: renumbering costs a pass over the map,
    /// and doing it for a handful of values would just repeat next scene. Below the threshold
    /// the wrap happens exactly as it always did.
    pub(super) fn rebase_epoch_if_exhausted_map(&mut self, map: &dyn StampMap) {
        /// How close to the ceiling the epoch has to be before renumbering is worth a pass
        /// over the map. `bump_dirty_epoch` wraps at 255.
        const NEAR_CEILING: u8 = 250;
        /// How much of the range live stamps keep. An entry whose stamp is older than this
        /// is DROPPED rather than renumbered: without a stamp it falls through to one compare
        /// the next time it is used, which is the cost of one texture - against the whole
        /// working set, which is what a wrap costs. Everything below the floor is what the
        /// renumbering hands back.
        const RETAIN: u8 = 128;
        let Some(epoch) = map.epoch() else {
            return;
        };
        if epoch < NEAR_CEILING {
            return;
        }
        // The floor is CHOSEN, not measured. Taking the lowest live stamp instead sounds
        // safer and is useless: one entry established just after the last wrap and proven
        // clean ever since pins it at 1, and then there is nothing to reclaim - which is
        // exactly what happened, measured, before this was a window rather than a minimum.
        let floor = epoch.saturating_sub(RETAIN);
        if floor < 2 {
            return;
        }
        // An entry older than the window loses its stamp. That is not a correctness question:
        // no stamp means "no answer", and `get_or_read` already falls through to the compare
        // for one ([`GuestMemory::dirty_since`] is emphatic that `None` is not "clean").
        self.stamps.retain(|_, s| *s >= floor);
        self.vertex_stamps.retain(|_, s| *s >= floor);
        self.index_stamps.retain(|_, s| *s >= floor);
        // The gather memo's stamps rest on the same map and are rebased with it - an entry
        // proven at an epoch below the floor has no proof left and goes; the rest shift. A
        // memo left un-rebased here answered from stale proofs after every rebase (a golf
        // title's picture moved on 7 of 12 shots), exactly the failure a stamp is for.
        self.gather_memo
            .retain(|_, e| e.stamps.iter().all(|&(_, _, st)| st >= floor));
        self.gather_memo_bytes = self.gather_memo.values().map(|e| e.result.len()).sum();
        // ...and the INSTANCED expansion memo, on the same terms and for the same reason.
        self.instanced_memo
            .retain(|_, e| e.stamps.iter().all(|&(_, _, st)| st >= floor));
        self.instanced_memo_bytes = self
            .instanced_memo
            .values()
            .map(|e| e.vertices.len() + e.indices.len())
            .sum();
        self.window_entries.retain(|_, (_, st)| *st >= floor);
        self.window_bytes = self.window_entries.values().map(|(b, _)| b.len()).sum();
        let Some(_new_epoch) = map.rebase_epoch(floor) else {
            return;
        };
        // Every stamp owes the same subtraction the map just took. `floor` is the minimum, so
        // none of these can underflow.
        let shift = floor - 1;
        for s in self.stamps.values_mut() {
            *s -= shift;
        }
        for s in self.vertex_stamps.values_mut() {
            *s -= shift;
        }
        for s in self.index_stamps.values_mut() {
            *s -= shift;
        }
        for e in self.gather_memo.values_mut() {
            for st in e.stamps.iter_mut() {
                st.2 -= shift;
            }
        }
        for e in self.instanced_memo.values_mut() {
            for st in e.stamps.iter_mut() {
                st.2 -= shift;
            }
        }
        for (_, st) in self.window_entries.values_mut() {
            *st -= shift;
        }
        // The copies this shift cannot reach - dep, decoded,
        // palette and identity stamps - translate lazily
        // through this record instead of declining every set
        // until the ladder recaptures it. The last few are
        // kept: a stamp unproven through more rebases than
        // that has aged past a retain floor regardless.
        self.rebase_translations.push_back(RebaseTranslation {
            old_generation: self.stamp_generation,
            floor,
            shift,
        });
        while self.rebase_translations.len() > 3 {
            self.rebase_translations.pop_front();
        }
        self.stamp_generation += 1;
        crate::perf::note_epoch_rebase();
    }

    /// SHED THE COLDEST SNAPSHOTS UNTIL THE CACHE FITS, INSTEAD OF DROPPING ALL OF THEM.
    ///
    /// This replaces a `clear()` whose own comment priced it at **2.1 seconds of `build`**, and
    /// which the user's device reported doing over and over at `held_mb=191 entries=3264` - hard
    /// against a 192 MB cap, so it re-fired as fast as the working set could be rebuilt. See
    /// [`lru_victims`] for the four dumps that show what that costs across a session.
    ///
    /// # The two maps that would have made this buy nothing
    /// `snapshot_sets` and `decoded` hold `Arc` clones of the very buffers `entries` holds, so
    /// dropping an `entries` key while a memo still names it reclaims NO memory - it only makes
    /// the byte count lie. Both are re-derivable and both already carry their own recency
    /// (`valid_scene`), so the entries that are not current are dropped FIRST, before anything is
    /// weighed: an entry the current scene has not proven is one the next use would re-prove
    /// anyway, so this costs a re-derivation and never an answer.
    ///
    /// `want` is the incoming buffer's size, so the eviction makes room for it rather than
    /// merely getting back under the line and immediately crossing it again.
    pub(super) fn evict_textures_to_budget(&mut self, want: usize) {
        let budget = texture_snapshot_budget();
        // EVICTED BELOW THE LINE, NOT TO IT. Freeing exactly enough for the incoming buffer
        // means the next insert is over budget again, so every insert would pay a sort of the
        // whole cache. An eighth of the budget of headroom turns that into one eviction pass per
        // many inserts, which is the same hysteresis the renderer's own caches use.
        let target = budget.saturating_sub(want + budget / 8);
        let victims = lru_victims(
            &self.entries,
            &self.used,
            self.bytes,
            target,
            self.frame_seq,
            |b: &Arc<[u8]>| b.len(),
        );
        // THE MEMO SWEEP IS ONCE PER FRAME, NOT ONCE PER INSERT.
        //
        // A title sitting hard against its budget - which is exactly what the device reported,
        // `held_mb=191` of 192 - calls this on EVERY changed texture. Both maps are bounded at
        // 16,384 entries, so a `retain` over them per insert would be tens of thousands of
        // visits per frame: a cost that grows with cache size, imposed by the code that exists
        // to stop costs growing with cache size. Once a frame is enough, because that is the
        // cadence at which `valid_scene` can have changed for anything.
        // No victims, no sweep: with last frame's set protected
        // an over-budget insert often sheds nothing, and sweeping
        // then only destroys the set proofs later scenes of this
        // frame re-validate from, freeing no entry buffer at all.
        if !victims.is_empty() && self.memo_swept_frame != self.frame_seq {
            self.memo_swept_frame = self.frame_seq;
            // The memos pin the very buffers `entries` holds, so sweeping them before
            // evicting the victims is what makes it reclaim memory rather than accounting.
            let scene = self.scene_seq;
            // Last frame's working set survives, as its entries
            // do: a set the stamp prover proved last frame has a
            // stale `valid_scene` - the prover may not move it -
            // and sweeping by scene alone deleted every such set
            // once a frame, turning the next frame's proofs into
            // no-entry misses and guest rebuilds. Per-scene sets
            // and per-scene sets keep the scene cadence.
            let recent = self.frame_seq.saturating_sub(1);
            let sets_before = self.snapshot_sets.len();
            self.snapshot_sets.retain(|_, e| {
                e.valid_scene == scene || (e.deps.is_some() && e.proven_frame >= recent)
            });
            self.decoded.retain(|_, e| {
                e.valid_scene == scene || e.used_frame >= recent
            });
            use std::sync::atomic::Ordering::Relaxed;
            MEMO_SWEEPS.fetch_add(1, Relaxed);
            SETS_SWEPT.fetch_add((sets_before - self.snapshot_sets.len()) as u64, Relaxed);
        }
        let mut freed = 0usize;
        for k in &victims {
            if let Some(old) = self.entries.remove(k) {
                freed += old.len();
                self.bytes = self.bytes.saturating_sub(old.len());
                // The identity is remembered against the contents it
                // named, so a re-read of those same contents reclaims
                // it by proof instead of minting a new one by residency.
                // A resident whose arrival already paid for its hash
                // records that hash as-is; only a never-hashed one
                // (`None` - see [`PixelIdentity`]) is hashed here.
                // The entry's stamp rides along, so a re-read the
                // map still proves clean restores the identity
                // without hashing the return at all.
                if let Some(identity) = self.pixel_ids.get(k).copied() {
                    let stamp = self.stamps.get(k).map(|&s| (s, self.stamp_generation));
                    match identity.hash {
                        Some(hash) => self.record_identity_hash(*k, hash, identity.id, stamp),
                        None => self.record_identity(*k, &old, identity.id, stamp),
                    }
                }
            }
            // Everything keyed on this entry goes with it. A stamp or a cadence flag left
            // behind describes a buffer that is no longer here, and `pixel_ids` in particular
            // is an IDENTITY - a stale entry could hand a fresh buffer its predecessor's id
            // and every cache keyed on that id would hit wrongly.
            self.pixel_ids.remove(k);
            self.identity_miss_streak.remove(k);
            self.stamps.remove(k);
            self.used.remove(k);
            self.mutable.remove(k);
            self.checked_this_scene.remove(k);
            self.checked_this_frame.remove(k);
            // The expansion of a paletted texture is keyed by the same guest range and is four
            // times its size; it cannot outlive the indices it was expanded from.
            if let Some(old) = self.palette_expanded.remove(k) {
                self.palette_bytes = self.palette_bytes.saturating_sub(old.pixels.len());
            }
        }
        snapcounts::note_evicted(victims.len() as u64, freed as u64);
        if victims.is_empty() && self.bytes + want > budget {
            // Nothing was evictable: every retained buffer belongs to the last two frames,
            // so the working set genuinely does not fit and the frame has to finish anyway.
            // REPORTED rather than silently done - this is the state the budget is wrong for,
            // and on a phone it is also how a worker gets killed with no error at all.
            report_snapshot_working_set_over_budget(self.bytes >> 20, self.entries.len());
        }
    }

    /// The vertex twin of [`Self::evict_textures_to_budget`]: shed the coldest meshes until the
    /// snapshots fit, with room for the incoming one.
    ///
    /// The CONTENT index holds `Arc` clones of exactly these buffers, so an eviction that did not
    /// reach it would drop the accounting and not the memory - it is swept on the same clock,
    /// just below.
    pub(super) fn evict_vertices_to_budget(&mut self, want: usize) {
        let budget = vertex_snapshot_budget();
        let victims = lru_victims(
            &self.vertex_entries,
            &self.vertex_used,
            self.vertex_bytes,
            // Below the line rather than to it, so this is one pass per many inserts - see
            // `evict_textures_to_budget` for why that matters on a cache under steady pressure.
            budget.saturating_sub(want + budget / 8),
            self.frame_seq,
            |b: &Arc<[u8]>| b.len(),
        );
        for k in &victims {
            if let Some(old) = self.vertex_entries.remove(k) {
                self.vertex_bytes = self.vertex_bytes.saturating_sub(old.len());
            }
            self.vertex_stamps.remove(k);
            self.vertex_used.remove(k);
        }
        use std::sync::atomic::Ordering::Relaxed;
        snapcounts::VERTEX_EVICTED.fetch_add(victims.len() as u64, Relaxed);
        // The interned copies of what was just dropped are what would keep it alive. Swept to
        // the same budget rather than cleared, for the same reason everything else here is.
        self.evict_interned_vertices(want);
    }

    /// Shed the coldest INTERNED vertex buffers - the content-addressed index that recognises a
    /// mesh the guest rebuilt at a new address.
    ///
    /// Bounded twice, by bytes and by entries, because an entry here is held by this map alone
    /// and its size is the mesh's. A drop costs one re-intern and can never change an answer:
    /// every hit is proven by a full comparison, so the index is a pure accelerator.
    pub(super) fn evict_interned_vertices(&mut self, want: usize) {
        let budget = vertex_snapshot_budget();
        let mut victims = lru_victims(
            &self.vertex_by_content,
            &self.vertex_content_used,
            self.vertex_content_bytes,
            budget.saturating_sub(want + budget / 8),
            self.frame_seq,
            |b: &Arc<[u8]>| b.len(),
        );
        // The ENTRY cap is the other half of the bound, and bytes alone will not satisfy it: a
        // map full of tiny meshes reaches the count long before the budget.
        if self.vertex_by_content.len() >= VERTEX_CONTENT_INDEX_CAP {
            let keep = VERTEX_CONTENT_INDEX_CAP - VERTEX_CONTENT_INDEX_CAP / 4;
            if self.vertex_by_content.len().saturating_sub(victims.len()) > keep {
                let mut by_age: Vec<((usize, u64), u64)> = self
                    .vertex_by_content
                    .keys()
                    .map(|k| (*k, self.vertex_content_used.get(k).copied().unwrap_or(0)))
                    .filter(|(_, u)| *u != self.frame_seq)
                    .collect();
                by_age.sort_by_key(|(_, u)| *u);
                let want_n = self.vertex_by_content.len() - keep;
                victims = by_age.into_iter().take(want_n).map(|(k, _)| k).collect();
            }
        }
        use std::sync::atomic::Ordering::Relaxed;
        snapcounts::VERTEX_INTERN_EVICTED.fetch_add(victims.len() as u64, Relaxed);
        for k in &victims {
            if let Some(old) = self.vertex_by_content.remove(k) {
                self.vertex_content_bytes = self.vertex_content_bytes.saturating_sub(old.len());
                snapcounts::VERTEX_INTERN_EVICTED_BYTES.fetch_add(old.len() as u64, Relaxed);
            }
            self.vertex_content_used.remove(k);
        }
    }

    /// The index twin of [`Self::evict_vertices_to_budget`].
    pub(super) fn evict_indices_to_budget(&mut self, want: usize) {
        let budget = vertex_snapshot_budget();
        let victims = lru_victims(
            &self.index_entries,
            &self.index_used,
            self.index_bytes,
            budget.saturating_sub(want + budget / 8),
            self.frame_seq,
            |v: &DrawIndices| v.held_bytes(),
        );
        for k in &victims {
            if let Some(old) = self.index_entries.remove(k) {
                self.index_bytes = self.index_bytes.saturating_sub(old.held_bytes());
            }
            self.index_stamps.remove(k);
            self.index_used.remove(k);
        }
        use std::sync::atomic::Ordering::Relaxed;
        snapcounts::INDEX_EVICTED.fetch_add(victims.len() as u64, Relaxed);
    }

    /// Note one settled identity in the process-wide
    /// counts the chain line differences.
    fn note_identity(&mut self, event: vitars_platform::gpu::TextureIdentityEvent) {
        vitars_platform::gpu::note_texture_identity(event);
        #[cfg(test)]
        self.identity_counts.note(event);
    }

    /// Hash snapshot contents, counting the bytes hashed.
    fn hash_identity_bytes(&mut self, bytes: &[u8]) -> [u64; 2] {
        vitars_platform::gpu::note_texture_identity_hashed(bytes.len());
        #[cfg(test)]
        {
            self.identity_counts.hashed_bytes += bytes.len() as u64;
        }
        snapshot_content_hash(bytes)
    }

    /// Remember that `range` held `bytes` under identity
    /// `id`, so the same contents returning to the range
    /// reclaim `id`. Bounded: the last few contents per
    /// range, and a total cap shed oldest first. Forgetting
    /// costs a fresh identity and the re-upload it causes,
    /// never a wrong one - the hash is 128 bits over the
    /// whole buffer, and it is only ever compared against
    /// contents of the same guest range.
    fn record_identity(
        &mut self,
        range: (u32, usize),
        bytes: &[u8],
        id: u64,
        stamp: Option<(u8, u64)>,
    ) {
        if id == 0 {
            return;
        }
        let hash = self.hash_identity_bytes(bytes);
        self.record_identity_hash(range, hash, id, stamp);
    }

    fn record_identity_hash(
        &mut self,
        range: (u32, usize),
        hash: [u64; 2],
        id: u64,
        stamp: Option<(u8, u64)>,
    ) {
        if id == 0 {
            return;
        }
        let held = self.identity_history.entry(range).or_default();
        if let Some(known) = held.iter_mut().find(|known| known.hash == hash) {
            // Known contents departing again: refresh the stamp
            // a clean re-read will be proven against.
            if stamp.is_some() {
                known.stamp = stamp;
            }
            return;
        }
        held.push(IdentityHistoryEntry { hash, id, stamp });
        // A range cycling more contents than this is
        // streaming, not returning; keep its latest few.
        if held.len() > 4 {
            held.remove(0);
        }
        self.identity_history_order.push_back((range, hash));
        const IDENTITY_HISTORY_CAP: usize = 8192;
        while self.identity_history_order.len() > IDENTITY_HISTORY_CAP {
            let Some((range, hash)) = self.identity_history_order.pop_front() else {
                break;
            };
            if let Some(held) = self.identity_history.get_mut(&range) {
                held.retain(|known| known.hash != hash);
                if held.is_empty() {
                    self.identity_history.remove(&range);
                }
            }
        }
    }

    pub(super) fn insert(&mut self, addr: u32, len: usize, bytes: Arc<[u8]>) {
        self.insert_inner(addr, len, bytes, None, None, None);
    }

    /// The identity a re-read of an evicted range restores
    /// from stamps alone, when the history entry recorded at
    /// eviction still proves clean: guest memory holds the
    /// very bytes that identity named, so hashing the return
    /// would only re-establish what the scan just proved.
    /// `None` - written, renumbered, no stamp recorded, or
    /// stamps being falsified - leaves the return to the hash.
    fn stamp_restored_identity(
        &self,
        ctx: &GuestCtx,
        addr: u32,
        len: usize,
    ) -> Option<PixelIdentity> {
        if texture_check() == TextureCheck::Bytes || stamp_verify() {
            return None;
        }
        self.identity_history.get(&(addr, len))?.iter().find_map(|held| {
            let stamp = self.translate_stamp(held.stamp?)?;
            (ctx.dirty_since(addr, len, stamp) == Some(false)).then_some(PixelIdentity {
                id: held.id,
                hash: Some(held.hash),
            })
        })
    }

    /// `changed_from` is the held buffer a compare already
    /// proved `bytes` differ from - the carried verdict
    /// against its held buffer, the dirty runs against the
    /// retained one, the whole, unlent or copy compare
    /// against the resident one. It is spent only where the
    /// resident entry is still that very buffer,
    /// pointer-checked here; an evicted or replaced entry
    /// declines to the equality below, as does every
    /// establishment no compare decided - a declined carry's
    /// live copy, an authored picture.
    fn insert_inner(
        &mut self,
        addr: u32,
        len: usize,
        bytes: Arc<[u8]>,
        proven: Option<PixelIdentity>,
        carried: Option<&CarriedBytes>,
        changed_from: Option<&Arc<[u8]>>,
    ) {
        if self.bytes + bytes.len() > texture_snapshot_budget() {
            self.evict_textures_to_budget(bytes.len());
        }
        let range = (addr, len);
        let old = self.entries.get(&range).cloned();
        let old_identity = self.pixel_ids.get(&range).copied();
        let old_id = old_identity.map_or(0, |identity| identity.id);
        // THE IDENTITY IS A FUNCTION OF THE CONTENTS, NOT OF
        // RESIDENCY. `insert` is reached when the bytes were
        // proven to have CHANGED, were read for the first
        // time, or were re-read after this cache evicted them
        // - and the last of those is byte-identical to what
        // was evicted whenever the guest did not write it.
        // Minting a fresh identity there made every cache
        // downstream (decode, GPU upload) treat held texels
        // as new: on the phone, 94 misses a chain classified
        // new, 96 MB re-uploaded and 93 evicted a chain, the
        // GPU cache pinned at its cap, at about a frame a
        // second. Contents this range held before reclaim
        // their identity by hash; genuinely new contents
        // mint, exactly as before. The hash is paid only
        // where a return is possible - a range with a
        // history, or one being replaced - never on a first
        // read, and it runs over bytes this insert has just
        // copied anyway - or, on a carried establishment,
        // over bytes the prover copied and hashed beside
        // its verdict, so this thread reads neither buffer
        // whole to settle what the prover already settled.
        // Where it is paid it is stored
        // beside the identity it settled ([`PixelIdentity`]),
        // so the buffer's departure records that hash
        // instead of hashing the same bytes a second time;
        // a first read stores `None` and its departure pays
        // the hash then, once.
        let streak = self
            .identity_miss_streak
            .get(&range)
            .copied()
            .unwrap_or(0);
        let streaming = old.is_some()
            && len >= IDENTITY_STREAM_MIN_BYTES
            && (IDENTITY_STREAM_MISSES..IDENTITY_STREAM_REPROBE).contains(&streak);
        // A proven change settles the equality without
        // re-scanning old against new to the first
        // difference the deciding compare already found -
        // whole where that difference sits late, beside a
        // guest frame the compare phase already charges
        // 12.9-13.6ms. The identity below is the one the
        // equality's false answer always settled.
        let proven_changed = match (&old, changed_from) {
            (Some(old), Some(held)) => Arc::ptr_eq(old, held),
            _ => false,
        };
        let unchanged = if proven_changed {
            false
        } else {
            match &old {
                Some(old) => {
                    #[cfg(test)]
                    {
                        self.insert_compared_bytes += old.len().min(bytes.len()) as u64;
                    }
                    old[..] == bytes[..]
                }
                None => false,
            }
        };
        let identity = if let Some(proven) = proven.filter(|_| old.is_none()) {
            // Proven unchanged since eviction by stamps (see
            // `stamp_restored_identity`): restored, unhashed.
            self.note_identity(vitars_platform::gpu::TextureIdentityEvent::SnapshotRestored);
            proven
        } else if unchanged && old_id != 0 {
            // The resident buffer stands, hash or `None`
            // exactly as it was: re-inserting unchanged
            // contents settles nothing new.
            old_identity.expect("a nonzero identity is stored")
        } else if streaming {
            // A large range replaced by never-held contents
            // eight times running is streaming (a dynamic
            // texture rewritten every frame): history holds
            // only its last four contents, so hashing each
            // arrival at the flip cannot reclaim anything a
            // cycle would not already have reclaimed. Mint
            // fresh - exactly what changed contents got
            // anyway - and reprobe after a bounded run, or
            // at eviction, where the departing contents are
            // recorded once for an unchanged return.
            self.note_identity(vitars_platform::gpu::TextureIdentityEvent::MintedReplaced);
            self.identity_miss_streak.insert(range, streak + 1);
            PixelIdentity {
                id: crate::capture::next_pixels_id(),
                hash: None,
            }
        } else if old.is_some() || self.identity_history.contains_key(&range) {
            let replaced = old.is_some();
            if let Some(old) = &old {
                // A carried hash is spent only on the exact
                // buffer it was hashed over, pointer-checked
                // here rather than trusted from the caller.
                let carried_held = carried
                    .filter(|carry| Arc::ptr_eq(old, &carry.held))
                    .and_then(|carry| carry.held_hash);
                match old_identity.and_then(|identity| identity.hash).or(carried_held) {
                    Some(hash) => self.record_identity_hash(range, hash, old_id, None),
                    None => self.record_identity(range, old, old_id, None),
                }
            }
            let hash = match carried
                .filter(|carry| Arc::ptr_eq(&bytes, &carry.bytes))
                .and_then(|carry| carry.hash)
            {
                Some(hash) => hash,
                None => self.hash_identity_bytes(&bytes),
            };
            let id = match self
                .identity_history
                .get(&range)
                .and_then(|held| held.iter().find(|known| known.hash == hash))
                .map(|known| known.id)
            {
                Some(id) => {
                    self.note_identity(
                        vitars_platform::gpu::TextureIdentityEvent::SnapshotRestored,
                    );
                    self.identity_miss_streak.remove(&range);
                    id
                }
                None => {
                    // A resident entry changed to contents
                    // never held here, or a remembered range
                    // returned with new contents: the two
                    // mints a returning-contents reclaim
                    // cannot save, named apart.
                    self.note_identity(if replaced {
                        vitars_platform::gpu::TextureIdentityEvent::MintedReplaced
                    } else {
                        vitars_platform::gpu::TextureIdentityEvent::MintedHistoryMiss
                    });
                    if len >= IDENTITY_STREAM_MIN_BYTES {
                        if !self.identity_miss_streak.contains_key(&range)
                            && self.identity_miss_streak.len() >= 8192
                        {
                            self.identity_miss_streak.clear();
                        }
                        let at = if streak >= IDENTITY_STREAM_REPROBE {
                            1
                        } else {
                            streak + 1
                        };
                        self.identity_miss_streak.insert(range, at);
                    }
                    let id = crate::capture::next_pixels_id();
                    self.record_identity_hash(range, hash, id, None);
                    id
                }
            };
            PixelIdentity {
                id,
                hash: Some(hash),
            }
        } else {
            self.note_identity(vitars_platform::gpu::TextureIdentityEvent::MintedNoHistory);
            PixelIdentity {
                id: crate::capture::next_pixels_id(),
                hash: None,
            }
        };
        if let Some(old) = self.entries.insert(range, bytes.clone()) {
            self.bytes -= old.len();
        }
        // ESTABLISHING AN ENTRY IS USING IT, and stamping here rather than only in
        // `get_or_read` is what makes that true on every path. `author` - the decoded video
        // picture, written by the ENGINE rather than read from the guest - reaches this function
        // without going through the read ladder, so without this line a picture would arrive
        // unstamped and be the FIRST thing the next eviction chose, every frame.
        self.used.insert(range, self.frame_seq);
        self.pixel_ids.insert(range, identity);
        self.bytes += bytes.len();
    }

    /// THE EXPANSION OF A PALETTED TEXTURE, AND THE IDENTITY THAT GOES WITH IT.
    ///
    /// A P8/P4 texture is turned into an ordinary `U8U8U8U8` image before anything downstream
    /// sees it (see `expand_paletted_texture`), and that expansion is a HOST-BUILT buffer, so
    /// it cannot inherit the snapshot layer's identity - the same indices under a different
    /// palette are different texels. It used to MINT a fresh id on every decode instead.
    ///
    /// That is a cache key that changes when nothing has changed. MEASURED on this title's
    /// menu, one browser frame: **20 textures re-expanded and re-uploaded every frame, 8.90 MB
    /// of them**, against `draw: snapshot textures (miss path)` of 0.00 MB - the snapshot layer
    /// was proving every one of them unchanged and the expansion was throwing that proof away.
    /// [[vitars-an-address-is-not-an-identity]] is the same lesson from the other side: an
    /// identity must be a function of the CONTENTS, and a fresh number is not.
    ///
    /// So the expansion is remembered against the two things it is a function of - the identity
    /// of the index buffer it read (`src`, which the snapshot layer already mints exactly) and
    /// the palette's own bytes (`pal`, hashed; it is at most 1 KB and it can change under a
    /// texture that did not). Same inputs, same buffer, same id, and every cache keyed on that
    /// id keeps hitting.
    /// The identity for expanding `src` through palette
    /// `pal` at this range: the one minted last time those
    /// exact inputs expanded, or a fresh one. Bounded like
    /// [`Self::identity_history`].
    pub(super) fn palette_identity(&mut self, addr: u32, len: usize, src: u64, pal: u64) -> u64 {
        let key = (addr, len, src, pal);
        if let Some(&id) = self.palette_identity_history.get(&key) {
            self.note_identity(vitars_platform::gpu::TextureIdentityEvent::PaletteRestored);
            return id;
        }
        self.note_identity(vitars_platform::gpu::TextureIdentityEvent::PaletteMinted);
        let id = crate::capture::next_pixels_id();
        self.palette_identity_history.insert(key, id);
        self.palette_identity_order.push_back(key);
        const PALETTE_IDENTITY_CAP: usize = 4096;
        while self.palette_identity_order.len() > PALETTE_IDENTITY_CAP {
            let Some(old) = self.palette_identity_order.pop_front() else {
                break;
            };
            self.palette_identity_history.remove(&old);
        }
        id
    }

    pub(super) fn expanded_palette(
        &self,
        addr: u32,
        len: usize,
        src: u64,
        pal: u64,
    ) -> Option<&PaletteExpansion> {
        self.palette_expanded
            .get(&(addr, len))
            .filter(|e| e.src == src && e.pal == pal)
    }

    /// Record an expansion against its inputs - see [`Self::expanded_palette`]. One entry per
    /// paletted texture: a re-expansion replaces the entry it supersedes, so this is bounded by
    /// the working set rather than by the run.
    pub(super) fn remember_palette(&mut self, addr: u32, len: usize, e: PaletteExpansion) {
        // BOUNDED, because this map PINS buffers nothing else would keep. An expansion is
        // four times its indices, one entry per paletted texture, and a title that reaches new
        // paletted art all run would otherwise grow it to the run.
        //
        // It used to clear WHOLE, and the device reported it doing so at `held_mb=95
        // entries=169`. Every entry is re-derivable, so that was safe - and it cost a
        // re-expansion AND a re-upload of every paletted texture in the next frame, which is
        // precisely the work this memo exists to avoid, repeated as fast as the cap could be
        // reached. The coldest are shed instead, on the same recency as the snapshots they are
        // keyed alongside (`used`, stamped by `get_or_read` - a paletted texture's expansion is
        // used exactly when its indices are).
        if self.palette_bytes + e.pixels.len() > palette_memo_budget() {
            let budget = palette_memo_budget();
            let victims = lru_victims(
                &self.palette_expanded,
                &self.used,
                self.palette_bytes,
                budget.saturating_sub(e.pixels.len() + budget / 8),
                self.frame_seq,
                |x: &PaletteExpansion| x.pixels.len(),
            );
            for k in &victims {
                if let Some(old) = self.palette_expanded.remove(k) {
                    self.palette_bytes = self.palette_bytes.saturating_sub(old.pixels.len());
                }
            }
        }
        self.palette_bytes += e.pixels.len();
        if let Some(old) = self.palette_expanded.insert((addr, len), e) {
            self.palette_bytes = self.palette_bytes.saturating_sub(old.pixels.len());
        }
    }

    /// The identity of the buffer currently held for `(addr, len)` - see
    /// [`crate::capture::BoundTexture::pixels_id`]. `0` when nothing is held, which is the
    /// same id the shared zero-texel buffer carries and is correct for both: neither names a
    /// distinct snapshot.
    pub(super) fn pixels_id(&self, addr: u32, len: usize) -> u64 {
        self.pixel_ids
            .get(&(addr, len))
            .map_or(0, |identity| identity.id)
    }

    /// Clear the per-scene stamp so the next snapshot takes a fresh epoch, which is what
    /// `begin_scene` plus the next scene's first snapshot do together. Tests only.
    #[cfg(test)]
    pub(super) fn end_scene_for_test(&mut self) {
        self.scene_stamp = 0;
    }

    /// Start a new scene: every retained entry becomes due for one comparison again, and the
    /// next snapshot takes a fresh guest-store epoch.
    pub(super) fn begin_scene(&mut self) {
        self.checked_this_scene.clear();
        // The finished-list and per-binding memos are NOT cleared: each entry carries the
        // scene it was last proven in, and its first use in a new scene re-proves it against
        // the guest-store epoch before it is believed (see [`SetEntry::deps`]). The proof is
        // the same `get_or_read` ladder a rebuild would run, so keeping the entry changes
        // what is REDERIVED, never what is answered. `VITARS_TEX_MEMO_PER_SCENE` is the
        // A/B arm: the old cadence, cleared whole.
        if tex_memo_per_scene() {
            self.snapshot_sets.clear();
            self.decoded.clear();
        }
        self.scene_seq += 1;
        // Zero means "this scene has not taken one yet" - `arm_scene_stamp` fills it in on the
        // first snapshot. It is not a valid stamp: the epoch counter restarts at 1 after a wrap
        // and never returns to 0, so a stale 0 can never be mistaken for a real one.
        self.scene_stamp = 0;
    }

    /// Drop the scene-scoped proof marks without beginning a
    /// scene: checked ranges clear and every entry's
    /// `valid_scene` stops naming the current sequence, so
    /// the next use re-proves from stamps or compare. The
    /// armed stamp stays: stamps recorded under it still
    /// read a later guest store as dirty. For a deferred
    /// scene's ladder running beside an open live scene -
    /// before it, so it cannot take the live proof over
    /// bytes written since, and after it, so the live scene
    /// does not inherit the deferred proof.
    pub(super) fn invalidate_scene_marks(&mut self) {
        self.checked_this_scene.clear();
        self.checked_this_frame.clear();
        self.scene_seq += 1;
    }

    /// Start a new FRAME: even a texture never seen to change is due for one comparison.
    /// See [`Self::get_or_read`] for why the two cadences exist.
    pub(super) fn begin_frame(&mut self) {
        self.checked_this_frame.clear();
        // The recency clock for every eviction in this struct. It is a FRAME rather than a
        // scene because a frame is what a working set is a property of: a title's passes bind
        // different subsets of the same textures, and an entry unused by one scene of a frame
        // is not therefore cold.
        self.frame_seq = self.frame_seq.wrapping_add(1);
        // Occupancy, for the panel line - see [`snapshot_cache_report`]. Five relaxed stores a
        // frame, against a symptom that previously needed a 48,000-frame session to see.
        {
            use std::sync::atomic::Ordering::Relaxed;
            snapcounts::HELD_BYTES.store(self.bytes as u64, Relaxed);
            snapcounts::ENTRIES.store(self.entries.len() as u64, Relaxed);
            snapcounts::VERTEX_BYTES.store(self.vertex_bytes as u64, Relaxed);
            snapcounts::VERTEX_CONTENT_BYTES.store(self.vertex_content_bytes as u64, Relaxed);
            snapcounts::VERTEX_CONTENT_ENTRIES.store(self.vertex_by_content.len() as u64, Relaxed);
            snapcounts::INDEX_BYTES.store(self.index_bytes as u64, Relaxed);
        }
    }

    /// The memoised decode for `key`, PROVEN current for this scene - or `None` when there is
    /// no entry or the entry could not be proven (it is dropped here and the caller rebuilds).
    ///
    /// The proof: the pixels came out of [`Self::get_or_read`] under `snap`, so asking it
    /// again this scene and getting the SAME buffer back (`Arc::ptr_eq`) re-establishes every
    /// byte through the same stamps-then-compare ladder a rebuild would use. A changed texture
    /// returns a fresh buffer, the pointers differ, and the entry dies.
    /// Bound on distinct per-binding decodes held across a long run, now that the map survives
    /// scenes. Past it the entries proven LONGEST AGO go - re-derivation, never correctness -
    /// like [`TEXTURE_TEMPLATE_CAP`] and the set cache's own cap.
    pub(super) const DECODED_CAP: usize = 16_384;

    pub(super) fn decoded_validated(
        &mut self,
        ctx: &GuestCtx,
        key: (u32, [u32; 4]),
    ) -> Option<Result<crate::capture::BoundTexture, u8>> {
        self.decoded_validated_fallen(ctx, key, false)
    }

    /// [`Self::decoded_validated`] where the set proof has
    /// just declined this decode's exact inputs dirty -
    /// same snapshot, stamp, held buffer and palette, as
    /// [`Self::set_validated`] verifies before passing
    /// `fallen_dirty`: re-running the proof here would
    /// rescan every page to decline dirty again, so the
    /// ladder decides from the runs scan alone.
    fn decoded_validated_fallen(
        &mut self,
        ctx: &GuestCtx,
        key: (u32, [u32; 4]),
        fallen_dirty: bool,
    ) -> Option<Result<crate::capture::BoundTexture, u8>> {
        // THE ALREADY-PROVEN CASE TAKES ONE PROBE AND TOUCHES NOTHING ELSE.
        //
        // This used to read the entry, clone the pixel `Arc` out of it, compare the scene, and
        // then probe the map a SECOND time to clone the result - so the overwhelmingly common
        // answer ("proven earlier in this scene") paid two hashes and a refcount pair it had no
        // use for. It is called once per dependency of every set re-proven in a scene, which is
        // ~1,150 times a frame on a race.
        let (snap, stamp, mut used_frame, mut palette) = match self.decoded.get(&key) {
            None => return None,
            Some(e)
                if e.valid_scene == self.scene_seq
                    && !self.parallel_resumes_live
                    && !self.decoded_compare_changed(e) =>
            {
                return Some(e.res.clone());
            }
            Some(e) => (e.snap, e.stamp, e.used_frame, e.palette.clone()),
        };
        // Clean stamps answer alone - see `prove_inputs_clean`. A paletted
        // decode proves its index range and its colour table, the two
        // ranges the expansion is a function of.
        let held_pixels = self
            .decoded
            .get(&key)
            .and_then(|e| e.res.as_ref().ok())
            .map(|t| t.pixels.clone());
        let noted_changed = !self.compare_changed.is_empty()
            && (snap.is_some_and(|s| self.compare_changed.contains_key(&s))
                || palette
                    .as_ref()
                    .is_some_and(|p| self.compare_changed.contains_key(&p.snap)));
        if !fallen_dirty
            && !noted_changed
            && let Some(snap) = snap
            && let Some(held) = &held_pixels
            && let StampProof::Proven(stamp, _) = self.prove_inputs_clean(
                ctx,
                snap,
                stamp,
                &mut used_frame,
                held,
                palette.as_mut(),
            )
            && let Some(e) = self.decoded.get_mut(&key)
        {
            e.stamp = Some(stamp);
            e.used_frame = used_frame;
            e.palette = palette;
            e.valid_scene = self.scene_seq;
            return Some(e.res.clone());
        }
        let pixels = held_pixels;
        // A dropped decode is re-attempted each new scene at this per-binding level;
        // a kept SET carrying one proves from its other deps and re-notes the drop
        // (see [`SetEntry::drop_codes`]), so this retry is only for a binding reached
        // outside a proven set.
        let Some(held) = pixels else {
            self.decoded.remove(&key);
            return None;
        };
        let (addr, len) = snap.expect("an Ok entry always records its snapshot key");
        // The ladder, over the same inputs the stamp proof names: the
        // snapshot buffer itself, or - paletted - the index buffer and the
        // colour table the expansion was built from. Either range handing
        // back a different buffer is a different texture, and the entry
        // dies for the rebuild; a range written with identical bytes hands
        // back the same buffer and the expansion stands.
        let current = self.get_or_read_known(ctx, addr, len, fallen_dirty);
        let proven = match &palette {
            None => Arc::ptr_eq(&current, &held),
            Some(p) => {
                Arc::ptr_eq(&current, &p.indices)
                    && Arc::ptr_eq(
                        &self.get_or_read_known(ctx, p.snap.0, p.snap.1, fallen_dirty),
                        &p.palette,
                    )
            }
        };
        if proven {
            // Re-fetched rather than held across the `get_or_read`: that call can clear
            // this very map (its insert enforces the snapshot budget), and then there is
            // nothing left to stamp - which falls through to the rebuild, correctly.
            let stamp = self.proof_stamp((addr, len));
            if let Some(p) = &mut palette {
                p.stamp = self.proof_stamp(p.snap);
                p.used_frame = self.frame_seq;
            }
            if let Some(e) = self.decoded.get_mut(&key) {
                e.valid_scene = self.scene_seq;
                e.stamp = stamp;
                e.used_frame = self.frame_seq;
                e.palette = palette;
                return Some(e.res.clone());
            }
        }
        self.decoded.remove(&key);
        None
    }

    /// The finished list for this exact set of bindings, PROVEN current for this scene.
    ///
    /// `tag` and `bindings` are the exact key material; `key` is their 64-bit fold, and the
    /// fold alone is never trusted - a hit whose stored bindings differ is a collision and is
    /// treated as a miss ([[vitars-content-hash-cache-must-verify]]).
    pub(super) fn set_validated(
        &mut self,
        ctx: &GuestCtx,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
    ) -> Option<Arc<[crate::capture::BoundTexture]>> {
        let entry = self.snapshot_sets.get(&key)?;
        if entry.tag != tag
            || entry.bindings.len() != bindings.len()
            || !entry
                .bindings
                .iter()
                .zip(bindings)
                .all(|(&(u, a, w), b)| u == b.unit && a == b.addr && w == b.words)
        {
            report_set_key_collision();
            return None;
        }
        if entry.valid_scene == self.scene_seq && !self.parallel_resumes_live {
            return Some(entry.list.clone());
        }
        let _reproof = crate::perf::scope(crate::perf::Phase::DrawTexBindReproof);
        // THE DEPENDENCY LIST IS BORROWED OUT AND PUT BACK, NOT CLONED.
        //
        // The loop below needs `self` borrowed mutably while it walks the deps, and the old
        // way to get that was to CLONE the list - an allocation plus a refcount pair per
        // dependency, on a path that runs once per set per scene (~290 times a frame on a
        // race, ~1,150 dependencies). Taking the `Vec` leaves an empty one behind, which is
        // not a state anything can observe: the guest cannot run inside a host call, and every
        // exit below either restores it or removes the entry outright.
        let Some(mut deps) = self.snapshot_sets.get_mut(&key).and_then(|e| e.deps.take()) else {
            // A unit's decode was already evicted when this set was built, so nothing
            // recorded what it answered: the set dies with its scene.
            self.snapshot_sets.remove(&key);
            return None;
        };
        let e = self.snapshot_sets.get(&key)?;
        let (list, drop_codes) = (e.list.clone(), e.drop_codes.clone());
        // Clean stamps on every dependency answer alone, without the
        // per-binding ladder below - see `prove_inputs_clean`. A
        // dependency that declines (written, renumbered, evicted)
        // falls through to that ladder, which decides as before;
        // stamps refreshed on the way stay refreshed either way.
        // The clean prefix before the decline stands on its proof
        // in the ladder too: the proof scanned every page of it
        // with the landing accounting either side and certified
        // the very buffer the list holds, so the per-binding
        // ladder rescanning it - and the recapture re-reading
        // the stamp map over the stamp just recorded, which for
        // an evicted range could only regress it - answered
        // nothing the proof had not. Only the declined
        // dependency and those after it take the ladder.
        // The declined dependency itself, where the proof
        // declined it dirty and its decode carries the
        // proof's exact inputs, is not scanned twice more
        // by that ladder - the per-binding proof declining
        // dirty again, then the re-read's untouched scan
        // ahead of the runs scan that decides the bytes:
        // it goes straight to the runs. A decode whose
        // stamp or buffers have moved on from the dep's
        // keeps its own proof, which may yet answer clean
        // where the dep's declined.
        let mut clean_prefix = 0;
        let mut fallen_dirty = false;
        for dep in deps.iter_mut() {
            match self.prove_inputs_clean(
                ctx,
                dep.snap,
                dep.stamp,
                &mut dep.used_frame,
                &dep.pixels,
                dep.palette.as_mut(),
            ) {
                StampProof::Proven(stamp, _) => {
                    dep.stamp = Some(stamp);
                    clean_prefix += 1;
                }
                StampProof::Declined(StampDecline::Dirty) => {
                    fallen_dirty = self.decoded_inputs_match(dep);
                    break;
                }
                StampProof::Declined(_) | StampProof::Activity => break,
            }
        }
        let mut proven = clean_prefix == deps.len();
        if !proven {
            proven = true;
            for (at, dep) in deps[clean_prefix..].iter().enumerate() {
                // The pointer compare against the SET's own buffer is what makes this exact
                // even when the per-binding entry was independently rebuilt this scene: a
                // "valid" decode holding DIFFERENT bytes than this list must kill the list.
                if !self.decoded_pixels_are(ctx, dep.key, &dep.pixels, at == 0 && fallen_dirty) {
                    proven = false;
                    break;
                }
            }
            if proven {
                // Recapture the stamps the ladder just re-established,
                // so the next scene can take the stamp proof - the
                // colour table's beside the indices'.
                for dep in deps[clean_prefix..].iter_mut() {
                    dep.stamp = self.proof_stamp(dep.snap);
                    dep.used_frame = self.frame_seq;
                    if let Some(p) = &mut dep.palette {
                        p.stamp = self.proof_stamp(p.snap);
                        p.used_frame = self.frame_seq;
                    }
                }
            }
        }
        if !proven {
            self.snapshot_sets.remove(&key);
            return None;
        }
        // The dropped units' per-build notes, re-issued so keeping the set does
        // not quiet the counter that reports them.
        for &code in &*drop_codes {
            note_texture_drop(code as usize);
        }
        // `get_or_read` inside the loop can clear this whole map (its insert enforces the
        // snapshot budget), so the entry may be gone - in which case there is nothing to
        // restore and nothing to stamp, and the list this proved is still the right answer
        // for THIS draw.
        if let Some(e) = self.snapshot_sets.get_mut(&key) {
            e.deps = Some(std::mem::take(&mut deps));
            e.valid_scene = self.scene_seq;
            e.proven_frame = self.frame_seq;
        }
        Some(list)
    }

    /// [`Self::set_validated`] from stamps alone, over a lent
    /// map: the proving worker's form. A set stamps cannot prove
    /// DECLINES with its entry kept - deps restored, nothing
    /// removed - because the guest thread's full ladder is what
    /// decides it next; removing it here would turn a
    /// written-but-unchanged texture into a rebuild. Kept is not
    /// untouched, though: the attempt may have armed the epoch
    /// (registering the stacks, and on a wrap or rebase clearing or
    /// renumbering the cache's stamps and bumping the stamp
    /// generation) and refreshed the stamps and recency of the
    /// dependencies it proved before the one that declined.
    /// Every one of those is a state the ladder already answers
    /// from - a renumbered generation declines there too, a
    /// refreshed stamp is one a clean scan earned - so the
    /// decline costs the ladder nothing it would not have paid.
    ///
    /// A key collision declines with the entry kept, exactly as
    /// `set_validated` declines it; an unprovable (per-scene,
    /// `deps: None`) entry declines kept here where
    /// `set_validated` would drop it and let the caller rebuild.
    ///
    /// The entry's `valid_scene` is neither read nor written:
    /// it names the guest thread's live scene, and this proof is
    /// for a deferred one. Reading it would answer a deferred
    /// draw with a list proven for the live scene without a
    /// dirty check; writing it would let the live scene skip
    /// its own check on this proof's strength. Every call
    /// therefore runs the dependency scans - a repeat set in
    /// one prover job is answered by that job's dedup before
    /// it reaches here - and the guest thread's next
    /// `set_validated` re-proves once more, cheaply, from
    /// the stamps this proof refreshed.
    ///
    /// The production caller is [`Self::set_validated_stamp_outcome`],
    /// which keeps the decline's reason for the bounded retry;
    /// this reasonless form remains for the tests that pin the
    /// proof itself.
    #[cfg(test)]
    pub(super) fn set_validated_stamp_only(
        &mut self,
        map: &dyn StampMap,
        base: u32,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
    ) -> Option<Arc<[crate::capture::BoundTexture]>> {
        match self.set_validated_stamp_outcome(None, map, base, key, tag, bindings) {
            StampSetOutcome::Hit(list, _) => Some(list),
            StampSetOutcome::Miss(_) | StampSetOutcome::Activity => None,
        }
    }

    /// [`Self::set_validated_stamp_only`] with the decline's
    /// reason kept: an activity decline is the stamp worker's
    /// to retry (bounded), every other decline is the guest
    /// ladder's.
    pub(super) fn set_validated_stamp_outcome(
        &mut self,
        mut dedup: Option<&mut StampDepDedup>,
        map: &dyn StampMap,
        base: u32,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
    ) -> StampSetOutcome {
        let Some(entry) = self.snapshot_sets.get(&key) else {
            return StampSetOutcome::Miss(StampDecline::NoEntry);
        };
        if entry.tag != tag
            || entry.bindings.len() != bindings.len()
            || !entry
                .bindings
                .iter()
                .zip(bindings)
                .all(|(&(u, a, w), b)| u == b.unit && a == b.addr && w == b.words)
        {
            report_set_key_collision();
            return StampSetOutcome::Miss(StampDecline::Collision);
        }
        let _reproof = crate::perf::scope(crate::perf::Phase::DrawTexBindReproof);
        // Borrowed out and put back on every exit, as in
        // `set_validated` - here including the decline. A
        // `deps: None` entry declines here with the entry kept.
        let Some(mut deps) = self.snapshot_sets.get_mut(&key).and_then(|e| e.deps.take()) else {
            return StampSetOutcome::Miss(StampDecline::DepsNone);
        };
        let (list, drop_codes) = {
            let Some(e) = self.snapshot_sets.get(&key) else {
                return StampSetOutcome::Miss(StampDecline::NoEntry);
            };
            (e.list.clone(), e.drop_codes.clone())
        };
        let mut outcome = StampSetOutcome::Hit(list, drop_codes.clone());
        // A panic inside the scan (the stamp worker's tex-failed
        // post) must not strand the borrowed deps: put them back
        // before resuming, so the guest ladder that recovers the
        // scene finds the entry whole and can re-prove the same
        // list instead of rebuilding it.
        let proved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for dep in deps.iter_mut() {
                match self.prove_inputs_clean_map(
                    dedup.as_deref_mut(),
                    map,
                    base,
                    dep.snap,
                    dep.stamp,
                    &mut dep.used_frame,
                    &dep.pixels,
                    dep.palette.as_mut(),
                    false,
                ) {
                    StampProof::Proven(stamp, _) => dep.stamp = Some(stamp),
                    StampProof::Declined(reason) => {
                        outcome = StampSetOutcome::Miss(reason);
                        break;
                    }
                    StampProof::Activity => {
                        outcome = StampSetOutcome::Activity;
                        break;
                    }
                }
            }
        }));
        if matches!(outcome, StampSetOutcome::Hit(..)) {
            for dep in &deps {
                if let Some(e) = self.decoded.get_mut(&dep.key) {
                    e.used_frame = self.frame_seq;
                }
            }
        }
        if let Some(e) = self.snapshot_sets.get_mut(&key) {
            e.deps = Some(deps);
            // Recency only: `valid_scene` stays the guest
            // thread's, as the note above requires.
            if matches!(outcome, StampSetOutcome::Hit(..)) {
                e.proven_frame = self.frame_seq;
            }
        }
        if let Err(payload) = proved {
            std::panic::resume_unwind(payload);
        }
        if matches!(outcome, StampSetOutcome::Hit(..)) {
            for &code in &*drop_codes {
                note_texture_drop(code as usize);
            }
        }
        outcome
    }

    /// The compare plan for a stamp miss - see
    /// [`super::resolve::prove_tex_chunks`]: the kept list and
    /// every guest range its dependencies hold, or `None`
    /// where the apply ladder would not have proven the set
    /// either (no entry, a fold collision, a per-scene set, a
    /// decode gone or holding another buffer, a resident
    /// snapshot holding another buffer, a held buffer shorter
    /// than its range). No scene mark or checked range is
    /// written here; the epoch is armed where none was, as
    /// the stamp proof arms it, and the plan captures that
    /// stamp and generation for the verify to record under.
    pub(super) fn set_compare_plan(
        &mut self,
        map: &dyn StampMap,
        base: u32,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
    ) -> Option<ComparePlan> {
        // Shape first, so a declining plan arms nothing.
        // Where no epoch is armed - a set no stamp names
        // declined before any arm - arm as the stamp proof
        // arms: a plan capturing the zero stamp could never
        // record its hit, so the same whole compare paid
        // every scene. Arming may wrap or rebase, so the
        // shape is then read again, in the generation the
        // plan names, with its recorded stamps translated
        // against that generation.
        let shape = self.compare_shape(key, tag, bindings)?;
        let (list, drop_codes, ranges, dep_keys) = if self.scene_stamp == 0 {
            self.arm_scene_stamp_map(map, base);
            self.compare_shape(key, tag, bindings)?
        } else {
            shape
        };
        Some(ComparePlan {
            list,
            drop_codes,
            ranges,
            dep_keys,
            generation: self.stamp_generation,
            scene_stamp: self.scene_stamp,
        })
    }

    /// Re-verify a compare plan after its bytes compared
    /// equal with the snapshot lock released: the entry, its
    /// list and every held buffer must still be the ones the
    /// plan named, in the same stamp generation, or the set
    /// was rebuilt meanwhile and the miss declines whole.
    /// Recency is written, as a stamp hit writes it, and the
    /// null-handle drop notes are re-issued.
    ///
    /// `recordable` is the compare's own verdict that a
    /// stamp may be recorded for the bytes it read: every
    /// range armed before it was compared, and the landing
    /// accounting over each range quiescent and unchanged
    /// across the compare (see `compare_ranges`). Where it
    /// holds, the hit records the plan's stamp exactly as a
    /// stamp hit records its refreshed one
    /// ([`Self::prove_stamp_clean_map`]): the resident
    /// snapshot's stamp where the resident entry is the very
    /// buffer compared, and this set's dep, palette and
    /// per-binding decode stamps. An evicted range gets no
    /// orphan snapshot stamp, as there. Without the
    /// recording a dirty-but-identical set re-compared its
    /// dirty runs every scene for ever: the stamp proof
    /// declined dirty, the compare proved the bytes, and
    /// nothing advanced the stamp either proof reads.
    ///
    /// A newer scene arming its own stamp meanwhile does
    /// not decline the recording. Within one generation the
    /// epoch only advances - a wrap or rebase bumps the
    /// generation and declines the hit whole above - so a
    /// store landing after the compare stamps at or after
    /// the plan stamp and reads dirty against it, and a
    /// store overlapping the compare is the landing
    /// accounting's to decline. Requiring the armed stamp
    /// to stand still made the recording lose to exactly
    /// the guest progress the prover exists to trail: the
    /// guest a scene ahead re-armed during every compare,
    /// nothing recorded, and the same ranges compared again
    /// next frame. Where recording does decline - a landing
    /// overlapped, or no epoch exists to record - the hit
    /// stands and only the recording is skipped, counted by
    /// the caller from the returned flag; the next scene
    /// compares again, as every scene did before. A stamp
    /// already newer than the plan's is kept, never
    /// regressed to it.
    ///
    /// No scene-scoped mark is written either way:
    /// `valid_scene` and the checked ranges name the guest
    /// thread's live scene, and this proof is for a deferred
    /// one, under parallel resumes exactly as on the baton -
    /// the recorded stamp is the mechanism that stays exact
    /// while a peer core stores, because the range was armed
    /// before the compare and a later store stamps at or
    /// after it.
    pub(super) fn set_compare_verify(
        &mut self,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
        plan: &mut ComparePlan,
        recordable: bool,
    ) -> Option<(Arc<[crate::capture::BoundTexture]>, bool)> {
        let recorded_stamp = recordable && plan.scene_stamp != 0;
        let list = self.compare_plan_walk(key, tag, bindings, plan, &|_, _| recordable)?;
        self.spend_compare_recording(key, plan, true);
        if let Some(e) = self.snapshot_sets.get_mut(&key) {
            e.proven_frame = self.frame_seq;
        }
        for &code in &*plan.drop_codes {
            note_texture_drop(code as usize);
        }
        Some((list, recorded_stamp))
    }

    /// Record the plan stamp for the ranges a declined
    /// compare proved equal - `equal` names each by plan
    /// index with its own recording verdict, the landing
    /// accounting over it quiescent and unchanged across the
    /// compare that read it, on the hit's terms above. The
    /// changed or unmapped sibling took the set's verdict to
    /// the ladder; discarding the equal ranges' recording
    /// with it paid their dirty runs again next scene, for
    /// as long as a sibling kept changing. Only the equal
    /// ranges record: the entry, its list and every held
    /// buffer re-verify whole first, in the plan's
    /// generation, so a set rebuilt meanwhile records
    /// nothing, and no scene mark, recency or drop note is
    /// written for a set that was not proven. A range
    /// repeated inside the plan under another dep records
    /// on its first occurrence's verdict, the same address
    /// and held buffer the compare decided once. Returns
    /// the ranges recorded.
    pub(super) fn set_compare_record_equal_siblings(
        &mut self,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
        plan: &mut ComparePlan,
        equal: &[(usize, bool)],
    ) -> u64 {
        if plan.scene_stamp == 0 || !equal.iter().any(|&(_, recordable)| recordable) {
            return 0;
        }
        // One verdict a plan range: its own entry where it
        // has one, else a repeated range's first verdict,
        // conjoined where entries for one range disagree.
        // Indexed in O(N + M) under the snapshot lock.
        let mut by_key: crate::fasthash::FxHashMap<(u32, usize, usize), bool> =
            crate::fasthash::FxHashMap::with_capacity_and_hasher(equal.len(), Default::default());
        for &(index, entry) in equal {
            if let Some(first) = plan.ranges.get(index) {
                let key = (first.addr, first.held.as_ptr() as usize, first.held.len());
                by_key
                    .entry(key)
                    .and_modify(|v| *v &= entry)
                    .or_insert(entry);
            }
        }
        let recordable: Vec<bool> = plan
            .ranges
            .iter()
            .map(|range| {
                let key = (range.addr, range.held.as_ptr() as usize, range.held.len());
                by_key.get(&key).copied().unwrap_or(false)
            })
            .collect();
        if self
            .compare_plan_walk(key, tag, bindings, plan, &|at, _| recordable[at])
            .is_none()
        {
            return 0;
        }
        self.spend_compare_recording(key, plan, false)
    }

    /// Re-check the entry against the plan in place,
    /// rather than re-deriving the plan's shape to compare
    /// it with itself: the shape form allocated its ranges
    /// and dep keys, cloned every held buffer and probed
    /// the decode, resident and stamp maps a range, and
    /// the recording then probed them all again to decide
    /// and spend its advances - per set, per present, on
    /// the prover and on the head when it helps. One walk
    /// decides everything the recording spends, stashing
    /// its verdicts on the plan's ranges; nothing mutates
    /// until the whole entry verifies, so a set rebuilt
    /// meanwhile still declines whole with nothing
    /// recorded. `recordable` is the compare's verdict a
    /// range, by plan index: every range on a hit, the
    /// equal siblings alone on a decline.
    fn compare_plan_walk(
        &self,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
        plan: &mut ComparePlan,
        recordable: &dyn Fn(usize, &CompareRange) -> bool,
    ) -> Option<Arc<[crate::capture::BoundTexture]>> {
        if plan.generation != self.stamp_generation {
            return None;
        }
        // Whether an existing stamp is older than the
        // recording: an untranslatable stamp names no proof
        // in this generation, so the recording replaces it.
        let scene_stamp = plan.scene_stamp;
        let older = |existing: Option<(u8, u64)>| {
            existing
                .and_then(|stamp| self.translate_stamp(stamp))
                .is_none_or(|epoch| epoch < scene_stamp)
        };
        let entry = self.snapshot_sets.get(&key)?;
        if entry.tag != tag
            || entry.bindings.len() != bindings.len()
            || !entry
                .bindings
                .iter()
                .zip(bindings)
                .all(|(&(u, a, w), b)| u == b.unit && a == b.addr && w == b.words)
        {
            report_set_key_collision();
            return None;
        }
        if !Arc::ptr_eq(&entry.list, &plan.list) {
            return None;
        }
        let deps = entry.deps.as_ref()?;
        if deps.len() != plan.dep_keys.len() {
            return None;
        }
        let mut ranges = plan.ranges.iter_mut().enumerate();
        for (index, dep) in deps.iter().enumerate() {
            if dep.key != plan.dep_keys[index] {
                return None;
            }
            let decoded = self.decoded.get(&dep.key)?;
            if decoded.snap != Some(dep.snap)
                || !matches!(&decoded.res, Ok(t) if Arc::ptr_eq(&t.pixels, &dep.pixels))
            {
                return None;
            }
            // The ranges this dep named at plan time, in
            // plan order: its snapshot range, then its
            // palette range where it has one.
            let named: [Option<((u32, usize), &Arc<[u8]>, Option<(u8, u64)>, Option<(u8, u64)>)>; 2] =
                match (&dep.palette, &decoded.palette) {
                    (None, None) => [Some((dep.snap, &dep.pixels, dep.stamp, decoded.stamp)), None],
                    (Some(p), Some(d))
                        if p.snap == d.snap
                            && Arc::ptr_eq(&p.indices, &d.indices)
                            && Arc::ptr_eq(&p.palette, &d.palette) =>
                    {
                        [
                            Some((dep.snap, &p.indices, dep.stamp, decoded.stamp)),
                            Some((p.snap, &p.palette, p.stamp, d.stamp)),
                        ]
                    }
                    _ => return None,
                };
            for (palette, named) in named.into_iter().enumerate() {
                let Some((snap, held, dep_stamp, decoded_stamp)) = named else {
                    continue;
                };
                let (at, range) = ranges.next()?;
                if range.dep != index
                    || range.palette != (palette == 1)
                    || range.addr != snap.0
                    || held.len() != snap.1
                    || !Arc::ptr_eq(&range.held, held)
                {
                    return None;
                }
                range.resident = match self.entries.get(&snap) {
                    Some(resident) if Arc::ptr_eq(resident, held) => true,
                    Some(_) => return None,
                    None => false,
                };
                range.record_range = recordable(at, range) && scene_stamp != 0;
                range.advance_dep = range.record_range && older(dep_stamp);
                range.advance_decoded = range.record_range && older(decoded_stamp);
            }
        }
        if ranges.next().is_some() {
            return None;
        }
        Some(entry.list.clone())
    }

    /// Spend the recording verdicts
    /// [`Self::compare_plan_walk`] stashed: the resident
    /// snapshot's stamp where the resident entry is the
    /// very buffer compared, and the dep, palette and
    /// per-binding decode stamps, each only where older
    /// than the plan's - a stamp already newer is kept,
    /// never regressed. `recency` is the hit's alone: a
    /// declined set's equal siblings record their stamps
    /// without claiming the set was used. Returns the
    /// ranges recorded.
    fn spend_compare_recording(
        &mut self,
        key: u64,
        plan: &ComparePlan,
        recency: bool,
    ) -> u64 {
        let recorded = (plan.scene_stamp, plan.generation);
        let mut ranges_recorded = 0u64;
        for range in &plan.ranges {
            if !range.record_range {
                continue;
            }
            ranges_recorded += 1;
            let snap = (range.addr, range.held.len());
            if range.resident
                && self
                    .stamps
                    .get(&snap)
                    .is_none_or(|&epoch| epoch < plan.scene_stamp)
            {
                self.stamps.insert(snap, plan.scene_stamp);
            }
        }
        if let Some(deps) = self
            .snapshot_sets
            .get_mut(&key)
            .and_then(|e| e.deps.as_mut())
        {
            for range in &plan.ranges {
                if range.advance_dep && let Some(dep) = deps.get_mut(range.dep) {
                    if range.palette {
                        if let Some(palette) = &mut dep.palette {
                            palette.stamp = Some(recorded);
                        }
                    } else {
                        dep.stamp = Some(recorded);
                    }
                }
            }
        }
        // The per-binding decode carries the same stamp, or
        // its next proof declines dirty and pays the ladder
        // the set proof just saved; its recency rides the
        // same probe, once a dep on its snapshot range.
        for range in &plan.ranges {
            if range.palette && !range.advance_decoded {
                continue;
            }
            if !recency && !range.advance_decoded {
                continue;
            }
            let Some(dep_key) = plan.dep_keys.get(range.dep) else {
                continue;
            };
            if let Some(e) = self.decoded.get_mut(dep_key) {
                if recency && !range.palette {
                    e.used_frame = self.frame_seq;
                }
                if range.advance_decoded {
                    if range.palette {
                        if let Some(palette) = &mut e.palette {
                            palette.stamp = Some(recorded);
                        }
                    } else {
                        e.stamp = Some(recorded);
                    }
                }
            }
        }
        ranges_recorded
    }

    /// The kept list and compare ranges for `key`, verified
    /// as the ladder verifies them minus its scene shortcut:
    /// bindings exact, dependencies present, each decode
    /// still holding the buffer the list holds. A paletted
    /// dependency names both its ranges, indices and colour
    /// table, as its stamp proof does.
    fn compare_shape(
        &self,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
    ) -> Option<(
        Arc<[crate::capture::BoundTexture]>,
        Arc<[u8]>,
        Vec<CompareRange>,
        Vec<(u32, [u32; 4])>,
    )> {
        let entry = self.snapshot_sets.get(&key)?;
        if entry.tag != tag
            || entry.bindings.len() != bindings.len()
            || !entry
                .bindings
                .iter()
                .zip(bindings)
                .all(|(&(u, a, w), b)| u == b.unit && a == b.addr && w == b.words)
        {
            report_set_key_collision();
            return None;
        }
        let deps = entry.deps.as_ref()?;
        let mut ranges = Vec::with_capacity(deps.len());
        let mut dep_keys = Vec::with_capacity(deps.len());
        for (index, dep) in deps.iter().enumerate() {
            let decoded = self.decoded.get(&dep.key)?;
            if decoded.snap != Some(dep.snap)
                || !matches!(&decoded.res, Ok(t) if Arc::ptr_eq(&t.pixels, &dep.pixels))
            {
                return None;
            }
            dep_keys.push(dep.key);
            match (&dep.palette, &decoded.palette) {
                (None, None) => ranges.push(self.compare_range(
                    dep.snap,
                    &dep.pixels,
                    dep.stamp,
                    index,
                    false,
                )?),
                (Some(p), Some(d))
                    if p.snap == d.snap
                        && Arc::ptr_eq(&p.indices, &d.indices)
                        && Arc::ptr_eq(&p.palette, &d.palette) =>
                {
                    ranges.push(self.compare_range(dep.snap, &p.indices, dep.stamp, index, false)?);
                    ranges.push(self.compare_range(p.snap, &p.palette, p.stamp, index, true)?);
                }
                _ => return None,
            }
        }
        Some((entry.list.clone(), entry.drop_codes.clone(), ranges, dep_keys))
    }

    /// One range of a compare plan. A resident snapshot
    /// holding a different buffer declines, as the stamp
    /// proof declines it; an evicted one does not, because
    /// the held buffer is compared against live bytes either
    /// way. The recorded stamp is the dependency's translated
    /// to the current generation, or - where that does not
    /// translate - the snapshot map's own for a resident
    /// buffer it certifies.
    fn compare_range(
        &self,
        snap: (u32, usize),
        held: &Arc<[u8]>,
        stamp: Option<(u8, u64)>,
        dep: usize,
        palette: bool,
    ) -> Option<CompareRange> {
        if held.len() != snap.1 {
            return None;
        }
        let resident = match self.entries.get(&snap) {
            Some(entry) if Arc::ptr_eq(entry, held) => true,
            Some(_) => return None,
            None => false,
        };
        let recorded = stamp
            .and_then(|stamp| self.translate_stamp(stamp))
            .or_else(|| resident.then(|| self.stamps.get(&snap).copied()).flatten());
        // The insert's streaming terms, read here so the
        // prover hashes only what the build would: a
        // streaming range mints without hashing, and
        // hashing its carried copy would be pure prover
        // waste every scene it changes.
        let streak = if resident && snap.1 >= IDENTITY_STREAM_MIN_BYTES {
            self.identity_miss_streak
                .get(&snap)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        let streaming = resident
            && snap.1 >= IDENTITY_STREAM_MIN_BYTES
            && (IDENTITY_STREAM_MISSES..IDENTITY_STREAM_REPROBE).contains(&streak);
        let carry_hash = resident && !streaming;
        let carry_held_hash = carry_hash
            && self
                .pixel_ids
                .get(&snap)
                .is_some_and(|identity| identity.id != 0 && identity.hash.is_none());
        Some(CompareRange {
            addr: snap.0,
            held: held.clone(),
            recorded,
            dep,
            palette,
            resident: false,
            record_range: false,
            advance_dep: false,
            advance_decoded: false,
            carry_hash,
            carry_held_hash,
        })
    }

    /// Whether the decode behind `dep` carries the dep's
    /// exact proof inputs - snapshot, stamp, held buffer
    /// and palette - so a dirty decline on the dep is a
    /// dirty decline on the decode, scan for scan.
    fn decoded_inputs_match(&self, dep: &SetDep) -> bool {
        let Some(e) = self.decoded.get(&dep.key) else {
            return false;
        };
        e.snap == Some(dep.snap)
            && e.stamp == dep.stamp
            && matches!(&e.res, Ok(t) if Arc::ptr_eq(&t.pixels, &dep.pixels))
            && match (&dep.palette, &e.palette) {
                (None, None) => true,
                (Some(p), Some(d)) => {
                    p.snap == d.snap
                        && p.stamp == d.stamp
                        && Arc::ptr_eq(&p.indices, &d.indices)
                        && Arc::ptr_eq(&p.palette, &d.palette)
                }
                _ => false,
            }
    }

    /// Just the PIXELS of a memoised decode, proven current for this scene.
    ///
    /// The set re-proof compares pixel buffers by pointer and wants nothing else, so it does
    /// not need [`Self::decoded_validated`]'s full [`crate::capture::BoundTexture`] clone -
    /// which copies a dozen fields and a second `Arc` per dependency, ~1,150 times a frame.
    pub(super) fn decoded_pixels_are(
        &mut self,
        ctx: &GuestCtx,
        key: (u32, [u32; 4]),
        held: &Arc<[u8]>,
        fallen_dirty: bool,
    ) -> bool {
        // THE ANSWER IS A POINTER COMPARE, SO THE BUFFER IS NEVER CLONED OUT.
        //
        // The only caller is the set re-proof, which took the `Arc` out, compared it by
        // pointer and dropped it again - a refcount pair, both of them ATOMIC on this target,
        // once per dependency of every set re-proven in a scene (MEASURED on a baseball
        // title's gameplay: ~1,260 a frame, and `set_validated` is 2.4% of the busy worker).
        // Nothing ever wanted the bytes.
        if let Some(e) = self.decoded.get(&key)
            && e.valid_scene == self.scene_seq
            && !self.parallel_resumes_live
        {
            return matches!(e.res.as_ref(), Ok(t) if Arc::ptr_eq(&t.pixels, held));
        }
        matches!(
            self.decoded_validated_fallen(ctx, key, fallen_dirty),
            Some(Ok(t)) if Arc::ptr_eq(&t.pixels, held)
        )
    }

    /// The PREVIOUS draw's finished fragment list, if this draw's sampler block is byte
    /// identical to the one it was decoded from and the two draws are in the same scene and
    /// bound the same fragment program. See [`Self::last_set`] for why that is exact.
    pub(super) fn set_from_previous_draw(
        &self,
        span: &[u8],
        fheader: u32,
    ) -> Option<Arc<[crate::capture::BoundTexture]>> {
        let last = self.last_set.as_ref()?;
        if last.fheader != fheader || &*last.span != span {
            return None;
        }
        // THE ENTRY IS RE-PROBED, AND THAT IS WHAT MAKES THIS SAFE TO ADD.
        //
        // The list is only believed while the set cache still holds it, still under the same
        // key, still proven for THIS scene, and still the same buffer. Every invalidation
        // this cache has - a new scene, a freed range, a re-initialised texture format, a
        // budget clear, the `VITARS_TEX_MEMO_PER_SCENE` arm - drops or ages that entry, so
        // each of them refuses this shortcut too, with nothing to remember to do here. A memo
        // that carried its own scene number instead would have to be cleared at seven separate
        // sites and silently serve a stale list the first time a new one was added.
        let entry = self.snapshot_sets.get(&last.key)?;
        (!self.parallel_resumes_live
            && entry.valid_scene == self.scene_seq
            && Arc::ptr_eq(&entry.list, &last.list))
        .then(|| last.list.clone())
    }

    /// Remember this draw's finished fragment list against the sampler bytes it came from.
    pub(super) fn remember_last_set(
        &mut self,
        span: &[u8],
        fheader: u32,
        key: u64,
        list: Arc<[crate::capture::BoundTexture]>,
    ) {
        match &mut self.last_set {
            // Reuse the box rather than allocate one per draw: the span is a fixed size, so
            // this is a copy into memory that is already the right shape.
            Some(last) if last.span.len() == span.len() => {
                last.span.copy_from_slice(span);
                last.fheader = fheader;
                last.key = key;
                last.list = list;
            }
            slot => {
                *slot = Some(LastSet {
                    span: span.to_vec().into_boxed_slice(),
                    fheader,
                    key,
                    list,
                })
            }
        }
    }

    /// The PREVIOUS draw's finished VERTEX-stage list, if nothing has rebound a vertex
    /// sampler since and the set-cache entry it came from is still current for this scene.
    pub(super) fn vertex_set_from_previous_draw(
        &self,
        generation: u64,
    ) -> Option<Arc<[crate::capture::BoundTexture]>> {
        let last = self.last_vertex_set.as_ref()?;
        if last.generation != generation {
            return None;
        }
        let entry = self.snapshot_sets.get(&last.key)?;
        (!self.parallel_resumes_live
            && entry.valid_scene == self.scene_seq
            && Arc::ptr_eq(&entry.list, &last.list))
        .then(|| last.list.clone())
    }

    /// Remember this draw's finished VERTEX-stage list against the generation it came from.
    pub(super) fn remember_last_vertex_set(
        &mut self,
        generation: u64,
        key: u64,
        list: Arc<[crate::capture::BoundTexture]>,
    ) {
        self.last_vertex_set = Some(LastVertexSet {
            generation,
            key,
            list,
        });
    }

    /// Remember a finished list under its fold, with the exact key material and the
    /// per-binding facts a later scene's re-proof will check. See [`SetEntry`].
    pub(super) fn set_insert(
        &mut self,
        key: u64,
        tag: u64,
        bindings: &[TextureBinding],
        list: Arc<[crate::capture::BoundTexture]>,
    ) {
        let mut drop_codes: Vec<u8> = Vec::new();
        let mut deps = Some(Vec::with_capacity(bindings.len()));
        for b in bindings {
            // Mirrors `decode_texture`'s early arms exactly. `addr == 0` returns `None`
            // there - the unit is silently absent from the list, noting nothing - so it
            // contributes no dep and no re-issued note here. A null HANDLE (readable
            // address, all-zero control words) binds the constant zero texel and notes
            // drop 0 once per set build; constants need no re-proof, only the re-note.
            if b.addr == 0 {
                continue;
            }
            if b.is_null() {
                drop_codes.push(0);
                continue;
            }
            let dep_key = (b.addr, b.words);
            // The buffer recorded here is the one `list` holds for this unit: the list's
            // items are clones of the entry being probed, taken within this same host call,
            // so nothing can have rebuilt it in between. A dropped unit records only its
            // drop code, for the re-note: the verdict is a function of the binding and
            // the recorded format, and a format change clears every set, so it cannot
            // move under a kept set (see [`SetEntry::deps`]). Only a unit whose decode
            // entry is already gone - evicted between its decode and this insert, so
            // nothing recorded what it answered - makes the whole set per-scene.
            match self.decoded.get(&dep_key) {
                Some(e) => match (&e.res, e.snap) {
                    (Ok(t), Some(snap)) => {
                        if let Some(d) = deps.as_mut() {
                            d.push(SetDep {
                                key: dep_key,
                                pixels: t.pixels.clone(),
                                snap,
                                stamp: e.stamp,
                                used_frame: e.used_frame,
                                palette: e.palette.clone(),
                            });
                        }
                    }
                    (Err(code), _) => drop_codes.push(*code),
                    _ => deps = None,
                },
                None => deps = None,
            }
        }
        // A bound on distinct sets held across a long run, in the spirit of
        // [`TEXTURE_TEMPLATE_CAP`]. Shedding costs re-derivation and never correctness - the
        // entries re-prove themselves from live guest state - so it sheds the ones proven
        // LONGEST AGO, which each entry already records, rather than all of them.
        if self.snapshot_sets.len() >= SET_CAP {
            let frame = self.frame_seq;
            for k in count_victims(&self.snapshot_sets, SET_CAP - SET_CAP / 4, frame, |e| {
                e.proven_frame
            }) {
                self.snapshot_sets.remove(&k);
                snapcounts::SET_EVICTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.snapshot_sets.insert(
            key,
            SetEntry {
                list,
                tag,
                bindings: bindings.iter().map(|b| (b.unit, b.addr, b.words)).collect(),
                deps,
                drop_codes: drop_codes.into(),
                valid_scene: self.scene_seq,
                proven_frame: self.frame_seq,
            },
        );
        // A GAUGE, not a tally: published here because this is the only place the map grows.
        // See `snapcounts::SET_LIVE`.
        snapcounts::SET_LIVE.store(
            self.snapshot_sets.len() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// The mean colour of `t`'s pixels, computed once per distinct byte buffer.
    /// `None` for a texture whose format cannot be sampled, exactly as
    /// [`crate::software_rasterizer::texture_mean_rgb`] reports it.
    pub(super) fn mean_rgb(&mut self, t: &crate::capture::BoundTexture) -> Option<[f32; 3]> {
        let key = Arc::as_ptr(&t.pixels) as *const u8 as usize;
        if let Some((m, _)) = self.means.get(&key) {
            return Some(*m);
        }
        let m = crate::software_rasterizer::texture_mean_rgb(t)?;
        // Bounded by the snapshot cache it shadows: a buffer that is dropped there
        // would keep its entry alive here, so drop entries whose buffer this cache is
        // now the only owner of.
        self.means.retain(|_, (_, buf)| Arc::strong_count(buf) > 1);
        self.means.insert(key, (m, t.pixels.clone()));
        Some(m)
    }

    /// Drop every snapshot overlapping `[addr, addr+len)`, for memory the guest has
    /// released. Not needed for correctness (the comparison covers content changes),
    /// but a snapshot of freed memory is dead weight the cache should not hold.
    pub(super) fn invalidate_range(&mut self, addr: u32, len: usize) {
        // The per-scene lists hold `Arc`s to snapshots this is about to drop. Keeping them would
        // hand a later draw of the same scene a texture whose memory the guest has released,
        // which is the one thing this function exists to stop.
        self.snapshot_sets.clear();
        self.decoded.clear();
        // The content index is keyed by BYTES, not by address, so nothing in it can be located
        // by the range being freed - and a buffer it still holds would keep handing its
        // identity to a later allocation that happens to contain the same geometry. Dropped
        // whole: it is a pure accelerator, so losing it costs a re-read and never an answer.
        self.vertex_by_content.clear();
        self.vertex_content_bytes = 0;
        // The gather memo is keyed on guest spans and a freed range may be reallocated under a
        // memoised span with new bytes the dirty map has not seen; dropped whole, like the
        // content index, for the same reason: it is a pure accelerator.
        self.gather_memo.clear();
        self.gather_memo_bytes = 0;
        // The instanced expansion memo is keyed on guest spans too, and is dropped here for
        // exactly the same reason - see `instanced_memo`.
        self.instanced_memo.clear();
        self.instanced_memo_bytes = 0;
        self.window_entries.clear();
        self.window_bytes = 0;
        let end = addr as u64 + len as u64;
        let mut freed = 0usize;
        self.entries.retain(|&(a, l), bytes| {
            let overlaps = (a as u64) < end && (addr as u64) < (a as u64 + l as u64);
            if overlaps {
                freed += bytes.len();
            }
            !overlaps
        });
        // Keep the cadence bookkeeping in step with the entries it describes. A stale key
        // here is harmless (the `entries` lookup misses first and the texture is re-read),
        // but leaving it means the sets grow with every address the run ever touched.
        let overlapping =
            |&(a, l): &(u32, usize)| (a as u64) < end && (addr as u64) < (a as u64 + l as u64);
        self.mutable.retain(|k| !overlapping(k));
        self.checked_this_scene.retain(|k| !overlapping(k));
        self.checked_this_frame.retain(|k| !overlapping(k));
        self.bytes -= freed;

        // The same for VERTEX snapshots. Correctness does not rest on this either - freed memory
        // that comes back as a new mesh is WRITTEN by the guest, which stamps its pages, so the
        // dirty map reports it changed - but a vertex snapshot has no byte comparison behind it,
        // only the stamps, so leaving a freed range cached is a claim resting on one mechanism
        // where the texture path has two. Dropping it costs a re-read and removes the question.
        let mut vfreed = 0usize;
        self.vertex_entries.retain(|k, bytes| {
            if overlapping(k) {
                vfreed += bytes.len();
                return false;
            }
            true
        });
        self.vertex_stamps.retain(|k, _| !overlapping(k));
        self.vertex_bytes -= vfreed;
    }
}

#[cfg(test)]
mod covered_window_tests {
    use super::uncovered;

    /// The gaps a cover leaves are exactly the window's other bytes - before, between and after
    /// its ranges - and a cover past the window's end is clipped to it.
    #[test]
    fn uncovered_is_the_complement_of_the_cover() {
        let gaps = |len, cover: &[(u32, u32)]| uncovered(len, cover).collect::<Vec<_>>();
        assert_eq!(gaps(100, &[]), vec![(0, 100)]);
        assert_eq!(gaps(100, &[(0, 100)]), vec![]);
        assert_eq!(
            gaps(100, &[(8, 16), (40, 48)]), vec![(0, 8), (16, 40), (48, 100)]
        );
        assert_eq!(gaps(100, &[(0, 60), (60, 200)]), vec![]);
        assert_eq!(gaps(100, &[(20, 200)]), vec![(0, 20)]);
    }
}

#[cfg(test)]
mod identity_history_tests {
    use super::*;

    fn bytes(byte: u8) -> Arc<[u8]> {
        Arc::from(vec![byte; 4096].into_boxed_slice())
    }

    #[test]
    fn last_frames_working_set_survives_budget_eviction() {
        // Deferred texture proving stamps recency at the
        // flip, in scene order: a texture a later scene of
        // this frame binds still reads as used LAST frame
        // while earlier scenes' inserts enforce the budget.
        // Evicting it there forces the same flip to re-read,
        // re-hash and re-decode it. Last frame's set is
        // therefore protected; one more idle frame sheds it.
        let mut cache = TextureSnapshots::new();
        cache.insert(0x8100_0000, 4096, bytes(1));
        // A set memo proven in an earlier scene: the proof a
        // later scene of this frame re-validates from.
        cache.snapshot_sets.insert(
            7,
            SetEntry {
                list: Arc::from(&[][..]),
                tag: 0,
                bindings: Vec::new(),
                deps: None,
                drop_codes: Arc::from(&[][..]),
                valid_scene: 0,
                proven_frame: 0,
            },
        );
        cache.begin_scene();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        assert!(
            cache.entries.contains_key(&(0x8100_0000, 4096)),
            "used last frame: this frame's working set, not a victim"
        );
        assert!(
            cache.snapshot_sets.contains_key(&7),
            "no victims: the memo sweep must not destroy later scenes' proofs"
        );
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        assert!(cache.entries.is_empty(), "idle two frames: shed");
        assert!(!cache.snapshot_sets.contains_key(&7));
    }

    #[test]
    fn a_stamp_proven_set_survives_the_memo_sweep() {
        // A set the stamp prover keeps hitting never moves
        // `valid_scene`, so a sweep ordered by scene deleted it
        // once a frame and the next proof declined no-entry.
        // Proven last frame, it is this frame's working set.
        let mut cache = TextureSnapshots::new();
        cache.insert(0x8100_0000, 4096, bytes(1));
        cache.begin_scene();
        cache.begin_frame();
        cache.begin_frame();
        let set = |proven_frame| SetEntry {
            list: Arc::from(&[][..]),
            tag: 0,
            bindings: Vec::new(),
            deps: Some(Vec::new()),
            drop_codes: Arc::from(&[][..]),
            valid_scene: 0,
            proven_frame,
        };
        cache.snapshot_sets.insert(7, set(cache.frame_seq));
        cache.snapshot_sets.insert(8, set(0));
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        assert!(
            cache.snapshot_sets.contains_key(&7),
            "proven last frame: kept for this frame's proofs"
        );
        assert!(
            !cache.snapshot_sets.contains_key(&8),
            "proven long ago: swept"
        );
    }

    #[test]
    fn returning_contents_reclaim_their_identity() {
        // A range whose contents cycle A -> B -> A (a streaming
        // pool, or an evicted snapshot re-read unchanged) must
        // hand back A's identity, or every downstream cache
        // keyed on it treats the same texels as a new texture
        // and re-decodes and re-uploads them every cycle.
        let mut cache = TextureSnapshots::new();
        cache.insert(0x8100_0000, 4096, bytes(1));
        let first = cache.pixels_id(0x8100_0000, 4096);
        assert_ne!(first, 0);
        cache.insert(0x8100_0000, 4096, bytes(2));
        let second = cache.pixels_id(0x8100_0000, 4096);
        assert_ne!(second, first, "changed contents keep a new identity");
        cache.insert(0x8100_0000, 4096, bytes(1));
        assert_eq!(
            cache.pixels_id(0x8100_0000, 4096),
            first,
            "returning contents reclaim their identity"
        );
        cache.insert(0x8100_0000, 4096, bytes(2));
        assert_eq!(cache.pixels_id(0x8100_0000, 4096), second);
        // The same bytes at another range are another texture:
        // identity is per guest range, never content alone.
        cache.insert(0x8200_0000, 4096, bytes(1));
        assert_ne!(cache.pixels_id(0x8200_0000, 4096), first);
    }

    #[test]
    fn an_evicted_snapshot_re_read_unchanged_reclaims_its_identity() {
        // The cyclic working set past the snapshot budget:
        // entries evict, the next frame re-reads the same
        // guest bytes, and the identity must come back with
        // them or the GPU cache re-uploads the set whole.
        let mut cache = TextureSnapshots::new();
        let mut ids = Vec::new();
        for at in 0..4u32 {
            cache.insert(0x8100_0000 + at * 0x10000, 4096, bytes(at as u8 + 1));
            ids.push(cache.pixels_id(0x8100_0000 + at * 0x10000, 4096));
        }
        cache.begin_frame();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        assert!(cache.entries.is_empty(), "the set evicted whole");
        for (at, id) in ids.iter().enumerate() {
            cache.insert(
                0x8100_0000 + at as u32 * 0x10000,
                4096,
                bytes(at as u8 + 1),
            );
            assert_eq!(cache.pixels_id(0x8100_0000 + at as u32 * 0x10000, 4096), *id);
        }
        // Changed contents after eviction mint fresh.
        cache.begin_frame();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        cache.insert(0x8100_0000, 4096, bytes(99));
        assert_ne!(cache.pixels_id(0x8100_0000, 4096), ids[0]);
    }

    #[test]
    fn identity_counts_classify_every_settlement_exactly() {
        use vitars_platform::gpu::TextureIdentityCounts;
        let mut cache = TextureSnapshots::new();
        let at = 0x8100_0000;
        // First read: no history to reclaim from, no hash.
        cache.insert(at, 4096, bytes(1));
        // Resident and unchanged: the identity simply
        // stands, neither restored nor minted.
        cache.insert(at, 4096, bytes(1));
        // Resident contents replaced by never-held ones:
        // the departing buffer was never hashed, so it and
        // the arriving buffer both hash here.
        cache.insert(at, 4096, bytes(2));
        // The first contents return over the resident
        // entry and reclaim by hash; the departing
        // buffer's hash is the stored one, so only the
        // arrival hashes.
        cache.insert(at, 4096, bytes(1));
        // Evicted whole, then re-read unchanged: restored
        // again, the eviction recording the stored hash
        // without hashing and the arrival proving itself.
        cache.begin_frame();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        cache.insert(at, 4096, bytes(1));
        // Evicted again and returning with contents the
        // remembered range never held: a history miss.
        cache.begin_frame();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        cache.insert(at, 4096, bytes(3));
        assert_eq!(
            cache.identity_counts,
            TextureIdentityCounts {
                snapshot_restored: 2,
                palette_restored: 0,
                minted_no_history: 1,
                minted_history_miss: 1,
                minted_replaced: 1,
                palette_minted: 0,
                // Five 4 KiB hashes: departing + arriving
                // on the first replacement, then one arrival
                // hash each for the return and the two
                // post-eviction arrivals. Departures and
                // evictions of a resident whose hash is
                // stored add nothing.
                hashed_bytes: 5 * 4096,
            }
        );
    }

    #[test]
    fn a_resident_identity_hash_is_paid_once_not_per_departure() {
        // A -> B -> C -> D at one range: A arrives unhashed,
        // so B's arrival pays for A departing and B arriving.
        // From there each resident buffer's hash is already
        // known when it departs, so C and D each pay only
        // their own arrival: four lengths hashed in total,
        // not the six that re-hashing every departing buffer
        // costs. Evicting a resident whose hash is known
        // adds nothing, and contents returning afterwards
        // still reclaim their exact identities.
        let mut cache = TextureSnapshots::new();
        let at = 0x8100_0000;
        cache.insert(at, 4096, bytes(1));
        let id_a = cache.pixels_id(at, 4096);
        assert_eq!(cache.identity_counts.hashed_bytes, 0);
        cache.insert(at, 4096, bytes(2));
        let id_b = cache.pixels_id(at, 4096);
        assert_ne!(id_b, id_a);
        assert_eq!(cache.identity_counts.hashed_bytes, 2 * 4096);
        cache.insert(at, 4096, bytes(3));
        assert_eq!(cache.identity_counts.hashed_bytes, 3 * 4096);
        cache.insert(at, 4096, bytes(4));
        let id_d = cache.pixels_id(at, 4096);
        assert_eq!(cache.identity_counts.hashed_bytes, 4 * 4096);
        // D departs by eviction, not replacement: its known
        // hash is recorded as-is, so nothing is hashed.
        cache.begin_frame();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        assert!(cache.entries.is_empty(), "the entry evicted whole");
        assert_eq!(cache.identity_counts.hashed_bytes, 4 * 4096);
        // D returns and reclaims its exact identity, paying
        // only its own arrival hash to prove the return.
        cache.insert(at, 4096, bytes(4));
        assert_eq!(cache.pixels_id(at, 4096), id_d);
        assert_eq!(cache.identity_counts.hashed_bytes, 5 * 4096);
        // B returns over the resident D the same way.
        cache.insert(at, 4096, bytes(2));
        assert_eq!(cache.pixels_id(at, 4096), id_b);
        assert_eq!(cache.identity_counts.hashed_bytes, 6 * 4096);
    }

    #[test]
    fn content_hash_distinguishes_every_lane_tail_and_length() {
        let base: Vec<u8> = (0..512u32).map(|i| (i * 37 + 11) as u8).collect();
        let want = snapshot_content_hash(&base);
        for lane in 0..8 {
            let mut changed = base.clone();
            changed[lane * 8] ^= 1;
            assert_ne!(snapshot_content_hash(&changed), want, "lane {lane}");
            let mut moved = base.clone();
            moved.swap(lane * 8, lane * 8 + 64);
            assert_ne!(snapshot_content_hash(&moved), want, "moved lane {lane}");
        }
        let mut tail = base.clone();
        tail.push(7);
        assert_ne!(snapshot_content_hash(&tail), want, "tail byte");
        assert_ne!(snapshot_content_hash(&base[..511]), want, "length");
        assert_eq!(snapshot_content_hash(&base), want, "deterministic");
    }

    #[test]
    fn a_large_streaming_range_stops_hashing_for_identity() {
        // History keeps only a range's last few contents, so a
        // large buffer replaced by never-held contents again
        // and again cannot reclaim: hashing every arrival at
        // the flip is pure tax. After eight such misses the
        // range mints without hashing until eviction, where
        // the departing contents are recorded once and an
        // unchanged return still reclaims.
        let mut cache = TextureSnapshots::new();
        let at = 0x8100_0000;
        let len = 256 * 1024;
        let large = |byte: u8| Arc::from(vec![byte; len].into_boxed_slice());
        cache.insert(at, len, large(1));
        for byte in 2..=9u8 {
            cache.insert(at, len, large(byte));
        }
        assert_eq!(cache.identity_counts.hashed_bytes, 9 * len as u64);
        cache.insert(at, len, large(10));
        let id_10 = cache.pixels_id(at, len);
        cache.insert(at, len, large(11));
        let id_11 = cache.pixels_id(at, len);
        assert_ne!(id_11, id_10);
        assert_eq!(
            cache.identity_counts.hashed_bytes,
            9 * len as u64,
            "streaming arrivals mint without hashing"
        );
        cache.insert(at, len, large(11));
        assert_eq!(cache.pixels_id(at, len), id_11);
        cache.begin_frame();
        cache.begin_frame();
        cache.evict_textures_to_budget(200 << 20);
        assert!(cache.entries.is_empty());
        cache.insert(at, len, large(11));
        assert_eq!(cache.pixels_id(at, len), id_11);
        assert_eq!(cache.identity_counts.hashed_bytes, 11 * len as u64);
    }

    #[test]
    fn palette_identity_counts_stay_separate_from_snapshots() {
        use vitars_platform::gpu::TextureIdentityCounts;
        let mut cache = TextureSnapshots::new();
        let first = cache.palette_identity(0x8100_0000, 4096, 11, 22);
        // The exact inputs return: palette-restored, and
        // no snapshot counter moves for it.
        assert_eq!(cache.palette_identity(0x8100_0000, 4096, 11, 22), first);
        // A different palette over the same indices is a
        // different expansion and mints, as does the same
        // palette over different indices.
        assert_ne!(cache.palette_identity(0x8100_0000, 4096, 11, 33), first);
        assert_ne!(cache.palette_identity(0x8100_0000, 4096, 44, 22), first);
        assert_eq!(
            cache.identity_counts,
            TextureIdentityCounts {
                snapshot_restored: 0,
                palette_restored: 1,
                minted_no_history: 0,
                minted_history_miss: 0,
                minted_replaced: 0,
                palette_minted: 3,
                hashed_bytes: 0,
            }
        );
    }
}
