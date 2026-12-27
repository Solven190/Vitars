//! The surface cache's retained store: colour and
//! depth surfaces kept across scenes, keyed by the
//! guest address range identity each kind spells.
//! Seventh file of the renderer restructure
//! (`docs/vulkan-restructure.md`, gate 3); the old
//! renderer calls everything here, so a retained
//! surface's cap, age, record order and overlap
//! retirement are exactly what they were before the
//! move, spelled once for both kinds instead of
//! twice.
//!
//! One store serves both kinds because their
//! bookkeeping was already one spelling: a byte cap
//! past which the store clears wholesale at record
//! time, never under a live chain; an age horizon
//! past which an untouched surface drops; a record
//! sequence, so an overlay or a commit replays
//! surfaces in the order the guest drew them; and
//! overlap retirement, so a surface a later write
//! overwrote never answers a load or a sample
//! again. What differs stays with the kind that
//! owns it: the colour key is the stored extent,
//! sample grid included for a raw multisample
//! surface, and overlapping colour identities stay
//! for the overlay a descriptor may still name;
//! the depth key carries its format and sample
//! count, a depth store retires what it overlaps,
//! and the FORCE_LOAD and FORCE_STORE intent that
//! names its surfaces is judged where it always
//! was. The casted views a sampled surface binds
//! through, the framebuffer cache and the
//! materialisation escape hatch likewise stay in
//! the old tree with the types they name, until
//! the slices that own those types.

use std::hash::Hash;
use std::ops::{Deref, DerefMut};

use vitars_platform::fasthash::FxHashMap;

/// Retained surface cap, colour and depth alike: a
/// display-sized surface is a few MiB at either
/// kind's estimate, so this holds display buffers,
/// accumulation atlases and a deferred frame's
/// depth hand-offs without letting a title that
/// renders into ever-new addresses grow the store
/// without bound.
pub(crate) const SURFACE_CAP: usize = 64 << 20;

/// Frames an untouched retained surface survives,
/// so an address recycled long after its last draw
/// does not resurrect.
pub(crate) const SURFACE_TTL_FRAMES: u64 = 1800;

/// One guest byte range a surface occupies: its
/// address and its extent in bytes, priced by the
/// kind that owns the surface. Address zero names
/// no surface and overlaps nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuestRange {
    pub(crate) addr: u32,
    pub(crate) bytes: u64,
}

impl GuestRange {
    pub(crate) fn new(addr: u32, bytes: u64) -> Self {
        Self { addr, bytes }
    }

    /// Whether two guest ranges share a byte. The
    /// ends saturate: guest dimensions are not yet
    /// extent-checked where a range is priced, and
    /// an extent past the address space overlaps
    /// everything above its start rather than
    /// wrapping under it.
    pub(crate) fn overlaps(self, other: GuestRange) -> bool {
        if self.addr == 0 || other.addr == 0 {
            return false;
        }
        let (a, b) = (self.addr as u64, other.addr as u64);
        a < b.saturating_add(other.bytes) && b < a.saturating_add(self.bytes)
    }
}

/// Whether two guest ranges overlap, spelled as
/// the pair of address and extent every caller
/// already holds.
pub(crate) fn ranges_overlap(a_addr: u32, a_bytes: u64, b_addr: u32, b_bytes: u64) -> bool {
    GuestRange::new(a_addr, a_bytes).overlaps(GuestRange::new(b_addr, b_bytes))
}

/// One retained surface and the bookkeeping the
/// store keeps for it: the surface itself, its
/// tight bytes for the cap accounting, the frame
/// it was last touched, and its record sequence.
/// The entry dereferences to the surface, so a
/// reader names the surface's own fields where it
/// always did and the bookkeeping beside them.
pub(crate) struct SurfaceEntry<V> {
    pub(crate) value: V,
    pub(crate) bytes: usize,
    pub(crate) touched: u64,
    pub(crate) seq: u64,
}

impl<V> Deref for SurfaceEntry<V> {
    type Target = V;

    fn deref(&self) -> &V {
        &self.value
    }
}

impl<V> DerefMut for SurfaceEntry<V> {
    fn deref_mut(&mut self) -> &mut V {
        &mut self.value
    }
}

/// Retained surfaces of one kind, keyed by that
/// kind's guest identity: the entries, their total
/// bytes against the cap, the frame the age
/// horizon counts from, and the record sequence.
/// Every removal hands the surface to the caller's
/// callback: at submission the callback is the
/// graveyard, which destroys or recycles it only
/// once the chain has drained, and at commit or
/// invalidation, where nothing submitted can still
/// name it, the callback recycles it by shape at
/// once. The scan ledger counts the colour store's
/// whole-store walks for the timing line; the
/// depth stores leave it at zero. The map hashes
/// with the fast hasher both stores already used:
/// guest addresses are not an adversary, and a
/// retained lookup sits on the frame's path.
pub(crate) struct SurfaceStore<K, V> {
    pub(crate) entries: FxHashMap<K, SurfaceEntry<V>>,
    pub(crate) bytes: usize,
    pub(crate) frame: u64,
    pub(crate) scans: u64,
    cap: usize,
    next_seq: u64,
}

impl<K: Copy + Eq + Hash, V> SurfaceStore<K, V> {
    /// An empty store bounded by `cap` bytes.
    pub(crate) fn with_cap(cap: usize) -> Self {
        Self {
            entries: FxHashMap::default(),
            bytes: 0,
            frame: 0,
            scans: 0,
            cap,
            next_seq: 0,
        }
    }

    /// A new frame chain: age the store and drop
    /// surfaces nothing has touched past the
    /// reclaim horizon.
    pub(crate) fn age_frame(&mut self, destroy: &mut dyn FnMut(V)) {
        self.frame += 1;
        let frame = self.frame;
        self.remove_where(
            |_, entry| frame - entry.touched > SURFACE_TTL_FRAMES,
            destroy,
        );
    }

    /// Mark a surface used this frame, so a
    /// hand-off a title makes every frame never
    /// ages out under it.
    pub(crate) fn touch_entry(&mut self, key: &K) {
        if let Some(entry) = self.entries.get_mut(key) {
            entry.touched = self.frame;
        }
    }

    /// Remove one surface whole, for an in-place
    /// load whose pass stores it back under the
    /// same key at finish.
    pub(crate) fn take_entry(&mut self, key: &K) -> Option<SurfaceEntry<V>> {
        let entry = self.entries.remove(key)?;
        self.bytes -= entry.bytes;
        Some(entry)
    }

    /// Stage a surface inside a chain: replace the
    /// same surface, but enforce no cap - a later
    /// pass in the chain may still load what was
    /// staged, and the cap is a commit-time bound.
    /// Overlap retirement is the caller's, judged
    /// by its kind before the stage lands.
    pub(crate) fn insert_uncapped(
        &mut self,
        key: K,
        value: V,
        bytes: usize,
        destroy: &mut dyn FnMut(V),
    ) {
        if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes;
            destroy(old.value);
        }
        self.insert(key, value, bytes);
    }

    /// Record a surface at commit: as
    /// `insert_uncapped`, plus the cap. A surface
    /// larger than the whole cap is not kept, and
    /// the surface it replaced does not stand
    /// behind it; past the cap the store clears
    /// wholesale rather than evicting under a live
    /// chain. An overlapping surface under another
    /// identity is the caller's judgement, made
    /// before the record: colour keeps it for the
    /// overlay, depth retires it.
    pub(crate) fn insert_capped(
        &mut self,
        key: K,
        value: V,
        bytes: usize,
        destroy: &mut dyn FnMut(V),
    ) {
        if bytes > self.cap {
            if let Some(old) = self.entries.remove(&key) {
                self.bytes -= old.bytes;
                destroy(old.value);
            }
            destroy(value);
            return;
        }
        let replaced = self.entries.get(&key).map_or(0, |entry| entry.bytes);
        if self.bytes - replaced + bytes > self.cap {
            self.discard_all(destroy);
        } else if let Some(old) = self.entries.remove(&key) {
            self.bytes -= old.bytes;
            destroy(old.value);
        }
        self.insert(key, value, bytes);
    }

    fn insert(&mut self, key: K, value: V, bytes: usize) {
        self.bytes += bytes;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.entries.insert(
            key,
            SurfaceEntry {
                value,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Drop every surface the judgement names: a
    /// refused frame's surfaces another writer
    /// drew, or the surfaces a new store's guest
    /// range overwrites.
    pub(crate) fn remove_where(
        &mut self,
        mut judged: impl FnMut(&K, &SurfaceEntry<V>) -> bool,
        destroy: &mut dyn FnMut(V),
    ) {
        let dropped: Vec<K> = self
            .entries
            .iter()
            .filter(|(key, entry)| judged(key, entry))
            .map(|(key, _)| *key)
            .collect();
        for key in dropped {
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes -= entry.bytes;
                destroy(entry.value);
            }
        }
    }

    /// The latest surface the judgement names, in
    /// record order: whether a first pass into a
    /// surface loads its own image rather than a
    /// reformatted neighbour's is this answer.
    pub(crate) fn latest_key(
        &self,
        mut judged: impl FnMut(&K, &SurfaceEntry<V>) -> bool,
    ) -> Option<K> {
        self.entries
            .iter()
            .filter(|(key, entry)| judged(key, entry))
            .max_by_key(|(_, entry)| entry.seq)
            .map(|(key, _)| *key)
    }

    /// Every surface the judgement names, in record
    /// order: the overlay a sample reads, as live
    /// passes overlay within a frame.
    pub(crate) fn keys_in_order(
        &self,
        mut judged: impl FnMut(&K, &SurfaceEntry<V>) -> bool,
    ) -> Vec<K> {
        let mut keys: Vec<K> = self
            .entries
            .iter()
            .filter(|(key, entry)| judged(key, entry))
            .map(|(key, _)| *key)
            .collect();
        keys.sort_by_key(|key| self.entries[key].seq);
        keys
    }

    /// Empty the store, destroying every surface:
    /// a discarded pending store, the wholesale
    /// clear past the cap, or the renderer's drop
    /// after its idle.
    pub(crate) fn discard_all(&mut self, destroy: &mut dyn FnMut(V)) {
        self.bytes = 0;
        for (_, entry) in self.entries.drain() {
            destroy(entry.value);
        }
    }

    /// Take every staged surface out for commit in
    /// staging order, so the commit replays the
    /// chain's stores in pass order rather than
    /// hash order. A restaged surface takes its
    /// latest pass's place.
    pub(crate) fn drain_in_order(&mut self) -> Vec<(K, SurfaceEntry<V>)> {
        self.bytes = 0;
        let mut staged: Vec<(K, SurfaceEntry<V>)> = self.entries.drain().collect();
        staged.sort_by_key(|(_, entry)| entry.seq);
        staged
    }
}

#[cfg(test)]
#[path = "surface_cache_tests.rs"]
mod tests;
