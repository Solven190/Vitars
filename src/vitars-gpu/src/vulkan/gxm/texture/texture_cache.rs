//! Retained texture images kept across scenes.
//!
//! A scene used to create, upload and destroy every texture
//! image it sampled, so a frame paid the full texture set's
//! allocation and transfer again however little changed.
//! Uploaded images now stay here, keyed by the texture
//! identity and shape and verified against the decode
//! identity, or the decoded level-0 bytes while the decode
//! cache still holds them, before reuse, so a changed
//! texture under the same identity uploads fresh instead
//! of sampling stale pixels. Entries rest in
//! shader-read-only layout.
//!
//! The cap prices the GPU image alone - the uploaded chain
//! whole, mip levels and layers included - exactly as the
//! wgpu view cache prices its entries. It used to add the
//! decoded source beside the chain, which priced a mip
//! texture at 7/3 of level 0 for a 4/3 image and held the
//! cap's working set at barely half the bytes the cap
//! names; measured on the phone, the cache sat at its
//! 256 MiB cap while 79 misses, 79 promotions and 79
//! evictions a chain re-uploaded 85 MB of the same set.
//! A source with a decode identity is not pinned here
//! either: the entry keeps the identity and a weak
//! handle, so the decode cache's own budget bounds the
//! CPU copy and a rebuilt decode still hits by identity
//! after that copy is gone. A source with no identity
//! pins its bytes instead, the only proof a later hit
//! can check. Eviction is least-recently-used among
//! entries the current chain has not touched - a cyclic
//! working set past the cap otherwise evicts, at insert
//! time, the
//! very entries the chain just used and the next chain
//! asks for first - so one chain's set may sit above the
//! cap, but only to a hard ceiling of half the cap again:
//! past it the current chain's own least recently used
//! entries evict too, because a cyclic set larger than
//! that is not a working set to protect whole on unified
//! memory, it is an unbounded retention. The caller
//! destroys evicted images only after the drain that
//! proves no submission still names them, holding them
//! in the graveyard until then.

use super::super::*;

/// Cap on retained GPU texture bytes: the uploaded chain
/// whole, per entry.
pub(in super::super) const TEXTURE_CACHE_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Least-recently-used retention under a byte cap, generic
/// over the payload so the bookkeeping tests without a
/// Vulkan device.
pub(in super::super) struct TextureCache<T> {
    entries: Vec<Entry<T>>,
    /// Entry indices by key, so a lookup scans only the
    /// contents retained under its own key instead of
    /// every retained texture (1444 hits a chain against
    /// hundreds of entries was plan time). Fx-hashed:
    /// a first spelling in its scene probes it once
    /// under a six-integer key, beside the identity
    /// dedup index of the same key.
    pub(in super::super) index:
        vitars_platform::fasthash::FxHashMap<TextureCacheKey, Vec<usize>>,
    /// Entries retained per texture identity, so a miss
    /// can tell a re-keyed identity from a new one
    /// without scanning every entry.
    pub(in super::super) identities: vitars_platform::fasthash::FxHashMap<u64, usize>,
    bytes: u64,
    cap: u64,
    clock: u64,
    /// The chain being planned or finished; see
    /// [`TextureCache::begin_chain`].
    epoch: u64,
    /// Uploads retained here, cumulative: the promotions
    /// a chain paid an upload for, differenced per chain.
    promotions: u64,
    /// Entries the byte cap evicted, cumulative. A chain
    /// whose misses match its evictions is thrashing a
    /// working set past the cap; a chain whose misses
    /// evict nothing is meeting genuinely new contents.
    /// The two read identically in the miss count alone.
    evictions: u64,
    /// `(key, decode identity)` the cap evicted lately,
    /// for [`TextureMissReasons::evicted`], oldest first.
    pub(in super::super) evicted_ring: std::collections::VecDeque<(TextureCacheKey, u64)>,
    /// Evictions in the ring not yet charged to a miss,
    /// counted per `(key, decode identity)` so charging
    /// one is a map probe, not a ring scan. The same
    /// pair can be evicted twice before either is
    /// charged, so the count, not presence, is the fact.
    pub(in super::super) evicted_unread: vitars_platform::fasthash::FxHashMap<(TextureCacheKey, u64), usize>,
    /// Ring entries a miss already charged, counted the
    /// same way: the charge leaves the ring entry in
    /// place, and when the ring later drops it this
    /// count, not `evicted_unread`, is what the drop
    /// settles. Which duplicate was charged is
    /// indistinguishable and does not matter; the two
    /// counts together always split the ring whole.
    pub(in super::super) evicted_read: vitars_platform::fasthash::FxHashMap<(TextureCacheKey, u64), usize>,
    pub(in super::super) miss_reasons: TextureMissReasons,
}

impl<T> TextureCache<T> {
    pub(in super::super) fn new(cap: u64) -> Self {
        Self {
            entries: Vec::new(),
            index: vitars_platform::fasthash::FxHashMap::default(),
            identities: vitars_platform::fasthash::FxHashMap::default(),
            bytes: 0,
            cap,
            clock: 0,
            epoch: 0,
            promotions: 0,
            evictions: 0,
            evicted_ring: std::collections::VecDeque::new(),
            evicted_unread: vitars_platform::fasthash::FxHashMap::default(),
            evicted_read: vitars_platform::fasthash::FxHashMap::default(),
            miss_reasons: TextureMissReasons::default(),
        }
    }

    /// A new chain is being planned: entries it touches
    /// are its working set and leave the eviction
    /// candidates until a later chain passes them by.
    pub(in super::super) fn begin_chain(&mut self) {
        self.epoch += 1;
    }

    /// The hard bound on retained bytes: the cap plus
    /// half of it again. The measured cyclic set that
    /// motivated protecting the current chain sat about
    /// a third past the 256 MiB cap, so half again
    /// retains it whole with headroom; twice the cap
    /// would hold 512 MiB of GPU images on unified
    /// memory beside everything else the title keeps,
    /// which is the retention the ceiling exists to
    /// refuse.
    fn ceiling(&self) -> u64 {
        self.cap + self.cap / 2
    }

    /// The entry for `key` holding `source`'s decode:
    /// identity first, without reading the texels, so a
    /// lazy decode a retained image already answers is
    /// never forced just to prove the hit. Only an
    /// identity miss reads them, for the byte compare
    /// that decides a content hit.
    fn find(&self, key: TextureCacheKey, source: &Texels) -> Option<usize> {
        let slots = self.index.get(&key)?;
        // Newest first within the key: a title flipping
        // between contents hits its latest first.
        if let Some(&index) = slots
            .iter()
            .rev()
            .find(|&&index| self.entries[index].same_decode(source))
        {
            return Some(index);
        }
        let bytes: &[u8] = source;
        slots.iter().rev().copied().find(|&index| {
            self.entries[index]
                .resident_bytes()
                .is_some_and(|held| !held.is_empty() && held.as_slice() == bytes)
        })
    }

    /// Remove the entry at `index`, keeping the key index
    /// exact as later entries shift down.
    fn remove_entry(&mut self, index: usize) -> Entry<T> {
        let old = self.entries.remove(index);
        settle_count(&mut self.identities, &old.key.identity);
        if let Some(slots) = self.index.get_mut(&old.key) {
            slots.retain(|&slot| slot != index);
            if slots.is_empty() {
                self.index.remove(&old.key);
            }
        }
        for slots in self.index.values_mut() {
            for slot in slots.iter_mut() {
                if *slot > index {
                    *slot -= 1;
                }
            }
        }
        old
    }

    /// The retained payload for `key` and its held
    /// source length, only when the decode's identity or
    /// its bytes match exactly; a hit counts as used in
    /// the current chain, never forces a lazy decode the
    /// identity already answers, and the held length lets
    /// a caller judge its shape without reading that
    /// decode.
    pub(in super::super) fn lookup(&mut self, key: TextureCacheKey, source: &Texels) -> Option<(&T, usize)> {
        let index = self.find(key, source)?;
        self.clock += 1;
        self.entries[index].last_used = self.clock;
        self.entries[index].epoch = self.epoch;
        let entry = &self.entries[index];
        Some((&entry.payload, entry.source_len))
    }

    /// Uploads retained so far; see `promotions`.
    pub(in super::super) fn promotions(&self) -> u64 {
        self.promotions
    }

    /// Cap evictions so far; see `evictions`.
    pub(in super::super) fn evictions(&self) -> u64 {
        self.evictions
    }

    /// GPU bytes retained against the cap.
    pub(in super::super) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Retain one uploaded texture, returning the payloads
    /// evicted to stay under the cap for the caller to
    /// destroy. A texture too large for the cap alone comes
    /// back in that list unretained. A different texture
    /// under the same key is kept beside the old one, so a
    /// title flipping between two contents hits both.
    /// Entries the current chain touched are not the
    /// eviction while the cache sits at or under its
    /// ceiling, so a chain whose own set passes the cap
    /// leaves the cache above it until a later chain's
    /// inserts shed what that chain passed by; past the
    /// ceiling the chain's own least recently used
    /// entries evict too, and retained bytes never pass
    /// it. An upload with no source decode to verify a
    /// later hit against comes back unretained, as an
    /// oversized one does: it could never hit, and
    /// retaining it would only charge the cap.
    pub(in super::super) fn insert(
        &mut self,
        key: TextureCacheKey,
        source_len: usize,
        source_id: Option<Texels>,
        upload_bytes: u64,
        payload: T,
    ) -> Vec<T> {
        if upload_bytes > self.cap || source_id.is_none() {
            return vec![payload];
        }
        let mut evicted = Vec::new();
        // The upload already materialised these bytes, so
        // the replace check compares the resident decodes
        // directly, forcing neither.
        let slots = self.index.get(&key).cloned().unwrap_or_default();
        let replaced = source_id.as_ref().and_then(|wanted| {
            slots
                .iter()
                .copied()
                .find(|&index| self.entries[index].same_decode(wanted))
                .or_else(|| {
                    let wanted = wanted.resident_bytes()?;
                    slots.iter().copied().find(|&index| {
                        self.entries[index]
                            .resident_bytes()
                            .is_some_and(|held| !held.is_empty() && held.as_slice() == wanted)
                    })
                })
        });
        if let Some(index) = replaced {
            let old = self.remove_entry(index);
            self.bytes -= old.bytes;
            evicted.push(old.payload);
        }
        self.clock += 1;
        self.promotions += 1;
        self.bytes += upload_bytes;
        self.index.entry(key).or_default().push(self.entries.len());
        *self.identities.entry(key.identity).or_default() += 1;
        let source = source_id.expect("a source-less upload returned above");
        let decode_id = source.decode_id();
        self.entries.push(Entry {
            key,
            source_len,
            decode_id,
            source: if decode_id != 0 {
                SourceHandle::Weak(source.downgrade())
            } else {
                SourceHandle::Strong(source)
            },
            bytes: upload_bytes,
            last_used: self.clock,
            epoch: self.epoch,
            payload,
        });
        while self.bytes > self.cap {
            // Least recently used among the entries this
            // chain has not touched; past the ceiling the
            // chain's own entries are candidates too, so
            // the overshoot protection cannot retain a
            // cyclic set whole however large it cycles.
            // None left means the chain's own set passes
            // the cap but not the ceiling: it stays, and
            // a later chain sheds it.
            let over_ceiling = self.bytes > self.ceiling();
            let Some(index) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| over_ceiling || entry.epoch != self.epoch)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
            else {
                break;
            };
            let old = self.remove_entry(index);
            self.bytes -= old.bytes;
            self.evictions += 1;
            self.note_evicted(old.key, old.decode_id);
            evicted.push(old.payload);
        }
        evicted
    }

    /// Every retained payload, for the owner to destroy.
    pub(in super::super) fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
        self.index.clear();
        self.identities.clear();
        self.forget_evicted();
        self.entries.drain(..).map(|entry| entry.payload).collect()
    }
}

