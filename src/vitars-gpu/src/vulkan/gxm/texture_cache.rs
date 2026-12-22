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

use super::*;

/// Cap on retained GPU texture bytes: the uploaded chain
/// whole, per entry.
pub(super) const TEXTURE_CACHE_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Why a planned texture missed, cumulative. The miss
/// count alone cannot split a working set thrashing past
/// the cap from genuinely new contents, a shape change
/// re-keying the same texture, or contents changing
/// under a held key, and each wants a different fix.
#[derive(Clone, Copy, Default)]
pub(super) struct TextureMissReasons {
    /// This key and decode were retained and the cap
    /// evicted them: the thrash count.
    pub(super) evicted: u64,
    /// The key is retained with other contents.
    pub(super) content_changed: u64,
    /// The identity is retained under another shape.
    pub(super) key_changed: u64,
    /// Nothing like it was retained or evicted lately.
    pub(super) never_seen: u64,
}

impl TextureMissReasons {
    pub(super) fn since(self, earlier: Self) -> Self {
        Self {
            evicted: self.evicted - earlier.evicted,
            content_changed: self.content_changed - earlier.content_changed,
            key_changed: self.key_changed - earlier.key_changed,
            never_seen: self.never_seen - earlier.never_seen,
        }
    }
}

/// Evicted identities remembered for
/// [`TextureMissReasons::evicted`]. Bounded by dropping
/// the oldest: forgetting one under-counts thrash and
/// nothing else.
const EVICTED_RING_CAP: usize = 4096;

/// Drop one from a counted map, removing the key at
/// zero so presence alone stays the fact. A missing key
/// settles nothing: the counts are bookkeeping, and a
/// drifted one must not take the cache down with it.
fn settle_count<K: std::hash::Hash + Eq>(
    counts: &mut std::collections::HashMap<K, usize>,
    key: &K,
) {
    if let Some(count) = counts.get_mut(key) {
        *count -= 1;
        if *count == 0 {
            counts.remove(key);
        }
    }
}

/// One retained texture's identity and upload shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TextureCacheKey {
    pub(super) identity: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: i32,
    pub(super) layers: u32,
    pub(super) levels: u32,
}

/// One uploaded texture image the cache owns.
pub(super) struct CachedTextureImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
    pub(super) view: vk::ImageView,
}

impl CachedTextureImage {
    pub(super) fn destroy(&self, device: &ash::Device) {
        // SAFETY: the caller waited the fence of the last
        // submission naming this image, and it was created on
        // this device.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// How an entry names the decode it uploaded. A decode
/// with an identity needs no pin: the identity proves a
/// rebuilt decode is the same texture after the decode
/// cache sheds the CPU copy, and the weak handle answers
/// the content compare a different decode owes for as
/// long as that copy lives. A decode with no identity
/// (zero) proves nothing once its bytes are gone, so its
/// entry either pins them or could never hit again while
/// still charging the cap: it pins.
enum SourceHandle {
    Weak(TexelsWeak),
    Strong(Texels),
}

impl SourceHandle {
    fn held(&self) -> Option<Texels> {
        match self {
            SourceHandle::Weak(weak) => weak.upgrade(),
            SourceHandle::Strong(held) => Some(held.clone()),
        }
    }
}

struct Entry<T> {
    key: TextureCacheKey,
    source_len: usize,
    /// The decode this image uploaded; see
    /// [`SourceHandle`] for when it is pinned.
    decode_id: u64,
    source: SourceHandle,
    bytes: u64,
    last_used: u64,
    /// The chain epoch this entry was last used or
    /// inserted in; the current epoch is protected from
    /// eviction up to the ceiling, never past it.
    epoch: u64,
    payload: T,
}

impl<T> Entry<T> {
    fn same_decode(&self, source: &Texels) -> bool {
        (self.decode_id != 0 && self.decode_id == source.decode_id())
            || self
                .source
                .held()
                .is_some_and(|held| held.same_decode(source))
    }

    fn resident_bytes(&self) -> Option<Texels> {
        self.source.held().filter(|held| held.resident())
    }
}

/// Least-recently-used retention under a byte cap, generic
/// over the payload so the bookkeeping tests without a
/// Vulkan device.
pub(super) struct TextureCache<T> {
    entries: Vec<Entry<T>>,
    /// Entry indices by key, so a lookup scans only the
    /// contents retained under its own key instead of
    /// every retained texture (1444 hits a chain against
    /// hundreds of entries was plan time).
    index: std::collections::HashMap<TextureCacheKey, Vec<usize>>,
    /// Entries retained per texture identity, so a miss
    /// can tell a re-keyed identity from a new one
    /// without scanning every entry.
    identities: std::collections::HashMap<u64, usize>,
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
    evicted_ring: std::collections::VecDeque<(TextureCacheKey, u64)>,
    /// Evictions in the ring not yet charged to a miss,
    /// counted per `(key, decode identity)` so charging
    /// one is a map probe, not a ring scan. The same
    /// pair can be evicted twice before either is
    /// charged, so the count, not presence, is the fact.
    evicted_unread: std::collections::HashMap<(TextureCacheKey, u64), usize>,
    /// Ring entries a miss already charged, counted the
    /// same way: the charge leaves the ring entry in
    /// place, and when the ring later drops it this
    /// count, not `evicted_unread`, is what the drop
    /// settles. Which duplicate was charged is
    /// indistinguishable and does not matter; the two
    /// counts together always split the ring whole.
    evicted_read: std::collections::HashMap<(TextureCacheKey, u64), usize>,
    miss_reasons: TextureMissReasons,
}

impl<T> TextureCache<T> {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            entries: Vec::new(),
            index: std::collections::HashMap::new(),
            identities: std::collections::HashMap::new(),
            bytes: 0,
            cap,
            clock: 0,
            epoch: 0,
            promotions: 0,
            evictions: 0,
            evicted_ring: std::collections::VecDeque::new(),
            evicted_unread: std::collections::HashMap::new(),
            evicted_read: std::collections::HashMap::new(),
            miss_reasons: TextureMissReasons::default(),
        }
    }

    /// A new chain is being planned: entries it touches
    /// are its working set and leave the eviction
    /// candidates until a later chain passes them by.
    pub(super) fn begin_chain(&mut self) {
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
    pub(super) fn lookup(&mut self, key: TextureCacheKey, source: &Texels) -> Option<(&T, usize)> {
        let index = self.find(key, source)?;
        self.clock += 1;
        self.entries[index].last_used = self.clock;
        self.entries[index].epoch = self.epoch;
        let entry = &self.entries[index];
        Some((&entry.payload, entry.source_len))
    }

    /// Charge one planner miss to its reason; see
    /// [`TextureMissReasons`]. Called once per counted
    /// miss, never on a speculative lookup.
    pub(super) fn note_miss(&mut self, key: TextureCacheKey, source: &Texels) {
        let decode_id = source.decode_id();
        // The same decode evicted under another key: known
        // contents re-keyed by a sampler or upload-spelling
        // change, not a never-seen texture. Charged against
        // that eviction, once, like the exact case below -
        // reading it as new hides key instability behind
        // genuine streaming, which is how a chain of 94
        // misses could read all-new beside 93 evictions.
        let rekeyed = (decode_id != 0)
            .then(|| {
                self.evicted_unread
                    .keys()
                    .find(|&&(known, id)| id == decode_id && known != key)
                    .copied()
            })
            .flatten();
        if let Some(evicted_id) = rekeyed {
            settle_count(&mut self.evicted_unread, &evicted_id);
            *self.evicted_read.entry(evicted_id).or_default() += 1;
            self.miss_reasons.key_changed += 1;
        } else if decode_id != 0 && self.evicted_unread.contains_key(&(key, decode_id)) {
            // Counted once per eviction: the re-upload
            // retains it again, so a second charge would
            // blame the same eviction twice. The ring
            // entry stays for the ring's own bound; the
            // read count is what its eventual drop
            // settles.
            settle_count(&mut self.evicted_unread, &(key, decode_id));
            *self.evicted_read.entry((key, decode_id)).or_default() += 1;
            self.miss_reasons.evicted += 1;
        } else if self.index.contains_key(&key) {
            self.miss_reasons.content_changed += 1;
        } else if self.identities.contains_key(&key.identity) {
            self.miss_reasons.key_changed += 1;
        } else {
            self.miss_reasons.never_seen += 1;
        }
    }

    /// Miss reasons so far; see [`TextureMissReasons`].
    pub(super) fn miss_reasons(&self) -> TextureMissReasons {
        self.miss_reasons
    }

    /// Uploads retained so far; see `promotions`.
    pub(super) fn promotions(&self) -> u64 {
        self.promotions
    }

    /// Cap evictions so far; see `evictions`.
    pub(super) fn evictions(&self) -> u64 {
        self.evictions
    }

    /// GPU bytes retained against the cap.
    pub(super) fn bytes(&self) -> u64 {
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
    pub(super) fn insert(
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
            if old.decode_id != 0 {
                let evicted_id = (old.key, old.decode_id);
                self.evicted_ring.push_back(evicted_id);
                *self.evicted_unread.entry(evicted_id).or_default() += 1;
                while self.evicted_ring.len() > EVICTED_RING_CAP {
                    let dropped = self
                        .evicted_ring
                        .pop_front()
                        .expect("the ring is over its cap, so not empty");
                    // A charged entry's drop settles the
                    // read count; an uncharged one is
                    // forgotten and settles the unread.
                    if self.evicted_read.contains_key(&dropped) {
                        settle_count(&mut self.evicted_read, &dropped);
                    } else {
                        settle_count(&mut self.evicted_unread, &dropped);
                    }
                }
            }
            evicted.push(old.payload);
        }
        evicted
    }

    /// Every retained payload, for the owner to destroy.
    pub(super) fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
        self.index.clear();
        self.identities.clear();
        self.evicted_ring.clear();
        self.evicted_unread.clear();
        self.evicted_read.clear();
        self.entries.drain(..).map(|entry| entry.payload).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(identity: u64) -> TextureCacheKey {
        TextureCacheKey {
            identity,
            width: 4,
            height: 4,
            format: 44,
            layers: 1,
            levels: 1,
        }
    }

    #[test]
    fn lookup_verifies_the_bytes_not_the_key_alone() {
        // The sources stay held here, as the decode cache
        // holds them in a run: the entry keeps only a weak
        // handle, and the content compare reads through it.
        let mut cache = TextureCache::new(1024);
        let seven = Texels::ready(vec![7; 16]);
        let eight = Texels::ready(vec![8; 16]);
        assert!(
            cache
                .insert(key(1), 16, Some(seven.clone()), 16, "a")
                .is_empty()
        );
        assert_eq!(
            cache.lookup(key(1), &Texels::ready(vec![7; 16])),
            Some((&"a", 16))
        );
        // Same key, changed pixels: no hit, and the new
        // content is retained beside the old.
        assert_eq!(cache.lookup(key(1), &eight), None);
        assert!(
            cache
                .insert(key(1), 16, Some(eight.clone()), 16, "b")
                .is_empty()
        );
        assert_eq!(
            cache.lookup(key(1), &Texels::ready(vec![7; 16])),
            Some((&"a", 16))
        );
        assert_eq!(
            cache.lookup(key(1), &Texels::ready(vec![8; 16])),
            Some((&"b", 16))
        );
        // Same pixels under another shape: no hit.
        let mut other = key(1);
        other.levels = 3;
        assert_eq!(cache.lookup(other, &seven), None);
    }

    #[test]
    fn a_dropped_source_still_hits_by_decode_identity() {
        let mut cache = TextureCache::new(1024);
        let first = Texels::lazy_with_id(51, || vec![7; 16]);
        assert!(cache.insert(key(1), 16, Some(first), 16, "a").is_empty());
        // The decode cache has since shed the CPU copy and
        // the bind rebuilt it: the identity alone hits,
        // unforced, because the entry pinned no bytes.
        let rebuilt = Texels::lazy_with_id(51, || panic!("identity hit forced a decode"));
        assert_eq!(cache.lookup(key(1), &rebuilt), Some((&"a", 16)));
        // A different decode with the same pixels cannot
        // prove it once the held bytes are gone, and
        // misses rather than sampling on trust.
        let same = Texels::lazy_with_id(52, || vec![7; 16]);
        assert_eq!(cache.lookup(key(1), &same), None);
        cache.note_miss(key(1), &same);
        assert_eq!(cache.miss_reasons().content_changed, 1);
    }

    #[test]
    fn lookup_hits_by_decode_identity() {
        let mut cache = TextureCache::new(1024);
        let decode = Texels::ready(vec![7; 16]);
        assert!(
            cache
                .insert(key(1), 16, Some(decode.clone()), 16, "a")
                .is_empty()
        );
        // The same decode hits by identity; a different
        // decode with changed pixels still misses, and one
        // with the same pixels hits by content.
        assert_eq!(cache.lookup(key(1), &decode), Some((&"a", 16)));
        let changed = Texels::ready(vec![8; 16]);
        assert_eq!(cache.lookup(key(1), &changed), None);
        let same = Texels::ready(vec![7; 16]);
        assert_eq!(cache.lookup(key(1), &same), Some((&"a", 16)));
        // A rebuilt decode carrying the builder identity hits
        // the retained entry without a byte compare, and an
        // older same-key entry never shadows it.
        let first = Texels::lazy_with_id(41, || vec![9; 16]);
        let rebuilt = Texels::lazy_with_id(41, || vec![9; 16]);
        assert!(
            cache
                .insert(key(2), 16, Some(Texels::ready(vec![7; 16])), 16, "old")
                .is_empty()
        );
        assert!(cache.insert(key(2), 16, Some(first), 16, "new").is_empty());
        assert_eq!(cache.lookup(key(2), &rebuilt), Some((&"new", 16)));
    }

    #[test]
    fn identity_hit_never_forces_the_lazy_decode() {
        let mut cache = TextureCache::new(1024);
        let first = Texels::lazy_with_id(77, || vec![9; 16]);
        assert!(cache.insert(key(1), 16, Some(first), 16, "a").is_empty());
        // The rebuilt decode panics if read: an identity
        // hit must answer from the identity alone and
        // leave it unresident.
        let rebuilt = Texels::lazy_with_id(77, || panic!("identity hit forced a decode"));
        assert_eq!(cache.lookup(key(1), &rebuilt), Some((&"a", 16)));
        assert!(!rebuilt.resident());
        // A different identity still reads for the byte
        // compare, and changed bytes miss.
        let changed = Texels::lazy_with_id(78, || vec![8; 16]);
        assert_eq!(cache.lookup(key(1), &changed), None);
        assert!(changed.resident());
    }

    #[test]
    fn eviction_is_least_recently_used_under_the_cap() {
        // Each entry counts its 16 uploaded bytes; the cap
        // holds two. A new chain first, so the entries the
        // earlier chain inserted are candidates again.
        let mut cache = TextureCache::new(32);
        let one = Texels::lazy_with_id(1, || vec![1; 16]);
        let two = Texels::lazy_with_id(2, || vec![2; 16]);
        let three = Texels::lazy_with_id(3, || vec![3; 16]);
        assert!(
            cache
                .insert(key(1), 16, Some(one.clone()), 16, 1)
                .is_empty()
        );
        assert!(
            cache
                .insert(key(2), 16, Some(two.clone()), 16, 2)
                .is_empty()
        );
        cache.begin_chain();
        // Touching the first makes the second the eviction.
        assert_eq!(cache.lookup(key(1), &one), Some((&1, 16)));
        assert_eq!(
            cache.insert(key(3), 16, Some(three.clone()), 16, 3),
            vec![2]
        );
        assert_eq!(cache.evictions(), 1, "the cap eviction is counted");
        assert_eq!(cache.bytes(), 32, "held bytes sit at the cap");
        assert_eq!(cache.lookup(key(2), &two), None);
        // The miss names its reason: this decode was
        // evicted, not new.
        cache.note_miss(key(2), &two);
        assert_eq!(cache.miss_reasons().evicted, 1);
        assert_eq!(cache.lookup(key(1), &one), Some((&1, 16)));
        assert_eq!(cache.lookup(key(3), &three), Some((&3, 16)));
    }

    #[test]
    fn a_cyclic_working_set_past_the_cap_stops_re_missing() {
        // The phone pattern in miniature: a chain cycles
        // four 16-byte textures through a 48-byte cap.
        // Plain LRU evicts the chain's earliest entries at
        // insert time and every later chain re-misses and
        // re-uploads the overflow whole, forever. Protecting
        // the current chain bounds the misses to the first
        // cycle; the set then sits above the cap, bounded
        // by one chain, until a chain passes it by.
        let mut cache = TextureCache::new(48);
        let sources: Vec<Texels> = (1..=4u64)
            .map(|id| Texels::lazy_with_id(id, move || vec![id as u8; 16]))
            .collect();
        let mut misses = 0;
        for _ in 0..5 {
            cache.begin_chain();
            let mut planned_misses = Vec::new();
            for (at, source) in sources.iter().enumerate() {
                if cache.lookup(key(at as u64 + 1), source).is_none() {
                    misses += 1;
                    planned_misses.push(at);
                }
            }
            // Uploads retain at the chain's finish, after
            // every lookup, as in a run.
            for at in planned_misses {
                cache.insert(
                    key(at as u64 + 1),
                    16,
                    Some(sources[at].clone()),
                    16,
                    at as u64 + 1,
                );
            }
        }
        assert_eq!(misses, 4, "only the first cycle misses");
        assert_eq!(cache.evictions(), 0);
        assert_eq!(cache.bytes(), 64, "one chain's set above the cap");
        // A chain that touches none of it and inserts a
        // new set sheds the old one back under the cap.
        cache.begin_chain();
        for id in 5..=7u64 {
            let source = Texels::lazy_with_id(id, move || vec![id as u8; 16]);
            cache.insert(key(id), 16, Some(source), 16, id);
        }
        assert!(cache.bytes() <= 48, "held {} past the cap", cache.bytes());
        assert!(cache.evictions() >= 4);
    }

    #[test]
    fn a_cyclic_set_past_the_ceiling_is_bounded_by_it() {
        // Six 16-byte textures cycle through a 48-byte
        // cap: the set is 96 bytes, past the 72-byte
        // ceiling, so protecting the current chain whole
        // would retain all of it however often it cycles.
        // Past the ceiling the chain's own least recently
        // used entries evict, retained bytes stay at or
        // under the ceiling every cycle, and the overflow
        // re-misses - the price of the bound, paid in
        // uploads instead of unified memory. The four-
        // texture set in the test above sits within the
        // ceiling and is retained whole.
        let mut cache = TextureCache::new(48);
        let sources: Vec<Texels> = (1..=6u64)
            .map(|id| Texels::lazy_with_id(id, move || vec![id as u8; 16]))
            .collect();
        let mut misses = 0;
        for _ in 0..3 {
            cache.begin_chain();
            let mut planned_misses = Vec::new();
            for (at, source) in sources.iter().enumerate() {
                if cache.lookup(key(at as u64 + 1), source).is_none() {
                    misses += 1;
                    planned_misses.push(at);
                }
            }
            for at in planned_misses {
                cache.insert(
                    key(at as u64 + 1),
                    16,
                    Some(sources[at].clone()),
                    16,
                    at as u64 + 1,
                );
                assert!(
                    cache.bytes() <= 72,
                    "retained {} past the ceiling",
                    cache.bytes()
                );
            }
        }
        // The first cycle misses all six; each later
        // cycle re-misses only the two the ceiling shed.
        assert_eq!(misses, 10);
        assert!(cache.evictions() > 0, "the ceiling evicted");
        assert_eq!(cache.bytes(), 64);
    }

    #[test]
    fn an_identity_less_source_is_pinned_and_a_missing_one_refused() {
        let mut cache = TextureCache::new(1024);
        // No decode identity: the entry pins the bytes,
        // so dropping every other handle still leaves a
        // content hit instead of a retained image nothing
        // can ever prove.
        assert!(
            cache
                .insert(key(1), 16, Some(Texels::ready(vec![7; 16])), 16, "a")
                .is_empty()
        );
        assert_eq!(
            cache.lookup(key(1), &Texels::ready(vec![7; 16])),
            Some((&"a", 16))
        );
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![8; 16])), None);
        // No source at all: returned unretained, charging
        // neither the cap nor a promotion.
        assert_eq!(cache.insert(key(2), 16, None, 16, "b"), vec!["b"]);
        assert_eq!(cache.bytes(), 16);
        assert_eq!(cache.promotions(), 1);
    }

    #[test]
    fn an_eviction_charges_once_however_often_it_repeats() {
        // The same decode evicted twice before either
        // miss is charged: each eviction charges once,
        // and a third miss is new again, not a third
        // charge against two evictions.
        let mut cache = TextureCache::new(32);
        let source = |id: u64| Texels::lazy_with_id(id, move || vec![id as u8; 16]);
        cache.insert(key(1), 16, Some(source(1)), 16, 1);
        cache.insert(key(2), 16, Some(source(2)), 16, 2);
        cache.begin_chain();
        cache.insert(key(3), 16, Some(source(3)), 16, 3);
        // Key 1 evicted once. Reinsert it uncharged, then
        // cycle the others out until it evicts again.
        cache.begin_chain();
        cache.insert(key(1), 16, Some(source(1)), 16, 1);
        cache.begin_chain();
        cache.insert(key(4), 16, Some(source(4)), 16, 4);
        cache.begin_chain();
        cache.insert(key(5), 16, Some(source(5)), 16, 5);
        assert_eq!(cache.lookup(key(1), &source(1)), None);
        cache.note_miss(key(1), &source(1));
        cache.note_miss(key(1), &source(1));
        cache.note_miss(key(1), &source(1));
        let reasons = cache.miss_reasons();
        assert_eq!(reasons.evicted, 2, "one charge per eviction");
        assert_eq!(reasons.never_seen, 1);
    }

    #[test]
    fn the_evicted_ring_forgets_past_its_bound() {
        // More evictions than the ring holds: the oldest
        // is forgotten and its miss reads as new, the
        // newest still charges as evicted, and charging
        // it does not resurrect the forgotten one when
        // the ring drops further entries.
        let mut cache = TextureCache::new(16);
        let total = EVICTED_RING_CAP as u64 + 2;
        for id in 1..=total {
            cache.begin_chain();
            let source = Texels::lazy_with_id(id, move || vec![id as u8; 16]);
            cache.insert(key(id), 16, Some(source), 16, id);
        }
        let forgotten = Texels::lazy_with_id(1, || vec![1; 16]);
        cache.note_miss(key(1), &forgotten);
        assert_eq!(cache.miss_reasons().never_seen, 1);
        assert_eq!(cache.miss_reasons().evicted, 0);
        let newest = total - 1;
        let source = Texels::lazy_with_id(newest, move || vec![newest as u8; 16]);
        cache.note_miss(key(newest), &source);
        assert_eq!(cache.miss_reasons().evicted, 1);
        cache.note_miss(key(newest), &source);
        assert_eq!(cache.miss_reasons().evicted, 1, "charged once");
    }

    #[test]
    fn miss_reasons_split_new_changed_and_rekeyed() {
        let mut cache = TextureCache::new(1024);
        let held = Texels::lazy_with_id(61, || vec![7; 16]);
        assert!(cache.insert(key(1), 16, Some(held), 16, "a").is_empty());
        // Changed contents under a held key.
        cache.note_miss(key(1), &Texels::lazy_with_id(62, || vec![8; 16]));
        // The same identity under another shape.
        let mut other = key(1);
        other.levels = 3;
        cache.note_miss(other, &Texels::lazy_with_id(63, || vec![7; 16]));
        // Nothing like it held or evicted.
        cache.note_miss(key(9), &Texels::lazy_with_id(64, || vec![7; 16]));
        let reasons = cache.miss_reasons();
        assert_eq!(reasons.content_changed, 1);
        assert_eq!(reasons.key_changed, 1);
        assert_eq!(reasons.never_seen, 1);
        assert_eq!(reasons.evicted, 0);
    }

    #[test]
    fn same_key_contents_survive_removal_of_the_earliest() {
        let mut cache = TextureCache::new(1024);
        let held: Vec<Texels> = [1u8, 9, 2, 3]
            .iter()
            .map(|&byte| Texels::ready(vec![byte; 16]))
            .collect();
        assert!(
            cache
                .insert(key(1), 16, Some(held[0].clone()), 16, "a")
                .is_empty()
        );
        assert!(
            cache
                .insert(key(2), 16, Some(held[1].clone()), 16, "x")
                .is_empty()
        );
        assert!(
            cache
                .insert(key(1), 16, Some(held[2].clone()), 16, "b")
                .is_empty()
        );
        assert!(
            cache
                .insert(key(1), 16, Some(held[3].clone()), 16, "c")
                .is_empty()
        );
        // Replacing the earliest same-key content removes
        // index 0; the later contents must stay reachable.
        assert_eq!(
            cache.insert(key(1), 16, Some(held[0].clone()), 16, "a2"),
            vec!["a"]
        );
        assert_eq!(cache.lookup(key(1), &held[2]), Some((&"b", 16)));
        assert_eq!(cache.lookup(key(1), &held[3]), Some((&"c", 16)));
        assert_eq!(cache.lookup(key(2), &held[1]), Some((&"x", 16)));
    }

    #[test]
    fn oversized_and_replaced_entries_come_back() {
        let mut cache = TextureCache::new(64);
        // Too large for the cap alone: returned unretained.
        assert_eq!(
            cache.insert(key(1), 16, Some(Texels::ready(vec![1; 16])), 100, 1),
            vec![1]
        );
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![1; 16])), None);
        // Reinserting the same key and bytes replaces the
        // old payload instead of doubling the accounting.
        let two = Texels::ready(vec![2; 16]);
        assert!(
            cache
                .insert(key(2), 16, Some(two.clone()), 16, 2)
                .is_empty()
        );
        assert_eq!(cache.insert(key(2), 16, Some(two.clone()), 16, 3), vec![2]);
        assert_eq!(cache.lookup(key(2), &two), Some((&3, 16)));
        assert_eq!(cache.drain(), vec![3]);
        assert_eq!(cache.lookup(key(2), &Texels::ready(vec![2; 16])), None);
    }

    #[test]
    fn pricing_counts_the_gpu_image_not_the_source_again() {
        // A mip chain uploads 32 bytes from a 24-byte
        // level 0. Three such images are 96 GPU bytes and
        // fit a 96-byte cap whole; charging the source
        // beside the chain prices each at 56 and evicts
        // the working set it was asked to retain.
        let mut cache = TextureCache::new(96);
        for identity in 1..=3u64 {
            let source = Texels::ready(vec![identity as u8; 24]);
            assert!(
                cache
                    .insert(key(identity), 24, Some(source), 32, identity)
                    .is_empty(),
                "entry {identity} evicted under a cap its GPU bytes fit"
            );
        }
        assert_eq!(cache.bytes(), 96);
        assert_eq!(cache.evictions(), 0);
    }
    #[test]
    fn a_decode_evicted_under_another_key_reads_as_rekeyed_not_new() {
        // The same decode retained under one key, evicted, then
        // asked for under another (a sampler or upload-spelling
        // change re-keyed it): the miss is a re-keying of known
        // contents, not a never-seen texture. Reading it as new
        // hides key instability behind genuine streaming.
        let mut cache = TextureCache::new(32);
        let one = Texels::lazy_with_id(1, || vec![1; 16]);
        let two = Texels::lazy_with_id(2, || vec![2; 16]);
        let three = Texels::lazy_with_id(3, || vec![3; 16]);
        cache.insert(key(1), 16, Some(one.clone()), 16, 1);
        cache.insert(key(2), 16, Some(two), 16, 2);
        cache.begin_chain();
        cache.insert(key(3), 16, Some(three), 16, 3);
        assert_eq!(cache.evictions(), 1);
        let mut rekeyed = key(1);
        rekeyed.levels = 3;
        cache.note_miss(rekeyed, &one);
        let reasons = cache.miss_reasons();
        assert_eq!(reasons.key_changed, 1);
        assert_eq!(reasons.never_seen, 0);
        assert_eq!(reasons.evicted, 0);
    }
}
