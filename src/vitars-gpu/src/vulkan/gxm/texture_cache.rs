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
//! The source is no longer pinned here either: the entry
//! keeps the decode identity and a weak handle, so the
//! decode cache's own budget bounds the CPU copy and a
//! rebuilt decode still hits by identity after that copy
//! is gone. Eviction is least-recently-used among entries
//! the current chain has not touched - a cyclic working
//! set past the cap otherwise evicts, at insert time, the
//! very entries the chain just used and the next chain
//! asks for first - so the bound is honoured eventually
//! and one chain's set may sit above it, as in every
//! other bounded cache here. The caller destroys evicted
//! images only after the drain that proves no submission
//! still names them, holding them in the graveyard until
//! then.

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

struct Entry<T> {
    key: TextureCacheKey,
    source_len: usize,
    /// The decode this image uploaded, named without
    /// pinning it: its identity proves a rebuilt decode
    /// is the same texture, and the weak handle answers
    /// the content compare a different decode owes for
    /// as long as the decode cache holds the bytes.
    decode_id: u64,
    source: Option<TexelsWeak>,
    bytes: u64,
    last_used: u64,
    /// The chain epoch this entry was last used or
    /// inserted in; the current epoch is never evicted.
    epoch: u64,
    payload: T,
}

impl<T> Entry<T> {
    fn same_decode(&self, source: &Texels) -> bool {
        (self.decode_id != 0 && self.decode_id == source.decode_id())
            || self
                .source
                .as_ref()
                .and_then(TexelsWeak::upgrade)
                .is_some_and(|held| held.same_decode(source))
    }

    fn resident_bytes(&self) -> Option<Texels> {
        self.source
            .as_ref()
            .and_then(TexelsWeak::upgrade)
            .filter(|held| held.resident())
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
    /// for [`TextureMissReasons::evicted`].
    evicted_ring: std::collections::VecDeque<(TextureCacheKey, u64)>,
    miss_reasons: TextureMissReasons,
}

impl<T> TextureCache<T> {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            entries: Vec::new(),
            index: std::collections::HashMap::new(),
            bytes: 0,
            cap,
            clock: 0,
            epoch: 0,
            promotions: 0,
            evictions: 0,
            evicted_ring: std::collections::VecDeque::new(),
            miss_reasons: TextureMissReasons::default(),
        }
    }

    /// A new chain is being planned: entries it touches
    /// are its working set and leave the eviction
    /// candidates until a later chain passes them by.
    pub(super) fn begin_chain(&mut self) {
        self.epoch += 1;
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
        if decode_id != 0
            && let Some(at) = self
                .evicted_ring
                .iter()
                .position(|&(held_key, held_id)| held_key == key && held_id == decode_id)
        {
            // Counted once per eviction: the re-upload
            // retains it again, so a second charge would
            // blame the same eviction twice.
            self.evicted_ring.remove(at);
            self.miss_reasons.evicted += 1;
        } else if self.index.contains_key(&key) {
            self.miss_reasons.content_changed += 1;
        } else if self
            .entries
            .iter()
            .any(|entry| entry.key.identity == key.identity)
        {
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
    /// Entries the current chain touched are never the
    /// eviction, so a chain whose own set passes the cap
    /// leaves the cache above it until a later chain's
    /// inserts shed what that chain passed by.
    pub(super) fn insert(
        &mut self,
        key: TextureCacheKey,
        source_len: usize,
        source_id: Option<Texels>,
        upload_bytes: u64,
        payload: T,
    ) -> Vec<T> {
        if upload_bytes > self.cap {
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
        self.entries.push(Entry {
            key,
            source_len,
            decode_id: source_id.as_ref().map_or(0, Texels::decode_id),
            source: source_id.as_ref().map(Texels::downgrade),
            bytes: upload_bytes,
            last_used: self.clock,
            epoch: self.epoch,
            payload,
        });
        while self.bytes > self.cap {
            // Least recently used among the entries this
            // chain has not touched. None left means the
            // chain's own set passes the cap: it stays,
            // bounded by that set, and a later chain
            // sheds it.
            let Some(index) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.epoch != self.epoch)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
            else {
                break;
            };
            let old = self.remove_entry(index);
            self.bytes -= old.bytes;
            self.evictions += 1;
            if old.decode_id != 0 {
                self.evicted_ring.push_back((old.key, old.decode_id));
                while self.evicted_ring.len() > EVICTED_RING_CAP {
                    self.evicted_ring.pop_front();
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
        self.evicted_ring.clear();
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
}
