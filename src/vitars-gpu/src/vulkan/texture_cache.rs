//! The texture cache: retained guest texture images
//! kept across scenes, with the identity proof a hit
//! owes before reuse. Eighth file of the renderer
//! restructure (`docs/vulkan-restructure.md`, gate 3);
//! the old renderer calls everything here, so what
//! hits, what uploads, what the cap evicts and what a
//! miss is charged to are exactly what they were
//! before the move, spelled once in the new tree
//! instead of across four old-tree files.
//!
//! A scene used to create, upload and destroy every
//! texture image it sampled, so a frame paid the full
//! texture set's allocation and transfer again
//! however little changed. Uploaded images now stay
//! here, keyed by the texture identity and shape and
//! verified against the decode identity, or the
//! decoded level-0 bytes while the decode cache still
//! holds them, before reuse, so a changed texture
//! under the same identity uploads fresh instead of
//! sampling stale pixels. Entries rest in
//! shader-read-only layout.
//!
//! The cap prices the GPU image alone - the uploaded
//! chain whole, mip levels and layers included -
//! exactly as the wgpu view cache prices its entries.
//! It used to add the decoded source beside the
//! chain, which priced a mip texture at 7/3 of level
//! 0 for a 4/3 image and held the cap's working set
//! at barely half the bytes the cap names; measured
//! on the phone, the cache sat at its 256 MiB cap
//! while 79 misses, 79 promotions and 79 evictions a
//! chain re-uploaded 85 MB of the same set. A source
//! with a decode identity is not pinned here either:
//! the entry keeps the identity and a weak handle, so
//! the decode cache's own budget bounds the CPU copy
//! and a rebuilt decode still hits by identity after
//! that copy is gone. A source with no identity pins
//! its bytes instead, the only proof a later hit can
//! check. Eviction is least-recently-used among
//! entries the current chain has not touched - a
//! cyclic working set past the cap otherwise evicts,
//! at insert time, the very entries the chain just
//! used and the next chain asks for first - so one
//! chain's set may sit above the cap, but only to a
//! hard ceiling of half the cap again: past it the
//! current chain's own least recently used entries
//! evict too, because a cyclic set larger than that
//! is not a working set to protect whole on unified
//! memory, it is an unbounded retention. The caller
//! destroys evicted images only after the drain that
//! proves no submission still names them, holding
//! them in the graveyard until then. Planning a
//! texture, staging and recording its upload, and
//! the texel spelling its formats need stay in the
//! old tree with the types they name, until the
//! slices that own those types.

use std::collections::VecDeque;
use std::hash::Hash;

use ash::vk;
use vitars_platform::fasthash::FxHashMap;
use vitars_platform::gpu::{Texels, TexelsWeak};

/// One retained texture's identity and upload shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TextureCacheKey {
    pub(crate) identity: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: i32,
    pub(crate) layers: u32,
    pub(crate) levels: u32,
}

/// One uploaded texture image the cache owns.
pub(crate) struct CachedTextureImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
}

impl CachedTextureImage {
    pub(crate) fn destroy(&self, device: &ash::Device) {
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

/// Why a planned texture missed, cumulative. The miss
/// count alone cannot split a working set thrashing past
/// the cap from genuinely new contents, a shape change
/// re-keying the same texture, or contents changing
/// under a held key, and each wants a different fix.
#[derive(Clone, Copy, Default)]
pub(crate) struct TextureMissReasons {
    /// This key and decode were retained and the cap
    /// evicted them: the thrash count.
    pub(crate) evicted: u64,
    /// The key is retained with other contents.
    pub(crate) content_changed: u64,
    /// The identity is retained under another shape.
    pub(crate) key_changed: u64,
    /// Nothing like it was retained or evicted lately.
    pub(crate) never_seen: u64,
}

impl TextureMissReasons {
    pub(crate) fn since(self, earlier: Self) -> Self {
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
pub(crate) const EVICTED_RING_CAP: usize = 4096;

/// Drop one from a counted map, removing the key at
/// zero so presence alone stays the fact. A missing key
/// settles nothing: the counts are bookkeeping, and a
/// drifted one must not take the cache down with it.
fn settle_count<K: Hash + Eq>(
    counts: &mut FxHashMap<K, usize>,
    key: &K,
) {
    if let Some(count) = counts.get_mut(key) {
        *count -= 1;
        if *count == 0 {
            counts.remove(key);
        }
    }
}

/// Cap on retained GPU texture bytes: the uploaded chain
/// whole, per entry.
pub(crate) const TEXTURE_CACHE_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Least-recently-used retention under a byte cap, generic
/// over the payload so the bookkeeping tests without a
/// Vulkan device.
pub(crate) struct TextureCache<T> {
    entries: Vec<Entry<T>>,
    /// Entry indices by key, so a lookup scans only the
    /// contents retained under its own key instead of
    /// every retained texture (1444 hits a chain against
    /// hundreds of entries was plan time). Fx-hashed:
    /// a first spelling in its scene probes it once
    /// under a six-integer key, beside the identity
    /// dedup index of the same key.
    pub(crate) index: FxHashMap<TextureCacheKey, Vec<usize>>,
    /// Entries retained per texture identity, so a miss
    /// can tell a re-keyed identity from a new one
    /// without scanning every entry.
    identities: FxHashMap<u64, usize>,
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
    evicted_ring: VecDeque<(TextureCacheKey, u64)>,
    /// Evictions in the ring not yet charged to a miss,
    /// counted per `(key, decode identity)` so charging
    /// one is a map probe, not a ring scan. The same
    /// pair can be evicted twice before either is
    /// charged, so the count, not presence, is the fact.
    evicted_unread: FxHashMap<(TextureCacheKey, u64), usize>,
    /// Ring entries a miss already charged, counted the
    /// same way: the charge leaves the ring entry in
    /// place, and when the ring later drops it this
    /// count, not `evicted_unread`, is what the drop
    /// settles. Which duplicate was charged is
    /// indistinguishable and does not matter; the two
    /// counts together always split the ring whole.
    evicted_read: FxHashMap<(TextureCacheKey, u64), usize>,
    miss_reasons: TextureMissReasons,
}

impl<T> TextureCache<T> {
    pub(crate) fn new(cap: u64) -> Self {
        Self {
            entries: Vec::new(),
            index: FxHashMap::default(),
            identities: FxHashMap::default(),
            bytes: 0,
            cap,
            clock: 0,
            epoch: 0,
            promotions: 0,
            evictions: 0,
            evicted_ring: VecDeque::new(),
            evicted_unread: FxHashMap::default(),
            evicted_read: FxHashMap::default(),
            miss_reasons: TextureMissReasons::default(),
        }
    }

    /// A new chain is being planned: entries it touches
    /// are its working set and leave the eviction
    /// candidates until a later chain passes them by.
    pub(crate) fn begin_chain(&mut self) {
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
    pub(crate) fn lookup(&mut self, key: TextureCacheKey, source: &Texels) -> Option<(&T, usize)> {
        let index = self.find(key, source)?;
        self.clock += 1;
        self.entries[index].last_used = self.clock;
        self.entries[index].epoch = self.epoch;
        let entry = &self.entries[index];
        Some((&entry.payload, entry.source_len))
    }

    /// Uploads retained so far; see `promotions`.
    pub(crate) fn promotions(&self) -> u64 {
        self.promotions
    }

    /// Cap evictions so far; see `evictions`.
    pub(crate) fn evictions(&self) -> u64 {
        self.evictions
    }

    /// GPU bytes retained against the cap.
    pub(crate) fn bytes(&self) -> u64 {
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
    pub(crate) fn insert(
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
    pub(crate) fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
        self.index.clear();
        self.identities.clear();
        self.forget_evicted();
        self.entries.drain(..).map(|entry| entry.payload).collect()
    }
}

impl<T> TextureCache<T> {
    /// Charge one planner miss to its reason; see
    /// [`TextureMissReasons`]. Called once per counted
    /// miss, never on a speculative lookup.
    pub(crate) fn note_miss(&mut self, key: TextureCacheKey, source: &Texels) {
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
    pub(crate) fn miss_reasons(&self) -> TextureMissReasons {
        self.miss_reasons
    }

    /// Record one cap eviction in the ring a later miss
    /// charges against. An identity-less decode records
    /// nothing: no later miss could name it.
    fn note_evicted(&mut self, key: TextureCacheKey, decode_id: u64) {
        if decode_id != 0 {
            let evicted_id = (key, decode_id);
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
    }

    /// Forget every recorded eviction, charged or not:
    /// the cache drains whole and no miss after it may
    /// charge against an eviction from before.
    fn forget_evicted(&mut self) {
        self.evicted_ring.clear();
        self.evicted_unread.clear();
        self.evicted_read.clear();
    }
}
