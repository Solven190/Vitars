//! Retained texture images kept across scenes.
//!
//! A scene used to create, upload and destroy every texture
//! image it sampled, so a frame paid the full texture set's
//! allocation and transfer again however little changed.
//! Uploaded images now stay here, keyed by the texture
//! identity and shape and verified against the decoded
//! level-0 bytes before reuse, so a changed texture under
//! the same identity uploads fresh instead of sampling stale
//! pixels. Entries rest in shader-read-only layout. Eviction
//! is least-recently-used under a byte cap counting both the
//! uploaded image bytes and the verification copy; the
//! caller destroys evicted images only after the drain
//! that proves no submission still names them, holding
//! them in the graveyard until then.

use super::*;

/// Cap on retained texture bytes, image and verification
/// copy together.
pub(super) const TEXTURE_CACHE_CAP_BYTES: u64 = 256 * 1024 * 1024;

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
    /// The decode this image uploaded, kept alive so its
    /// identity can never be recycled by another decode:
    /// a repeat bind of the same decode hits by identity
    /// instead of comparing the whole texture each scene,
    /// and its resident bytes answer the content compare
    /// a different decode owes, so no second copy of
    /// level 0 is retained beside the handle.
    source_id: Option<Texels>,
    bytes: u64,
    last_used: u64,
    payload: T,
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
    /// Uploads retained here, cumulative: the promotions
    /// a chain paid an upload for, differenced per chain.
    promotions: u64,
    /// Entries the byte cap evicted, cumulative. A chain
    /// whose misses match its evictions is thrashing a
    /// working set past the cap; a chain whose misses
    /// evict nothing is meeting genuinely new contents.
    /// The two read identically in the miss count alone.
    evictions: u64,
}

impl<T> TextureCache<T> {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            entries: Vec::new(),
            index: std::collections::HashMap::new(),
            bytes: 0,
            cap,
            clock: 0,
            promotions: 0,
            evictions: 0,
        }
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
        if let Some(&index) = slots.iter().rev().find(|&&index| {
            self.entries[index]
                .source_id
                .as_ref()
                .is_some_and(|held| held.same_decode(source))
        }) {
            return Some(index);
        }
        let bytes: &[u8] = source;
        slots.iter().rev().copied().find(|&index| {
            self.entries[index]
                .source_id
                .as_ref()
                .and_then(Texels::resident_bytes)
                .is_some_and(|held| !held.is_empty() && held == bytes)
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
    /// its bytes match exactly; a hit counts as used,
    /// never forces a lazy decode the identity already
    /// answers, and the held length lets a caller judge
    /// its shape without reading that decode.
    /// caller can judge its shape against the held bytes
    /// without reading a lazy decode the identity hit
    /// already answered.
    pub(super) fn lookup(
        &mut self,
        key: TextureCacheKey,
        source: &Texels,
    ) -> Option<(&T, usize)> {
        let index = self.find(key, source)?;
        self.clock += 1;
        self.entries[index].last_used = self.clock;
        let entry = &self.entries[index];
        Some((&entry.payload, entry.source_len))
    }

    /// Uploads retained so far; see `promotions`.
    pub(super) fn promotions(&self) -> u64 {
        self.promotions
    }

    /// Cap evictions so far; see `evictions`.
    pub(super) fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Bytes retained against the cap, image and
    /// verification copy together.
    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Retain one uploaded texture, returning the payloads
    /// evicted to stay under the cap for the caller to
    /// destroy. A texture too large for the cap alone comes
    /// back in that list unretained. A different texture
    /// under the same key is kept beside the old one, so a
    /// title flipping between two contents hits both.
    pub(super) fn insert(
        &mut self,
        key: TextureCacheKey,
        source_len: usize,
        source_id: Option<Texels>,
        upload_bytes: u64,
        payload: T,
    ) -> Vec<T> {
        let bytes = upload_bytes.saturating_add(source_len as u64);
        if bytes > self.cap {
            return vec![payload];
        }
        let mut evicted = Vec::new();
        // The upload already materialised these bytes, so
        // the replace check compares the resident decodes
        // directly, forcing neither.
        let slots = self.index.get(&key).cloned().unwrap_or_default();
        let replaced = slots
            .iter()
            .copied()
            .find(|&index| {
                match (&self.entries[index].source_id, &source_id) {
                    (Some(held), Some(wanted)) => held.same_decode(wanted),
                    _ => false,
                }
            })
            .or_else(|| {
                let wanted = source_id.as_ref().and_then(Texels::resident_bytes);
                slots.iter().copied().find(|&index| {
                    let held = self.entries[index]
                        .source_id
                        .as_ref()
                        .and_then(Texels::resident_bytes);
                    matches!((held, wanted), (Some(held), Some(wanted))
                        if !held.is_empty() && held == wanted)
                })
            });
        if let Some(index) = replaced {
            let old = self.remove_entry(index);
            self.bytes -= old.bytes;
            evicted.push(old.payload);
        }
        self.clock += 1;
        self.promotions += 1;
        self.bytes += bytes;
        self.index
            .entry(key)
            .or_default()
            .push(self.entries.len());
        self.entries.push(Entry {
            key,
            source_len,
            source_id,
            bytes,
            last_used: self.clock,
            payload,
        });
        while self.bytes > self.cap {
            // The entry just inserted is the most recent and
            // fits the cap alone, so the least recent is
            // always another entry here.
            let index = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(index, _)| index)
                .expect("bytes over the cap means an entry exists");
            let old = self.remove_entry(index);
            self.bytes -= old.bytes;
            self.evictions += 1;
            evicted.push(old.payload);
        }
        evicted
    }

    /// Every retained payload, for the owner to destroy.
    pub(super) fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
        self.index.clear();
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
        let mut cache = TextureCache::new(1024);
        assert!(cache.insert(key(1), 16, Some(Texels::ready(vec![7; 16])), 16, "a").is_empty());
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![7; 16])), Some((&"a", 16)));
        // Same key, changed pixels: no hit, and the new
        // content is retained beside the old.
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![8; 16])), None);
        assert!(cache.insert(key(1), 16, Some(Texels::ready(vec![8; 16])), 16, "b").is_empty());
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![7; 16])), Some((&"a", 16)));
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![8; 16])), Some((&"b", 16)));
        // Same pixels under another shape: no hit.
        let mut other = key(1);
        other.levels = 3;
        assert_eq!(cache.lookup(other, &Texels::ready(vec![7; 16])), None);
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
        assert!(
            cache
                .insert(key(2), 16, Some(first), 16, "new")
                .is_empty()
        );
        assert_eq!(cache.lookup(key(2), &rebuilt), Some((&"new", 16)));
    }

    #[test]
    fn identity_hit_never_forces_the_lazy_decode() {
        let mut cache = TextureCache::new(1024);
        let first = Texels::lazy_with_id(77, || vec![9; 16]);
        assert!(
            cache
                .insert(key(1), 16, Some(first), 16, "a")
                .is_empty()
        );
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
        // Each entry counts 32 bytes; the cap holds two.
        let mut cache = TextureCache::new(64);
        assert!(cache.insert(key(1), 16, Some(Texels::ready(vec![1; 16])), 16, 1).is_empty());
        assert!(cache.insert(key(2), 16, Some(Texels::ready(vec![2; 16])), 16, 2).is_empty());
        // Touching the first makes the second the eviction.
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![1; 16])), Some((&1, 16)));
        assert_eq!(cache.insert(key(3), 16, Some(Texels::ready(vec![3; 16])), 16, 3), vec![2]);
        assert_eq!(cache.evictions(), 1, "the cap eviction is counted");
        assert_eq!(cache.bytes(), 64, "held bytes sit at the cap");
        assert_eq!(cache.lookup(key(2), &Texels::ready(vec![2; 16])), None);
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![1; 16])), Some((&1, 16)));
        assert_eq!(cache.lookup(key(3), &Texels::ready(vec![3; 16])), Some((&3, 16)));
    }

    #[test]
    fn same_key_contents_survive_removal_of_the_earliest() {
        let mut cache = TextureCache::new(1024);
        assert!(cache.insert(key(1), 16, Some(Texels::ready(vec![1; 16])), 16, "a").is_empty());
        assert!(cache.insert(key(2), 16, Some(Texels::ready(vec![9; 16])), 16, "x").is_empty());
        assert!(cache.insert(key(1), 16, Some(Texels::ready(vec![2; 16])), 16, "b").is_empty());
        assert!(cache.insert(key(1), 16, Some(Texels::ready(vec![3; 16])), 16, "c").is_empty());
        // Replacing the earliest same-key content removes
        // index 0; the later contents must stay reachable.
        assert_eq!(
            cache.insert(key(1), 16, Some(Texels::ready(vec![1; 16])), 16, "a2"),
            vec!["a"]
        );
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![2; 16])), Some((&"b", 16)));
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![3; 16])), Some((&"c", 16)));
        assert_eq!(cache.lookup(key(2), &Texels::ready(vec![9; 16])), Some((&"x", 16)));
    }

    #[test]
    fn oversized_and_replaced_entries_come_back() {
        let mut cache = TextureCache::new(64);
        // Too large for the cap alone: returned unretained.
        assert_eq!(cache.insert(key(1), 16, Some(Texels::ready(vec![1; 16])), 100, 1), vec![1]);
        assert_eq!(cache.lookup(key(1), &Texels::ready(vec![1; 16])), None);
        // Reinserting the same key and bytes replaces the
        // old payload instead of doubling the accounting.
        assert!(cache.insert(key(2), 16, Some(Texels::ready(vec![2; 16])), 16, 2).is_empty());
        assert_eq!(cache.insert(key(2), 16, Some(Texels::ready(vec![2; 16])), 16, 3), vec![2]);
        assert_eq!(cache.lookup(key(2), &Texels::ready(vec![2; 16])), Some((&3, 16)));
        assert_eq!(cache.drain(), vec![3]);
        assert_eq!(cache.lookup(key(2), &Texels::ready(vec![2; 16])), None);
    }
}
