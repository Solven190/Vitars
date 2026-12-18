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
//! caller destroys evicted images only after the fence of
//! the last submission that could name them, which the
//! per-scene fence wait in the renderer guarantees.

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
    source: Vec<u8>,
    /// The decode `source` came from, kept alive so its
    /// identity can never be recycled by another decode:
    /// a repeat bind of the same decode hits by identity
    /// instead of comparing the whole texture each scene.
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
    bytes: u64,
    cap: u64,
    clock: u64,
}

impl<T> TextureCache<T> {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
            cap,
            clock: 0,
        }
    }

    /// The entry for `key` holding `source`: identity first,
    /// so an older same-key entry never pays a full byte
    /// compare in front of the decode that names itself, and
    /// bytes only where no identity answers.
    fn find(
        &self,
        key: TextureCacheKey,
        source: &[u8],
        source_id: Option<&Texels>,
    ) -> Option<usize> {
        if let Some(wanted) = source_id
            && let Some(index) = self.entries.iter().position(|entry| {
                entry.key == key
                    && entry
                        .source_id
                        .as_ref()
                        .is_some_and(|held| held.same_decode(wanted))
            })
        {
            return Some(index);
        }
        self.entries
            .iter()
            .position(|entry| entry.key == key && entry.source == source)
    }

    /// The retained payload for `key`, only when its stored
    /// bytes match `source` exactly; a hit counts as used.
    pub(super) fn lookup(
        &mut self,
        key: TextureCacheKey,
        source: &[u8],
        source_id: Option<&Texels>,
    ) -> Option<&T> {
        let index = self.find(key, source, source_id



        )?;
        self.clock += 1;
        self.entries[index].last_used = self.clock;
        Some(&self.entries[index].payload)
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
        source: Vec<u8>,
        source_id: Option<Texels>,
        upload_bytes: u64,
        payload: T,
    ) -> Vec<T> {
        let bytes = upload_bytes.saturating_add(source.len() as u64);
        if bytes > self.cap {
            return vec![payload];
        }
        let mut evicted = Vec::new();
        if let Some(index) = self.find(
            key
                  , &source, source_id.as_ref()


        ) {
            let old = self.entries.remove(index);
            self.bytes -= old.bytes;
            evicted.push(old.payload);
        }
        self.clock += 1;
        self.bytes += bytes;
        self.entries.push(Entry {
            key,
            source,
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
            let old = self.entries.remove(index);
            self.bytes -= old.bytes;
            evicted.push(old.payload);
        }
        evicted
    }

    /// Every retained payload, for the owner to destroy.
    pub(super) fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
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
        assert!(cache.insert(key(1), vec![7; 16], None, 16, "a").is_empty());
        assert_eq!(cache.lookup(key(1), &[7; 16], None), Some(&"a"));
        // Same key, changed pixels: no hit, and the new
        // content is retained beside the old.
        assert_eq!(cache.lookup(key(1), &[8; 16], None), None);
        assert!(cache.insert(key(1), vec![8; 16], None, 16, "b").is_empty());
        assert_eq!(cache.lookup(key(1), &[7; 16], None), Some(&"a"));
        assert_eq!(cache.lookup(key(1), &[8; 16], None), Some(&"b"));
        // Same pixels under another shape: no hit.
        let mut other = key(1);
        other.levels = 3;
        assert_eq!(cache.lookup(other, &[7; 16], None), None);
    }

    #[test]
    fn lookup_hits_by_decode_identity() {
        let mut cache = TextureCache::new(1024);
        let decode = Texels::ready(vec![7; 16]);
        assert!(
            cache
                .insert(key(1), vec![7; 16], Some(decode.clone()), 16, "a")
                .is_empty()
        );
        // The same decode hits by identity; a different
        // decode with changed pixels still misses, and one
        // with the same pixels hits by content.
        assert_eq!(cache.lookup(key(1), &[7; 16], Some(&decode)), Some(&"a"));
        let changed = Texels::ready(vec![8; 16]);
        assert_eq!(cache.lookup(key(1), &[8; 16], Some(&changed)), None);
        let same = Texels::ready(vec![7; 16]);
        assert_eq!(cache.lookup(key(1), &[7; 16], Some(&same)), Some(&"a"));
        // A rebuilt decode carrying the builder identity hits
        // the retained entry without a byte compare, and an
        // older same-key entry never shadows it.
        let first = Texels::lazy_with_id(41, || vec![9; 16]);
        let rebuilt = Texels::lazy_with_id(41, || vec![9; 16]);
        assert!(
            cache
                .insert(key(2), vec![7; 16], None, 16, "old")
                .is_empty()
        );
        assert!(
            cache
                .insert(key(2), vec![9; 16], Some(first), 16, "new")
                .is_empty()
        );
        assert_eq!(cache.lookup(key(2), &[7; 16], Some(&rebuilt)), Some(&"new"));
    }

    #[test]
    fn eviction_is_least_recently_used_under_the_cap() {
        // Each entry counts 32 bytes; the cap holds two.
        let mut cache = TextureCache::new(64);
        assert!(cache.insert(key(1), vec![1; 16], None, 16, 1).is_empty());
        assert!(cache.insert(key(2), vec![2; 16], None, 16, 2).is_empty());
        // Touching the first makes the second the eviction.
        assert_eq!(cache.lookup(key(1), &[1; 16], None), Some(&1));
        assert_eq!(cache.insert(key(3), vec![3; 16], None, 16, 3), vec![2]);
        assert_eq!(cache.lookup(key(2), &[2; 16], None), None);
        assert_eq!(cache.lookup(key(1), &[1; 16], None), Some(&1));
        assert_eq!(cache.lookup(key(3), &[3; 16], None), Some(&3));
    }

    #[test]
    fn oversized_and_replaced_entries_come_back() {
        let mut cache = TextureCache::new(64);
        // Too large for the cap alone: returned unretained.
        assert_eq!(cache.insert(key(1), vec![1; 16], None, 100, 1), vec![1]);
        assert_eq!(cache.lookup(key(1), &[1; 16], None), None);
        // Reinserting the same key and bytes replaces the
        // old payload instead of doubling the accounting.
        assert!(cache.insert(key(2), vec![2; 16], None, 16, 2).is_empty());
        assert_eq!(cache.insert(key(2), vec![2; 16], None, 16, 3), vec![2]);
        assert_eq!(cache.lookup(key(2), &[2; 16], None), Some(&3));
        assert_eq!(cache.drain(), vec![3]);
        assert_eq!(cache.lookup(key(2), &[2; 16], None), None);
    }
}
