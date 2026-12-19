//! Repacked vertices and clamped indices kept across scenes.
//!
//! Planning a draw repacked every guest vertex through the
//! attribute decoder and scanned every index for the clamp,
//! every frame, however static the mesh was. The capture
//! interns a static mesh's vertex snapshot and the builder
//! caches its expanded indices, so both arrive as the same
//! shared allocation frame after frame: identity is the key,
//! and the entry holds the source allocation so its address
//! can never be recycled by another mesh while the entry
//! lives. A changed mesh arrives as a new allocation and
//! repacks fresh. Bounded by a byte cap, cleared wholesale
//! past it; a planned scene copies what it needs into its
//! arena, so clearing never disturbs a live plan.

use super::*;

/// Cap on retained repacked and clamped bytes together.
const VERTEX_CACHE_CAP: usize = 64 << 20;

/// What one repack is a function of besides the source
/// allocation itself: guest stride and, per linked
/// attribute, guest offset, format, component count and
/// surplus fill bits.
#[derive(PartialEq, Eq, Hash)]
struct RepackKey {
    source: usize,
    len: usize,
    stride: u32,
    layout: Vec<(u32, u8, u8, [u32; 4])>,
}

struct RepackEntry {
    source: Arc<[u8]>,
    packed: Arc<[u8]>,
}

/// What one index clamp is a function of besides the source
/// allocation: element width and the vertex count indices
/// clamp against.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
struct ClampKey {
    source: usize,
    len: usize,
    index_u32: bool,
    vertex_count: usize,
}

struct ClampEntry {
    source: Arc<[u8]>,
    clamped: Arc<[u8]>,
    any_clamped: bool,
}

pub(super) struct VertexCache {
    repacked: HashMap<RepackKey, RepackEntry>,
    clamped: HashMap<ClampKey, ClampEntry>,
    bytes: usize,
    hits: u64,
    misses: u64,
}

impl VertexCache {
    pub(super) fn new() -> Self {
        Self {
            repacked: HashMap::new(),
            clamped: HashMap::new(),
            bytes: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Lookup hits and misses over both caches.
    pub(super) fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    fn room(&mut self, adding: usize) {
        if self.bytes + adding > VERTEX_CACHE_CAP {
            self.repacked.clear();
            self.clamped.clear();
            self.bytes = 0;
        }
    }

    /// The repacked vertices for `source` under `layout`,
    /// built by `build` only on a miss.
    pub(super) fn packed(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: Vec<(u32, u8, u8, [u32; 4])>,
        build: impl FnOnce() -> Vec<u8>,
    ) -> Arc<[u8]> {
        let key = RepackKey {
            source: source.as_ptr() as usize,
            len: source.len(),
            stride,
            layout,
        };
        if let Some(entry) = self.repacked.get(&key) {
            debug_assert!(Arc::ptr_eq(&entry.source, source));
            self.hits += 1;
            return entry.packed.clone();
        }
        self.misses += 1;
        let packed: Arc<[u8]> = build().into();
        self.room(packed.len());
        if packed.len() <= VERTEX_CACHE_CAP {
            self.bytes += packed.len();
            self.repacked.insert(
                key,
                RepackEntry {
                    source: source.clone(),
                    packed: packed.clone(),
                },
            );
        }
        packed
    }

    /// The clamped indices for `source`, built by `build`
    /// only on a miss, with whether any index clamped.
    pub(super) fn clamped_indices(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
        build: impl FnOnce() -> (Vec<u8>, bool),
    ) -> (Arc<[u8]>, bool) {
        let key = ClampKey {
            source: source.as_ptr() as usize,
            len: source.len(),
            index_u32,
            vertex_count,
        };
        if let Some(entry) = self.clamped.get(&key) {
            debug_assert!(Arc::ptr_eq(&entry.source, source));
            self.hits += 1;
            return (entry.clamped.clone(), entry.any_clamped);
        }
        self.misses += 1;
        let (clamped, any_clamped) = build();
        let clamped: Arc<[u8]> = clamped.into();
        self.room(clamped.len());
        if clamped.len() <= VERTEX_CACHE_CAP {
            self.bytes += clamped.len();
            self.clamped.insert(
                key,
                ClampEntry {
                    source: source.clone(),
                    clamped: clamped.clone(),
                    any_clamped,
                },
            );
        }
        (clamped, any_clamped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_hits_and_change_misses() {
        let mut cache = VertexCache::new();
        let source: Arc<[u8]> = Arc::from([1u8; 32]);
        let layout = vec![(0, 1, 4, [0; 4])];
        let mut builds = 0;
        let packed = cache.packed(&source, 32, layout.clone(), || {
            builds += 1;
            vec![9; 16]
        });
        assert_eq!(&*packed, &[9; 16]);
        // Same allocation and layout: no rebuild.
        let again = cache.packed(&source, 32, layout.clone(), || {
            builds += 1;
            vec![3; 16]
        });
        assert_eq!(&*again, &[9; 16]);
        assert_eq!(builds, 1);
        // Another allocation with the same bytes is another
        // mesh until proven otherwise: it rebuilds.
        let other: Arc<[u8]> = Arc::from([1u8; 32]);
        let rebuilt = cache.packed(&other, 32, layout, || {
            builds += 1;
            vec![3; 16]
        });
        assert_eq!(&*rebuilt, &[3; 16]);
        assert_eq!(builds, 2);

        let indices: Arc<[u8]> = Arc::from([0u8, 0, 5, 0]);
        let (clamped, any) = cache.clamped_indices(&indices, false, 4, || (vec![0, 0, 4, 0], true));
        assert_eq!(&*clamped, &[0, 0, 4, 0]);
        assert!(any);
        // A different vertex count is a different clamp.
        let (_, any) = cache.clamped_indices(&indices, false, 8, || (vec![0, 0, 5, 0], false));
        assert!(!any);
    }
}
