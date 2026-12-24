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
//! arena, so clearing never disturbs a live plan. A blob
//! sighted again is uploaded once into its own resident
//! buffer and bound from there ever after: static geometry
//! then crosses neither the planning arena nor the mapped
//! copy a chain, however many passes redraw it. Clearing
//! retires resident buffers instead of destroying them,
//! because a submitted scene may still name one; the owner
//! destroys the retired set once the chain that could name
//! them has drained.
//!
//! Identity is probed first. A first sighting is not
//! inserted: dynamic geometry arrives as a new allocation
//! every frame, and inserting it only copied the repack
//! through a temporary and an owned blob into the arena
//! while evicting static entries. The planner writes a
//! first sighting straight into its arena reservation and
//! notes the sighting weakly, pinning nothing; a second
//! sighting of the same allocation proves the blob static
//! enough to build and insert, and the next hit promotes
//! it resident as before.

use std::sync::Weak;

use super::*;

/// Cap on retained repacked and clamped bytes together.
pub(super) const VERTEX_CACHE_CAP: usize = 64 << 20;

/// Sightings noted before the set clears wholesale: a
/// dynamic title names a new allocation a frame, and the
/// weak notes must not grow with its history.
const SEEN_CAP: usize = 16384;

/// What one repack is a function of besides the source
/// allocation and stride, per linked attribute.
/// One attribute's geometry-cache spelling: guest offset,
/// guest format, guest components, surplus fill bits and
/// the packed format the row fetches it with. The packed
/// format stands in the key because the packed bytes are
/// its function: a device that cannot fetch a format
/// repacks the lane, and its bytes must never answer a
/// draw planned native, or the reverse.
pub(super) type LayoutKey = Vec<(u32, u8, u8, [u32; 4], u32)>;

/// Cap on resident geometry bytes, and on resident buffers:
/// past either, geometry keeps the arena path it always had.
const GPU_GEOMETRY_CAP: usize = 64 << 20;
// Blob count, not bytes, was the binding cap on the
// logged gameplay chain: 8007 KB resident of the 64 MB
// byte cap, yet 3660 KB of arena geometry a chain
// because the 1024 buffers were spent on earlier
// scenes. 4096 small buffers stay well inside driver
// allocation limits while covering a full scene set.
const GPU_GEOMETRY_BLOBS: usize = 4096;

/// One geometry blob uploaded once and bound from its own
/// buffer ever after.
#[derive(Clone, Copy)]
struct GpuBlob {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    len: usize,
}

impl GpuBlob {
    fn destroy(&self, device: &ash::Device) {
        // SAFETY: the owner drained or idled every submission
        // that could name this buffer first, and both handles
        // were created together by `upload_blob`.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Upload `bytes` plus `tail_zero` zeroed bytes into a fresh
/// host-visible buffer of `usage`, or `None` where creation
/// or mapping failed and the arena path must serve instead.
/// The tail is the zero vertex a clamped index fetches, laid
/// out after the packed vertices exactly as the arena laid
/// it, so a resident draw needs no arena append.
fn upload_blob(
    device: &Device,
    bytes: &[u8],
    tail_zero: usize,
    usage: vk::BufferUsageFlags,
) -> Option<GpuBlob> {
    let size = bytes.len().checked_add(tail_zero)?;
    if size == 0 {
        return None;
    }
    let (buffer, memory) = host_buffer(device, size as u64, usage).ok()?;
    // SAFETY: the memory is host-visible and coherent, sized
    // `size`, and nothing else maps or submits it yet.
    let mapped = unsafe {
        device
            .handle()
            .map_memory(memory, 0, size as u64, vk::MemoryMapFlags::empty())
    };
    let mapped = match mapped {
        Ok(mapped) => mapped as *mut u8,
        Err(_) => {
            // SAFETY: the buffer was never submitted.
            unsafe {
                device.handle().destroy_buffer(buffer, None);
                device.handle().free_memory(memory, None);
            }
            return None;
        }
    };
    // SAFETY: the mapping covers `size` bytes, `bytes` fits
    // its head and the tail zeroing stays inside it.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped, bytes.len());
        std::ptr::write_bytes(mapped.add(bytes.len()), 0, tail_zero);
        device.handle().unmap_memory(memory);
    }
    Some(GpuBlob {
        buffer,
        memory,
        len: size,
    })
}

/// What one repack is a function of besides the source
/// allocation itself: guest stride and, per linked
/// attribute, guest offset, format, component count and
/// surplus fill bits.
#[derive(PartialEq, Eq, Hash, Clone)]
pub(super) struct RepackKey {
    source: usize,
    len: usize,
    stride: u32,
    layout: LayoutKey,
}

impl RepackKey {
    pub(super) fn new(source: &Arc<[u8]>, stride: u32, layout: LayoutKey) -> Self {
        Self {
            source: source.as_ptr() as usize,
            len: source.len(),
            stride,
            layout,
        }
    }
}

struct RepackEntry {
    source: Arc<[u8]>,
    packed: Arc<[u8]>,
    gpu: Option<GpuBlob>,
    gpu_failed: bool,
}

/// What one index clamp is a function of besides the source
/// allocation: element width and the vertex count indices
/// clamp against.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
pub(super) struct ClampKey {
    source: usize,
    len: usize,
    index_u32: bool,
    vertex_count: usize,
}

impl ClampKey {
    pub(super) fn new(source: &Arc<[u8]>, index_u32: bool, vertex_count: usize) -> Self {
        Self {
            source: source.as_ptr() as usize,
            len: source.len(),
            index_u32,
            vertex_count,
        }
    }
}

/// A probe of the repack cache: a hit carries the held
/// blob and its resident buffer where one stands, a miss
/// hands the layout list back for the planner's own
/// sighting, insert or direct arena write.
pub(super) enum PackedProbe {
    Hit {
        packed: Arc<[u8]>,
        buffer: Option<vk::Buffer>,
        layout: LayoutKey,
    },
    Miss {
        layout: LayoutKey,
    },
}

/// A probe of the clamp cache, as [`PackedProbe`].
pub(super) enum ClampedProbe {
    Hit {
        clamped: Arc<[u8]>,
        any_clamped: bool,
        buffer: Option<vk::Buffer>,
    },
    Miss,
}

struct ClampEntry {
    source: Arc<[u8]>,
    clamped: Arc<[u8]>,
    any_clamped: bool,
    gpu: Option<GpuBlob>,
    gpu_failed: bool,
}

pub(super) struct VertexCache {
    repacked: HashMap<RepackKey, RepackEntry>,
    clamped: HashMap<ClampKey, ClampEntry>,
    /// First sightings awaiting a second, weakly: the
    /// note pins no snapshot, and a dead note whose
    /// address a new allocation recycled reads as the
    /// first sighting it is.
    seen_packed: HashMap<RepackKey, Weak<[u8]>>,
    seen_clamped: HashMap<ClampKey, Weak<[u8]>>,
    bytes: usize,
    hits: u64,
    misses: u64,
    /// Resident buffers a clear retired: destroyed by the
    /// owner once no submission can name them.
    retired: Vec<GpuBlob>,
    gpu_bytes: usize,
    gpu_blobs: usize,
}

impl VertexCache {
    pub(super) fn new() -> Self {
        Self {
            repacked: HashMap::new(),
            clamped: HashMap::new(),
            seen_packed: HashMap::new(),
            seen_clamped: HashMap::new(),
            bytes: 0,
            hits: 0,
            misses: 0,
            retired: Vec::new(),
            gpu_bytes: 0,
            gpu_blobs: 0,
        }
    }

    /// Lookup hits and misses over both caches.
    pub(super) fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    /// Resident geometry bytes currently held.
    pub(super) fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    fn room(&mut self, adding: usize) {
        if self.bytes + adding > VERTEX_CACHE_CAP {
            // A submitted scene may still name a resident
            // buffer, so clearing retires them for the owner
            // to destroy after the chain drains.
            for (_, entry) in self.repacked.drain() {
                if let Some(blob) = entry.gpu {
                    self.retired.push(blob);
                }
            }
            for (_, entry) in self.clamped.drain() {
                if let Some(blob) = entry.gpu {
                    self.retired.push(blob);
                }
            }
            self.bytes = 0;
            self.gpu_bytes = 0;
            self.gpu_blobs = 0;
        }
    }

    /// Destroy every retired resident buffer. The owner
    /// calls this only where the previous chain has drained,
    /// so nothing submitted can still name one.
    pub(super) fn destroy_retired(&mut self, device: &ash::Device) {
        for blob in self.retired.drain(..) {
            blob.destroy(device);
        }
    }

    /// Destroy every resident buffer, retired and held. The
    /// owner idled the device first.
    pub(super) fn destroy_all(&mut self, device: &ash::Device) {
        self.seen_packed.clear();
        self.seen_clamped.clear();
        self.destroy_retired(device);
        for (_, entry) in self.repacked.drain() {
            if let Some(blob) = entry.gpu {
                blob.destroy(device);
            }
        }
        for (_, entry) in self.clamped.drain() {
            if let Some(blob) = entry.gpu {
                blob.destroy(device);
            }
        }
        self.gpu_bytes = 0;
        self.gpu_blobs = 0;
    }

    /// Whether a blob sighted again may go resident: dynamic
    /// geometry arrives as a new allocation and misses, so
    /// only a hit proves the blob static enough to upload.
    fn may_promote(&self, was_hit: bool, len: usize) -> bool {
        was_hit
            && self.gpu_blobs < GPU_GEOMETRY_BLOBS
            && self.gpu_bytes + len <= GPU_GEOMETRY_CAP
    }

    /// The held repack for `source` under `layout`, where
    /// one stands: the blob, a lookup-valid key where
    /// promotion may still need one, and the resident
    /// state. The layout list returns cleared for reuse
    /// where the cache did not spend it keeping that key
    /// whole, and intact on a miss for the planner.
    fn lookup_packed(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: LayoutKey,
    ) -> (
        Option<(Arc<[u8]>, Option<RepackKey>, Option<vk::Buffer>, bool)>,
        LayoutKey,
    ) {
        let mut key = RepackKey::new(source, stride, layout);
        let Some(entry) = self.repacked.get(&key) else {
            self.misses += 1;
            return (None, std::mem::take(&mut key.layout));
        };
        debug_assert!(Arc::ptr_eq(&entry.source, source));
        self.hits += 1;
        let packed = entry.packed.clone();
        let buffer = entry.gpu.map(|blob| blob.buffer);
        if buffer.is_some() || entry.gpu_failed {
            // Settled resident state: no promotion lookup
            // follows, so the layout recycles.
            let mut layout = std::mem::take(&mut key.layout);
            layout.clear();
            (Some((packed, None, buffer, entry.gpu_failed)), layout)
        } else {
            // Promotable: the key stays whole for the
            // promotion store, and the layout list is
            // spent with it, once a blob.
            (Some((packed, Some(key), buffer, false)), Vec::new())
        }
    }

    /// Probe the repack cache by identity, promoting a
    /// hit resident where it may: `tail_zero` zeroed bytes
    /// follow the vertices in the upload for the zero
    /// vertex a clamped index fetches. A miss builds and
    /// inserts nothing; the planner notes the sighting
    /// and writes the arena, or inserts on a second
    /// sighting through `insert_packed`.
    pub(super) fn probe_packed(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        stride: u32,
        tail_zero: usize,
        layout: LayoutKey,
    ) -> PackedProbe {
        let (hit, layout) = self.lookup_packed(source, stride, layout);
        let Some((packed, key, buffer, gpu_failed)) = hit else {
            return PackedProbe::Miss { layout };
        };
        if buffer.is_some() || gpu_failed {
            return PackedProbe::Hit {
                packed,
                buffer,
                layout,
            };
        }
        if !self.may_promote(true, packed.len() + tail_zero) {
            // A cap refusal is not a failure: room may
            // free when the cache clears, so the blob
            // stays promotable instead of arena-bound
            // for the cache's whole life. Its layout list
            // was spent keeping the promotion key whole;
            // the next sighting allocates its own.
            return PackedProbe::Hit {
                packed,
                buffer: None,
                layout,
            };
        }
        let key = key.expect("a promotable hit keeps its key");
        // Promotion happens once a blob; only it pays a
        // second lookup, to store the buffer it made.
        let blob = upload_blob(
            device,
            &packed,
            tail_zero,
            vk::BufferUsageFlags::VERTEX_BUFFER,
        );
        match blob {
            Some(blob) => {
                self.gpu_bytes += blob.len;
                self.gpu_blobs += 1;
                if let Some(entry) = self.repacked.get_mut(&key) {
                    entry.gpu = Some(blob);
                } else {
                    // The entry left the cache under the
                    // upload; retire the buffer rather than
                    // lose it.
                    self.retired.push(blob);
                }
                PackedProbe::Hit {
                    packed,
                    buffer: Some(blob.buffer),
                    layout,
                }
            }
            None => {
                if let Some(entry) = self.repacked.get_mut(&key) {
                    entry.gpu_failed = true;
                }
                PackedProbe::Hit {
                    packed,
                    buffer: None,
                    layout,
                }
            }
        }
    }

    /// Note one repack sighting the cache missed, and
    /// whether it is the second: the first is noted
    /// weakly and the planner writes its arena direct,
    /// the second consumes the note and the planner
    /// builds and inserts. A note whose allocation died
    /// is a first sighting again, however its address
    /// recycled.
    pub(super) fn note_packed_sighting(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: &LayoutKey,
    ) -> bool {
        let key = RepackKey::new(source, stride, layout.clone());
        if let Some(seen) = self.seen_packed.get(&key) {
            if seen
                .upgrade()
                .is_some_and(|held| Arc::ptr_eq(&held, source))
            {
                self.seen_packed.remove(&key);
                return true;
            }
            self.seen_packed.insert(key, Arc::downgrade(source));
            return false;
        }
        self.seen_room();
        self.seen_packed.insert(key, Arc::downgrade(source));
        false
    }

    /// Insert a built repack on its second sighting,
    /// returning the held blob and the layout list
    /// cleared for reuse. Past the byte cap nothing is
    /// held and the blob rides the arena alone, as a
    /// first sighting would have written it.
    pub(super) fn insert_packed(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: LayoutKey,
        packed: Vec<u8>,
    ) -> (Arc<[u8]>, LayoutKey) {
        let packed: Arc<[u8]> = packed.into();
        self.room(packed.len());
        if packed.len() > VERTEX_CACHE_CAP {
            let mut layout = layout;
            layout.clear();
            return (packed, layout);
        }
        self.bytes += packed.len();
        // The cache keeps the layout; a clone rides back
        // as the caller's spare, on an insert only.
        let mut spare = layout.clone();
        spare.clear();
        self.repacked.insert(
            RepackKey::new(source, stride, layout),
            RepackEntry {
                source: source.clone(),
                packed: packed.clone(),
                gpu: None,
                gpu_failed: false,
            },
        );
        (packed, spare)
    }

    /// Room for one more sighting note, clearing both
    /// sets wholesale past the cap.
    fn seen_room(&mut self) {
        if self.seen_packed.len() + self.seen_clamped.len() >= SEEN_CAP {
            self.seen_packed.clear();
            self.seen_clamped.clear();
        }
    }

    /// The held clamp for `source`, where one stands:
    /// the blob, whether any index clamped, its key and
    /// the resident state.
    fn lookup_clamped(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> Option<(Arc<[u8]>, bool, ClampKey, Option<vk::Buffer>, bool)> {
        let key = ClampKey::new(source, index_u32, vertex_count);
        let Some(entry) = self.clamped.get(&key) else {
            self.misses += 1;
            return None;
        };
        debug_assert!(Arc::ptr_eq(&entry.source, source));
        self.hits += 1;
        Some((
            entry.clamped.clone(),
            entry.any_clamped,
            key,
            entry.gpu.map(|blob| blob.buffer),
            entry.gpu_failed,
        ))
    }

    /// Probe the clamp cache by identity, promoting a
    /// hit resident where it may. A miss builds and
    /// inserts nothing, as `probe_packed`.
    pub(super) fn probe_clamped(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> ClampedProbe {
        let Some((clamped, any_clamped, key, buffer, gpu_failed)) =
            self.lookup_clamped(source, index_u32, vertex_count)
        else {
            return ClampedProbe::Miss;
        };
        if buffer.is_some() || gpu_failed || !self.may_promote(true, clamped.len()) {
            // Settled, failed, or a cap refusal that is
            // not a failure: see probe_packed.
            return ClampedProbe::Hit {
                clamped,
                any_clamped,
                buffer,
            };
        }
        match upload_blob(device, &clamped, 0, vk::BufferUsageFlags::INDEX_BUFFER) {
            Some(blob) => {
                self.gpu_bytes += blob.len;
                self.gpu_blobs += 1;
                if let Some(entry) = self.clamped.get_mut(&key) {
                    entry.gpu = Some(blob);
                } else {
                    self.retired.push(blob);
                }
                ClampedProbe::Hit {
                    clamped,
                    any_clamped,
                    buffer: Some(blob.buffer),
                }
            }
            None => {
                if let Some(entry) = self.clamped.get_mut(&key) {
                    entry.gpu_failed = true;
                }
                ClampedProbe::Hit {
                    clamped,
                    any_clamped,
                    buffer: None,
                }
            }
        }
    }

    /// Note one clamp sighting the cache missed, and
    /// whether it is the second, as
    /// `note_packed_sighting`.
    pub(super) fn note_clamped_sighting(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> bool {
        let key = ClampKey::new(source, index_u32, vertex_count);
        if let Some(seen) = self.seen_clamped.get(&key) {
            if seen
                .upgrade()
                .is_some_and(|held| Arc::ptr_eq(&held, source))
            {
                self.seen_clamped.remove(&key);
                return true;
            }
            self.seen_clamped.insert(key, Arc::downgrade(source));
            return false;
        }
        self.seen_room();
        self.seen_clamped.insert(key, Arc::downgrade(source));
        false
    }

    /// Insert a built clamp on its second sighting,
    /// returning the held blob. Past the byte cap
    /// nothing is held, as `insert_packed`.
    pub(super) fn insert_clamped(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
        clamped: Vec<u8>,
        any_clamped: bool,
    ) -> Arc<[u8]> {
        let clamped: Arc<[u8]> = clamped.into();
        self.room(clamped.len());
        if clamped.len() <= VERTEX_CACHE_CAP {
            self.bytes += clamped.len();
            self.clamped.insert(
                ClampKey::new(source, index_u32, vertex_count),
                ClampEntry {
                    source: source.clone(),
                    clamped: clamped.clone(),
                    any_clamped,
                    gpu: None,
                    gpu_failed: false,
                },
            );
        }
        clamped
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Handle as _;

    use super::*;

    #[test]
    fn identity_hits_and_change_misses() {
        let mut cache = VertexCache::new();
        let source: Arc<[u8]> = Arc::from([1u8; 32]);
        let layout = vec![(0, 1, 4, [0; 4], 44)];
        // A first sighting misses and inserts nothing:
        // the layout returns intact for the arena write.
        let (hit, returned) = cache.lookup_packed(&source, 32, layout.clone());
        assert!(hit.is_none());
        assert_eq!(returned, layout);
        assert!(!cache.note_packed_sighting(&source, 32, &layout));
        // The second sighting consumes the note and the
        // built blob inserts.
        assert!(cache.note_packed_sighting(&source, 32, &layout));
        let (packed, spare) =
            cache.insert_packed(&source, 32, layout.clone(), vec![9; 16]);
        assert_eq!(&*packed, &[9; 16]);
        assert!(spare.is_empty());
        // Same allocation and layout: a hit, the resident
        // state rides the one lookup, and a promotable
        // hit spends its layout keeping the promotion
        // key whole.
        let (hit, returned) = cache.lookup_packed(&source, 32, layout.clone());
        let (again, key, buffer, failed) = hit.expect("identity hit");
        assert_eq!(&*again, &[9; 16]);
        assert!(key.is_some() && buffer.is_none() && !failed);
        assert!(returned.is_empty());
        // Once the entry settles, a hit returns the
        // layout list cleared in its own allocation.
        cache
            .repacked
            .values_mut()
            .next()
            .expect("entry held")
            .gpu_failed = true;
        let probe = layout.clone();
        let probe_ptr = probe.as_ptr();
        let (hit, returned) = cache.lookup_packed(&source, 32, probe);
        let (_, key, _, failed) = hit.expect("settled hit");
        assert!(key.is_none() && failed);
        assert!(returned.is_empty());
        assert_eq!(returned.as_ptr(), probe_ptr);
        // The same allocation under another packed
        // spelling is another packed blob: bytes packed
        // native must never answer a repacked draw.
        let respelled = vec![(0, 1, 4, [0; 4], 37)];
        let (hit, _) = cache.lookup_packed(&source, 32, respelled);
        assert!(hit.is_none(), "packed spelling divides the cache");
        // Another allocation with the same bytes is
        // another mesh until proven otherwise: it misses,
        // and its first sighting is its own.
        let other: Arc<[u8]> = Arc::from([1u8; 32]);
        let (hit, _) = cache.lookup_packed(&other, 32, layout.clone());
        assert!(hit.is_none());
        assert!(!cache.note_packed_sighting(&other, 32, &layout));

        let indices: Arc<[u8]> = Arc::from([0u8, 0, 5, 0]);
        assert!(cache.lookup_clamped(&indices, false, 4).is_none());
        assert!(!cache.note_clamped_sighting(&indices, false, 4));
        assert!(cache.note_clamped_sighting(&indices, false, 4));
        let clamped = cache.insert_clamped(&indices, false, 4, vec![0, 0, 4, 0], true);
        assert_eq!(&*clamped, &[0, 0, 4, 0]);
        let (again, any, _, _, _) =
            cache.lookup_clamped(&indices, false, 4).expect("clamp hit");
        assert_eq!(&*again, &[0, 0, 4, 0]);
        assert!(any);
        // A different vertex count is a different clamp,
        // sighted on its own.
        assert!(cache.lookup_clamped(&indices, false, 8).is_none());
        assert!(!cache.note_clamped_sighting(&indices, false, 8));
    }

    #[test]
    fn a_dead_sighting_note_never_proves_a_recycled_address() {
        let mut cache = VertexCache::new();
        let layout = vec![(0, 1, 4, [0; 4], 44)];
        let source: Arc<[u8]> = Arc::from([1u8; 32]);
        // A note left by an allocation that died, under
        // the address a live one now holds: the live
        // blob's first sighting must not read as its
        // second, or dynamic geometry would insert on
        // an address collision alone.
        let dead: Arc<[u8]> = Arc::from([2u8; 32]);
        cache.seen_packed.insert(
            RepackKey::new(&source, 32, layout.clone()),
            Arc::downgrade(&dead),
        );
        drop(dead);
        assert!(!cache.note_packed_sighting(&source, 32, &layout));
        // The note now names the live allocation, so its
        // next sighting is genuinely the second.
        assert!(cache.note_packed_sighting(&source, 32, &layout));
        // A consumed note starts over: a blob evicted
        // after inserting is sighted afresh, not
        // reinserted on its first return.
        assert!(!cache.note_packed_sighting(&source, 32, &layout));
    }

    #[test]
    fn clearing_retires_resident_buffers_instead_of_dropping_them() {
        let mut cache = VertexCache::new();
        let source: Arc<[u8]> = Arc::from([1u8; 32]);
        let layout = vec![(0, 1, 4, [0; 4], 44)];
        let _ = cache.insert_packed(&source, 32, layout.clone(), vec![9; 16]);
        let key = RepackKey::new(&source, 32, layout);
        // A resident buffer under a fabricated handle: the
        // clear must retire it, never destroy or lose it,
        // because a submitted scene may still name it.
        let entry = cache.repacked.get_mut(&key).expect("entry held");
        entry.gpu = Some(GpuBlob {
            buffer: vk::Buffer::from_raw(7),
            memory: vk::DeviceMemory::from_raw(9),
            len: 16,
        });
        cache.gpu_bytes = 16;
        cache.gpu_blobs = 1;
        cache.room(VERTEX_CACHE_CAP);
        assert!(cache.repacked.is_empty());
        assert_eq!(cache.retired.len(), 1);
        assert_eq!(cache.retired[0].buffer, vk::Buffer::from_raw(7));
        assert_eq!(cache.gpu_bytes(), 0);
        // Promotion needs a hit: a first sighting never
        // uploads, however small.
        assert!(!cache.may_promote(false, 16));
        assert!(cache.may_promote(true, 16));
        // The logged gameplay chain held 8007 KB resident
        // yet arena-copied 3660 KB a chain: the old 1024
        // blob cap, not the byte cap, refused promotion.
        cache.gpu_blobs = 1024;
        cache.gpu_bytes = 8007 * 1024;
        assert!(cache.may_promote(true, 3660 * 1024));
    }
}
