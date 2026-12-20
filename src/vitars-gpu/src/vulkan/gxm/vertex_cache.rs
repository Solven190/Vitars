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

use super::*;

/// Cap on retained repacked and clamped bytes together.
const VERTEX_CACHE_CAP: usize = 64 << 20;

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
struct RepackKey {
    source: usize,
    len: usize,
    stride: u32,
    layout: Vec<(u32, u8, u8, [u32; 4])>,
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
    gpu: Option<GpuBlob>,
    gpu_failed: bool,
}

pub(super) struct VertexCache {
    repacked: HashMap<RepackKey, RepackEntry>,
    clamped: HashMap<ClampKey, ClampEntry>,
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

    /// The repacked vertices for `source` under `layout`,
    /// built by `build` only on a miss, with whether the
    /// lookup hit and the key it settled under.
    fn lookup_packed(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: Vec<(u32, u8, u8, [u32; 4])>,
        build: impl FnOnce() -> Vec<u8>,
    ) -> (Arc<[u8]>, RepackKey, bool) {
        let key = RepackKey {
            source: source.as_ptr() as usize,
            len: source.len(),
            stride,
            layout,
        };
        if let Some(entry) = self.repacked.get(&key) {
            debug_assert!(Arc::ptr_eq(&entry.source, source));
            self.hits += 1;
            return (entry.packed.clone(), key, true);
        }
        self.misses += 1;
        let packed: Arc<[u8]> = build().into();
        self.room(packed.len());
        if packed.len() <= VERTEX_CACHE_CAP {
            self.bytes += packed.len();
            self.repacked.insert(
                RepackKey {
                    source: key.source,
                    len: key.len,
                    stride: key.stride,
                    layout: key.layout.clone(),
                },
                RepackEntry {
                    source: source.clone(),
                    packed: packed.clone(),
                    gpu: None,
                    gpu_failed: false,
                },
            );
        }
        (packed, key, false)
    }

    /// The repacked vertices and, once the same blob is
    /// sighted again, its resident buffer: `tail_zero` zeroed
    /// bytes follow the vertices in the upload for the zero
    /// vertex a clamped index fetches. `None` keeps the
    /// arena path - a first sighting, a failed upload, or a
    /// resident cap reached.
    pub(super) fn packed_gpu(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        stride: u32,
        layout: Vec<(u32, u8, u8, [u32; 4])>,
        tail_zero: usize,
        build: impl FnOnce() -> Vec<u8>,
    ) -> (Arc<[u8]>, Option<vk::Buffer>) {
        let (packed, key, was_hit) = self.lookup_packed(source, stride, layout, build);
        let held = self
            .repacked
            .get(&key)
            .map(|entry| (entry.gpu.map(|blob| blob.buffer), entry.gpu_failed));
        let Some((held_buffer, gpu_failed)) = held else {
            return (packed, None);
        };
        if held_buffer.is_some() || gpu_failed {
            return (packed, held_buffer);
        }
        if !self.may_promote(was_hit, packed.len() + tail_zero) {
            // A cap refusal is not a failure: room may
            // free when the cache clears, so the blob
            // stays promotable instead of arena-bound
            // for the cache's whole life.
            return (packed, None);
        }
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
                (packed, Some(blob.buffer))
            }
            None => {
                if let Some(entry) = self.repacked.get_mut(&key) {
                    entry.gpu_failed = true;
                }
                (packed, None)
            }
        }
    }

    /// The clamped indices for `source`, built by `build`
    /// only on a miss, with whether any index clamped,
    /// whether the lookup hit and the key it settled under.
    fn lookup_clamped(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
        build: impl FnOnce() -> (Vec<u8>, bool),
    ) -> (Arc<[u8]>, bool, ClampKey, bool) {
        let key = ClampKey {
            source: source.as_ptr() as usize,
            len: source.len(),
            index_u32,
            vertex_count,
        };
        if let Some(entry) = self.clamped.get(&key) {
            debug_assert!(Arc::ptr_eq(&entry.source, source));
            self.hits += 1;
            return (entry.clamped.clone(), entry.any_clamped, key, true);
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
                    gpu: None,
                    gpu_failed: false,
                },
            );
        }
        (clamped, any_clamped, key, false)
    }

    /// The clamped indices and, once the same blob is
    /// sighted again, its resident buffer. `None` keeps the
    /// arena path, as for vertices.
    pub(super) fn clamped_gpu(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
        build: impl FnOnce() -> (Vec<u8>, bool),
    ) -> (Arc<[u8]>, bool, Option<vk::Buffer>) {
        let (clamped, any_clamped, key, was_hit) =
            self.lookup_clamped(source, index_u32, vertex_count, build);
        let held = self
            .clamped
            .get(&key)
            .map(|entry| (entry.gpu.map(|blob| blob.buffer), entry.gpu_failed));
        let Some((held_buffer, gpu_failed)) = held else {
            return (clamped, any_clamped, None);
        };
        if held_buffer.is_some() || gpu_failed {
            return (clamped, any_clamped, held_buffer);
        }
        if !self.may_promote(was_hit, clamped.len()) {
            // Cap refusal, not failure: see packed_gpu.
            return (clamped, any_clamped, None);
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
                (clamped, any_clamped, Some(blob.buffer))
            }
            None => {
                if let Some(entry) = self.clamped.get_mut(&key) {
                    entry.gpu_failed = true;
                }
                (clamped, any_clamped, None)
            }
        }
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
        let layout = vec![(0, 1, 4, [0; 4])];
        let mut builds = 0;
        let (packed, _, _) = cache.lookup_packed(&source, 32, layout.clone(), || {
            builds += 1;
            vec![9; 16]
        });
        assert_eq!(&*packed, &[9; 16]);
        // Same allocation and layout: no rebuild.
        let (again, _, hit) = cache.lookup_packed(&source, 32, layout.clone(), || {
            builds += 1;
            vec![3; 16]
        });
        assert_eq!(&*again, &[9; 16]);
        assert!(hit);
        assert_eq!(builds, 1);
        // Another allocation with the same bytes is another
        // mesh until proven otherwise: it rebuilds.
        let other: Arc<[u8]> = Arc::from([1u8; 32]);
        let (rebuilt, _, hit) = cache.lookup_packed(&other, 32, layout, || {
            builds += 1;
            vec![3; 16]
        });
        assert_eq!(&*rebuilt, &[3; 16]);
        assert!(!hit);
        assert_eq!(builds, 2);

        let indices: Arc<[u8]> = Arc::from([0u8, 0, 5, 0]);
        let (clamped, any, _, _) = cache.lookup_clamped(&indices, false, 4, || (vec![0, 0, 4, 0], true));
        assert_eq!(&*clamped, &[0, 0, 4, 0]);
        assert!(any);
        // A different vertex count is a different clamp.
        let (_, any, _, _) = cache.lookup_clamped(&indices, false, 8, || (vec![0, 0, 5, 0], false));
        assert!(!any);
    }

    #[test]
    fn clearing_retires_resident_buffers_instead_of_dropping_them() {
        let mut cache = VertexCache::new();
        let source: Arc<[u8]> = Arc::from([1u8; 32]);
        let layout = vec![(0, 1, 4, [0; 4])];
        let (_, key, _) = cache.lookup_packed(&source, 32, layout, || vec![9; 16]);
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
