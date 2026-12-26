//! What a cached geometry blob is a function of.
//!
//! The layout, repack and clamp keys the vertex cache
//! and the dynamic-geometry memos share: source identity
//! plus every spelling the packed or clamped bytes depend
//! on, so one spelling's bytes never answer another's
//! draw. Kept apart from the cache that holds them.

use super::*;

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

/// The layout list's Fx hash, spelled once where the
/// list is built and carried beside it: a draw state
/// holds its layout across scenes, so the hash is
/// priced once a state instead of once a probe, and
/// every geometry map the key enters hashes four
/// integers rather than the list whole. Equality
/// still compares the list, so a hash collision can
/// only share a bucket, never a blob.
pub(super) fn layout_hash(layout: &[(u32, u8, u8, [u32; 4], u32)]) -> u64 {
    use std::hash::{Hash as _, Hasher as _};
    let mut hasher = vitars_platform::fasthash::FxHasher::default();
    layout.hash(&mut hasher);
    hasher.finish()
}

/// What one repack is a function of besides the source
/// allocation itself: guest stride and, per linked
/// attribute, guest offset, format, component count and
/// surplus fill bits.
#[derive(PartialEq, Eq, Clone)]
pub(super) struct RepackKey {
    source: usize,
    len: usize,
    stride: u32,
    /// [`layout_hash`] of `layout`, carried so hashing
    /// the key never re-walks the list. Derived from
    /// the list at every construction, so equal keys
    /// always carry equal hashes.
    layout_hash: u64,
    pub(super) layout: LayoutKey,
}

impl std::hash::Hash for RepackKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.source);
        state.write_usize(self.len);
        state.write_u32(self.stride);
        state.write_u64(self.layout_hash);
    }
}

impl RepackKey {
    /// The key pricing its layout list itself, for
    /// callers holding no carried hash.
    #[cfg(test)]
    pub(super) fn new(source: &Arc<[u8]>, stride: u32, layout: LayoutKey) -> Self {
        let hash = layout_hash(&layout);
        Self::with_hash(source, stride, layout, hash)
    }

    /// The key under a layout hash its caller already
    /// holds, spelled where the layout was built.
    pub(super) fn with_hash(
        source: &Arc<[u8]>,
        stride: u32,
        layout: LayoutKey,
        layout_hash: u64,
    ) -> Self {
        Self {
            source: source.as_ptr() as usize,
            len: source.len(),
            stride,
            layout_hash,
            layout,
        }
    }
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
