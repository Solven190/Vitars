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

/// What one repack is a function of besides the source
/// allocation itself: guest stride and, per linked
/// attribute, guest offset, format, component count and
/// surplus fill bits.
#[derive(PartialEq, Eq, Hash, Clone)]
pub(super) struct RepackKey {
    source: usize,
    len: usize,
    stride: u32,
    pub(super) layout: LayoutKey,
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
