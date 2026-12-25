//! One retained texture entry: its cache key, the
//! uploaded image the cache owns, and how the entry
//! names the decode it uploaded.

use super::super::*;

/// One retained texture's identity and upload shape.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in super::super) struct TextureCacheKey {
    pub(in super::super) identity: u64,
    pub(in super::super) width: u32,
    pub(in super::super) height: u32,
    pub(in super::super) format: i32,
    pub(in super::super) layers: u32,
    pub(in super::super) levels: u32,
}

/// One uploaded texture image the cache owns.
pub(in super::super) struct CachedTextureImage {
    pub(in super::super) image: vk::Image,
    pub(in super::super) memory: vk::DeviceMemory,
    pub(in super::super) view: vk::ImageView,
}

impl CachedTextureImage {
    pub(in super::super) fn destroy(&self, device: &ash::Device) {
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
pub(in super::super) enum SourceHandle {
    Weak(TexelsWeak),
    Strong(Texels),
}

impl SourceHandle {
    pub(in super::super) fn held(&self) -> Option<Texels> {
        match self {
            SourceHandle::Weak(weak) => weak.upgrade(),
            SourceHandle::Strong(held) => Some(held.clone()),
        }
    }
}

pub(in super::super) struct Entry<T> {
    pub(in super::super) key: TextureCacheKey,
    pub(in super::super) source_len: usize,
    /// The decode this image uploaded; see
    /// [`SourceHandle`] for when it is pinned.
    pub(in super::super) decode_id: u64,
    pub(in super::super) source: SourceHandle,
    pub(in super::super) bytes: u64,
    pub(in super::super) last_used: u64,
    /// The chain epoch this entry was last used or
    /// inserted in; the current epoch is protected from
    /// eviction up to the ceiling, never past it.
    pub(in super::super) epoch: u64,
    pub(in super::super) payload: T,
}

impl<T> Entry<T> {
    pub(in super::super) fn same_decode(&self, source: &Texels) -> bool {
        (self.decode_id != 0 && self.decode_id == source.decode_id())
            || self
                .source
                .held()
                .is_some_and(|held| held.same_decode(source))
    }

    pub(in super::super) fn resident_bytes(&self) -> Option<Texels> {
        self.source.held().filter(|held| held.resident())
    }
}
