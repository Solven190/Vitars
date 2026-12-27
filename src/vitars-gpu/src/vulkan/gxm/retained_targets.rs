//! The retained colour store kept across frames:
//! its keyed images and the record, sample and
//! invalidation walks over them. The store itself
//! - cap, age, record order, overlap retirement -
//! is the surface cache's one spelling, shared
//! with retained depth; what stands here is what
//! colour alone judges.

use super::*;

use crate::vulkan::surface_cache::{SURFACE_CAP, SurfaceStore};
#[cfg(test)]
use crate::vulkan::surface_cache::SURFACE_TTL_FRAMES;

/// Colour surfaces kept across frames, keyed by the target's
/// whole identity - address, extent, pitch, format and
/// gamma - because any of those changing at the address is
/// a reinterpretation, not the same surface. The tiler loads
/// the colour surface at `sceGxmBeginScene`, so a target a
/// title accumulates into keeps what earlier frames put
/// there; clearing its first pass every frame is the one
/// loss nothing later can recover. The image is GPU-resident;
/// CPU bytes ride along only once materialised.
///
/// Records commit only when a whole chain drew: a refused
/// frame is drawn by the software chain instead, another
/// writer of these surfaces, so its named targets are
/// invalidated rather than left holding a pre-software or
/// intermediate image. Bounded by the surface cache's byte
/// cap (past it the store clears wholesale, at chain end,
/// never under a live frame) and by age, so an address
/// recycled long after its last draw does not resurrect.
/// Every removal hands the GPU image to the caller's
/// callback, as the surface cache spells it.
pub(super) type RetainedTargets = SurfaceStore<RetainedKey, RetainedImage>;

/// One retained surface's identity is the surface itself:
/// address, stored extent, pitch, format and gamma. A
/// downscale or single-sample surface stores its raster
/// extent, so a title whose multisampled world pass and
/// single-sample overlay pass share an address composes
/// onto the same surface across the change; a raw
/// multisample surface stores its sample grid, a different
/// extent and so a different surface.
pub(super) type RetainedKey = TargetSurface;

pub(super) struct RetainedImage {
    pub(super) gpu: Option<ColourImage>,
    pub(super) cpu: Option<Arc<[u8]>>,
}

impl RetainedImage {
    pub(super) fn reference(&self, key: RetainedKey) -> Option<ColourRef> {
        self.gpu.as_ref().map(|gpu| gpu.reference(key.format))
    }
}

pub(super) fn retained_key(target: &RttTarget) -> RetainedKey {
    TargetSurface::from(target)
}

/// Retained colour cap: the surface cache's cap,
/// spelled for the colour callers that price a
/// record against it before committing.
pub(super) const RETAINED_CAP: usize = SURFACE_CAP;

/// Frames an untouched retained image survives:
/// the surface cache's horizon, spelled for the
/// tests that age a store past it.
#[cfg(test)]
pub(super) const RETAINED_TTL_FRAMES: u64 = SURFACE_TTL_FRAMES;

impl SurfaceStore<RetainedKey, RetainedImage> {
    pub(super) fn new() -> Self {
        Self::with_cap(RETAINED_CAP)
    }

    /// A new frame chain: age the store and drop images
    /// nothing has touched past the reclaim horizon.
    pub(super) fn begin_frame(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
        self.scans += 1;
        self.age_frame(&mut |image| {
            if let Some(gpu) = image.gpu {
                destroy(gpu);
            }
        });
    }

    /// Whether the latest surface overlapping `key` is `key`
    /// itself, so a first pass into it loads its own image
    /// rather than a reformatted neighbour's.
    fn latest_is(&mut self, key: RetainedKey) -> bool {
        self.scans += 1;
        let range = surface_bytes(&key);
        self.latest_key(|other, _| colour_surface_overlaps(key.addr, range, other))
            == Some(key)
    }

    /// A first pass into `key` starts from the retained image
    /// when one is held under that exact identity, and from
    /// `clear` when the image is new or the clear-every-frame
    /// knob asks for the old behaviour. An F11F11F10 surface
    /// seeds from the GPU image like any other; the seed
    /// forces its unstored alpha lane to one on the GPU.
    pub(super) fn start(
        &mut self,
        key: RetainedKey,
        clear: [f32; 4],
        clear_every_frame: bool,
    ) -> ColourStart {
        if clear_every_frame || !self.latest_is(key) {
            return ColourStart::Clear(clear);
        }
        match self.entries.get_mut(&key) {
            Some(image) => {
                image.touched = self.frame;
                if let Some(gpu) = &image.gpu {
                    ColourStart::LoadGpu(gpu.reference(key.format))
                } else if let Some(cpu) = &image.cpu {
                    ColourStart::LoadCpu(cpu.clone())
                } else {
                    ColourStart::Clear(clear)
                }
            }
            None => ColourStart::Clear(clear),
        }
    }

    /// Every retained surface overlapping a sample's guest
    /// range, in record order: the address may have been
    /// reformatted since an earlier frame drew the wider
    /// surface a descriptor still names, and the overlay of
    /// both is what guest memory holds, exactly as live
    /// passes overlay within a frame.
    pub(super) fn sample_overlay_keys(&mut self, addr: u32, range: u64) -> Vec<RetainedKey> {
        self.scans += 1;
        let keys = self.keys_in_order(|key, _| colour_surface_overlaps(addr, range, key));
        for key in &keys {
            self.entries.get_mut(key).expect("key listed").touched = self.frame;
        }
        keys
    }

    /// Keep a drawn pass's retained image as its target's
    /// surface for the next frame. An overlapping surface
    /// under another identity stays: a later descriptor may
    /// still name the wider view, and the overlay in record
    /// order is what guest memory holds. An image larger
    /// than the whole cap is not kept, and returns through
    /// `destroy` like a replaced one.
    pub(super) fn record(
        &mut self,
        key: RetainedKey,
        gpu: Option<ColourImage>,
        cpu: Option<Arc<[u8]>>,
        bytes: usize,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        self.insert_capped(key, RetainedImage { gpu, cpu }, bytes, &mut |image| {
            if let Some(gpu) = image.gpu {
                destroy(gpu);
            }
        });
    }

    /// Take the GPU image held under `key` where it is the
    /// named handle: an in-place load's ownership transfer
    /// at its pass's finish, before the colour write
    /// retires overlapping retained surfaces. The entry
    /// stays for its CPU snapshot until commit replaces it.
    pub(super) fn take_gpu(&mut self, image: vk::Image) -> Option<ColourImage> {
        self.scans += 1;
        self.entries
            .values_mut()
            .find(|entry| {
                entry.gpu.as_ref().is_some_and(|gpu| gpu.image == image)
            })
            .and_then(|entry| entry.gpu.take())
    }

    /// Empty the store, destroying every GPU image: the
    /// renderer's drop, after its idle.
    pub(super) fn discard(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
        self.discard_all(&mut |image| {
            if let Some(gpu) = image.gpu {
                destroy(gpu);
            }
        });
    }

    /// Drop every retained surface overlapping a named
    /// target: a frame this renderer refused was drawn by
    /// another writer, so nothing retained under its targets
    /// is still the surface.
    pub(super) fn invalidate(&mut self, target: &RttTarget, destroy: &mut dyn FnMut(ColourImage)) {
        let range = target_bytes(target);
        self.invalidate_range(target.data_addr, range, destroy);
    }

    /// Drop every retained surface overlapping a guest range:
    /// a refused frame's depth surface is another writer of
    /// that memory too.
    pub(super) fn invalidate_range(
        &mut self,
        addr: u32,
        range: u64,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        self.invalidate_range_except_addr(addr, range, None, destroy);
    }

    /// As `invalidate_range`, sparing the retained colour
    /// at `keep_addr`: the final composite a depth store
    /// aliases, which stays the presented picture.
    pub(super) fn invalidate_range_except_addr(
        &mut self,
        addr: u32,
        range: u64,
        keep_addr: Option<u32>,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        self.scans += 1;
        self.remove_where(
            |key, _| {
                Some(key.addr) != keep_addr
                    && colour_surface_overlaps(addr, range, key)
            },
            &mut |image| {
                if let Some(gpu) = image.gpu {
                    destroy(gpu);
                }
            },
        );
    }
}
