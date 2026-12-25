//! The retained colour store kept across frames: its
//! keyed images, byte cap and age bound, and the
//! record, sample and invalidation walks over it.

use super::*;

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
/// intermediate image. Bounded by a byte cap (past it the
/// store clears wholesale, at chain end, never under a live
/// frame) and by age, so an address recycled long after its
/// last draw does not resurrect. Every removal hands the
/// GPU image to the caller's callback: at submission the
/// callback is the graveyard, which destroys or recycles
/// it only once the chain has drained, and at commit or
/// invalidation, where nothing submitted can still name
/// it, the callback recycles it by shape at once.
pub(super) struct RetainedTargets {
    pub(super) images: HashMap<RetainedKey, RetainedImage>,
    pub(super) bytes: usize,
    pub(super) frame: u64,
    seq: u64,
    /// Whole-store walks, cumulative and differenced per
    /// chain for the timing line, beside the held count.
    pub(super) scans: u64,
}

/// One retained surface's identity: address, stored extent,
/// pitch, format and gamma. A downscale or single-sample
/// surface stores its raster extent, so a title whose
/// multisampled world pass and single-sample overlay pass
/// share an address composes onto the same surface across
/// the change; a raw multisample surface stores its sample
/// grid, a different extent and so a different surface.
pub(super) type RetainedKey = (u32, u32, u32, u32, u32, bool);

pub(super) struct RetainedImage {
    pub(super) gpu: Option<ColourImage>,
    pub(super) cpu: Option<Arc<[u8]>>,
    /// Tight attachment bytes, the cap accounting.
    pub(super) bytes: usize,
    pub(super) touched: u64,
    /// Record order: a reformatted address keeps every
    /// surface drawn over it, and a later sample overlays
    /// them in this order, as live passes overlay within a
    /// frame.
    pub(super) seq: u64,
}

impl RetainedImage {
    pub(super) fn reference(&self, key: RetainedKey) -> Option<ColourRef> {
        self.gpu.as_ref().map(|gpu| gpu.reference(key.4))
    }
}

pub(super) fn retained_key(target: &RttTarget) -> RetainedKey {
    let (width, height) = stored_extent(target);
    (
        target.data_addr,
        width,
        height,
        target.stride_px,
        target.format,
        target.gamma,
    )
}

/// Retained colour cap: three 960x544 frames are about
/// 6 MiB, so this holds display buffers plus accumulation
/// atlases without letting a title that renders into
/// ever-new addresses grow the store without bound.
pub(super) const RETAINED_CAP: usize = 64 << 20;

/// Frames an untouched retained image survives.
pub(super) const RETAINED_TTL_FRAMES: u64 = 1800;

impl RetainedTargets {
    pub(super) fn new() -> Self {
        Self {
            images: HashMap::new(),
            bytes: 0,
            frame: 0,
            seq: 0,
            scans: 0,
        }
    }

    /// A new frame chain: age the store and drop images
    /// nothing has touched past the reclaim horizon.
    pub(super) fn begin_frame(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
        self.scans += 1;
        self.frame += 1;
        let frame = self.frame;
        let expired: Vec<RetainedKey> = self
            .images
            .iter()
            .filter(|(_, image)| frame - image.touched > RETAINED_TTL_FRAMES)
            .map(|(key, _)| *key)
            .collect();
        for key in expired {
            if let Some(image) = self.images.remove(&key) {
                self.bytes -= image.bytes;
                if let Some(gpu) = image.gpu {
                    destroy(gpu);
                }
            }
        }
    }

    /// Whether the latest surface overlapping `key` is `key`
    /// itself, so a first pass into it loads its own image
    /// rather than a reformatted neighbour's.
    fn latest_is(&mut self, key: RetainedKey) -> bool {
        self.scans += 1;
        let range = surface_bytes(key.3, key.1, key.2, key.4);
        self.images
            .iter()
            .filter(|(other, _)| {
                ranges_overlap(
                    key.0,
                    range,
                    other.0,
                    surface_bytes(other.3, other.1, other.2, other.4),
                )
            })
            .max_by_key(|(_, image)| image.seq)
            .is_some_and(|(other, _)| *other == key)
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
        match self.images.get_mut(&key) {
            Some(image) => {
                image.touched = self.frame;
                if let Some(gpu) = &image.gpu {
                    ColourStart::LoadGpu(gpu.reference(key.4))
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
        let mut keys: Vec<RetainedKey> = self
            .images
            .keys()
            .filter(|key| {
                ranges_overlap(
                    addr,
                    range,
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
            .copied()
            .collect();
        keys.sort_by_key(|key| self.images[key].seq);
        for key in &keys {
            self.images.get_mut(key).expect("key listed").touched = self.frame;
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
        if bytes > RETAINED_CAP {
            if let Some(old) = self.images.remove(&key) {
                self.bytes -= old.bytes;
                if let Some(old_gpu) = old.gpu {
                    destroy(old_gpu);
                }
            }
            if let Some(gpu) = gpu {
                destroy(gpu);
            }
            return;
        }
        let replaced = self.images.get(&key).map_or(0, |image| image.bytes);
        if self.bytes - replaced + bytes > RETAINED_CAP {
            for (_, old) in self.images.drain() {
                if let Some(old_gpu) = old.gpu {
                    destroy(old_gpu);
                }
            }
            self.bytes = 0;
        } else if let Some(old) = self.images.remove(&key) {
            self.bytes -= old.bytes;
            if let Some(old_gpu) = old.gpu {
                destroy(old_gpu);
            }
        }
        self.bytes += bytes;
        self.seq += 1;
        let seq = self.seq;
        self.images.insert(
            key,
            RetainedImage {
                gpu,
                cpu,
                bytes,
                touched: self.frame,
                seq,
            },
        );
    }

    /// Take the GPU image held under `key` where it is the
    /// named handle: an in-place load's ownership transfer
    /// at its pass's finish, before the colour write
    /// retires overlapping retained surfaces. The entry
    /// stays for its CPU snapshot until commit replaces it.
    pub(super) fn take_gpu(&mut self, image: vk::Image) -> Option<ColourImage> {
        self.scans += 1;
        self.images
            .values_mut()
            .find(|entry| {
                entry.gpu.as_ref().is_some_and(|gpu| gpu.image == image)
            })
            .and_then(|entry| entry.gpu.take())
    }

    /// Empty the store, destroying every GPU image: the
    /// renderer's drop, after its idle.
    pub(super) fn discard(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
        self.bytes = 0;
        for (_, image) in self.images.drain() {
            if let Some(gpu) = image.gpu {
                destroy(gpu);
            }
        }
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
        let dropped: Vec<RetainedKey> = self
            .images
            .keys()
            .filter(|key| {
                Some(key.0) != keep_addr
                    && ranges_overlap(
                    addr,
                    range,
                    key.0,
                    surface_bytes(key.3, key.1, key.2, key.4),
                )
            })
            .copied()
            .collect();
        for key in dropped {
            if let Some(image) = self.images.remove(&key) {
                self.bytes -= image.bytes;
                if let Some(gpu) = image.gpu {
                    destroy(gpu);
                }
            }
        }
    }
}
