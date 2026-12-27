//! The retained colour targets store and the depth writeback plan. Recorded split of `surface_cache.rs` (the restructure's depth sub-plan slice, `docs/vulkan-restructure.md`, gate 3).

use super::scene_draw_shape::depth_store_range;
use super::scene_plan::ColourStart;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::colour_surface_overlaps;
use super::scene_plan_shape::depth_only_extent;
use super::scene_plan_shape::sample_scale_for_count;
use super::scene_plan_shape::surface_bytes;
use super::scene_plan_shape::target_bytes;
use super::scene_plan_surface::ColourRef;
use super::scene_retained_colour::ColourImage;
use super::scene_shape_detail::note_once;
use super::surface_cache::SURFACE_CAP;
#[cfg(test)]
use super::surface_cache::SURFACE_TTL_FRAMES;
use super::surface_cache::SurfaceStore;
use super::translate::target_sample_count;
use ash::vk;
use std::sync::Arc;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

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
pub(crate) type RetainedTargets = SurfaceStore<RetainedKey, RetainedImage>;

/// One retained surface's identity is the surface itself:
/// address, stored extent, pitch, format and gamma. A
/// downscale or single-sample surface stores its raster
/// extent, so a title whose multisampled world pass and
/// single-sample overlay pass share an address composes
/// onto the same surface across the change; a raw
/// multisample surface stores its sample grid, a different
/// extent and so a different surface.
pub(crate) type RetainedKey = TargetSurface;

pub(crate) struct RetainedImage {
    pub(crate) gpu: Option<ColourImage>,
    pub(crate) cpu: Option<Arc<[u8]>>,
}

impl RetainedImage {
    pub(crate) fn reference(&self, key: RetainedKey) -> Option<ColourRef> {
        self.gpu.as_ref().map(|gpu| gpu.reference(key.format))
    }
}

pub(crate) fn retained_key(target: &RttTarget) -> RetainedKey {
    TargetSurface::from(target)
}

/// Retained colour cap: the surface cache's cap,
/// spelled for the colour callers that price a
/// record against it before committing.
pub(crate) const RETAINED_CAP: usize = SURFACE_CAP;

/// Frames an untouched retained image survives:
/// the surface cache's horizon, spelled for the
/// tests that age a store past it.
#[cfg(test)]
pub(crate) const RETAINED_TTL_FRAMES: u64 = SURFACE_TTL_FRAMES;

impl SurfaceStore<RetainedKey, RetainedImage> {
    pub(crate) fn new() -> Self {
        Self::with_cap(RETAINED_CAP)
    }

    /// A new frame chain: age the store and drop images
    /// nothing has touched past the reclaim horizon.
    pub(crate) fn begin_frame(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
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
        self.latest_key(|other, _| colour_surface_overlaps(key.addr, range, other)) == Some(key)
    }

    /// A first pass into `key` starts from the retained image
    /// when one is held under that exact identity, and from
    /// `clear` when the image is new or the clear-every-frame
    /// knob asks for the old behaviour. An F11F11F10 surface
    /// seeds from the GPU image like any other; the seed
    /// forces its unstored alpha lane to one on the GPU.
    pub(crate) fn start(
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
    pub(crate) fn sample_overlay_keys(&mut self, addr: u32, range: u64) -> Vec<RetainedKey> {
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
    pub(crate) fn record(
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
    pub(crate) fn take_gpu(&mut self, image: vk::Image) -> Option<ColourImage> {
        self.scans += 1;
        self.entries
            .values_mut()
            .find(|entry| entry.gpu.as_ref().is_some_and(|gpu| gpu.image == image))
            .and_then(|entry| entry.gpu.take())
    }

    /// Empty the store, destroying every GPU image: the
    /// renderer's drop, after its idle.
    pub(crate) fn discard(&mut self, destroy: &mut dyn FnMut(ColourImage)) {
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
    pub(crate) fn invalidate(&mut self, target: &RttTarget, destroy: &mut dyn FnMut(ColourImage)) {
        let range = target_bytes(target);
        self.invalidate_range(target.data_addr, range, destroy);
    }

    /// Drop every retained surface overlapping a guest range:
    /// a refused frame's depth surface is another writer of
    /// that memory too.
    pub(crate) fn invalidate_range(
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
    pub(crate) fn invalidate_range_except_addr(
        &mut self,
        addr: u32,
        range: u64,
        keep_addr: Option<u32>,
        destroy: &mut dyn FnMut(ColourImage),
    ) {
        self.scans += 1;
        self.remove_where(
            |key, _| Some(key.addr) != keep_addr && colour_surface_overlaps(addr, range, key),
            &mut |image| {
                if let Some(gpu) = image.gpu {
                    destroy(gpu);
                }
            },
        );
    }
}

/// One scene's depth writeback, planned whole: the guest
/// planes it names and the stride their rows land at.
/// `width`/`height` are the stored extent the planes hold:
/// the sample grid where the pass rasterised at the
/// guest's multisample count, the raster extent at one
/// sample. `samples` is that raster count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DepthWritebackPlan {
    pub(crate) depth_addr: u32,
    pub(crate) stencil_addr: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride_samples: u32,
    pub(crate) samples: u32,
    pub(crate) write_depth: bool,
    pub(crate) write_stencil: bool,
    /// The guest depth sample form, by `zlsControl` format.
    pub(crate) guest_format: u32,
}

/// Whether a scene's stored depth-stencil is read back for
/// guest memory, and in what plane form. Every published
/// format qualifies in its own sample form - `DF32`/`DF32M`
/// f32 depth, `S8` stencil alone, the `_S8` pair beside a
/// separate stencil plane, packed `S8D24`, `D16` - and only
/// linear, at a stride covering the pass,
/// within the caller's texel cap: a full-size surface is
/// consumed on the GPU and reading it back every frame would
/// stall for bytes no CPU reader walks, exactly the colour
/// writeback's rule. The `zlsControl` fields are the ones
/// `sceGxmDepthStencilSurfaceInit` packs: format at
/// `0x07EEE000`, type at `0x00011000` (0 is linear), stride
/// in samples at bits 10:3 as `stride / 32 - 1`. A
/// depth-only pass plans at its depth extent, one
/// sample: the Android head plans the same surface from
/// the captured extent, so the harvest pairs.
pub(crate) fn depth_writeback_plan(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
) -> Option<DepthWritebackPlan> {
    depth_writeback_plan_mode(
        scene,
        zls_on,
        cap_texels,
        vitars_platform::knobs::msaa_mode(),
    )
}

/// As [`depth_writeback_plan`], at a named anti-aliasing
/// mode: the guest planes hold the guest count's sample
/// grid whatever the colour surface stores, so only a
/// pass rasterised at that count spells them exact. A
/// forced count of its own has no exact spelling at the
/// guest grid and the writeback is held back by name; one
/// sample (the setting off, a raw64 surface) keeps the
/// raster-extent writeback those paths already land.
pub(crate) fn depth_writeback_plan_mode(
    scene: &RenderScene,
    zls_on: bool,
    cap_texels: u32,
    mode: vitars_platform::knobs::MsaaMode,
) -> Option<DepthWritebackPlan> {
    if cap_texels == 0 || depth_store_range(scene, zls_on).is_none() {
        return None;
    }
    // A depth-only pass names its extent through the
    // depth surface alone and rasterises at one sample:
    // the capture carries no count for it.
    let (extent, guest_samples, samples) = match scene.target.as_ref() {
        Some(target) => {
            let guest_samples = match target.multisample {
                0 => 1,
                1 => 2,
                2 => 4,
                _ => return None,
            };
            let samples = if vitars_platform::gpu::raw64_color_format(target.format) {
                1
            } else {
                target_sample_count(target.multisample, target.msaa_downscale, mode).unwrap_or(1)
            };
            ((target.width, target.height), guest_samples, samples)
        }
        None => (depth_only_extent(scene)?, 1, 1),
    };
    if samples > 1 && samples != guest_samples {
        note_once(format!(
            "depth writeback held back at {:#x}: rasterised at {samples} samples \
             where the guest planes hold the {guest_samples}-sample grid",
            scene.depth_addr
        ));
        return None;
    }
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let (width, height) = (
        extent.0.saturating_mul(scale_x),
        extent.1.saturating_mul(scale_y),
    );
    if width == 0
        || height == 0
        || (width as u64).saturating_mul(height as u64) > cap_texels as u64
        || scene.zls_control & 0x0001_1000 != 0
    {
        return None;
    }
    let stride_samples = (((scene.zls_control >> 3) & 0xff) + 1) * 32;
    if stride_samples < width {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    let (write_depth, write_stencil) = match guest_format {
        // DF32, DF32M, D16: depth alone.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 => (true, false),
        // DF32_S8, DF32M_S8: depth beside a stencil plane.
        0x0006_6000 | 0x000E_E000 => (true, scene.stencil_addr != 0),
        // S8D24: stencil packed over depth in one word.
        0x0126_6000 => (true, true),
        // S8: stencil alone, in its own plane.
        0x0002_2000 if scene.stencil_addr != 0 => (false, true),
        _ => return None,
    };
    Some(DepthWritebackPlan {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples,
        samples,
        write_depth,
        write_stencil,
        guest_format,
    })
}
