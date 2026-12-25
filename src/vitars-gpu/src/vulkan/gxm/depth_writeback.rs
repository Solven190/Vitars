//! Planning one scene's depth writeback: the guest
//! range its store writes and the planes, extent and
//! stride a readback for guest memory would land at.

use super::*;

/// The guest range a scene's depth store writes, when it
/// stores at all: the same gates `depth_intent` spells, at the
/// colour target's extent, which is the depth attachment's.
pub(super) fn depth_store_range(scene: &RenderScene, zls_on: bool) -> Option<(u32, u64)> {
    if !zls_on || scene.depth_addr == 0 || scene.draws.is_empty() || scene.zls_control & 0x4 == 0 {
        return None;
    }
    let (extent, samples) = match scene.target.as_ref() {
        Some(target) => ((target.width, target.height), scene_samples(target)),
        None => (depth_only_extent(scene)?, 1),
    };
    Some((
        scene.depth_addr,
        (extent.0 as u64)
            .saturating_mul(extent.1 as u64)
            .saturating_mul(u64::from(samples))
            .saturating_mul(4),
    ))
}

/// One scene's depth writeback, planned whole: the guest
/// planes it names and the stride their rows land at.
/// `width`/`height` are the stored extent the planes hold:
/// the sample grid where the pass rasterised at the
/// guest's multisample count, the raster extent at one
/// sample. `samples` is that raster count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DepthWritebackPlan {
    pub(super) depth_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_samples: u32,
    pub(super) samples: u32,
    pub(super) write_depth: bool,
    pub(super) write_stencil: bool,
    /// The guest depth sample form, by `zlsControl` format.
    pub(super) guest_format: u32,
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
pub(super) fn depth_writeback_plan(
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
pub(super) fn depth_writeback_plan_mode(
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
                target_sample_count(target.multisample, target.msaa_downscale, mode)
                    .unwrap_or(1)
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

