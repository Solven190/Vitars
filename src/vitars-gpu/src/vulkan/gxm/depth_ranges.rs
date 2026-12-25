//! The guest ranges one scene's depth planes occupy:
//! the plane ranges at their own stride and sample
//! width, the claim spelling of them, the injectable
//! plane writer and the store's written ranges.

use super::*;

/// The guest ranges one scene's depth planes occupy,
/// depth plane then stencil plane, each at its own stride
/// and sample width: a strided row lands far past the
/// tight extent, and an unknown format is taken at the
/// widest sample so an overlap is never missed. A packed
/// surface holds no separate stencil plane; a
/// stencil-only surface no depth plane; a D16 plane two
/// bytes a sample, ending where the next surface begins
/// rather than claiming it at four. The planes occupy
/// their ranges whether or not the pass stores them: a
/// retained surface a later pass samples is the same
/// guest allocation. `None` where no extent states the
/// plane's size.
pub(super) fn depth_plane_ranges(scene: &RenderScene) -> Option<[(u32, u64); 2]> {
    // A depth-only plane lands at its depth extent, one
    // sample, as it rasterised.
    let (extent, samples) = match scene.target.as_ref() {
        Some(target) => ((target.width, target.height), scene_samples(target)),
        None => (depth_only_extent(scene)?, 1),
    };
    // Rows land at the stored height: a multisampled
    // plane's rows are sample rows. A stride spelling
    // under the stored width never shrinks the range
    // below the tight extent the plane holds.
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    let stride =
        ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(extent.0.saturating_mul(scale_x));
    let rows = |sample: u64| {
        (stride as u64)
            .saturating_mul(sample)
            .saturating_mul(u64::from(extent.1) * u64::from(scale_y))
    };
    let (depth_sample, stencil) = match scene.zls_control & 0x07EE_E000 {
        0x0002_2000 => (0, true),
        0x0126_6000 => (4, false),
        0x0244_4000 => (2, false),
        0x0004_4000 | 0x000C_C000 => (4, false),
        _ => (4, true),
    };
    Some([
        (scene.depth_addr, rows(depth_sample)),
        (
            if stencil { scene.stencil_addr } else { 0 },
            if stencil { rows(1) } else { 0 },
        ),
    ])
}

/// [`depth_plane_ranges`] for a claim judgement, where
/// an extentless plane claims one widest sample at each
/// address it names, as it did at the default extent:
/// every refusal pricing a plane spells it this way, so
/// no site prices four bytes a texel plus a stencil
/// texel the format never wrote.
pub(super) fn depth_plane_ranges_or_sample(scene: &RenderScene) -> [(u32, u64); 2] {
    depth_plane_ranges(scene).unwrap_or([(scene.depth_addr, 4), (scene.stencil_addr, 1)])
}

/// The injectable plane writer one scene spells, where
/// its guest form is known exactly: a published format,
/// one sample (a multisampled plane's guest grid is the
/// sample rows, whose aspect copy is a separate path
/// the mixed reconstruction does not take), a stated
/// extent, and the stencil plane named where the format
/// writes one separately. The type field spells
/// `LINEAR` (0), whose tight rows inject whole, or
/// `TILED` (0x11000), whose origin segment alone
/// injects - the measured writer is tiled, its first
/// four guest bytes the descriptor's last texel, and
/// the layout past the first tile row is not
/// established in this tree (see [`PlaneLayout`]). An
/// unknown format, a type value neither of those, or a
/// multisampled plane returns `None`: its bytes have
/// no established guest form here and a descriptor
/// crossing it refuses as it always has. Whole-plane
/// consumers keep their own linear rule: the depth
/// writeback and the stencil mirror still refuse a
/// tiled plane whole, and an exact plane sample reads
/// the retained image by address and extent, where
/// the guest layout never enters.
pub(super) fn plane_writer(scene: &RenderScene) -> Option<PlaneWriter> {
    let layout = match scene.zls_control & 0x0001_1000 {
        0 => PlaneLayout::Linear,
        0x0001_1000 => PlaneLayout::Tiled,
        _ => return None,
    };
    if scene.depth_addr == 0 {
        return None;
    }
    let guest_format = scene.zls_control & 0x07EE_E000;
    match guest_format {
        // DF32, DF32M, D16, packed S8D24: no separate
        // stencil plane to name.
        0x0004_4000 | 0x000C_C000 | 0x0244_4000 | 0x0126_6000 => {}
        // DF32_S8, DF32M_S8, S8: the stencil plane is
        // named or its bytes are nowhere to inject from.
        0x0006_6000 | 0x000E_E000 | 0x0002_2000 if scene.stencil_addr != 0 => {}
        _ => return None,
    }
    let (width, height, samples) = match scene.target.as_ref() {
        Some(target) => (target.width, target.height, scene_samples(target)),
        None => {
            let (width, height) = depth_only_extent(scene)?;
            (width, height, 1)
        }
    };
    if width == 0 || height == 0 || samples != 1 {
        return None;
    }
    Some(PlaneWriter {
        depth_addr: scene.depth_addr,
        stencil_addr: scene.stencil_addr,
        width,
        height,
        stride_samples: ((((scene.zls_control >> 3) & 0xff) + 1) * 32).max(width),
        guest_format,
        layout,
    })
}

/// The guest ranges one scene's depth store writes: its
/// planes' ranges, where it stores at all.
pub(super) fn depth_store_ranges(scene: &RenderScene, zls_on: bool) -> Option<[(u32, u64); 2]> {
    depth_store_range(scene, zls_on)?;
    depth_plane_ranges(scene)
}
