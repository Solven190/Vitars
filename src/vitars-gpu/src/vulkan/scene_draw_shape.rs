//! Small shape judgements the draw sub-plans
//! share: the fragment elision and effective cull
//! spellings, the depth plane ranges a window
//! judgement prices, and the index clamp. Recorded
//! split of `scene.rs` (the restructure's sub-plan
//! slice, `docs/vulkan-restructure.md`, gate 3).

use ash::vk;
use vitars_platform::gpu::{DrawSpace, RenderScene};

use super::scene_plan_plane::{PlaneLayout, PlaneWriter};
use super::scene_plan_shape::{
    TargetSurface, depth_only_extent, sample_scale_for_count, scene_samples, surface_target,
};
use super::translate::{ColourKind, alpha_single_write_mask, colour_write_mask, has_stencil};

/// Whether a draw's fragment body can be elided whole:
/// its colour cannot land (a depth-only pass, a zero
/// write mask, or the fragment program disabled) and
/// the body has no other effect. The effects a linked
/// fragment can carry beside its colour are a kill
/// (`discard`), its own depth write (`frag_depth`) and
/// a store through a guest window (`gxp_store_word`
/// over `gxp_fst`); each spelling is the linker's own,
/// and a marker appearing anywhere in the module keeps
/// the body, so a false reading only ever costs the
/// elision. A destination read is pure: where the
/// colour lands nowhere it names nothing, which is
/// what lets a depth-only destination reader draw
/// instead of refusing the scene whole.
pub(crate) fn fragment_elided(
    depth_only: bool,
    alpha_single: bool,
    mask: u8,
    fragment_enabled: bool,
    wgsl: &str,
) -> bool {
    let written = if alpha_single {
        alpha_single_write_mask(mask, fragment_enabled)
    } else {
        colour_write_mask(mask, fragment_enabled)
    };
    (depth_only || written.is_empty())
        && !wgsl.contains("discard")
        && !wgsl.contains("frag_depth")
        && !wgsl.contains("gxp_store_word")
        && !wgsl.contains("gxp_fst")
}

/// The cull mode a draw actually rasterises under, as
/// the software rasteriser spells it: only an MVP-space
/// draw has a meaningful facing, so only it culls. A
/// fullscreen or 2D draw's winding is
/// submission-defined, and the sticky guest mode a
/// geometry pass left set must not cull the quad a
/// post pass draws with it.
pub(crate) fn effective_cull_mode(space: &DrawSpace, mode: u32) -> u32 {
    if matches!(space, DrawSpace::Mvp(_)) {
        mode
    } else {
        0
    }
}

/// Whole-surface depth-stencil copy regions: one per aspect,
/// because a copy region names a single aspect even when the
/// format carries both.
pub(crate) fn depth_copy_regions(
    format: vk::Format,
    width: u32,
    height: u32,
) -> Vec<vk::ImageCopy> {
    let mut aspects = vec![vk::ImageAspectFlags::DEPTH];
    if has_stencil(format) {
        aspects.push(vk::ImageAspectFlags::STENCIL);
    }
    aspects
        .into_iter()
        .map(|aspect| {
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            vk::ImageCopy::default()
                .src_subresource(layers)
                .dst_subresource(layers)
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
        })
        .collect()
}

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
pub(crate) fn depth_plane_ranges(scene: &RenderScene) -> Option<[(u32, u64); 2]> {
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
pub(crate) fn depth_plane_ranges_or_sample(scene: &RenderScene) -> [(u32, u64); 2] {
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
pub(crate) fn plane_writer(scene: &RenderScene) -> Option<PlaneWriter> {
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
pub(crate) fn depth_store_ranges(scene: &RenderScene, zls_on: bool) -> Option<[(u32, u64); 2]> {
    depth_store_range(scene, zls_on)?;
    depth_plane_ranges(scene)
}

/// Copy guest indices into `dst`, clamping every index
/// past the captured stream to the appended zero vertex
/// a robust fetch would have read, and whether any
/// index clamped.
pub(crate) fn clamp_indices_into(
    dst: &mut [u8],
    indices: &[u8],
    index_u32: bool,
    vertex_count: usize,
) -> bool {
    assert_eq!(dst.len(), indices.len());
    let index_bytes = if index_u32 { 4 } else { 2 };
    let mut clamped = false;
    // Written from the guest bytes alone, every byte of
    // `dst` whole: the arena reservation it lands in is
    // filled in place, with no zero-fill under it and no
    // read of what it held.
    for (chunk, guest) in dst
        .chunks_exact_mut(index_bytes)
        .zip(indices.chunks_exact(index_bytes))
    {
        let index = if index_u32 {
            u32::from_le_bytes(guest.try_into().expect("four bytes"))
        } else {
            u16::from_le_bytes(guest.try_into().expect("two bytes")) as u32
        };
        if index as usize >= vertex_count {
            clamped = true;
            if index_u32 {
                chunk.copy_from_slice(&(vertex_count as u32).to_le_bytes());
            } else {
                chunk.copy_from_slice(&(vertex_count as u16).to_le_bytes());
            }
        } else {
            chunk.copy_from_slice(guest);
        }
    }
    let tail = dst.len() % index_bytes;
    if tail > 0 {
        let at = dst.len() - tail;
        dst[at..].copy_from_slice(&indices[at..]);
    }
    clamped
}

/// The widest 32-bit index value whole primitives
/// submit past the device limit, or `None` where every
/// submitted value stands inside it. An index past the
/// captured stream submits at the appended zero vertex
/// it clamps to, so a stream no wider than the limit
/// needs no walk; a trailing partial index submits
/// nothing and refuses nothing.
pub(crate) fn indexed_index_past_limit(
    indices: &[u8],
    whole_count: u32,
    vertex_count: usize,
    limit: u32,
) -> Option<u64> {
    if vertex_count <= limit as usize {
        return None;
    }
    let submitted = indices
        .chunks_exact(4)
        .take(whole_count as usize)
        .map(|chunk| {
            u64::from(u32::from_le_bytes(chunk.try_into().expect("four bytes")))
                .min(vertex_count as u64)
        })
        .max()
        .unwrap_or(0);
    (submitted > u64::from(limit)).then_some(submitted)
}

/// The Vulkan format fetching a guest attribute of this
/// format and component count exactly as the repack's
/// component read would, or `None` for an unknown guest
/// format or a count outside 1..=4. The plain integer
/// formats fetch through the scaled spellings, whose
/// conversion to `f32` is the widening the repack does;
/// UNTYPED (10) is a 32-bit word handed over unconverted,
/// which is the float lane's own bits.
pub(crate) fn native_vertex_format(gxm_format: u8, components: u8) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match (gxm_format, components) {
        (0, 1) => F::R8_USCALED,
        (0, 2) => F::R8G8_USCALED,
        (0, 3) => F::R8G8B8_USCALED,
        (0, 4) => F::R8G8B8A8_USCALED,
        (1, 1) => F::R8_SSCALED,
        (1, 2) => F::R8G8_SSCALED,
        (1, 3) => F::R8G8B8_SSCALED,
        (1, 4) => F::R8G8B8A8_SSCALED,
        (2, 1) => F::R16_USCALED,
        (2, 2) => F::R16G16_USCALED,
        (2, 3) => F::R16G16B16_USCALED,
        (2, 4) => F::R16G16B16A16_USCALED,
        (3, 1) => F::R16_SSCALED,
        (3, 2) => F::R16G16_SSCALED,
        (3, 3) => F::R16G16B16_SSCALED,
        (3, 4) => F::R16G16B16A16_SSCALED,
        (4, 1) => F::R8_UNORM,
        (4, 2) => F::R8G8_UNORM,
        (4, 3) => F::R8G8B8_UNORM,
        (4, 4) => F::R8G8B8A8_UNORM,
        (5, 1) => F::R8_SNORM,
        (5, 2) => F::R8G8_SNORM,
        (5, 3) => F::R8G8B8_SNORM,
        (5, 4) => F::R8G8B8A8_SNORM,
        (6, 1) => F::R16_UNORM,
        (6, 2) => F::R16G16_UNORM,
        (6, 3) => F::R16G16B16_UNORM,
        (6, 4) => F::R16G16B16A16_UNORM,
        (7, 1) => F::R16_SNORM,
        (7, 2) => F::R16G16_SNORM,
        (7, 3) => F::R16G16B16_SNORM,
        (7, 4) => F::R16G16B16A16_SNORM,
        (8, 1) => F::R16_SFLOAT,
        (8, 2) => F::R16G16_SFLOAT,
        (8, 3) => F::R16G16B16_SFLOAT,
        (8, 4) => F::R16G16B16A16_SFLOAT,
        (9 | 10, 1) => F::R32_SFLOAT,
        (9 | 10, 2) => F::R32G32_SFLOAT,
        (9 | 10, 3) => F::R32G32B32_SFLOAT,
        (9 | 10, 4) => F::R32G32B32A32_SFLOAT,
        _ => return None,
    })
}

/// The Vulkan format fetching a plain-integer guest
/// attribute as an integer, for a module the link declared
/// integer-typed, or `None` outside GXM 0..3 and 1..=4
/// components. Separate from [`native_vertex_format`], as
/// on the wgpu chain: these deliver `u32`/`i32` and are
/// legal only against the matching shader input, while
/// the scaled spellings there deliver `f32`. Vulkan spells
/// every width, so no lane is fetched wider than bound.
pub(crate) fn integer_vertex_format(gxm_format: u8, components: u8) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match (gxm_format, components) {
        (0, 1) => F::R8_UINT,
        (0, 2) => F::R8G8_UINT,
        (0, 3) => F::R8G8B8_UINT,
        (0, 4) => F::R8G8B8A8_UINT,
        (1, 1) => F::R8_SINT,
        (1, 2) => F::R8G8_SINT,
        (1, 3) => F::R8G8B8_SINT,
        (1, 4) => F::R8G8B8A8_SINT,
        (2, 1) => F::R16_UINT,
        (2, 2) => F::R16G16_UINT,
        (2, 3) => F::R16G16B16_UINT,
        (2, 4) => F::R16G16B16A16_UINT,
        (3, 1) => F::R16_SINT,
        (3, 2) => F::R16G16_SINT,
        (3, 3) => F::R16G16B16_SINT,
        (3, 4) => F::R16G16B16A16_SINT,
        _ => return None,
    })
}

/// The guest range a scene's depth store writes, when it
/// stores at all: the same gates `depth_intent` spells, at the
/// colour target's extent, which is the depth attachment's.
pub(crate) fn depth_store_range(scene: &RenderScene, zls_on: bool) -> Option<(u32, u64)> {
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
/// Whether encoding the readback into guest bytes changes
/// nothing: the raw64 attachment holds the guest words
/// themselves, and the four-byte formats at selector zero
/// hold the readback's own channel order.
pub(crate) fn encode_is_identity(kind: ColourKind, format: u32) -> bool {
    match kind {
        ColourKind::Raw64 => true,
        ColourKind::Unorm8 | ColourKind::Srgb8 => {
            (format >> 20) & 3 == 0
                && matches!(
                    format & 0xF180_0000,
                    0x0000_0000 | 0xD080_0000 | 0xE080_0000
                )
        }
        ColourKind::Float16 => false,
    }
}
/// The attachment kind a surface spells, read through
/// its target spelling so no consumer rebuilds the
/// surface by hand only to ask its kind.
pub(crate) fn surface_kind(surface: &TargetSurface) -> ColourKind {
    ColourKind::of(&surface_target(surface))
}
