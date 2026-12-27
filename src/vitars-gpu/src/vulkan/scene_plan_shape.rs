//! Scene planning shape: what one draw and one pass
//! contribute, the stored extent a raw multisample
//! target keeps, one earlier surface in the guest byte
//! space, and the destination-read and internal-
//! resolution judgements sequencing reads. Recorded
//! split of `scene.rs` (the restructure's plan_scene
//! sequencing slice, `docs/vulkan-restructure.md`,
//! gate 3); the old renderer calls everything here
//! through its imports, so rasterising, stored-grid,
//! surface-range and destination-read decisions are
//! exactly what they were before the move, spelled
//! once in the target tree. Chain pass judgement
//! (draw, skip or refuse a whole pass) stays in the
//! old tree with the chain entry that drives it.

use ash::vk;
use vitars_platform::gpu::{GxmDraw, RenderScene, RttTarget};

use super::Device;
use super::surface_cache::ranges_overlap;
use super::translate::{ColourKind, primitive_index_multiple, target_sample_count};

/// A draw's own index count: the GXP count when a shader pair is
/// present (the fixed-function count stays zero for shader draws in
/// the live builder), the fixed-function count otherwise.
pub(crate) fn effective_index_count(draw: &GxmDraw) -> u32 {
    draw.gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count)
}

/// A draw's index count in whole primitives: a trailing
/// partial primitive assembles nothing on hardware, so
/// the count truncates to the primitive's multiple, and
/// a draw truncating to zero rasterises, samples and
/// stores nothing. `None` where the primitive encoding
/// is unknown or no shader pair names one: assembly
/// there is not this judgement's to guess.
pub(crate) fn whole_index_count(draw: &GxmDraw) -> Option<u32> {
    let gxp = draw.gxp.as_ref()?;
    let multiple = primitive_index_multiple(gxp.primitive)?;
    Some(gxp.index_count - gxp.index_count % multiple)
}

/// Whether `draw` assembles anything: indices naming at
/// least one whole primitive. An unknown primitive or a
/// draw with no shader pair stays effective where it
/// names indices at all - assembly there is not this
/// judgement's to guess, and planning refuses it by
/// name. A partial-only draw is not effective: it
/// rasterises, samples and stores nothing.
pub(crate) fn draw_is_effective(draw: &GxmDraw) -> bool {
    effective_index_count(draw) != 0 && whole_index_count(draw) != Some(0)
}

/// Whether `draw` rasterises into a `width` x `height`
/// target: a whole primitive to assemble and a region
/// clip with area there. A draw that does not samples,
/// reads and stores nothing, so no judgement may refuse
/// a chain for its bindings or windows; an unknown
/// primitive or a draw with no shader pair stays
/// effective, as [`draw_is_effective`] spells it.
pub(crate) fn draw_rasterises_in(draw: &GxmDraw, width: u32, height: u32) -> bool {
    draw_is_effective(draw)
        && !draw
            .region_clip
            .rect_in(width, height)
            .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
}

/// The extent `scene` rasterises at: its colour
/// target's, else a depth-only pass's stated depth
/// extent. `None` where neither states one.
pub(crate) fn raster_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    match scene.target.as_ref() {
        Some(target) => Some((target.width, target.height)),
        None => depth_only_extent(scene),
    }
}

/// Whether `draw` rasterises in `scene`, at the extent
/// the scene states. An extentless unnamed scene states
/// no clip area to judge, so only a partial primitive
/// or a clip-all draw rasterises nothing there.
pub(crate) fn draw_rasterises(scene: &RenderScene, draw: &GxmDraw) -> bool {
    match raster_extent(scene) {
        Some((width, height)) => draw_rasterises_in(draw, width, height),
        None => {
            draw_is_effective(draw)
                && draw.region_clip.mode & 0xC000_0000 != vitars_platform::gpu::RegionClip::ALL
        }
    }
}

/// Whether any draw in `scene` rasterises into a `width` x `height`
/// target: a scene with none is exactly its clear, which this
/// renderer never presents or writes back as a drawn target.
pub(crate) fn scene_draws_anything(scene: &RenderScene, width: u32, height: u32) -> bool {
    scene
        .draws
        .iter()
        .any(|draw| draw_rasterises_in(draw, width, height))
}

/// Whether any draw in `scene` would rasterise, at the
/// extent the scene states: a whole primitive to
/// assemble and a region clip with area there, or any
/// clip but clip-all where it states none.
pub(crate) fn scene_has_effective_draw(scene: &RenderScene) -> bool {
    scene.draws.iter().any(|draw| draw_rasterises(scene, draw))
}

/// The depth extent a depth-only pass rasterises at,
/// where the shape spells one exactly: no colour target,
/// a named depth surface, and a stated extent inside the
/// surface cap. The capture carries no multisample count
/// for a target-less pass, so it rasterises at one
/// sample, as the wgpu depth-only encoding does.
pub(crate) fn depth_only_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    if scene.target.is_some() || scene.depth_addr == 0 {
        return None;
    }
    let (width, height) = scene.depth_extent?;
    (width != 0
        && height != 0
        && width <= vitars_platform::gpu::MAX_SURFACE_EXTENT
        && height <= vitars_platform::gpu::MAX_SURFACE_EXTENT)
        .then_some((width, height))
}

/// The extent-only target a depth-only pass plans
/// through, where [`depth_only_extent`] spells one: no
/// colour surface stands behind it, so the address,
/// format and multisample mode are the dummy spelling
/// planning arithmetic alone reads, the stride is the
/// extent's own width, and the render pass created for
/// it carries no colour attachment.
pub(crate) fn depth_only_target(scene: &RenderScene) -> Option<RttTarget> {
    let (width, height) = depth_only_extent(scene)?;
    Some(RttTarget {
        data_addr: 0,
        width,
        height,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: width,
    })
}

/// The stored-grid scale of a guest multisample mode:
/// 2x stores two samples side by side, 4x a 2x2 grid.
/// `None` for single-sample and unknown modes.
pub(crate) fn sample_scale(mode: u32) -> Option<(u32, u32)> {
    match mode {
        1 => Some((2, 1)),
        2 => Some((2, 2)),
        _ => None,
    }
}

/// The stored-grid scale of a rasterisation sample
/// count, the same mapping by count.
pub(crate) fn sample_scale_for_count(samples: u32) -> (u32, u32) {
    match samples {
        2 => (2, 1),
        4 => (2, 2),
        _ => (1, 1),
    }
}

/// Whether `target` stores raw samples in guest memory:
/// a multisampled mode without the downscale resolve,
/// actually rasterised multisampled. Anti-aliasing off
/// forces one sample on both paths, so under it the
/// surface is the resolved image as the wgpu path keeps
/// it; a forced count keeps the guest count here, so the
/// raw grid is still the guest's. A raw64 surface
/// rasterises single-sample here either way.
pub(crate) fn raw_msaa(target: &RttTarget) -> bool {
    !target.msaa_downscale
        && sample_scale(target.multisample).is_some()
        && target_sample_count(
            target.multisample,
            target.msaa_downscale,
            vitars_platform::knobs::msaa_mode(),
        )
        .is_some_and(|samples| samples > 1)
        && !vitars_platform::gpu::raw64_color_format(target.format)
}

/// The extent `target`'s colour surface occupies in
/// guest memory and in its retained image: the stored
/// sample grid for a raw multisample target, the raster
/// extent otherwise.
pub(crate) fn stored_extent(target: &RttTarget) -> (u32, u32) {
    if raw_msaa(target) {
        let (scale_x, scale_y) = sample_scale(target.multisample).expect("raw mode scales");
        (
            target.width.saturating_mul(scale_x),
            target.height.saturating_mul(scale_y),
        )
    } else {
        (target.width, target.height)
    }
}

/// A scene's raw stored facts as planning holds them:
/// whether the pass is raw at all - a scene whose draws
/// all skip is exactly its clear, so its stored grid is
/// never written and the pass is not raw whatever the
/// target stores - and the stored extent the pass
/// plans at, the sample grid where raw, the raster
/// extent otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawStored {
    pub(crate) raw: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl RawStored {
    pub(crate) fn assemble(target: &RttTarget, draws_anything: bool) -> Self {
        let raw = draws_anything && raw_msaa(target);
        let (width, height) = if raw {
            stored_extent(target)
        } else {
            (target.width, target.height)
        };
        Self { raw, width, height }
    }
}

/// The sample count a scene rasterises at: one for a
/// raw64 surface, the anti-aliasing setting's decision
/// otherwise, one where the guest mode is unknown and
/// planning refuses by name anyway.
pub(crate) fn scene_samples(target: &RttTarget) -> u32 {
    if vitars_platform::gpu::raw64_color_format(target.format) {
        1
    } else {
        target_sample_count(
            target.multisample,
            target.msaa_downscale,
            vitars_platform::knobs::msaa_mode(),
        )
        .unwrap_or(1)
    }
}

/// The guest byte range `target`'s colour surface
/// occupies, priced at its stored extent.
pub(crate) fn target_bytes(target: &RttTarget) -> u64 {
    surface_bytes(&TargetSurface::from(target))
}

/// A surface's guest row pitch in pixels: its stride,
/// or its width where the stride names less than a row.
pub(crate) fn surface_pitch_px(surface: &TargetSurface) -> u32 {
    surface.stride_px.max(surface.width)
}

/// One earlier colour surface in the guest byte space: its
/// address, extent, pitch and format, in pass order with
/// the surfaces around it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TargetSurface {
    pub(crate) addr: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) stride_px: u32,
    pub(crate) format: u32,
    pub(crate) gamma: bool,
}

impl From<&RttTarget> for TargetSurface {
    fn from(target: &RttTarget) -> Self {
        // The surface identity is the stored extent: a
        // raw multisample target's guest surface is its
        // sample grid, not its raster extent.
        let (width, height) = stored_extent(target);
        Self {
            addr: target.data_addr,
            width,
            height,
            stride_px: target.stride_px,
            format: target.format,
            gamma: target.gamma,
        }
    }
}

/// The target spelling a surface stands as whole. Its
/// extent is already the stored extent, so the
/// multisample mode is the single-sample spelling: a
/// reader pricing or keying this target reads the
/// surface itself, never a sample grid scaled again.
pub(crate) fn surface_target(surface: &TargetSurface) -> RttTarget {
    RttTarget {
        data_addr: surface.addr,
        width: surface.width,
        height: surface.height,
        format: surface.format,
        gamma: surface.gamma,
        msaa_downscale: false,
        multisample: 0,
        stride_px: surface.stride_px,
    }
}

/// A surface's guest byte extent, saturating: guest
/// dimensions are not yet extent-checked here.
pub(crate) fn surface_bytes(surface: &TargetSurface) -> u64 {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(surface.format).unwrap_or(4) as u64;
    (surface_pitch_px(surface) as u64)
        .saturating_mul(surface.height as u64)
        .saturating_mul(bpp)
}

/// Whether a guest range overlaps a colour surface's bytes:
/// the one overlap judgement the retained store, the
/// seed and substitution's touch, claim, window and
/// clone stages share.
pub(crate) fn colour_surface_overlaps(addr: u32, range: u64, surface: &TargetSurface) -> bool {
    ranges_overlap(addr, range, surface.addr, surface_bytes(surface))
}

// Destination reads through an input attachment: the
// colour attachment is already in tile memory, so a
// destination reader reads it in place instead of
// splitting the pass for a whole-attachment copy. The
// SPIR-V rewrite that spells the read lives in
// `crate::vulkan::shader`.
/// Whether destination reads take the input-attachment path
/// at all: the opt-out knob restores the split-and-copy
/// serving whole, for a device whose feedback loop misbehaves.
pub(crate) fn dest_input_enabled() -> bool {
    use std::sync::OnceLock;
    static OFF: OnceLock<bool> = OnceLock::new();
    !*OFF.get_or_init(|| vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST"))
}

/// Whether this device can create the colour image with
/// input-attachment usage beside every use the retained
/// and pooled colour images already carry. A format that
/// cannot keeps the split path whole.
pub(crate) fn dest_input_format(device: &Device, colour: ColourKind) -> bool {
    device
        .image_format_properties(
            colour.format(),
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::INPUT_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            vk::ImageCreateFlags::empty(),
        )
        .is_some()
}

/// Name the path once in the log, so a phone log proves
/// whether destination reads split the pass or read the
/// attachment in place.
pub(crate) fn note_dest_input() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: destination input attachment ON (no pass split)"
        );
    });
}

/// Say once that a final pass kept the native extent under
/// a raised internal resolution, so a run that looks
/// unscaled names why instead of reading as a dead setting.
pub(crate) fn note_internal_resolution_native() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: internal resolution 2x asked, final pass shape keeps native extent"
        );
    });
}
