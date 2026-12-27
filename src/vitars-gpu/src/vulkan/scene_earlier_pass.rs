//! What the earlier passes of a chain left standing:
//! their depth and stencil planes as substitution
//! judges an exact sample against them, and the mixed
//! byte space their colour surfaces and planes wrote
//! in pass order.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::scene_draw_shape::depth_plane_ranges_or_sample;
use super::scene_draw_shape::plane_writer;
use super::scene_mixed_overlay::ByteWriter;
use super::scene_overlay_cover::surface_tight_intersects_descriptor;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::sample_scale_for_count;
use super::scene_plan_shape::scene_samples;
use super::scene_plan_surface::DepthPlane;
use super::scene_retained_colour::LiveColour;
use super::scene_sample_plan::depth_sample_shape;
use super::scene_texture_shape::texture_guest_bytes;
use super::surface_cache::ranges_overlap;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RenderScene;

/// One earlier pass's depth and stencil planes, as
/// substitution judges them: the guest ranges a window
/// or descriptor claim prices, the identity an exact
/// plane sample names, and where the pass sits among
/// the live colour slots, so a colour surface drawn
/// after the plane is told from the pass's own.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EarlierPlane {
    pub(crate) ranges: [(u32, u64); 2],
    pub(crate) depth_addr: u32,
    pub(crate) stencil_addr: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) scale_x: u32,
    pub(crate) scale_y: u32,
    pub(crate) colour_addr: u32,
    /// Live colour slots from this index drew after the
    /// plane: the pass's own colour drew before its
    /// depth store, so it is not among them.
    pub(crate) live_after: usize,
}

/// The planes of the drawn passes before a scene, in
/// pass order. The caller passes drawn passes only, as
/// `draw_chain` filters them; a pass naming no plane
/// contributes none.
pub(crate) fn earlier_planes<'a>(
    earlier: impl IntoIterator<Item = &'a RenderScene>,
) -> Vec<EarlierPlane> {
    let mut planes = Vec::new();
    let mut colour_slots = 0usize;
    for scene in earlier {
        if scene.depth_addr != 0 || scene.stencil_addr != 0 {
            let (width, height, scale_x, scale_y, colour_addr) = match scene.target.as_ref() {
                Some(target) => {
                    let (scale_x, scale_y) = sample_scale_for_count(scene_samples(target));
                    (
                        target.width,
                        target.height,
                        scale_x,
                        scale_y,
                        target.data_addr,
                    )
                }
                None => match scene.depth_extent {
                    Some((width, height)) => (width, height, 1, 1, 0),
                    None => (0, 0, 1, 1, 0),
                },
            };
            planes.push(EarlierPlane {
                ranges: depth_plane_ranges_or_sample(scene),
                depth_addr: scene.depth_addr,
                stencil_addr: scene.stencil_addr,
                width,
                height,
                scale_x,
                scale_y,
                colour_addr,
                live_after: colour_slots + usize::from(scene.target.is_some()),
            });
        }
        if scene.target.is_some() {
            colour_slots += 1;
        }
    }
    planes
}

/// Whether `texture` samples an earlier plane exactly,
/// with no later plane or colour surface writing over
/// its bytes: the sample the depth conversion answers,
/// judged before any colour range containing the plane.
/// The latest plane the descriptor names exactly is the
/// writer; a later plane claiming its priced range, or
/// a later colour surface whose tight rows touch it,
/// replaced what it would read.
pub(crate) fn exact_depth_claim(
    texture: &GxmTexture,
    planes: &[EarlierPlane],
    live: &[LiveColour],
) -> bool {
    let Some(spec) = depth_sample_shape(texture, false) else {
        return false;
    };
    let named = |plane: &EarlierPlane| {
        let plane_addr = match spec.plane {
            DepthPlane::Depth => plane.depth_addr,
            DepthPlane::Stencil => plane.stencil_addr,
        };
        plane_addr != 0
            && texture.data_addr == plane_addr
            && texture.data_addr != plane.colour_addr
            && ((texture.width == plane.width && texture.height == plane.height)
                || (texture.width == plane.width.saturating_mul(plane.scale_x)
                    && texture.height == plane.height.saturating_mul(plane.scale_y)))
    };
    let Some(at) = planes.iter().rposition(named) else {
        return false;
    };
    let range = texture_guest_bytes(texture);
    planes[at + 1..].iter().all(|later| {
        !later
            .ranges
            .iter()
            .any(|&(addr, bytes)| ranges_overlap(texture.data_addr, range, addr, bytes))
    }) && live[planes[at].live_after.min(live.len())..]
        .iter()
        .all(|slot| !surface_tight_intersects_descriptor(texture, &slot.surface))
}

/// The mixed byte space the earlier scenes left, in
/// pass order: each standing colour surface (the
/// overlay's surfaces, in their order) and each drawn
/// pass's planes behind its own colour, the depth store
/// being the later write within a pass. A plane writer
/// is injectable only where the chain retained it - its
/// store acts, or a later sample or mixed reader
/// retained it - and its guest form is known; otherwise
/// it stands by its spans and a byte it wrote last
/// refuses.
pub(crate) fn byte_writers(
    earlier: &[RenderScene],
    live: &[bool],
    drew: &[bool],
    retain: &[bool],
) -> (Vec<TargetSurface>, Vec<ByteWriter>) {
    let mut surfaces: Vec<TargetSurface> = Vec::new();
    let mut writers: Vec<ByteWriter> = Vec::new();
    for (at, scene) in earlier.iter().enumerate() {
        if !drew.get(at).copied().unwrap_or(false) {
            continue;
        }
        if live.get(at).copied().unwrap_or(false)
            && let Some(target) = scene.target.as_ref()
        {
            writers.push(ByteWriter::Colour(surfaces.len()));
            surfaces.push(TargetSurface::from(target));
        }
        let ranges = depth_plane_ranges_or_sample(scene);
        if ranges.iter().any(|&(addr, bytes)| addr != 0 && bytes > 0) {
            let writer = (depth_store_acts(scene) || retain.get(at).copied().unwrap_or(false))
                .then(|| plane_writer(scene))
                .flatten();
            writers.push(ByteWriter::Plane { ranges, writer });
        }
    }
    (surfaces, writers)
}

/// Whether `scene`'s depth-stencil FORCE_STORE would act:
/// the store a skipped pass must not lose. A load alone
/// writes nothing and does not block a skip; a later
/// sample of the attachment is the caller's chain-level
/// judgement (`retain_depth` in [`chain_pass`]).
pub(crate) fn depth_store_acts(scene: &RenderScene) -> bool {
    !scene.draws.is_empty()
        && scene.depth_addr != 0
        && scene.zls_control & 0x4 != 0
        && crate::gpu_state::zls_on()
}
