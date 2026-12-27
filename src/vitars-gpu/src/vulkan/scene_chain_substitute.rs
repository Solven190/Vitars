//! Substituting rendered surfaces a later pass samples or
//! composes onto: direct binds, CPU byte windows and the
//! materialisation claims behind them.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::scene_chain_shape::ClaimedStats;
use super::scene_convert_support::ConvertSupport;
use super::scene_earlier_pass::EarlierPlane;
use super::scene_gates::PlanResult;
use super::scene_mixed_overlay::ByteWriter;
use super::scene_plan::WindowFills;
use super::scene_plan_plane::PlaneSource;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_shape::colour_surface_overlaps;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::DirectBinds;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plane_geometry::PlaneBytes;
use super::scene_plane_geometry::PlaneRequest;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_targets::RetainedTargets;
use super::scene_self_window::SelfWindowSpecCache;
use super::scene_substitute_clone::apply_substitute_clone;
use super::scene_substitute_scan::SubstituteScan;
use super::scene_substitute_touch::substitute_touches;
use super::scene_substitute_windows::judge_substitute_windows;
use std::sync::Arc;
use vitars_platform::gpu::RenderScene;

/// `scene` with every texture naming already-drawn targets
/// served from those surfaces instead of the stale guest
/// bytes: bound directly from the retained GPU image where
/// the descriptor spells it exactly, and carrying the
/// overlay of materialised bytes where it spells another
/// view. A descriptor crossing from the overlay into an
/// earlier plane carries the mixed reconstruction instead,
/// its plane bytes crossed through `plane_bytes` as colour
/// crosses through `materialize`; `writers` is the mixed
/// byte space [`byte_writers`] spelled for the passes
/// before this scene, its colour indices naming the
/// standing surfaces in their order; `earlier_planes`
/// spells those passes' planes for the window, exact
/// depth and unanswered-claim judgements. A target a
/// later depth store superseded no longer stands as the
/// surface's colour and does not substitute: a claim
/// only it answers refuses. Sampler
/// state - filters, address modes, gamma, declared
/// levels - is the guest binding's own and stays. The
/// scene clones only where CPU bytes or a window fill
/// replace captured state; a direct bind alone borrows it
/// whole.
#[cfg(test)]
pub(crate) fn substitute_rendered<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds)> {
    substitute_rendered_with_specs(
        scene,
        live,
        retained,
        materialize,
        convert_ready,
        support,
        writers,
        &[],
        plane_bytes,
        &mut |_, _| None,
        &mut |_| false,
        &mut |_| false,
        &mut SelfWindowSpecCache::default(),
    )
    .map(|(scene, direct, _, _)| (scene, direct))
}

/// [`substitute_rendered`] spelling self windows through
/// the chain's cache, shared across its scenes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn substitute_rendered_with_specs<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    earlier_planes: &[EarlierPlane],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
    plane_source: &mut dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource>,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
    self_specs: &mut SelfWindowSpecCache,
) -> PlanResult<(
    std::borrow::Cow<'a, RenderScene>,
    DirectBinds,
    WindowFills,
    ClaimedStats,
)> {
    let overlaps = colour_surface_overlaps;
    let touches = substitute_touches(scene, live, retained, writers, earlier_planes, &overlaps);
    if !touches {
        return Ok((
            std::borrow::Cow::Borrowed(scene),
            Vec::new(),
            Vec::new(),
            ClaimedStats::default(),
        ));
    }
    let (standing, direct, actions, mut clone_needed, mut claimed) = SubstituteScan::new(
        scene,
        live,
        retained,
        materialize,
        convert_ready,
        support,
        writers,
        earlier_planes,
        plane_bytes,
        plane_source,
        decode_ready,
        encode_ready,
        self_specs,
    )
    .scan()?;
    let (window_fills, window_clone) =
        judge_substitute_windows(scene, live, earlier_planes, &overlaps, &mut claimed)?;
    clone_needed |= window_clone;
    if !clone_needed {
        return Ok((
            std::borrow::Cow::Borrowed(scene),
            direct,
            window_fills,
            claimed,
        ));
    }
    apply_substitute_clone(
        scene,
        live,
        &standing,
        support,
        materialize,
        &overlaps,
        actions,
        direct,
        window_fills,
        claimed,
    )
}
