//! Judging whether a submitted chain may be held across
//! the next frame, and what its finish still owes.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::scene_chain_pending::DeferRefusal;
use super::scene_chain_pending::defer_refusal;
use super::scene_depth_store::depth_writeback_superseded;
use super::scene_draw_shape::surface_kind;
use super::scene_renderer::GxmFinalImage;
use super::scene_resources::InFlight;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_targets::DepthWritebackPlan;
use super::scene_retained_targets::depth_writeback_plan;
use super::scene_shape_detail::note_once;
use ash::vk;
use vitars_platform::gpu::RenderScene;

/// The predicted final image, the depth writeback plans
/// the finish executes, and the deferral refusal where
/// the chain may not be held.
pub(crate) fn judge_chain_deferral(
    presentable: bool,
    flights: &[(Option<usize>, InFlight)],
    target_count: usize,
    scenes: &[RenderScene],
    depth_writeback_texels: u32,
    live: &[LiveColour],
    retained_bytes: usize,
) -> (
    Option<GxmFinalImage>,
    Vec<(usize, DepthWritebackPlan)>,
    Option<DeferRefusal>,
) {
    // The final picture as submission already knows it:
    // the last pass's retained image, which the present
    // quad may sample queued behind the chain on the
    // same queue. Only a presentable final predicts;
    // anything else keeps the readback picture the
    // synchronous finish produces.
    let predicted = if presentable {
        flights
            .iter()
            .rev()
            .find(|(index, _)| *index == Some(target_count - 1))
            .and_then(|(_, flight)| flight.colour_ref)
            .filter(|colour| colour.present_view != vk::ImageView::null())
            .map(|colour| GxmFinalImage {
                image: colour.image,
                view: colour.present_view,
                width: colour.width,
                height: colour.height,
            })
    } else {
        None
    };
    // Depth writebacks planned whole now, so the finish
    // needs no scene. The gate reads the same
    // superseded-filtered plans the finish executes: a
    // plan a later pass overwrote owes guest memory
    // nothing, so it must not refuse the hold either.
    let zls_on = crate::gpu_state::zls_on();
    let raw_depth_plans: Vec<Option<DepthWritebackPlan>> = scenes
        .iter()
        .map(|scene| depth_writeback_plan(scene, zls_on, depth_writeback_texels))
        .collect();
    // Each plan rides a target entry: a colour pass's
    // own, a depth-only pass's the presented entry,
    // in scene order either way.
    let mut colour_at = 0usize;
    let entry_of: Vec<usize> = scenes
        .iter()
        .map(|scene| {
            if scene.target.is_some() {
                let at = colour_at;
                colour_at += 1;
                at
            } else {
                target_count - 1
            }
        })
        .collect();
    let depth_plans: Vec<(usize, DepthWritebackPlan)> = raw_depth_plans
        .iter()
        .enumerate()
        .filter_map(|(index, plan)| {
            plan.filter(|plan| !depth_writeback_superseded(&scenes[index + 1..], zls_on, plan))
                .map(|plan| (entry_of[index], plan))
        })
        .collect();
    // What the commit will record, in bytes: standing
    // slots only, an adopted source's ownership moving
    // to its composing slot as the commit spells it.
    let mut standing: Vec<bool> = live.iter().map(|slot| slot.standing).collect();
    for slot in live {
        if let Some(source) = slot.adopted_from {
            standing[source] = false;
        }
    }
    let record_bytes: usize = live
        .iter()
        .zip(&standing)
        .filter(|(_, standing)| **standing)
        .map(|(slot, _)| {
            let surface = slot.surface;
            surface_kind(&surface).readback_size(surface.width, surface.height) as usize
        })
        .sum();
    let refusal = defer_refusal(
        presentable,
        predicted.is_some(),
        !depth_plans.is_empty(),
        retained_bytes,
        record_bytes,
    );
    if let Some(reason) = refusal {
        note_once(format!("chain deferral refused: {}", reason.as_str()));
    }
    (predicted, depth_plans, refusal)
}
