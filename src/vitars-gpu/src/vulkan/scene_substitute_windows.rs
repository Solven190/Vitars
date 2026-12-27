//! Judging a scene's memory windows against the surfaces
//! earlier passes rendered: GPU fills where a copy spells
//! the window whole, the raw64 CPU fill where it cannot,
//! and a whole-scene refusal over any other surface.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::refusal::IneligibleReason;
use super::refusal::note_refusal_keyed;
use super::scene_chain_shape::ClaimedStats;
use super::scene_draw_window::window_fill_copies;
use super::scene_draw_window::window_overlaps;
use super::scene_earlier_pass::EarlierPlane;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_plan::WindowFill;
use super::scene_plan::WindowFills;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::draw_rasterises;
use super::scene_retained_colour::LiveColour;
use super::scene_shape_detail::surface_detail;
use std::sync::Arc;
use vitars_platform::gpu::RenderScene;

/// The window fills this scene's memory windows take from
/// earlier surfaces, and whether a raw64 window forces the
/// clone its CPU fill lands in. `claimed` counts the fills
/// standing at the end, a withdrawn fill uncounted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn judge_substitute_windows(
    scene: &RenderScene,
    live: &[LiveColour],
    earlier_planes: &[EarlierPlane],
    overlaps: &dyn Fn(u32, u64, &TargetSurface) -> bool,
    claimed: &mut ClaimedStats,
) -> PlanResult<(WindowFills, bool)> {
    // A memory window naming an earlier pass's surface
    // reads bytes that pass rendered on the GPU, not the
    // captured guest bytes. Where every surface it meets
    // stands on the GPU in the identity byte layout -
    // raw64 and the four-byte formats at selector zero -
    // its tight rows copy into the packed window block in
    // this scene's command buffer, in pass order, and no
    // fence, readback or clone stands between the passes.
    // A standing raw64 window no copy spells whole keeps
    // the CPU fill below; a window over any other earlier
    // colour surface, standing or superseded, or over an
    // earlier plane at the ranges its guest format and
    // stride spell, refuses whole rather than binding
    // stale bytes. Judged after the bindings, as the
    // shape preflight judged them, so a texture refusal
    // keeps its name.
    let mut window_fills: WindowFills = Vec::new();
    let mut clone_forced = false;
    // One verdict a captured allocation: the same window
    // bound by two draws under spellings only one of
    // which a copy can align fills by the weaker verdict
    // whole, never half on the GPU and half stale.
    let mut window_verdicts: Vec<(usize, u32, bool)> = Vec::new();
    for draw in scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(scene, draw))
        .filter_map(|draw| draw.gxp.as_ref())
    {
        for set in [&draw.mem_windows, &draw.frag_mem_windows] {
            // A per-draw span places its windows by guest
            // address: a set naming a window off the word
            // grid cannot promise a copy's destination
            // alignment, so its windows keep the old verdict.
            let set_aligned = set.iter().all(|window| window.0 % 4 == 0);
            for window in set {
                let depth_overlap = earlier_planes.iter().any(|plane| {
                    plane
                        .ranges
                        .iter()
                        .any(|&(addr, bytes)| window_overlaps(window, addr, bytes))
                });
                let touching: Vec<usize> = live
                    .iter()
                    .enumerate()
                    .filter(|(_, slot)| overlaps(window.0, window.1.len() as u64, &slot.surface))
                    .map(|(index, _)| index)
                    .collect();
                let gpu_fill = if depth_overlap || touching.is_empty() || !set_aligned {
                    None
                } else {
                    let mut copies = Vec::new();
                    let mut spelled = true;
                    for &index in &touching {
                        let slot = &live[index];
                        match (slot.standing, slot.gpu) {
                            (true, Some(source)) => {
                                match window_fill_copies(window, &slot.surface, source) {
                                    Some(mut part) => copies.append(&mut part),
                                    None => spelled = false,
                                }
                            }
                            _ => spelled = false,
                        }
                        if !spelled {
                            break;
                        }
                    }
                    spelled.then_some(copies)
                };
                let key = (Arc::as_ptr(&window.1) as *const u8 as usize, window.0);
                let held = window_verdicts
                    .iter()
                    .find(|held| held.0 == key.0 && held.1 == key.1)
                    .map(|held| held.2);
                if let Some(copies) = gpu_fill.filter(|_| held != Some(false)) {
                    if held.is_none() {
                        window_verdicts.push((key.0, key.1, true));
                        claimed.split.window_fills += 1;
                        window_fills.push(WindowFill {
                            captured: window.1.clone(),
                            addr: window.0,
                            copies,
                        });
                    }
                    continue;
                }
                if held == Some(true) {
                    // A later spelling of a GPU-filled window no
                    // copy aligns: the fill leaves whole and the
                    // old verdict below answers every spelling.
                    window_verdicts
                        .iter_mut()
                        .find(|held| held.0 == key.0 && held.1 == key.1)
                        .expect("held checked")
                        .2 = false;
                    claimed.split.window_fills -= 1;
                    window_fills.retain(|fill| {
                        !(Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0)
                    });
                } else if held.is_none() && !touching.is_empty() {
                    window_verdicts.push((key.0, key.1, false));
                }
                let colour_overlap = touching.iter().any(|&index| {
                    !vitars_platform::gpu::raw64_color_format(live[index].surface.format)
                });
                if !depth_overlap
                    && !colour_overlap
                    && touching.iter().any(|&index| live[index].standing)
                {
                    // The raw64 CPU fill below, in the clone it
                    // forces.
                    clone_forced = true;
                }
                if depth_overlap || colour_overlap {
                    let class = if depth_overlap { "depth" } else { "colour" };
                    // Both claim families count into the key: a
                    // window crossing a plane and a colour
                    // surface refuses for both, and the class
                    // alone named only the first.
                    let depth_claims = earlier_planes
                        .iter()
                        .flat_map(|plane| plane.ranges.iter())
                        .filter(|&&(addr, bytes)| window_overlaps(window, addr, bytes))
                        .count();
                    let colour_claims = live
                        .iter()
                        .filter(|slot| {
                            !vitars_platform::gpu::raw64_color_format(slot.surface.format)
                                && overlaps(window.0, window.1.len() as u64, &slot.surface)
                        })
                        .count();
                    note_refusal_keyed(
                        IneligibleReason::MemoryWindow,
                        format!(
                            "chain window overlaps earlier {class} surface len {} depth-claims {} colour-claims {}",
                            window.1.len(),
                            depth_claims,
                            colour_claims
                        ),
                        || {
                            let mut planes: Vec<String> = Vec::new();
                            for plane in earlier_planes {
                                for &(addr, bytes) in &plane.ranges {
                                    if window_overlaps(window, addr, bytes) && planes.len() < 4 {
                                        planes.push(format!(
                                    "[range {:#x}+{} delta {} depth {:#x} stencil {:#x} colour {:#x} {}x{} scale {}x{}]",
                                    addr,
                                    bytes,
                                    i64::from(window.0) - i64::from(addr),
                                    plane.depth_addr,
                                    plane.stencil_addr,
                                    plane.colour_addr,
                                    plane.width,
                                    plane.height,
                                    plane.scale_x,
                                    plane.scale_y
                                ));
                                    }
                                }
                            }
                            let colour: Vec<String> = live
                                .iter()
                                .filter(|slot| {
                                    !vitars_platform::gpu::raw64_color_format(slot.surface.format)
                                        && overlaps(window.0, window.1.len() as u64, &slot.surface)
                                })
                                .take(4)
                                .map(|slot| {
                                    format!(
                                        "[{} standing {} delta {}]",
                                        surface_detail(&slot.surface),
                                        slot.standing,
                                        i64::from(window.0) - i64::from(slot.surface.addr)
                                    )
                                })
                                .collect();
                            format!(
                                "chain window {:#x}+{} overlaps earlier {} surface depth-claims {} [{}] colour-claims {} [{}]",
                                window.0,
                                window.1.len(),
                                class,
                                depth_claims,
                                planes.join(" "),
                                colour_claims,
                                colour.join(" ")
                            )
                        },
                    );
                    return refuse(IneligibleReason::MemoryWindow);
                }
            }
        }
    }
    Ok((window_fills, clone_forced))
}
