//! Whether a scene is substitution's to judge at all.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal_keyed;
use super::scene_direct_sample::direct_sample;
use super::scene_draw_window::window_overlaps;
use super::scene_earlier_pass::EarlierPlane;
use super::scene_earlier_pass::exact_depth_claim;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_mixed_overlay::ByteWriter;
use super::scene_overlay_cover::surface_tight_intersects_descriptor;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::colour_surface_overlaps;
use super::scene_plan_shape::draw_rasterises;
use super::scene_plan_surface::ColourRef;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_targets::RetainedTargets;
use super::scene_sample_plan::depth_sample_shape;
use super::scene_shape_detail::surface_detail;
use super::scene_shape_detail::surface_shape_key;
use super::scene_shape_detail::texture_shape_key;
use super::scene_texture_shape::texture_guest_bytes;
use super::surface_cache::ranges_overlap;
use vitars_platform::gpu::GxmTexture;
use vitars_platform::gpu::RenderScene;

/// Clone only when a window or binding could actually
/// take a substitution (or the inexact-overlay refusal):
/// a pass sampling nothing this frame rendered and no
/// retained surface is the scene as captured.
pub(crate) fn substitute_touches(
    scene: &RenderScene,
    live: &[LiveColour],
    retained: &RetainedTargets,
    writers: &[ByteWriter],
    earlier_planes: &[EarlierPlane],
    overlaps: &dyn Fn(u32, u64, &TargetSurface) -> bool,
) -> bool {
    scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(scene, draw))
        .filter_map(|draw| draw.gxp.as_ref())
        .any(|gxp| {
            gxp.mem_windows
                .iter()
                .chain(gxp.frag_mem_windows.iter())
                .any(|window| {
                    // A window over an earlier plane or a
                    // non-raw64 colour surface refuses
                    // below; a window over a standing raw64
                    // surface fills from it. Either way the
                    // scene is substitution's to judge.
                    earlier_planes.iter().any(|plane| {
                        plane
                            .ranges
                            .iter()
                            .any(|&(addr, bytes)| window_overlaps(window, addr, bytes))
                    }) || live.iter().any(|slot| {
                        overlaps(window.0, window.1.len() as u64, &slot.surface)
                            && (!vitars_platform::gpu::raw64_color_format(slot.surface.format)
                                || slot.standing)
                    })
                })
                || gxp
                    .textures
                    .iter()
                    .chain(gxp.vertex_textures.iter())
                    .any(|bound| {
                        let range = texture_guest_bytes(&bound.tex);
                        live.iter()
                            .any(|slot| overlaps(bound.tex.data_addr, range, &slot.surface))
                            || writers.iter().any(|writer| match writer {
                                ByteWriter::Plane { ranges, .. } => {
                                    ranges.iter().any(|&(addr, bytes)| {
                                        ranges_overlap(bound.tex.data_addr, range, addr, bytes)
                                    })
                                }
                                ByteWriter::Colour(_) => false,
                            })
                            || (bound.tex.guest_bytes_unwritten
                                && retained.entries.keys().any(|key| {
                                    colour_surface_overlaps(bound.tex.data_addr, range, key)
                                }))
                    })
        })
}

/// One binding's claim shape: whether it is plane-shaped,
/// its guest range, the latest standing surface claiming
/// it, whether it sits at a live base, and whether it
/// samples an earlier plane exactly. A plane-shaped
/// descriptor reading live colour away from every live
/// base refuses here, named whole.
pub(crate) fn substitute_claim_shape(
    tex: &GxmTexture,
    standing: &[usize],
    live: &[LiveColour],
    earlier_planes: &[EarlierPlane],
    standing_surfaces: &[TargetSurface],
    overlaps: &dyn Fn(u32, u64, &TargetSurface) -> bool,
) -> PlanResult<(bool, u64, Option<usize>, bool, bool)> {
    // A depth or stencil plane descriptor is a
    // colour sample only when it names a colour
    // target exactly, at its base: a U8 surface's
    // own texture form is the stencil plane's
    // shape too, and the address is what tells
    // them apart. Any other plane-shaped
    // descriptor is the retained surface's to
    // answer at plan time, converted.
    let plane_shaped = depth_sample_shape(tex, false).is_some();
    let range = texture_guest_bytes(tex);
    // The latest standing surface claiming this
    // descriptor, priced range and all.
    let claiming = standing
        .iter()
        .rev()
        .copied()
        .find(|&index| overlaps(tex.data_addr, range, &live[index].surface));
    let at_live_base = standing
        .iter()
        .any(|&index| live[index].surface.addr == tex.data_addr);
    let depth_exact = plane_shaped && exact_depth_claim(tex, earlier_planes, live);
    // A plane-shaped descriptor away from every
    // live colour base whose tight rows touch
    // live colour reads those bytes, not a
    // plane, unless it samples an earlier plane
    // exactly with nothing writing over it:
    // leaving it to the depth conversion would
    // bind a retained plane the colour
    // overwrote.
    if plane_shaped
        && !at_live_base
        && !depth_exact
        && standing_surfaces
            .iter()
            .any(|surface| surface_tight_intersects_descriptor(tex, surface))
    {
        note_texture_refusal_keyed(
            format!(
                "plane-shaped colour tex [{}] overlay [{}]",
                texture_shape_key(tex),
                standing_surfaces
                    .iter()
                    .map(|surface| format!("[{}]", surface_shape_key(surface)))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            || {
                // The surfaces its tight rows
                // touch, whole with their
                // deltas, and the claiming
                // surface where one prices it:
                // the colour the plane reading
                // would have overwritten.
                let touching: Vec<String> = standing_surfaces
                    .iter()
                    .filter(|surface| surface_tight_intersects_descriptor(tex, surface))
                    .map(|surface| {
                        format!(
                            "[{} delta {}]",
                            surface_detail(surface),
                            i64::from(tex.data_addr) - i64::from(surface.addr)
                        )
                    })
                    .collect();
                let claiming = claiming.map_or_else(
                    || "none".to_string(),
                    |index| surface_detail(&live[index].surface),
                );
                format!(
                    "plane-shaped colour tex {:#x} {}x{} format {:#x} swizzle {:#x} row {} unwritten {} claiming {} touching [{}]",
                    tex.data_addr,
                    tex.width,
                    tex.height,
                    tex.base_format,
                    tex.swizzle,
                    tex.row_bytes,
                    tex.guest_bytes_unwritten,
                    claiming,
                    touching.join(" ")
                )
            },
        );
        return refuse(IneligibleReason::Texture);
    }
    Ok((plane_shaped, range, claiming, at_live_base, depth_exact))
}

/// An earlier claim no standing answer spelled, by
/// kind and claimer index.
pub(crate) enum EarlierClaim {
    StandingPlaneShaped(usize),
    SupersededColour(usize),
    EarlierPlane(usize, u64),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn substitute_unanswered_claim(
    tex: &GxmTexture,
    range: u64,
    plane_shaped: bool,
    at_live_base: bool,
    claiming: Option<usize>,
    answered: bool,
    depth_exact: bool,
    live: &[LiveColour],
    earlier_planes: &[EarlierPlane],
    overlaps: &dyn Fn(u32, u64, &TargetSurface) -> bool,
) -> Option<EarlierClaim> {
    // Claims no standing answer spelled: a
    // plane-shaped descriptor a standing
    // surface prices away from its base, a
    // superseded colour surface, or an earlier
    // plane at its priced range. Either refuses
    // below rather than binding the guest bytes
    // the earlier render replaced, an exact
    // depth sample alone excepted. The claim
    // keeps its kind and claimer's shape for
    // the refusal's dedup key: folded into one
    // count, the three read as one refusal and
    // no log could say which surface to answer.
    // Kind and claimer by index, formatted
    // only where the refusal below is taken:
    // a retained answer may still serve this
    // binding, and the steady scan allocates
    // nothing for a claim it never names.
    if !answered && !depth_exact {
        if plane_shaped
            && !at_live_base
            && let Some(index) = claiming
        {
            Some(EarlierClaim::StandingPlaneShaped(index))
        } else if claiming.is_none()
            && let Some((index, _)) =
                live.iter().enumerate().rev().find(|(_, slot)| {
                    !slot.standing && overlaps(tex.data_addr, range, &slot.surface)
                })
        {
            Some(EarlierClaim::SupersededColour(index))
        } else {
            earlier_planes.iter().enumerate().find_map(|(at, plane)| {
                plane
                    .ranges
                    .iter()
                    .find(|&&(addr, bytes)| ranges_overlap(tex.data_addr, range, addr, bytes))
                    .map(|&(_, bytes)| EarlierClaim::EarlierPlane(at, bytes))
            })
        }
    } else {
        None
    }
}

/// Name an unanswered claim whole for the refusal log:
/// its kind and claimer in the dedup key, every claimer
/// in the record, formatted only where the refusal is
/// taken.
#[allow(clippy::too_many_arguments)]
pub(crate) fn note_unanswered_claim(
    tex: &GxmTexture,
    range: u64,
    plane_shaped: bool,
    at_live_base: bool,
    claiming: Option<usize>,
    standing: &[usize],
    live: &[LiveColour],
    earlier_planes: &[EarlierPlane],
    overlaps: &dyn Fn(u32, u64, &TargetSurface) -> bool,
    claim: EarlierClaim,
) {
    let (kind, claimer_shape) = match claim {
        EarlierClaim::StandingPlaneShaped(index) => (
            "standing-plane-shaped",
            surface_shape_key(&live[index].surface),
        ),
        EarlierClaim::SupersededColour(index) => {
            ("superseded-colour", surface_shape_key(&live[index].surface))
        }
        EarlierClaim::EarlierPlane(at, bytes) => {
            let plane = &earlier_planes[at];
            (
                "earlier-plane",
                format!(
                    "{}x{} scale {}x{} range-bytes {}",
                    plane.width, plane.height, plane.scale_x, plane.scale_y, bytes
                ),
            )
        }
    };
    note_texture_refusal_keyed(
        format!(
            "earlier claim inexact kind {} tex [{}] claimer [{}] standing {} live {} planes {}",
            kind,
            texture_shape_key(tex),
            claimer_shape,
            standing.len(),
            live.len(),
            earlier_planes.len()
        ),
        || {
            // Every claimer, not only
            // the kind the key names:
            // a descriptor two claims
            // cross refuses for both,
            // and answering one alone
            // would leave the other.
            let standing_claim = if plane_shaped && !at_live_base {
                claiming.map_or_else(
                    || "none".to_string(),
                    |index| {
                        let surface = live[index].surface;
                        format!(
                            "[{} delta {}]",
                            surface_detail(&surface),
                            i64::from(tex.data_addr) - i64::from(surface.addr)
                        )
                    },
                )
            } else {
                "none".to_string()
            };
            let superseded: Vec<String> = live
                .iter()
                .filter(|slot| !slot.standing && overlaps(tex.data_addr, range, &slot.surface))
                .take(4)
                .map(|slot| {
                    format!(
                        "[{} delta {}]",
                        surface_detail(&slot.surface),
                        i64::from(tex.data_addr) - i64::from(slot.surface.addr)
                    )
                })
                .collect();
            let superseded_total = live
                .iter()
                .filter(|slot| !slot.standing && overlaps(tex.data_addr, range, &slot.surface))
                .count();
            let mut planes: Vec<String> = Vec::new();
            let mut planes_total = 0usize;
            for plane in earlier_planes {
                for &(addr, bytes) in &plane.ranges {
                    if !ranges_overlap(tex.data_addr, range, addr, bytes) {
                        continue;
                    }
                    planes_total += 1;
                    if planes.len() < 4 {
                        planes.push(format!(
                            "[range {:#x}+{} delta {} depth {:#x} stencil {:#x} colour {:#x} {}x{} scale {}x{}]",
                            addr,
                            bytes,
                            i64::from(tex.data_addr)
                                - i64::from(addr),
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
            format!(
                "earlier claim inexact kind {} tex {:#x} {}x{} format {:#x} swizzle {:#x} row {} unwritten {} standing-plane-shaped {} superseded-colour {} [{}] earlier-plane {} [{}]",
                kind,
                tex.data_addr,
                tex.width,
                tex.height,
                tex.base_format,
                tex.swizzle,
                tex.row_bytes,
                tex.guest_bytes_unwritten,
                standing_claim,
                superseded_total,
                superseded.join(" "),
                planes_total,
                planes.join(" ")
            )
        },
    );
}

/// The standing surface's GPU image a descriptor binds
/// directly, where one spells it exactly.
pub(crate) fn direct_standing_bind(
    tex: &GxmTexture,
    standing: &[usize],
    live: &[LiveColour],
) -> Option<ColourRef> {
    // Direct binding is the first answer, over
    // every standing surface, not only the
    // claiming one: a neighbour may claim the
    // priced range through its padding while an
    // earlier surface spells the descriptor
    // exactly, and its image binds whole - no
    // conversion, copy or readback link for a
    // zero to hide in - where no later surface's
    // tight rows wrote over the descriptor.
    standing.iter().enumerate().rev().find_map(|(at, &index)| {
        let gpu = live[index].gpu?;
        (gpu.direct_view_ready()
            && direct_sample(tex, &live[index].surface)
            && !standing[at + 1..]
                .iter()
                .any(|&later| surface_tight_intersects_descriptor(tex, &live[later].surface)))
        .then_some(gpu)
    })
}
