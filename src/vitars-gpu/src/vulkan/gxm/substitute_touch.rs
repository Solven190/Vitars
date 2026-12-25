//! Whether a scene is substitution's to judge at all.

use super::*;

/// Clone only when a window or binding could actually
/// take a substitution (or the inexact-overlay refusal):
/// a pass sampling nothing this frame rendered and no
/// retained surface is the scene as captured.
pub(super) fn substitute_touches(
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
                        plane.ranges.iter().any(|&(addr, bytes)| {
                            window_overlaps(window, addr, bytes)
                        })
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
                            ByteWriter::Plane { ranges, .. } => ranges.iter().any(
                                |&(addr, bytes)| {
                                    ranges_overlap(bound.tex.data_addr, range, addr, bytes)
                                },
                            ),
                            ByteWriter::Colour(_) => false,
                        })
                        || (bound.tex.guest_bytes_unwritten
                            && retained.images.keys().any(|key| {
                                ranges_overlap(
                                    bound.tex.data_addr,
                                    range,
                                    key.0,
                                    surface_bytes(key.3, key.1, key.2, key.4),
                                )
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
pub(super) fn substitute_claim_shape(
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
    let depth_exact = plane_shaped
        && exact_depth_claim(tex, earlier_planes, live);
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
                    .filter(|surface| {
                        surface_tight_intersects_descriptor(tex, surface)
                    })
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
