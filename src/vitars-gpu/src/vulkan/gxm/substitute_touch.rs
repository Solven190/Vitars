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
