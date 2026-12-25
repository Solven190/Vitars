//! Which passes of a chain keep their colour: the
//! readback judgement, the painted-region size behind
//! it, the retain judgement, and the store no reader
//! touches that both judgements leave behind.

use super::*;

/// Which passes of a chain read their colour back to the
/// CPU: the final picture, and the latest pass at each
/// address a small writeback could name - whole within the
/// texel cap, or a large target whose last painted region
/// is within it, which the caller's region rule may write
/// back in part. Every other pass stays on the GPU; an
/// over-inclusive region judgement here only costs a
/// readback the caller then declines.
pub(super) fn chain_readbacks(scenes: &[RenderScene], cap_texels: u32) -> Vec<bool> {
    let mut readbacks = vec![false; scenes.len()];
    // The presented pass is the last drawn colour pass:
    // a trailing depth-only pass reads no colour back.
    let final_colour = scenes
        .iter()
        .rposition(|scene| scene.target.as_ref().is_some_and(|t| t.data_addr != 0));
    if let Some(last) = final_colour {
        readbacks[last] = true;
    }
    if cap_texels == 0 {
        return readbacks;
    }
    for (index, scene) in scenes.iter().enumerate() {
        let Some(target) = scene.target.as_ref() else {
            continue;
        };
        // Only the latest pass at an address is its final
        // contents, which is what a writeback writes.
        if scenes[index + 1..].iter().any(|later| {
            later
                .target
                .as_ref()
                .is_some_and(|t| t.data_addr == target.data_addr)
        }) {
            continue;
        }
        // A raw multisample surface's resolved readback
        // is a picture, never writeback bytes for its
        // sample grid: only the final pass reads back.
        if raw_msaa(target) && Some(index) != final_colour {
            continue;
        }
        let texels = (target.width as u64).saturating_mul(target.height as u64);
        if texels <= cap_texels as u64 || painted_region_small(scenes, target, cap_texels) {
            readbacks[index] = true;
        }
    }
    readbacks
}

/// Whether the last draw into `target` painted a region
/// within the cap, by its region clip or viewport: the
/// shape a region writeback of a large target takes.
pub(super) fn painted_region_small(
    scenes: &[RenderScene], target: &RttTarget, cap_texels: u32,
) -> bool {
    let Some(draw) = scenes
        .iter()
        .rev()
        .find(|scene| {
            scene
                .target
                .as_ref()
                .is_some_and(|t| t.data_addr == target.data_addr)
        })
        .and_then(|scene| scene.draws.last())
    else {
        return false;
    };
    let small = |width: u64, height: u64| width.saturating_mul(height) <= cap_texels as u64;
    // The caller's region rule names the OUTSIDE mode's
    // rectangle; INSIDE bounds the paint the same way, so
    // either small rectangle reads back.
    if matches!(
        draw.region_clip.mode,
        vitars_platform::gpu::RegionClip::OUTSIDE | vitars_platform::gpu::RegionClip::INSIDE
    ) {
        let [x0, y0, x1, y1] = draw.region_clip.rect;
        if small(
            (x1.saturating_sub(x0) as u64).saturating_add(1),
            (y1.saturating_sub(y0) as u64).saturating_add(1),
        ) {
            return true;
        }
    }
    if draw.viewport_enable == SCE_GXM_VIEWPORT_DISABLED {
        return false;
    }
    let [xo, xs, yo, ys, ..] = draw.viewport;
    if ![xo, xs, yo, ys].iter().all(|value| value.is_finite()) {
        return false;
    }
    let span = |offset: f32, scale: f32| {
        let lo = (offset - scale.abs()).max(0.0);
        let hi = (offset + scale.abs()).max(0.0).ceil();
        (hi - lo).max(0.0) as u64
    };
    small(span(xo, xs), span(yo, ys))
}

/// Which passes retain their colour on the GPU: one a later
/// pass composes onto - exactly, or through the overlay
/// seed an overlapping target loads - samples or fills a
/// window from, and one still standing at the chain's end,
/// which becomes a retained surface for the next frame. A
/// pass nothing later reads and a depth store supersedes
/// pays no copy.
pub(super) fn chain_retains(scenes: &[RenderScene]) -> Vec<bool> {
    // Standing at the end, as `draw_chain` marks it: a depth
    // store overlapping a surface ends its standing.
    let mut standing = vec![true; scenes.len()];
    let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
    let final_colour = scenes
        .iter()
        .rposition(|scene| scene.target.as_ref().is_some_and(|t| t.data_addr != 0));
    for (index, scene) in scenes.iter().enumerate() {
        // A depth-only pass stands no colour surface, but
        // its depth store still supersedes earlier ones.
        match scene.target.as_ref() {
            Some(target) => ranges.push((target.data_addr, target_bytes(target))),
            None => ranges.push((0, 0)),
        }
        let keep = final_colour.filter(|final_at| index >= *final_at);
        let mut live: Vec<bool> = standing[..ranges.len()].to_vec();
        mark_depth_store_superseded(&ranges, &mut live, scene, crate::gpu_state::zls_on(), keep);
        standing[..ranges.len()].copy_from_slice(&live);
    }
    scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            let Some(target) = scene.target.as_ref() else {
                return false;
            };
            if standing[index] {
                return true;
            }
            let range = target_bytes(target);
            scenes[index + 1..].iter().any(|later| {
                later.target.as_ref().is_some_and(|t| {
                    retained_key(t) == retained_key(target)
                        || ranges_overlap(
                            t.data_addr,
                            target_bytes(t),
                            target.data_addr,
                            range,
                        )
                }) || later
                    .draws
                    .iter()
                    .filter_map(|draw| draw.gxp.as_ref())
                    .any(|gxp| {
                        gxp.textures
                            .iter()
                            .chain(gxp.vertex_textures.iter())
                            .any(|bound| {
                                ranges_overlap(
                                    bound.tex.data_addr,
                                    texture_guest_bytes(&bound.tex),
                                    target.data_addr,
                                    range,
                                )
                            })
                            || gxp
                                .mem_windows
                                .iter()
                                .chain(gxp.frag_mem_windows.iter())
                                .any(|window| {
                                    ranges_overlap(
                                        window.0,
                                        window.1.len() as u64,
                                        target.data_addr,
                                        range,
                                    )
                                })
                    })
            })
        })
        .collect()
}

/// Whether a pass stores its colour for no reader: a
/// pass neither retained on the GPU nor read back to the
/// CPU - no later pass composes onto, samples or fills a
/// window from it, it does not stand for the next frame,
/// and no writeback or present names it. Its render pass
/// discards the colour store, resolve target included,
/// instead of storing every tile for nothing, and the
/// timing line counts its passes and pixels. A
/// depth-only pass stores no colour at all.
pub(super) fn colour_store_unread(depth_only: bool, retain_colour: bool, readback: bool) -> bool {
    !depth_only && !retain_colour && !readback
}

