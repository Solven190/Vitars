//! Applying substitution's verdicts to the cloned scene:
//! CPU reconstructions and direct binds written into the
//! captured bindings, raw64 windows filled from the live
//! surfaces in pass order.

use super::*;

/// One binding's verdict from the substitution scan: bind
/// the GPU image, substitute reconstructed bytes, or leave
/// the captured binding standing.
pub(super) enum SubstituteAction {
    Direct,
    Cpu(Texels),
    Leave,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_substitute_clone<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    standing: &[usize],
    support: ConvertSupport,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    overlaps: &dyn Fn(u32, u64, &TargetSurface) -> bool,
    actions: Vec<(usize, bool, usize, SubstituteAction)>,
    direct: DirectBinds,
    window_fills: WindowFills,
    mut claimed: ClaimedStats,
) -> PlanResult<(
    std::borrow::Cow<'a, RenderScene>,
    DirectBinds,
    WindowFills,
    ClaimedStats,
)> {
    // The clone the CPU actions force, timed in segments
    // around the window materialisations inside it: their
    // fence wait is the caller's mat-wait, and counting
    // it here too would double it in the split.
    claimed.split.clone_draws += scene.draws.len() as u64;
    let mut clone_started = std::time::Instant::now();
    let action_index: std::collections::HashMap<(usize, bool, usize), &SubstituteAction> = actions
        .iter()
        .map(|(draw_at, vertex_at, binding_at, action)| {
            ((*draw_at, *vertex_at, *binding_at), action)
        })
        .collect();
    let extent = raster_extent(scene);
    let mut scene = scene.clone();
    for (draw_index, draw) in scene.draws.iter_mut().enumerate() {
        let rasterises = match extent {
            Some((width, height)) => draw_rasterises_in(draw, width, height),
            None => {
                draw_is_effective(draw)
                    && draw.region_clip.mode & 0xC000_0000
                        != vitars_platform::gpu::RegionClip::ALL
            }
        };
        if !rasterises {
            continue;
        }
        let Some(gxp) = draw.gxp.as_mut() else {
            continue;
        };
        // Memory windows over an earlier raw64 target take
        // that target's bytes, in pass order so the latest
        // live pass wins; a window over any other earlier
        // surface refused above.
        for window in gxp
            .mem_windows
            .iter_mut()
            .chain(gxp.frag_mem_windows.iter_mut())
        {
            // A GPU-filled window's bytes land in its
            // packed block at recording; filling the
            // captured copy too would pay the fence the
            // fill exists to remove.
            if window_fills.iter().any(|fill| {
                Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0
            }) {
                continue;
            }
            for &index in standing {
                let surface = live[index].surface;
                if !vitars_platform::gpu::raw64_color_format(surface.format)
                    || !overlaps(window.0, window.1.len() as u64, &surface)
                {
                    continue;
                }
                if live[index].cpu.is_none()
                    && let Some(gpu) = live[index].gpu
                {
                    let offset = i64::from(window.0) - i64::from(surface.addr);
                    note_once_keyed(
                        format!(
                            "materialisation window len {} offset {} support shader {} byte {} raw-seed {} surface [{} kind {:?}]",
                            window.1.len(),
                            offset,
                            support.shader,
                            support.byte,
                            support.raw_seed,
                            surface_shape_key(&surface),
                            surface_kind(&surface)
                        ),
                        || {
                            format!(
                                "materialisation window {:#x}+{} offset {} support shader {} byte {} raw-seed {} surface [{:#x} {}x{} stride {} format {:#x} gamma {} kind {:?}]",
                                window.0,
                                window.1.len(),
                                offset,
                                support.shader,
                                support.byte,
                                support.raw_seed,
                                surface.addr,
                                surface.width,
                                surface.height,
                                surface.stride_px,
                                surface.format,
                                surface.gamma,
                                surface_kind(&surface)
                            )
                        },
                    );
                    claimed.split.mat_window += 1;
                    claimed.split.clone += clone_started.elapsed();
                    let materialised = materialize(&[gpu]).map(|mut bytes| bytes.remove(0));
                    clone_started = std::time::Instant::now();
                    live[index].cpu = Some(materialised?);
                }
                if let Some(cpu) = &live[index].cpu {
                    fill_window_from_raw(
                        window,
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        cpu,
                    );
                }
            }
        }
        for (vertex, bound_textures) in [
            (false, Arc::make_mut(&mut gxp.textures)),
            (true, Arc::make_mut(&mut gxp.vertex_textures)),
        ] {
            for (binding_index, bound) in bound_textures.iter_mut().enumerate() {
                let Some(action) = action_index.get(&(draw_index, vertex, binding_index)) else {
                    continue;
                };
                match action {
                    SubstituteAction::Direct => {
                        bound.tex.guest_bytes_unwritten = false;
                    }
                    SubstituteAction::Cpu(bytes) => {
                        let tex = &mut bound.tex;
                        tex.rgba = bytes.clone();
                        tex.guest_bytes_unwritten = false;
                        // A float descriptor's reconstruction
                        // is half texels: the seam spells
                        // them, and gamma, a byte spelling,
                        // no longer darkens the lanes.
                        if descriptor_is_wide(tex.base_format) {
                            tex.texel = TexelSeam::Rgba16Float;
                            tex.gamma = false;
                        }
                        tex.row_bytes = tex.width * tex.texel.bytes_per_texel() as u32;
                        // The payloads name the guest bytes
                        // this image replaces; left standing,
                        // an expansion downstream would read
                        // the stale bytes instead.
                        tex.compressed = None;
                        tex.raw = None;
                        tex.planar_yuv = None;
                    }
                    SubstituteAction::Leave => {}
                }
            }
        }
    }
    claimed.split.clone += clone_started.elapsed();
    Ok((std::borrow::Cow::Owned(scene), direct, window_fills, claimed))
}
