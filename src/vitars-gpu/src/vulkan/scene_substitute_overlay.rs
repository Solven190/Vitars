//! The live overlay reconstruction a binding attempts
//! before any retained answer or refusal.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::scene_chain_shape::ClaimedStats;
use super::scene_chain_shape::note_materialisation;
use super::scene_convert_support::ConvertSupport;
use super::scene_gates::PlanResult;
use super::scene_mixed_overlay::MixedPlan;
use super::scene_mixed_sample::mixed_overlay_sample_bytes_judged;
use super::scene_overlay_cover::OverlayVerdict;
use super::scene_overlay_cover::surface_tight_intersects_descriptor;
use super::scene_overlay_seed::overlay_sample_bytes_judged;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::surface_bytes;
use super::scene_plan_shape::surface_pitch_px;
use super::scene_plan_surface::ColourRef;
use super::scene_plane_geometry::PlaneBytes;
use super::scene_plane_geometry::PlaneRange;
use super::scene_plane_geometry::PlaneRequest;
use super::scene_plane_geometry::coalesce_plane_ranges;
use super::scene_retained_colour::LiveColour;
use super::scene_target_spelling::descriptor_bytes;
use super::surface_cache::ranges_overlap;
use std::sync::Arc;
use vitars_platform::gpu::GxmTexture;

/// The descriptor reconstructed from the standing
/// surfaces' overlay, mixed plane injections included,
/// or `None` where no candidate, plane shape or exact
/// overlay spelling serves it. The exact spelling and
/// the reconstruction answer from `verdict`, the
/// judgement's carried overlay verdict, so a
/// conversion that fell through leaves them nothing
/// to spell again. Materialisations and
/// plane crossings are counted into `claimed` as they
/// are paid.
#[allow(clippy::too_many_arguments)]
pub(crate) fn substitute_overlay(
    tex: &GxmTexture,
    plane_shaped: bool,
    at_live_base: bool,
    mixed: Option<&MixedPlan>,
    mixed_injects: bool,
    standing: &[usize],
    standing_surfaces: &[TargetSurface],
    live: &mut [LiveColour],
    claiming: Option<usize>,
    support: ConvertSupport,
    verdict: &mut OverlayVerdict,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
    plane_cache: &mut Vec<(PlaneWriter, PlaneBytes)>,
    claimed: &mut ClaimedStats,
) -> PlanResult<Option<Vec<u8>>> {
    // The live surfaces overlay in pass order: a
    // later pass overwrites its tight rows and
    // the earlier bytes remain elsewhere, so a
    // descriptor naming the old view of a
    // reformatted address reads both. Their bytes
    // materialise on demand and cache in the
    // live slot, so a surface crosses to the CPU
    // at most once a chain.
    // A cheap candidate test before the overlay
    // geometry, a superset of exactness: the
    // descriptor's tight span meets a standing
    // surface's priced range extended by the
    // one grace row past its end. Every byte
    // the overlay covers lies in that extended
    // range of the surface covering it - a
    // tight row, pitch padding, or the grace
    // row - so a composite two surfaces cover
    // between them, far from both bases and
    // contained in neither, still attempts.
    // Every other binding skips the attempt
    // whole instead of allocating its geometry
    // per draw; the shared overlay judgement
    // decides the candidates exactly.
    let desc_bpp =
        descriptor_bytes(tex.base_format).unwrap_or_else(|| tex.texel.bytes_per_texel()) as u64;
    let tight_span = (u64::from(tex.height.saturating_sub(1)))
        .saturating_mul(u64::from(tex.row_bytes))
        .saturating_add(u64::from(tex.width).saturating_mul(desc_bpp));
    let candidate = tex.height > 0
        && (mixed_injects
            || standing.iter().any(|&index| {
                let surface = live[index].surface;
                let bpp =
                    crate::gpu_state::gxm_color_bytes_per_pixel(surface.format).unwrap_or(4) as u64;
                let pitch = u64::from(surface_pitch_px(&surface)).saturating_mul(bpp);
                ranges_overlap(
                    tex.data_addr,
                    tight_span,
                    surface.addr,
                    surface_bytes(&surface).saturating_add(pitch),
                )
            }));
    // Judge the overlay on geometry alone first:
    // materialising a surface the descriptor's
    // tight rows never touch, or one whose bytes
    // the overlay then refuses, pays a chain drain
    // and a full readback for nothing.
    let overlay = if candidate
        && (!plane_shaped || at_live_base)
        && (mixed_injects || verdict.covers(tex, standing_surfaces, &[]))
    {
        let touching: Vec<TargetSurface> = standing
            .iter()
            .map(|&index| live[index].surface)
            .filter(|surface| surface_tight_intersects_descriptor(tex, surface))
            .collect();
        if standing.iter().any(|&index| {
            surface_tight_intersects_descriptor(tex, &live[index].surface)
                && live[index].cpu.is_none()
                && live[index].gpu.is_some()
        }) {
            note_materialisation(
                "live",
                tex,
                claiming.map_or(tex.data_addr, |index| live[index].surface.addr),
                &touching,
                support,
            );
        }
        let needed: Vec<usize> = standing
            .iter()
            .copied()
            .filter(|&index| {
                surface_tight_intersects_descriptor(tex, &live[index].surface)
                    && live[index].cpu.is_none()
                    && live[index].gpu.is_some()
            })
            .collect();
        if !needed.is_empty() {
            claimed.split.mat_live += needed.len() as u64;
            let colours: Vec<ColourRef> = needed
                .iter()
                .map(|&index| live[index].gpu.expect("filtered above"))
                .collect();
            for (&index, bytes) in needed.iter().zip(materialize(&colours)?) {
                live[index].cpu = Some(bytes);
            }
        }
        let surfaces: Vec<(TargetSurface, &[u8])> = standing
            .iter()
            .map(|&index| {
                (
                    live[index].surface,
                    live[index].cpu.as_deref().unwrap_or(&[]),
                )
            })
            .collect();
        if mixed_injects {
            // Cross only the tight ranges
            // this plan injects from each
            // writer, less what an earlier
            // binding already crossed; a
            // writer no retained surface
            // answers leaves the
            // reconstruction unspelled and
            // the refusal below names it.
            let plan = mixed.as_ref().expect("mixed_injects judged");
            let mut writers: Vec<PlaneWriter> = Vec::new();
            for injection in &plan.injections {
                if !writers.contains(&injection.writer) {
                    writers.push(injection.writer);
                }
            }
            for writer in writers {
                let wanted: Vec<PlaneRange> = plan
                    .injections
                    .iter()
                    .filter(|injection| injection.writer == writer)
                    .flat_map(|injection| {
                        injection
                            .segments
                            .iter()
                            .map(move |&(_, src, len)| PlaneRange {
                                stencil: injection.stencil,
                                offset: src,
                                len,
                            })
                    })
                    .collect();
                let missing = match plane_cache.iter().find(|(held, _)| *held == writer) {
                    Some((_, held)) => held.missing_ranges(&wanted),
                    None => coalesce_plane_ranges(&wanted),
                };
                if missing.is_empty() {
                    continue;
                }
                claimed.split.mat_plane += 1;
                let Some(crossed) = plane_bytes(&PlaneRequest {
                    writer: &writer,
                    ranges: &missing,
                })?
                else {
                    continue;
                };
                match plane_cache.iter_mut().find(|(held, _)| *held == writer) {
                    Some((_, held)) => {
                        held.segments.extend(crossed.segments);
                        held.copied_bytes += crossed.copied_bytes;
                    }
                    None => plane_cache.push((writer, crossed)),
                }
            }
            let recon_started = std::time::Instant::now();
            let bytes =
                mixed_overlay_sample_bytes_judged(tex, &surfaces, plan, plane_cache, verdict);
            claimed.split.recon += recon_started.elapsed();
            bytes
        } else {
            let recon_started = std::time::Instant::now();
            let bytes = overlay_sample_bytes_judged(tex, &surfaces, verdict);
            claimed.split.recon += recon_started.elapsed();
            bytes
        }
    } else {
        None
    };
    Ok(overlay)
}
