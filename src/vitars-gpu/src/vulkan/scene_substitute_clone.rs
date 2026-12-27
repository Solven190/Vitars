//! Applying substitution's verdicts to the cloned scene:
//! CPU reconstructions and direct binds written into the
//! captured bindings, raw64 windows filled from the live
//! surfaces in pass order.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::scene_chain_shape::ClaimedStats;
use super::scene_convert_support::ConvertSupport;
use super::scene_draw_shape::surface_kind;
use super::scene_draw_window::fill_window_from_raw;
use super::scene_gates::PlanResult;
use super::scene_plan::WindowFills;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::draw_is_effective;
use super::scene_plan_shape::draw_rasterises_in;
use super::scene_plan_shape::raster_extent;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::DirectBinds;
use super::scene_retained_colour::LiveColour;
use super::scene_shape_detail::note_once_keyed;
use super::scene_shape_detail::surface_shape_key;
use super::scene_target_spelling::descriptor_is_wide;
use std::sync::Arc;
use vitars_platform::gpu::GxpTex;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::TexelSeam;
use vitars_platform::gpu::Texels;

/// One binding's verdict from the substitution scan: bind
/// the GPU image, substitute reconstructed bytes, or leave
/// the captured binding standing.
pub(crate) enum SubstituteAction {
    Direct,
    Cpu(Texels),
    Leave,
}

/// One binding's mutation in a cloned list, normalised:
/// a direct bind whose guest bytes already stand written
/// mutates nothing and spells as no action, so two draws
/// whose verdicts differ only there still share.
enum ListMutation {
    Direct,
    Cpu(Texels),
}

impl ListMutation {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Direct, Self::Direct) => true,
            (Self::Cpu(held), Self::Cpu(other)) => held.same_decode(other),
            _ => false,
        }
    }
}

/// A mutated binding list and the verdict that built it,
/// keyed by the captured list's address and stage.
struct MutatedList {
    captured: usize,
    vertex: bool,
    verdict: Vec<Option<ListMutation>>,
    list: Arc<[GxpTex]>,
}

impl MutatedList {
    fn answers(&self, captured: usize, vertex: bool, verdict: &[Option<ListMutation>]) -> bool {
        self.captured == captured
            && self.vertex == vertex
            && self.verdict.len() == verdict.len()
            && self
                .verdict
                .iter()
                .zip(verdict)
                .all(|(held, asked)| match (held, asked) {
                    (None, None) => true,
                    (Some(held), Some(asked)) => held.same(asked),
                    _ => false,
                })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_substitute_clone<'a>(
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
    let action_index: vitars_platform::fasthash::FxHashMap<
        (usize, bool, usize),
        &SubstituteAction,
    > = actions
        .iter()
        .map(|(draw_at, vertex_at, binding_at, action)| {
            ((*draw_at, *vertex_at, *binding_at), action)
        })
        .collect();
    // Mutated binding lists by the captured list they came
    // from and the verdict they carry: draws sharing one
    // captured set under one verdict share the mutated
    // list whole, as they shared the capture, instead of
    // cloning the list a draw. The captured scene outlives
    // the clone, so a captured list's address names it
    // for the whole walk.
    let mut mutated: Vec<MutatedList> = Vec::new();
    // Raw64 window refills by the captured window they
    // came from: a refill is a function of the captured
    // allocation, its guest address and the standing
    // surfaces, all one across the draws naming that
    // window, so those draws share the refill whole, as
    // they shared the capture, instead of rebuilding it
    // a draw. The captured allocation is held, so its
    // identity cannot recycle while the clone walks.
    let mut refills: Vec<(u32, Arc<[u8]>, Arc<[u8]>)> = Vec::new();
    let extent = raster_extent(scene);
    let mut scene = scene.clone();
    for (draw_index, draw) in scene.draws.iter_mut().enumerate() {
        let rasterises = match extent {
            Some((width, height)) => draw_rasterises_in(draw, width, height),
            None => {
                draw_is_effective(draw)
                    && draw.region_clip.mode & 0xC000_0000 != vitars_platform::gpu::RegionClip::ALL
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
            if window_fills
                .iter()
                .any(|fill| Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0)
            {
                continue;
            }
            if let Some((_, _, filled)) = refills.iter().find(|(addr, captured, _)| {
                *addr == window.0
                    && captured.len() == window.1.len()
                    && Arc::ptr_eq(captured, &window.1)
            }) {
                window.1 = filled.clone();
                continue;
            }
            let captured_window = window.1.clone();
            let mut refilled = false;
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
                    refilled |= fill_window_from_raw(
                        window,
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        cpu,
                    );
                }
            }
            if refilled {
                claimed.split.clone_windows += 1;
                refills.push((window.0, captured_window, window.1.clone()));
            }
        }
        for vertex in [false, true] {
            let captured = if vertex {
                &gxp.vertex_textures
            } else {
                &gxp.textures
            };
            // The verdict this list carries, normalised to
            // its mutations: a list nothing mutates keeps
            // the captured Arc whole, where cloning it a
            // draw paid the binding list for no change.
            let verdict: Vec<Option<ListMutation>> = captured
                .iter()
                .enumerate()
                .map(|(binding_index, bound)| {
                    match action_index.get(&(draw_index, vertex, binding_index)) {
                        Some(SubstituteAction::Direct) if bound.tex.guest_bytes_unwritten => {
                            Some(ListMutation::Direct)
                        }
                        Some(SubstituteAction::Cpu(bytes)) => {
                            Some(ListMutation::Cpu((*bytes).clone()))
                        }
                        _ => None,
                    }
                })
                .collect();
            if verdict.iter().all(Option::is_none) {
                continue;
            }
            let captured_at = Arc::as_ptr(captured) as *const GxpTex as usize;
            let list = match mutated
                .iter()
                .find(|held| held.answers(captured_at, vertex, &verdict))
            {
                Some(held) => held.list.clone(),
                None => {
                    claimed.split.clone_lists += 1;
                    let mut list = captured.clone();
                    for (bound, mutation) in Arc::make_mut(&mut list).iter_mut().zip(&verdict) {
                        match mutation {
                            Some(ListMutation::Direct) => {
                                bound.tex.guest_bytes_unwritten = false;
                            }
                            Some(ListMutation::Cpu(bytes)) => {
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
                            None => {}
                        }
                    }
                    mutated.push(MutatedList {
                        captured: captured_at,
                        vertex,
                        verdict,
                        list: list.clone(),
                    });
                    list
                }
            };
            if vertex {
                gxp.vertex_textures = list;
            } else {
                gxp.textures = list;
            }
        }
    }
    claimed.split.clone += clone_started.elapsed();
    Ok((
        std::borrow::Cow::Owned(scene),
        direct,
        window_fills,
        claimed,
    ))
}
