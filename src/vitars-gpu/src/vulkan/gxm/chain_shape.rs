//! Judging a chain shape and substituting rendered surfaces
//! a later pass samples or composes onto.

use super::*;

/// A draw's own index count: the GXP count when a shader pair is
/// present (the fixed-function count stays zero for shader draws in
/// the live builder), the fixed-function count otherwise.
pub(super) fn effective_index_count(draw: &GxmDraw) -> u32 {
    draw.gxp
        .as_ref()
        .map_or(draw.index_count, |gxp| gxp.index_count)
}

/// Whether any draw in `scene` rasterises into a `width` x `height`
/// target: a scene with none is exactly its clear, which this
/// renderer never presents or writes back as a drawn target.
pub(super) fn scene_draws_anything(scene: &RenderScene, width: u32, height: u32) -> bool {
    scene.draws.iter().any(|draw| {
        effective_index_count(draw) != 0
            && !draw
                .region_clip
                .rect_in(width, height)
                .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
    })
}

/// The extent a scene's depth and stencil planes cover:
/// the depth extent it rasterised at, else its colour
/// target's.
pub(super) fn plane_extent(scene: &RenderScene) -> (u32, u32) {
    scene
        .depth_extent
        .or_else(|| {
            scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
        })
        .unwrap_or((1, 1))
}

/// The earlier surfaces an overlay judgement weighed, in
/// pass order with their standing, for a refusal log: the
/// latest claiming target alone no longer says why a
/// descriptor the overlay cannot cover refused.
pub(super) fn overlay_summary(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene.target.as_ref().map(|target| {
                format!(
                    "[{:#x} {}x{} stride {} format {:#x} gamma {} live {}]",
                    target.data_addr,
                    target.width,
                    target.height,
                    target.stride_px,
                    target.format,
                    target.gamma,
                    live
                )
            })
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}

/// Claimed texture bindings a chain judged, and the
/// distinct claimed descriptors among them: their ratio is
/// the memo's compression, named in the chain timing line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ChainShapeStats {
    pub(super) claimed_bindings: u64,
    pub(super) distinct_claimed: u64,
}

#[cfg(test)]
pub(super) fn chain_shape(scenes: &[RenderScene]) -> Result<(), IneligibleReason> {
    chain_shape_counted(scenes).map(|_| ())
}

/// One target's shape for a refusal detail: every field
/// a seeding or sampling judgement reads, spelled once.
fn target_shape(target: &RttTarget) -> String {
    format!(
        "{:#x} {}x{} stride {} format {:#x} gamma {} msaa {}/{} kind {:?} guest_bpp {:?}",
        target.data_addr,
        target.width,
        target.height,
        target.stride_px,
        target.format,
        target.gamma,
        target.multisample,
        target.msaa_downscale,
        ColourKind::of(target),
        crate::gpu_state::gxm_color_bytes_per_pixel(target.format)
    )
}

/// How a later target sits over an earlier one, with the
/// pitch and format changes named: the relation a seed
/// would have to reinterpret.
fn overlap_relation(later: &RttTarget, earlier: &RttTarget) -> String {
    let end = |target: &RttTarget| {
        u64::from(target.data_addr).saturating_add(surface_bytes(
            target.stride_px,
            target.width,
            target.height,
            target.format,
        ))
    };
    let base = if later.data_addr == earlier.data_addr
        && later.width == earlier.width
        && later.height == earlier.height
        && later.stride_px == earlier.stride_px
    {
        "same-addr-extent-pitch"
    } else if later.data_addr == earlier.data_addr
        && later.width <= earlier.width
        && later.height <= earlier.height
    {
        "same-base-smaller"
    } else if later.data_addr == earlier.data_addr {
        "same-base-larger"
    } else if later.data_addr > earlier.data_addr && end(later) <= end(earlier) {
        "shifted-contained"
    } else if earlier.data_addr > later.data_addr && end(earlier) <= end(later) {
        "containing"
    } else {
        "partial-overlap"
    };
    let mut relation = base.to_string();
    if later.stride_px != earlier.stride_px {
        relation.push_str("+pitch-change");
    }
    if later.format != earlier.format {
        relation.push_str("+format-change");
    }
    relation
}

/// The overlap refusal in detail, once per distinct
/// shape: both targets whole, their relation, and
/// whether the standing overlay could have seeded the
/// later surface, so one log names the reinterpretation
/// no seed serves instead of the site alone.
fn note_overlap_refusal(
    scenes: &[RenderScene],
    index: usize,
    live: &[bool],
    earlier_index: usize,
    seedable: bool,
) {
    let (Some(later), Some(earlier)) = (
        scenes[index].target.as_ref(),
        scenes[earlier_index].target.as_ref(),
    ) else {
        return;
    };
    let end = |target: &RttTarget| {
        u64::from(target.data_addr).saturating_add(surface_bytes(
            target.stride_px,
            target.width,
            target.height,
            target.format,
        ))
    };
    let lo = u64::from(later.data_addr.max(earlier.data_addr));
    let hi = end(later).min(end(earlier));
    note_refusal(
        IneligibleReason::ChainShape,
        format!(
            "chain overlap scene {}/{} earlier {} relation {} delta {} overlap {:#x}..{:#x} ({} bytes) standing {} seedable {} later [{}] earlier [{}] overlay {}",
            index,
            scenes.len(),
            earlier_index,
            overlap_relation(later, earlier),
            i64::from(later.data_addr) - i64::from(earlier.data_addr),
            lo,
            hi,
            hi.saturating_sub(lo),
            live.get(earlier_index).copied().unwrap_or(false),
            seedable,
            target_shape(later),
            target_shape(earlier),
            overlay_summary(&scenes[..index], live)
        ),
    );
}

/// The unnamed or empty target refusal in detail, once
/// per distinct shape.
fn note_empty_refusal(scenes: &[RenderScene], index: usize, live: &[bool]) {
    let scene = &scenes[index];
    let Some(target) = scene.target.as_ref() else {
        return;
    };
    note_refusal(
        IneligibleReason::ChainShape,
        format!(
            "chain target scene {}/{} class {} draws {} draws_anything {} target [{}] overlay {}",
            index,
            scenes.len(),
            if target.data_addr == 0 {
                "addr0"
            } else {
                "no-effective-draw"
            },
            scene.draws.len(),
            scene_draws_anything(scene, target.width, target.height),
            target_shape(target),
            overlay_summary(&scenes[..index], live)
        ),
    );
}

fn record_refusal(
    first: &mut Option<(usize, IneligibleReason)>,
    families: &mut Vec<IneligibleReason>,
    index: usize,
    reason: IneligibleReason,
) {
    if first.is_none() {
        *first = Some((index, reason));
    }
    if !families.contains(&reason) {
        families.push(reason);
    }
}

/// Scenes judged past the first refusal in the dry-run
/// continuation: enough to name the refusals the first
/// one masks, bounded so a refused chain stays cheap.
const DRY_RUN_SHAPE_SCENES: usize = 32;

/// Whether a chain's shape is one `draw_chain` carries exactly.
/// Per-scene eligibility stays with `plan_scene`; this is only what
/// sequencing the scenes adds: target identity, composition and
/// sampling an earlier pass. Counts its claimed bindings.
///
/// A later target overlapping an earlier one composes
/// onto the surface contents the tiler load holds: where
/// the standing overlay spells its descriptor exactly,
/// the pass seeds from that overlay; the exact surface
/// and the same-extent reformat keep their exemptions.
/// On a refusal the remaining scenes are still judged,
/// bounded, under the standing the guest passes would
/// have left, so one log names every refusal family the
/// first one masks; the first refusal is the verdict.
pub(super) fn chain_shape_counted(
    scenes: &[RenderScene],
) -> Result<ChainShapeStats, IneligibleReason> {
    if scenes.is_empty() {
        return Err(refuse_err(IneligibleReason::NoTarget));
    }
    let mut stats = ChainShapeStats::default();
    // (scene, textures Arc, vertex stage, slot) -> claimed.
    let mut memo: HashMap<(usize, usize, bool, usize), bool> = HashMap::new();
    let mut pins: Vec<Arc<[GxpTex]>> = Vec::new();
    // Which earlier surfaces still stand as their address's
    // colour, as `draw_chain` marks them: a depth store
    // overlapping a surface ends its standing, and a sample
    // the overlay of the live surfaces cannot cover refuses
    // here rather than reading bytes a store replaced.
    let mut live: Vec<bool> = Vec::with_capacity(scenes.len());
    let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
    let mut first: Option<(usize, IneligibleReason)> = None;
    let mut families: Vec<IneligibleReason> = Vec::new();
    let mut capped = false;
    for (index, scene) in scenes.iter().enumerate() {
        if let Some((first_index, _)) = first
            && index > first_index + DRY_RUN_SHAPE_SCENES
        {
            capped = true;
            break;
        }
        let Some(target) = scene.target.as_ref() else {
            note_refusal(
                IneligibleReason::NoTarget,
                format!(
                    "chain target scene {}/{} class no-target draws {}",
                    index,
                    scenes.len(),
                    scene.draws.len()
                ),
            );
            record_refusal(&mut first, &mut families, index, IneligibleReason::NoTarget);
            live.push(false);
            ranges.push((0, 0));
            continue;
        };
        // An unnamed target cannot be matched to its sampler or
        // written back. A pass with no effective draw leaves its
        // surface untouched on hardware, so clearing it here would
        // invent pixels - and writing that clear back would corrupt
        // guest memory. Its bindings are still judged below, so
        // the dry-run names what else the chain would refuse.
        let draws_anything = scene_draws_anything(scene, target.width, target.height);
        if target.data_addr == 0 || !draws_anything {
            note_empty_refusal(scenes, index, &live);
            record_refusal(&mut first, &mut families, index, IneligibleReason::ChainShape);
        } else {
            // Naming that exact surface again composes onto
            // its image; the sample state may differ, as the
            // image a composition seeds from is the resolved
            // one either way. Same address, extent and pitch
            // under another format is a new surface over the
            // same bytes: it clears (or loads its own
            // retained image), never composes onto the
            // earlier kind's bytes. Any other overlap - a
            // sub-rectangle, another extent or pitch, a
            // shifted tile - seeds from the standing overlay
            // where that spells the target exactly, and
            // refuses where it does not.
            let mut seedable: Option<bool> = None;
            let mut refusing: Option<usize> = None;
            for (earlier_index, earlier) in scenes[..index].iter().enumerate() {
                let Some(earlier_target) = earlier.target.as_ref() else {
                    continue;
                };
                if retained_key(target) == retained_key(earlier_target) {
                    continue;
                }
                if target.data_addr == earlier_target.data_addr
                    && target.width == earlier_target.width
                    && target.height == earlier_target.height
                    && target.stride_px == earlier_target.stride_px
                {
                    continue;
                }
                if !ranges_overlap(
                    target.data_addr,
                    surface_bytes(
                        target.stride_px,
                        target.width,
                        target.height,
                        target.format,
                    ),
                    earlier_target.data_addr,
                    surface_bytes(
                        earlier_target.stride_px,
                        earlier_target.width,
                        earlier_target.height,
                        earlier_target.format,
                    ),
                ) {
                    continue;
                }
                let seedable = *seedable.get_or_insert_with(|| {
                    let standing: Vec<TargetSurface> = scenes[..index]
                        .iter()
                        .zip(&live)
                        .filter(|(_, standing)| **standing)
                        .filter_map(|(scene, _)| scene.target.as_ref().map(TargetSurface::from))
                        .collect();
                    target_descriptor(target)
                        .is_some_and(|descriptor| exact_overlay_sample(&descriptor, &standing))
                });
                if !seedable {
                    refusing = Some(earlier_index);
                }
            }
            if let Some(earlier_index) = refusing {
                note_overlap_refusal(scenes, index, &live, earlier_index, false);
                record_refusal(
                    &mut first,
                    &mut families,
                    index,
                    IneligibleReason::ChainShape,
                );
            }
        }
        // One judgement a distinct claimed descriptor a
        // scene: the verdict is a pure function of the scene
        // index and the descriptor, and the capture shares
        // one textures Arc across a binding set's draws, so
        // identity (Arc, stage, slot) names the descriptor
        // exactly. The Arc clone pins the identity for the
        // chain; a descriptor no draw shares simply misses.
        for draw in &scene.draws {
            let Some(gxp) = draw.gxp.as_ref() else {
                continue;
            };
            for (vertex, bound_textures) in [(false, &gxp.textures), (true, &gxp.vertex_textures)]
            {
                for (slot, bound) in bound_textures.iter().enumerate() {
                    let key = (
                        index,
                        Arc::as_ptr(bound_textures) as *const GxpTex as usize,
                        vertex,
                        slot,
                    );
                    let claimed = match memo.get(&key) {
                        Some(claimed) => *claimed,
                        None => {
                            let claimed = match judge_claimed_texture(
                                &bound.tex,
                                &scenes[..index],
                                &live,
                            ) {
                                Ok(claimed) => claimed,
                                Err(reason) => {
                                    record_refusal(&mut first, &mut families, index, reason);
                                    false
                                }
                            };
                            pins.push(bound_textures.clone());
                            memo.insert(key, claimed);
                            claimed
                        }
                    };
                    if claimed {
                        stats.claimed_bindings += 1;
                    }
                }
            }
        }
        // A memory window naming an earlier pass's surface
        // reads bytes that pass rendered on the GPU, not the
        // captured guest bytes - the capture may not even have
        // read the covered range. A raw64 target's readback
        // fills it byte for byte in `substitute_rendered`, as
        // on the wgpu chain; any other surface refuses whole
        // rather than binding stale bytes.
        'windows: for window in scene
            .draws
            .iter()
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.mem_windows.iter().chain(gxp.frag_mem_windows.iter()))
        {
            for earlier in &scenes[..index] {
                let (plane_width, plane_height) = plane_extent(earlier);
                let texels = (plane_width as u64).saturating_mul(plane_height as u64);
                let depth_overlap = window_overlaps(window, earlier.depth_addr, texels * 4)
                    || window_overlaps(window, earlier.stencil_addr, texels);
                let colour_overlap = earlier.target.as_ref().is_some_and(|target| {
                    !vitars_platform::gpu::raw64_color_format(target.format)
                        && window_overlaps(
                            window,
                            target.data_addr,
                            surface_bytes(
                                target.stride_px,
                                target.width,
                                target.height,
                                target.format,
                            ),
                        )
                });
                if depth_overlap || colour_overlap {
                    note_refusal(
                        IneligibleReason::MemoryWindow,
                        format!(
                            "chain window {:#x}+{} overlaps earlier {} surface depth {:#x} stencil {:#x} target {:#x}",
                            window.0,
                            window.1.len(),
                            if depth_overlap { "depth" } else { "colour" },
                            earlier.depth_addr,
                            earlier.stencil_addr,
                            earlier.target.as_ref().map_or(0, |t| t.data_addr)
                        ),
                    );
                    record_refusal(
                        &mut first,
                        &mut families,
                        index,
                        IneligibleReason::MemoryWindow,
                    );
                    break 'windows;
                }
            }
        }
        // A pass that drew stands, refused or not: the
        // dry-run judges later scenes under the standing
        // the guest chain would have left.
        live.push(target.data_addr != 0 && draws_anything);
        ranges.push((
            target.data_addr,
            surface_bytes(target.stride_px, target.width, target.height, target.format),
        ));
        if let Some((addr, range)) = depth_store_range(scene, crate::gpu_state::zls_on()) {
            mark_superseded(&ranges, &mut live, addr, range);
            mark_superseded(
                &ranges,
                &mut live,
                scene.stencil_addr,
                (target.width as u64).saturating_mul(target.height as u64),
            );
        }
    }
    if let Some((_, reason)) = first {
        if families.len() > 1 || capped {
            let names: Vec<&str> = families.iter().map(|family| family.as_str()).collect();
            note_refusal(
                reason,
                format!(
                    "dry-run chain refusals families [{}] scenes {} judged {} capped {}",
                    names.join(" "),
                    scenes.len(),
                    live.len(),
                    capped
                ),
            );
        }
        return Err(reason);
    }
    stats.distinct_claimed = memo.values().filter(|claimed| **claimed).count() as u64;
    Ok(stats)
}

/// Whether `surface` is the exact surface `target`
/// names again: the composition the GPU image seeds
/// whole, with no overlay reinterpretation.
fn exact_identity(surface: TargetSurface, target: &RttTarget) -> bool {
    surface.addr == target.data_addr
        && surface.width == target.width
        && surface.height == target.height
        && surface.stride_px == target.stride_px
        && surface.format == target.format
        && surface.gamma == target.gamma
}

/// The CPU seed for a pass whose target overlaps a
/// standing surface without naming it exactly: the
/// standing overlay's bytes under the target's own
/// descriptor, materialising only the standing slots
/// its tight rows touch. `None` where no non-exact
/// overlap exists - the exact image or the retained
/// start answers - and where no seed spells exactly,
/// which the same-extent reformat exemption falls back
/// through. A seed supersedes the exact image where
/// another overlapping surface wrote bytes the exact
/// image does not hold.
pub(super) fn overlap_seed(
    target: &RttTarget,
    live: &mut [LiveColour],
    materialize: &dyn Fn(ColourRef) -> Result<Arc<[u8]>, VulkanError>,
) -> Result<Option<Arc<[u8]>>, VulkanError> {
    let range = surface_bytes(target.stride_px, target.width, target.height, target.format);
    let overlaps = |surface: TargetSurface| {
        ranges_overlap(
            target.data_addr,
            range,
            surface.addr,
            surface_bytes(
                surface.stride_px,
                surface.width,
                surface.height,
                surface.format,
            ),
        )
    };
    // Only a standing overlap reinterprets the surface
    // contents: a superseded surface's bytes were replaced
    // by the store that ended it, and the exact image (or
    // the retained start) already holds what stands.
    if !live.iter().any(|slot| {
        slot.standing && overlaps(slot.surface) && !exact_identity(slot.surface, target)
    }) {
        return Ok(None);
    }
    let standing_count = live.iter().filter(|slot| slot.standing).count();
    let unavailable = |class: &str| {
        note_once(format!(
            "overlay seed unavailable class {} target [{}] standing {}",
            class,
            target_shape(target),
            standing_count
        ));
    };
    let Some(descriptor) = target_descriptor(target) else {
        unavailable("descriptor-unmapped");
        return Ok(None);
    };
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let standing_surfaces: Vec<TargetSurface> =
        standing.iter().map(|&index| live[index].surface).collect();
    if !exact_overlay_sample(&descriptor, &standing_surfaces) {
        unavailable("not-exact");
        return Ok(None);
    }
    for &index in &standing {
        if surface_tight_intersects_descriptor(&descriptor, &live[index].surface)
            && live[index].cpu.is_none()
        {
            let Some(gpu) = live[index].gpu else {
                unavailable("no-image");
                return Ok(None);
            };
            live[index].cpu = Some(materialize(gpu)?);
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
    let Some(bytes) = overlay_seed_bytes(target, &surfaces) else {
        unavailable("bytes-refused");
        return Ok(None);
    };
    note_once(format!(
        "overlay seed target [{}] standing {}",
        target_shape(target),
        standing_surfaces.len()
    ));
    Ok(Some(bytes.into()))
}

/// Scenes and draws the refusal dry-run scans: bounded,
/// so naming masked refusals stays cheap beside the
/// software frame the refusal already pays.
const DRY_RUN_MAX_SCENES: usize = 64;
const DRY_RUN_MAX_DRAWS: usize = 8192;

/// The refusal families a chain's scenes spell under the
/// pure early planning gates, each once per distinct
/// detail: target presence and extent, the MSAA sample
/// count and its depth hand-off, and per draw the
/// program, primitive, store window, cull, blend,
/// viewport and sampler gates. A bounded diagnostic for
/// a chain that already refused, so one log names the
/// refusals the first one masks; it plans nothing on
/// the device and judges no shader, texture-content or
/// attribute gate, and it changes no verdict.
pub(super) fn dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) -> Vec<(IneligibleReason, String)> {
    let mut out: Vec<(IneligibleReason, String)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut push = |reason: IneligibleReason, detail: String| {
        if seen.insert(format!("{}:{detail}", reason.as_str())) {
            out.push((reason, detail));
        }
    };
    let mut draws_seen = 0usize;
    'scenes: for (at, scene) in scenes.iter().take(DRY_RUN_MAX_SCENES).enumerate() {
        let index = scene_offset + at;
        let Some(target) = scene.target.as_ref() else {
            push(
                IneligibleReason::NoTarget,
                format!("scene {index} class no-target draws {}", scene.draws.len()),
            );
            continue;
        };
        if target.width == 0
            || target.height == 0
            || target.width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || target.height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            push(
                IneligibleReason::ResourceLimit,
                format!("scene {index} target [{}]", target_shape(target)),
            );
        }
        let skipped = |draw: &GxmDraw| {
            effective_index_count(draw) == 0
                || draw
                    .region_clip
                    .rect_in(target.width, target.height)
                    .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
        };
        if scene_draws_anything(scene, target.width, target.height) {
            let samples = if vitars_platform::gpu::raw64_color_format(target.format) {
                Some(1)
            } else {
                target_sample_count(
                    target.multisample,
                    target.msaa_downscale,
                    no_multisample(),
                )
            };
            match samples {
                None => push(
                    IneligibleReason::TargetMsaa,
                    format!("scene {index} target [{}]", target_shape(target)),
                ),
                Some(samples) if samples > 1 => {
                    let intent = depth_intent(
                        scene,
                        target.width,
                        target.height,
                        vk::Format::D32_SFLOAT_S8_UINT,
                        crate::gpu_state::zls_on(),
                    );
                    let depth_sample_store = retain_depth.get(at).copied().unwrap_or(false)
                        && intent.store.is_none()
                        && scene.depth_addr != 0
                        && !scene.draws.is_empty();
                    if intent.load.is_some() || intent.store.is_some() || depth_sample_store {
                        push(
                            IneligibleReason::TargetMsaa,
                            format!(
                                "scene {index} msaa-depth-hand-off samples {} depth {:#x} stencil {:#x} zls {:#x} retain_depth {} target [{}]",
                                samples,
                                scene.depth_addr,
                                scene.stencil_addr,
                                scene.zls_control,
                                retain_depth.get(at).copied().unwrap_or(false),
                                target_shape(target)
                            ),
                        );
                    }
                }
                Some(_) => {}
            }
        }
        for (draw_index, draw) in scene.draws.iter().enumerate() {
            draws_seen += 1;
            if draws_seen > DRY_RUN_MAX_DRAWS {
                break 'scenes;
            }
            if skipped(draw) {
                continue;
            }
            let Some(gxp) = draw.gxp.as_ref() else {
                push(
                    IneligibleReason::DrawWithoutGxp,
                    format!("scene {index} draw {draw_index}"),
                );
                continue;
            };
            if !matches!(
                gxp.primitive,
                0x0000_0000 | 0x0400_0000 | 0x0800_0000 | 0x0C00_0000 | 0x1000_0000 | 0x1400_0000
            ) {
                push(
                    IneligibleReason::Primitive,
                    format!(
                        "scene {index} draw {draw_index} primitive {:#x}",
                        gxp.primitive
                    ),
                );
            }
            if !gxp.frag_store_windows.is_empty() {
                push(
                    IneligibleReason::StoreWindow,
                    format!(
                        "scene {index} draw {draw_index} windows {}",
                        gxp.frag_store_windows.len()
                    ),
                );
            }
            if !matches!(gxp.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
                && cull_flags(gxp.cull_mode).is_none()
            {
                push(
                    IneligibleReason::BlendState,
                    format!(
                        "scene {index} draw {draw_index} cull mode {}",
                        gxp.cull_mode
                    ),
                );
            }
            let [_mask, color_func, alpha_func, color_src, color_dst, alpha_src, alpha_dst] =
                gxp.blend_state;
            if blend_component(color_func, color_src, color_dst).is_none()
                || blend_component(alpha_func, alpha_src, alpha_dst).is_none()
            {
                push(
                    IneligibleReason::BlendState,
                    format!(
                        "scene {index} draw {draw_index} blend state {:?}",
                        gxp.blend_state
                    ),
                );
            }
            if planned_viewport(gxp, target.width, target.height).is_none() {
                push(
                    IneligibleReason::Viewport,
                    format!(
                        "scene {index} draw {draw_index} viewport {:?} target {}x{}",
                        gxp.viewport, target.width, target.height
                    ),
                );
            }
            for (vertex, bound) in gxp
                .textures
                .iter()
                .map(|bound| (false, bound))
                .chain(gxp.vertex_textures.iter().map(|bound| (true, bound)))
            {
                if address_mode(bound.tex.addr_mode_u).is_none()
                    || address_mode(bound.tex.addr_mode_v).is_none()
                {
                    push(
                        if vertex {
                            IneligibleReason::VertexSampler
                        } else {
                            IneligibleReason::SamplerState
                        },
                        format!(
                            "scene {index} draw {draw_index} addr_modes {} {}",
                            bound.tex.addr_mode_u, bound.tex.addr_mode_v
                        ),
                    );
                }
            }
        }
    }
    out
}

/// Note the dry-run families for `scenes` (whose first
/// scene is chain scene `scene_offset`), each once per
/// distinct detail.
pub(super) fn note_dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) {
    for (reason, detail) in dry_run_refusals(scenes, retain_depth, scene_offset) {
        note_refusal(reason, format!("dry-run {detail}"));
    }
}

/// Judge one texture binding against the earlier scenes:
/// `Ok(true)` where an earlier surface claims it and the
/// claim is served exactly, `Ok(false)` where nothing
/// claims it, and a refusal where a claim no exact
/// spelling serves would bind stale bytes. Pure in the
/// descriptor and the earlier scenes with their standing,
/// which is what the caller's memo keys on.
fn judge_claimed_texture(
    texture: &GxmTexture,
    earlier: &[RenderScene],
    live: &[bool],
) -> Result<bool, IneligibleReason> {
    // An earlier surface claims this texture when its
    // priced range overlaps the texture's: the bytes
    // may be ones the GPU wrote and guest memory
    // never held, so a claim substitutes exactly or
    // refuses whole. Colour surfaces claim together,
    // as the overlay of the live ones in pass order -
    // a later pass reformatting an address overwrites
    // its tight rows and leaves the earlier bytes
    // elsewhere, which is the measured G-buffer
    // chain. A neighbouring surface the texture
    // merely sits beside claims it only through that
    // priced overlap; the overlay covering the
    // descriptor's tight rows is what answers it,
    // whichever pass wrote each byte.
    let texture_bytes = texture_guest_bytes(texture);
    let plane_claim = |scene: &RenderScene| {
        let (plane_width, plane_height) = plane_extent(scene);
        let texels = (plane_width as u64).saturating_mul(plane_height as u64);
        ranges_overlap(
            texture.data_addr,
            texture_bytes,
            scene.depth_addr,
            texels.saturating_mul(4),
        ) || ranges_overlap(texture.data_addr, texture_bytes, scene.stencil_addr, texels)
    };
    // An exact depth or stencil plane sample is
    // served from the retained surface, converted to
    // the declared format, while no later pass wrote
    // over the descriptor's bytes: a later plane
    // claiming them, or a later colour surface whose
    // tight rows touch them. It is judged before the
    // colour overlay: a title allocates depth beside
    // colour, so the plane's address lies inside a
    // colour surface's range and a range match would
    // claim it for the colour image.
    let depth_exact = earlier
        .iter()
        .rposition(|scene| exact_depth_sample(texture, scene).is_some())
        .is_some_and(|at| {
            earlier[at + 1..].iter().all(|later| {
                !plane_claim(later)
                    && !later.target.as_ref().is_some_and(|target| {
                        surface_tight_intersects_descriptor(
                            texture,
                            &TargetSurface::from(target),
                        )
                    })
            })
        });
    if depth_exact {
        return Ok(true);
    }
    let colour_claim = earlier.iter().rev().find_map(|scene| {
        scene.target.as_ref().filter(|target| {
            ranges_overlap(
                texture.data_addr,
                texture_bytes,
                target.data_addr,
                surface_bytes(target.stride_px, target.width, target.height, target.format),
            )
        })
    });
    let depth_claim = earlier.iter().rev().find(|scene| plane_claim(scene));
    if colour_claim.is_none() && depth_claim.is_none() {
        return Ok(false);
    }
    let live_surfaces: Vec<TargetSurface> = earlier
        .iter()
        .zip(live)
        .filter(|(_, live)| **live)
        .filter_map(|(scene, _)| scene.target.as_ref().map(TargetSurface::from))
        .collect();
    // A depth or stencil plane whose bytes the
    // descriptor reads, and no later colour write
    // overwrote, is not the colour overlay's to
    // answer, however exactly it covers the rest.
    let plane_unoverwritten = earlier.iter().enumerate().any(|(at, scene)| {
        let (plane_width, plane_height) = plane_extent(scene);
        let texels = (plane_width as u64).saturating_mul(plane_height as u64);
        [
            (scene.depth_addr, texels.saturating_mul(4)),
            (scene.stencil_addr, texels),
        ]
        .into_iter()
        .any(|(addr, bytes)| {
            descriptor_tight_intersects_range(texture, addr, bytes)
                && !descriptor_range_covered_by_surfaces(
                    texture,
                    &earlier[at + 1..]
                        .iter()
                        .zip(&live[at + 1..])
                        .filter(|(_, live)| **live)
                        .filter_map(|(scene, _)| {
                            scene.target.as_ref().map(TargetSurface::from)
                        })
                        .collect::<Vec<_>>(),
                    addr,
                    bytes,
                )
        })
    });
    // A plane-shaped descriptor away from every live
    // colour base names a plane, and substitution
    // leaves it to the depth conversion: when its
    // tight rows touch live colour bytes it reads
    // those bytes, not a plane, so the chain refuses
    // rather than converting a surface they replaced.
    let plane_shaped_colour = depth_sample_shape(texture, false).is_some()
        && !live_surfaces
            .iter()
            .any(|surface| surface.addr == texture.data_addr)
        && live_surfaces
            .iter()
            .any(|surface| surface_tight_intersects_descriptor(texture, surface));
    if exact_overlay_sample(texture, &live_surfaces)
        && !plane_unoverwritten
        && !plane_shaped_colour
    {
        return Ok(true);
    }
    if let Some(scene) =
        depth_claim.filter(|_| colour_claim.is_none() || plane_unoverwritten)
    {
        let (plane_width, plane_height) = plane_extent(scene);
        note_texture_refusal(format!(
            "chain depth overlap tex {:#x} {}x{} faces {} levels {} format {:#x} swizzle {:#x} row {} gamma {} unwritten {} texel {:?} earlier depth {:#x} stencil {:#x} target {:#x} {}x{}",
            texture.data_addr,
            texture.width,
            texture.height,
            texture.faces,
            texture.levels,
            texture.base_format,
            texture.swizzle,
            texture.row_bytes,
            texture.gamma,
            texture.guest_bytes_unwritten,
            texture.texel,
            scene.depth_addr,
            scene.stencil_addr,
            scene.target.as_ref().map_or(0, |t| t.data_addr),
            plane_width,
            plane_height
        ));
        return Err(IneligibleReason::Texture);
    }
    let target = colour_claim.expect("a claim without a plane claim is colour");
    note_texture_refusal(format!(
        "{} overlay {}",
        exact_target_refusal(
            "chain target inexact",
            texture,
            target.data_addr,
            target.width,
            target.height,
            target.stride_px,
            target.format,
            target.gamma,
        ),
        overlay_summary(earlier, live)
    ));
    Err(IneligibleReason::Texture)
}


/// A surface's guest byte extent, saturating: guest dimensions are
/// not yet extent-checked when chain shape is judged.
pub(super) fn surface_bytes(stride_px: u32, width: u32, height: u32, format: u32) -> u64 {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(format).unwrap_or(4) as u64;
    (stride_px.max(width) as u64)
        .saturating_mul(height as u64)
        .saturating_mul(bpp)
}

pub(super) fn ranges_overlap(a_addr: u32, a_bytes: u64, b_addr: u32, b_bytes: u64) -> bool {
    if a_addr == 0 || b_addr == 0 {
        return false;
    }
    let (a, b) = (a_addr as u64, b_addr as u64);
    a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
}

/// Whether sampling this texture in its own scene refuses:
/// unwritten guest bytes name pixels only the GPU holds,
/// and the scene's colour target is written by its own
/// draws, so either would bind stale bytes. Overlap with
/// the scene's depth or stencil plane alone does not: a
/// written descriptor's decoded snapshot is the guest data
/// at bind time - a recycled G-buffer allocation now
/// serving as depth, or a plane guest writeback filled -
/// and the upload carries that snapshot while the depth
/// attachment is a separate image.
pub(super) fn own_surface_sample_refused(texture: &GxmTexture, target_addr: u32, target_bytes: u64) -> bool {
    // Unwritten bytes alone do not refuse: a placeholder or
    // not-yet-streamed texture's decoded snapshot is guest
    // truth, and any surface that could claim the range was
    // substituted or checked before planning. Only sampling
    // the scene's own colour target binds stale bytes.
    ranges_overlap(
        texture.data_addr,
        texture_guest_bytes(texture),
        target_addr,
        target_bytes,
    )
}

/// The GPU conversion answering `texture` over `surfaces`
/// in pass order, where one spells it exactly: the one
/// surface whose tight rows the descriptor wholly names
/// through the conversion shader, or a byte view of
/// identity-encoded surfaces through copies. `gpus`
/// aligns with `surfaces` and `claiming` is the latest
/// surface whose priced range overlaps the descriptor;
/// a part with no GPU image, a device that cannot carry
/// the conversion, or a conversion pipeline the cache
/// cannot build - `convert_ready` probes it here, where
/// the CPU overlay can still answer - leaves the overlay
/// to it.
fn convert_bind(
    texture: &GxmTexture,
    surfaces: &[TargetSurface],
    gpus: &[Option<ColourRef>],
    claiming: Option<usize>,
    support: ConvertSupport,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
) -> Option<ConvertBind> {
    if support.shader && let Some(claiming) = claiming {
        let attempt = |index: usize,
                       ready: &mut dyn FnMut(ColourConvertSpec) -> bool|
         -> Option<ConvertBind> {
            let gpu = gpus[index]?;
            // An sRGB surface converts from its UNORM view,
            // so the shader recovers the raw bytes the
            // readback held; without that view the overlay
            // answers.
            if !gpu.sampleable
                || (gpu.kind == ColourKind::Srgb8
                    && gpu.present_view == vk::ImageView::null())
            {
                return None;
            }
            let spec = convert_spec(texture, &surfaces[index])?;
            ready(spec).then_some(ConvertBind::Shader { spec, source: gpu })
        };
        // The claiming surface first: where it converts,
        // its tight rows cover the descriptor whole and no
        // later surface overlaps it, so it is the writer.
        if let Some(bind) = attempt(claiming, convert_ready) {
            return Some(bind);
        }
        // Otherwise the writer is the latest surface whose
        // tight rows the descriptor actually touches - a
        // neighbouring surface may claim the priced range
        // through its padding alone. Only that surface may
        // convert: an earlier one would ignore the bytes
        // it overwrote, and a composite no one surface
        // covers keeps the overlay.
        if let Some(writer) = (0..=claiming)
            .rev()
            .find(|&index| surface_tight_intersects_descriptor(texture, &surfaces[index]))
            && writer != claiming
            && let Some(bind) = attempt(writer, convert_ready)
        {
            return Some(bind);
        }
    }
    if support.byte
        && let Some((parts, selector, offset, texel_bytes)) = byte_view_parts(texture, surfaces)
    {
        let mut copies = Vec::with_capacity(parts.len());
        for part in parts {
            copies.push(ByteCopy {
                source: gpus[part.index]?,
                guest_bpp: part.guest_bpp,
                pitch_px: part.pitch_px,
                rows: part.rows,
                shift: part.shift,
            });
        }
        let format = match texture.texel {
            TexelSeam::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            TexelSeam::Rg32Float => vk::Format::R32G32_SFLOAT,
            _ if texture.gamma => vk::Format::R8G8B8A8_SRGB,
            _ => vk::Format::R8G8B8A8_UNORM,
        };
        return Some(ConvertBind::Byte {
            copies,
            row_bytes: texture.row_bytes,
            selector,
            offset,
            texel_bytes,
            format,
        });
    }
    None
}

/// One materialisation's shape in the log, once per
/// distinct shape: the site that paid the fence wait,
/// the descriptor whole, its offset from the surface it
/// names, the conversion support the device offered, and
/// every surface its tight rows touch. A chain still
/// paying materialisations names exactly which spelling
/// no GPU path took, instead of a count alone.
fn note_materialisation(
    site: &str,
    texture: &GxmTexture,
    base_addr: u32,
    touching: &[TargetSurface],
    support: ConvertSupport,
) {
    let surfaces: Vec<String> = touching
        .iter()
        .map(|surface| {
            format!(
                "[{:#x} {}x{} stride {} format {:#x} gamma {} kind {:?}]",
                surface.addr,
                surface.width,
                surface.height,
                surface.stride_px,
                surface.format,
                surface.gamma,
                surface_kind(surface)
            )
        })
        .collect();
    note_once(format!(
        "materialisation {site} tex {:#x} offset {} {}x{} row {} format {:#x}          selector {} texel {:?} faces {} levels {} mip_filter {} gamma {}          unwritten {} support shader {} byte {} surfaces [{}]",
        texture.data_addr,
        i64::from(texture.data_addr) - i64::from(base_addr),
        texture.width,
        texture.height,
        texture.row_bytes,
        texture.base_format,
        selector(texture),
        texture.texel,
        texture.faces,
        texture.levels,
        texture.mip_filter,
        texture.gamma,
        texture.guest_bytes_unwritten,
        support.shader,
        support.byte,
        surfaces.join(" ")
    ));
}

/// `scene` with every texture naming already-drawn targets
/// served from those surfaces instead of the stale guest
/// bytes: bound directly from the retained GPU image where
/// the descriptor spells it exactly, and carrying the
/// overlay of materialised bytes where it spells another
/// view. A target a later depth store superseded no longer
/// stands as the surface's colour and does not substitute.
/// Sampler state - filters, address modes, gamma, declared
/// levels - is the guest binding's own and stays. The scene
/// clones only where CPU bytes or a window fill replace
/// captured state; a direct bind alone borrows it whole.
pub(super) fn substitute_rendered<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(ColourRef) -> Result<Arc<[u8]>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds)> {
    // Standing surfaces in pass order, by live index.
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
    let surface_of = |slot: &LiveColour| slot.surface;
    let overlaps = |addr: u32, range: u64, surface: &TargetSurface| {
        ranges_overlap(
            addr,
            range,
            surface.addr,
            surface_bytes(surface.stride_px, surface.width, surface.height, surface.format),
        )
    };
    // Clone only when a window or binding could actually
    // take a substitution (or the inexact-overlay refusal):
    // a pass sampling nothing this frame rendered and no
    // retained surface is the scene as captured.
    let touches = scene.draws.iter().filter_map(|draw| draw.gxp.as_ref()).any(|gxp| {
            gxp.mem_windows
                .iter()
                .chain(gxp.frag_mem_windows.iter())
                .any(|window| {
                    standing.iter().any(|&index| {
                        let surface = surface_of(&live[index]);
                        vitars_platform::gpu::raw64_color_format(surface.format)
                            && overlaps(window.0, window.1.len() as u64, &surface)
                    })
                })
                || gxp
                    .textures
                    .iter()
                    .chain(gxp.vertex_textures.iter())
                    .any(|bound| {
                        let range = texture_guest_bytes(&bound.tex);
                    standing
                        .iter()
                        .any(|&index| overlaps(bound.tex.data_addr, range, &live[index].surface))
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
    });
    if !touches {
        return Ok((std::borrow::Cow::Borrowed(scene), Vec::new()));
    }
    // One binding's verdict from the scan: bind the GPU
    // image, substitute reconstructed bytes, or leave the
    // captured binding standing.
    enum Action {
        Direct,
        Cpu(Texels),
        Leave,
    }
    // One reconstruction per descriptor spelling a scene:
    // a lighting pass binding the same G-buffer surface in
    // many draws shares the one Texels handle, so neither
    // the per-texel reconstruction nor the texture cache's
    // byte compare repeats per binding. The standing and
    // retained surfaces do not change during this scan, so
    // the descriptor fields alone key the result; the tag
    // separates a live overlay from a retained one.
    type OverlayKey = [u64; 11];
    let mut overlay_memo: HashMap<OverlayKey, Texels> = HashMap::new();
    // Conversions memoise the same way: one spelling a
    // scene converts once however many draws bind it, and
    // planning dedupes the converted image by its sources.
    let mut convert_memo: HashMap<OverlayKey, SampleBind> = HashMap::new();
    let overlay_key = |retained: bool, tex: &GxmTexture| -> OverlayKey {
        [
            retained as u64,
            tex.data_addr as u64,
            tex.width as u64,
            tex.height as u64,
            tex.row_bytes as u64,
            tex.base_format as u64,
            tex.swizzle as u64,
            tex.faces as u64,
            tex.levels as u64,
            tex.gamma as u64
                | (tex.guest_bytes_unwritten as u64) << 1
                | (tex.compressed.is_some() as u64) << 2
                | (tex.planar_yuv.is_some() as u64) << 3
                | (tex.raw.is_some() as u64) << 4
                | (raw_payload_is_identity(tex) as u64) << 5
                | (tex.mip_filter as u64) << 6,
            tex.texel as u64,
        ]
    };
    // Standing surfaces and their GPU images, collected
    // once: neither changes during the scan (only a slot's
    // materialised CPU bytes fill in), so rebuilding these
    // vectors per binding was pure allocation.
    let standing_surfaces: Vec<TargetSurface> =
        standing.iter().map(|&index| live[index].surface).collect();
    let standing_gpus: Vec<Option<ColourRef>> =
        standing.iter().map(|&index| live[index].gpu).collect();
    let mut direct: DirectBinds = Vec::new();
    let mut actions: Vec<(usize, bool, usize, Action)> = Vec::new();
    let mut clone_needed = false;
    for (draw_index, draw) in scene.draws.iter().enumerate() {
        let Some(gxp) = draw.gxp.as_ref() else {
            continue;
        };
        if gxp
            .mem_windows
            .iter()
            .chain(gxp.frag_mem_windows.iter())
            .any(|window| {
                standing.iter().any(|&index| {
                    let surface = live[index].surface;
                    vitars_platform::gpu::raw64_color_format(surface.format)
                        && overlaps(window.0, window.1.len() as u64, &surface)
                })
            })
        {
            clone_needed = true;
        }
        for (vertex, bound_textures) in [(false, &gxp.textures), (true, &gxp.vertex_textures)] {
            for (binding_index, bound) in bound_textures.iter().enumerate() {
                let tex = &bound.tex;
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
                // descriptor: an exact spelling of it binds
                // its GPU image whole, with no readback, no
                // reconstruction and no upload.
                let claiming = standing
                    .iter()
                    .rev()
                    .copied()
                    .find(|&index| overlaps(tex.data_addr, range, &live[index].surface));
                if let Some(index) = claiming
                    && let Some(gpu) = live[index].gpu
                    && gpu.sampleable
                    && direct_sample(tex, &live[index].surface)
                {
                    direct.push((
                        draw_index,
                        vertex,
                        bound.unit as u32,
                        SampleBind::Direct(gpu),
                    ));
                    actions.push((draw_index, vertex, binding_index, Action::Direct));
                    continue;
                }
                let at_live_base = standing
                    .iter()
                    .any(|&index| live[index].surface.addr == tex.data_addr);
                // A memoised conversion answers only where a
                // fresh one could: a plane-shaped descriptor
                // away from a live base is the retained
                // depth surface's to answer, however an
                // identical spelling converted before.
                if (!plane_shaped || at_live_base)
                    && let Some(bind) = convert_memo
                        .get(&overlay_key(false, tex))
                        .or_else(|| convert_memo.get(&overlay_key(true, tex)))
                {
                    direct.push((draw_index, vertex, bound.unit as u32, bind.clone()));
                    actions.push((draw_index, vertex, binding_index, Action::Direct));
                    continue;
                }
                // A spelling no view binds directly may still
                // convert on the GPU: a float surface in its
                // own form, or the byte view of the surfaces
                // under it. Either queues behind the writers
                // in this scene's command buffer, where the
                // overlay reconstruction waited a fence and
                // crossed to the CPU.
                if !plane_shaped || at_live_base {
                    let claiming_at =
                        claiming.and_then(|index| standing.iter().position(|&held| held == index));
                    if let Some(convert) = convert_bind(
                        tex,
                        &standing_surfaces,
                        &standing_gpus,
                        claiming_at,
                        support,
                        convert_ready,
                    )
                    {
                        let bind = SampleBind::Convert(convert);
                        convert_memo.insert(overlay_key(false, tex), bind.clone());
                        direct.push((draw_index, vertex, bound.unit as u32, bind));
                        actions.push((draw_index, vertex, binding_index, Action::Direct));
                        continue;
                    }
                }
                if let Some(bytes) = overlay_memo
                    .get(&overlay_key(false, tex))
                    .or_else(|| overlay_memo.get(&overlay_key(true, tex)))
                {
                    clone_needed = true;
                    actions.push((
                        draw_index,
                        vertex,
                        binding_index,
                        Action::Cpu(bytes.clone()),
                    ));
                    continue;
                }
                // The live surfaces overlay in pass order: a
                // later pass overwrites its tight rows and
                // the earlier bytes remain elsewhere, so a
                // descriptor naming the old view of a
                // reformatted address reads both. Their bytes
                // materialise on demand and cache in the
                // live slot, so a surface crosses to the CPU
                // at most once a chain.
                // A cheap candidate test before the overlay
                // geometry: anchored at a standing surface's
                // base (or within the alias slack past it),
                // or a descriptor whose whole span sits
                // inside one standing surface's priced range
                // - a sub-rectangle deep inside a large
                // target. Every other binding skips the
                // attempt whole instead of allocating its
                // geometry per draw; the shared overlay
                // judgement decides the candidates exactly.
                let candidate = standing.iter().any(|&index| {
                    let surface = live[index].surface;
                    let base = surface.addr;
                    (tex.data_addr >= base
                        && tex.data_addr - base <= TARGET_SAMPLE_SLACK)
                        || (tex.data_addr >= base
                            && u64::from(tex.data_addr - base).saturating_add(range)
                                <= surface_bytes(
                                    surface.stride_px,
                                    surface.width,
                                    surface.height,
                                    surface.format,
                                ))
                });
                // Judge the overlay on geometry alone first:
                // materialising a surface the descriptor's
                // tight rows never touch, or one whose bytes
                // the overlay then refuses, pays a chain drain
                // and a full readback for nothing.
                let overlay = if candidate
                    && (!plane_shaped || at_live_base)
                    && exact_overlay_sample(tex, &standing_surfaces)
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
                    for &index in &standing {
                        if surface_tight_intersects_descriptor(tex, &live[index].surface)
                            && live[index].cpu.is_none()
                            && let Some(gpu) = live[index].gpu
                        {
                            live[index].cpu = Some(materialize(gpu)?);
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
                    overlay_sample_bytes(tex, &surfaces)
                } else {
                    None
                };
                let action = match overlay {
                    Some(bytes) => {
                        let bytes = Texels::ready(bytes);
                        overlay_memo.insert(overlay_key(false, tex), bytes.clone());
                        Action::Cpu(bytes)
                    }
                    None if !plane_shaped && claiming.is_some() => {
                        let surface = live[claiming.expect("checked")].surface;
                        note_texture_refusal(format!(
                            "{} overlay [{}]",
                            exact_target_refusal(
                                "rendered inexact",
                                tex,
                                surface.addr,
                                surface.width,
                                surface.height,
                                surface.stride_px,
                                surface.format,
                                surface.gamma,
                            ),
                            standing
                                .iter()
                                .map(|&index| {
                                    let surface = live[index].surface;
                                    format!(
                                        "[{:#x} {}x{} stride {} format {:#x} gamma {}]",
                                        surface.addr,
                                        surface.width,
                                        surface.height,
                                        surface.stride_px,
                                        surface.format,
                                        surface.gamma
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join(" ")
                        ));
                        return refuse(IneligibleReason::Texture);
                    }
                    None if tex.guest_bytes_unwritten => {
                        // Failing a live overlay, the image an
                        // earlier frame left there answers a
                        // sample whose guest bytes nothing
                        // wrote. Retained surfaces overlay in
                        // record order, as live passes do.
                        let held = retained.sample_overlay_keys(tex.data_addr, range);
                        if held.is_empty()
                            || (plane_shaped
                                && !held.iter().any(|key| key.0 == tex.data_addr))
                        {
                            Action::Leave
                        } else if let Some(key) = held.last().copied()
                            && let Some(entry) = retained.images.get(&key)
                            && let Some(gpu) = entry.reference(key)
                            && gpu.sampleable
                            && direct_sample(
                                tex,
                                &TargetSurface {
                                    addr: key.0,
                                    width: key.1,
                                    height: key.2,
                                    stride_px: key.3,
                                    format: key.4,
                                    gamma: key.5,
                                },
                            )
                        {
                            direct.push((
                                draw_index,
                                vertex,
                                bound.unit as u32,
                                SampleBind::Direct(gpu),
                            ));
                            Action::Direct
                        } else {
                            // As live: geometry first, and only
                            // surfaces the tight rows touch.
                            let geometries: Vec<TargetSurface> = held
                                .iter()
                                .map(|key| TargetSurface {
                                    addr: key.0,
                                    width: key.1,
                                    height: key.2,
                                    stride_px: key.3,
                                    format: key.4,
                                    gamma: key.5,
                                })
                                .collect();
                            // As live, a conversion answers
                            // before any byte materialises.
                            let gpus: Vec<Option<ColourRef>> = held
                                .iter()
                                .map(|key| {
                                    retained
                                        .images
                                        .get(key)
                                        .and_then(|entry| entry.reference(*key))
                                })
                                .collect();
                            if let Some(convert) = convert_bind(
                                tex,
                                &geometries,
                                &gpus,
                                Some(held.len() - 1),
                                support,
                                convert_ready,
                            ) {
                                let bind = SampleBind::Convert(convert);
                                convert_memo.insert(overlay_key(true, tex), bind.clone());
                                direct.push((draw_index, vertex, bound.unit as u32, bind));
                                Action::Direct
                            } else {
                                if exact_overlay_sample(tex, &geometries) {
                                    let touching: Vec<TargetSurface> = geometries
                                        .iter()
                                        .copied()
                                        .filter(|surface| {
                                            surface_tight_intersects_descriptor(tex, surface)
                                        })
                                        .collect();
                                    if held.iter().zip(&geometries).any(|(key, surface)| {
                                        surface_tight_intersects_descriptor(tex, surface)
                                            && retained.images[key].cpu.is_none()
                                            && retained.images[key].gpu.is_some()
                                    }) {
                                        note_materialisation(
                                            "retained",
                                            tex,
                                            held.last().map_or(tex.data_addr, |key| key.0),
                                            &touching,
                                            support,
                                        );
                                    }
                                    for (key, surface) in held.iter().zip(&geometries) {
                                        if !surface_tight_intersects_descriptor(tex, surface) {
                                            continue;
                                        }
                                        let entry =
                                            retained.images.get_mut(key).expect("key listed");
                                        if entry.cpu.is_none()
                                            && let Some(gpu) = entry.reference(*key)
                                        {
                                            entry.cpu = Some(materialize(gpu)?);
                                        }
                                    }
                                }
                                let surfaces: Vec<(TargetSurface, &[u8])> = held
                                    .iter()
                                    .map(|key| {
                                        (
                                            TargetSurface {
                                                addr: key.0,
                                                width: key.1,
                                                height: key.2,
                                                stride_px: key.3,
                                                format: key.4,
                                                gamma: key.5,
                                            },
                                        retained.images[key]
                                            .cpu
                                            .as_deref()
                                            .unwrap_or(&[]),
                                        )
                                    })
                                    .collect();
                                match overlay_sample_bytes(tex, &surfaces) {
                                    Some(bytes) => {
                                        let bytes = Texels::ready(bytes);
                                    overlay_memo
                                        .insert(overlay_key(true, tex), bytes.clone());
                                        Action::Cpu(bytes)
                                    }
                                    None if plane_shaped => Action::Leave,
                                    None => {
                                        let key = held.last().expect("held checked");
                                        note_texture_refusal(exact_target_refusal(
                                            "retained inexact",
                                            tex,
                                            key.0,
                                            key.1,
                                            key.2,
                                            key.3,
                                            key.4,
                                            key.5,
                                        ));
                                        return refuse(IneligibleReason::Texture);
                                    }
                                }
                            }
                        }
                    }
                    None => Action::Leave,
                };
                if matches!(action, Action::Cpu(_)) {
                    clone_needed = true;
                }
                actions.push((draw_index, vertex, binding_index, action));
            }
        }
    }
    if !clone_needed {
        return Ok((std::borrow::Cow::Borrowed(scene), direct));
    }
    let action_index: std::collections::HashMap<(usize, bool, usize), &Action> = actions
        .iter()
        .map(|(draw_at, vertex_at, binding_at, action)| {
            ((*draw_at, *vertex_at, *binding_at), action)
        })
        .collect();
    let mut scene = scene.clone();
    for (draw_index, draw) in scene.draws.iter_mut().enumerate() {
        let Some(gxp) = draw.gxp.as_mut() else {
            continue;
        };
        // Memory windows over an earlier raw64 target take
        // that target's bytes, in pass order so the latest
        // live pass wins. `chain_shape` already refused a
        // window over any other earlier surface.
        for window in gxp
            .mem_windows
            .iter_mut()
            .chain(gxp.frag_mem_windows.iter_mut())
        {
            for &index in &standing {
                let surface = live[index].surface;
                if !vitars_platform::gpu::raw64_color_format(surface.format)
                    || !overlaps(window.0, window.1.len() as u64, &surface)
                {
                    continue;
                }
                if live[index].cpu.is_none()
                    && let Some(gpu) = live[index].gpu
                {
                    note_once(format!(
                        "materialisation window {:#x}+{} offset {} support shader {}                          byte {} surface [{:#x} {}x{} stride {} format {:#x} gamma {} kind {:?}]",
                        window.0,
                        window.1.len(),
                        i64::from(window.0) - i64::from(surface.addr),
                        support.shader,
                        support.byte,
                        surface.addr,
                        surface.width,
                        surface.height,
                        surface.stride_px,
                        surface.format,
                        surface.gamma,
                        surface_kind(&surface)
                    ));
                    live[index].cpu = Some(materialize(gpu)?);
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
                    Action::Direct => {
                        bound.tex.guest_bytes_unwritten = false;
                    }
                    Action::Cpu(bytes) => {
                        let tex = &mut bound.tex;
                        tex.rgba = bytes.clone();
                        tex.guest_bytes_unwritten = false;
                        tex.row_bytes = tex.width * tex.texel.bytes_per_texel() as u32;
                        // The payloads name the guest bytes
                        // this image replaces; left standing,
                        // an expansion downstream would read
                        // the stale bytes instead.
                        tex.compressed = None;
                        tex.raw = None;
                        tex.planar_yuv = None;
                    }
                    Action::Leave => {}
                }
            }
        }
    }
    Ok((std::borrow::Cow::Owned(scene), direct))
}

/// Effective sampler LOD clamp: Vulkan requires `minLod <= maxLod`, so
/// a guest `lod_min` past the chain's last level clamps to it.
pub(super) fn effective_lod_min(lod_min: u32, levels: u32) -> u32 {
    lod_min.min(15).min(levels.saturating_sub(1))
}

/// The Vulkan viewport rectangle for one draw, or `None` when the
/// guest viewport is degenerate. Disabled and all-zero viewports cover
/// the whole target; a non-finite or zero-scale viewport refuses
/// the scene instead of becoming fullscreen.
pub(super) fn planned_viewport(
    gxp: &GxpRecompile,
    width: u32,
    height: u32,
) -> Option<(f32, f32, f32, f32)> {
    if gxp.viewport_enable == SCE_GXM_VIEWPORT_DISABLED
        || gxp.viewport.iter().all(|value| *value == 0.0)
    {
        return Some((0.0, 0.0, width as f32, height as f32));
    }
    if !gxp.viewport.iter().all(|value| value.is_finite())
        || gxp.viewport[1] <= 0.0
        || gxp.viewport[3] == 0.0
    {
        return None;
    }
    // A Vulkan viewport may extend past the framebuffer; the
    // scissor clips it, so the guest rectangle is exact here
    // where the wgpu helper must clamp it into the target.
    // Only a rectangle past every device's viewport bounds
    // (16384 at the Vulkan floor) refuses.
    let (x, y) = (
        gxp.viewport[0] - gxp.viewport[1],
        gxp.viewport[2] - gxp.viewport[3].abs(),
    );
    let (w, h) = (2.0 * gxp.viewport[1], 2.0 * gxp.viewport[3].abs());
    (x >= -16384.0 && y >= -16384.0 && w <= 16384.0 && h <= 16384.0).then_some((x, y, w, h))
}

/// Append `bytes` to an arena at `align`, returning the offset.
pub(super) fn arena_push(arena: &mut Vec<u8>, bytes: &[u8], align: usize) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(bytes.len())
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    // A generous but finite planning budget: a pathological scene
    // refuses cleanly instead of exhausting host memory.
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(offset, 0);
    arena.extend_from_slice(bytes);
    Ok(offset as u64)
}

/// Reserve `len` zeroed bytes in an arena at `align`,
/// returning the offset: uniform blocks written in place
/// instead of through a temporary vector a draw.
pub(super) fn arena_reserve(arena: &mut Vec<u8>, len: usize, align: usize) -> PlanResult<u64> {
    let offset = arena.len().next_multiple_of(align.max(1));
    let end = offset
        .checked_add(len)
        .ok_or_else(|| refuse_err(IneligibleReason::ResourceLimit))?;
    if end > 512 * 1024 * 1024 {
        return refuse(IneligibleReason::ResourceLimit);
    }
    arena.resize(end, 0);
    Ok(offset as u64)
}
