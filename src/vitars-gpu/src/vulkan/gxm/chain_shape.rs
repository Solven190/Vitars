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

/// A draw's index count in whole primitives: a trailing
/// partial primitive assembles nothing on hardware, so
/// the count truncates to the primitive's multiple, and
/// a draw truncating to zero rasterises, samples and
/// stores nothing. `None` where the primitive encoding
/// is unknown or no shader pair names one: assembly
/// there is not this judgement's to guess.
pub(super) fn whole_index_count(draw: &GxmDraw) -> Option<u32> {
    let gxp = draw.gxp.as_ref()?;
    let multiple = match gxp.primitive {
        0x0400_0000 | 0x1400_0000 => 2,
        0x0800_0000 => 1,
        0x0000_0000 | 0x0C00_0000 | 0x1000_0000 => 3,
        _ => return None,
    };
    Some(gxp.index_count - gxp.index_count % multiple)
}

/// Whether `draw` assembles anything: indices naming at
/// least one whole primitive. An unknown primitive or a
/// draw with no shader pair stays effective where it
/// names indices at all - assembly there is not this
/// judgement's to guess, and planning refuses it by
/// name. A partial-only draw is not effective: it
/// rasterises, samples and stores nothing.
pub(super) fn draw_is_effective(draw: &GxmDraw) -> bool {
    effective_index_count(draw) != 0 && whole_index_count(draw) != Some(0)
}

/// Whether `draw` rasterises into a `width` x `height`
/// target: a whole primitive to assemble and a region
/// clip with area there. A draw that does not samples,
/// reads and stores nothing, so no judgement may refuse
/// a chain for its bindings or windows; an unknown
/// primitive or a draw with no shader pair stays
/// effective, as [`draw_is_effective`] spells it.
pub(super) fn draw_rasterises_in(draw: &GxmDraw, width: u32, height: u32) -> bool {
    draw_is_effective(draw)
        && !draw
            .region_clip
            .rect_in(width, height)
            .is_some_and(|(_, _, w, h)| w == 0 || h == 0)
}

/// The extent `scene` rasterises at: its colour
/// target's, else a depth-only pass's stated depth
/// extent. `None` where neither states one.
pub(super) fn raster_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    match scene.target.as_ref() {
        Some(target) => Some((target.width, target.height)),
        None => depth_only_extent(scene),
    }
}

/// Whether `draw` rasterises in `scene`, at the extent
/// the scene states. An extentless unnamed scene states
/// no clip area to judge, so only a partial primitive
/// or a clip-all draw rasterises nothing there.
pub(super) fn draw_rasterises(scene: &RenderScene, draw: &GxmDraw) -> bool {
    match raster_extent(scene) {
        Some((width, height)) => draw_rasterises_in(draw, width, height),
        None => {
            draw_is_effective(draw)
                && draw.region_clip.mode & 0xC000_0000
                    != vitars_platform::gpu::RegionClip::ALL
        }
    }
}

/// Whether any draw in `scene` rasterises into a `width` x `height`
/// target: a scene with none is exactly its clear, which this
/// renderer never presents or writes back as a drawn target.
pub(super) fn scene_draws_anything(scene: &RenderScene, width: u32, height: u32) -> bool {
    scene
        .draws
        .iter()
        .any(|draw| draw_rasterises_in(draw, width, height))
}

/// What one pass contributes to a chain. A pass with no
/// draws produces no pass at all, as on the wgpu chain:
/// neither colour nor depth is loaded, cleared or stored,
/// so skipping it is exact whatever surface it names,
/// unless it names no colour target, states a depth
/// extent and a later pass samples its depth exactly:
/// the wgpu chain encodes that pass and clears the
/// depth, so it draws its clear and retains it here,
/// its FORCE_LOAD and FORCE_STORE bits acting on
/// neither chain. Sampled with no extent stated, it
/// refuses by class rather than guessing one. A
/// pass whose draws all skip (no whole primitive, or a region clip
/// with no area) likewise paints and samples nothing, and
/// skipping it is exact while no depth store or later
/// depth sample would have read the attachment it cleared
/// or loaded; where a later pass reads its colour
/// surface, its clear is the picture that read sees, so
/// the pass draws its clear instead of skipping, and a
/// depth-only pass at a stated extent draws its clear
/// where its store acts or a later pass samples it,
/// loading and storing as named. A pass that draws into no named surface -
/// no target, or address zero - paints a surface nothing
/// can sample, compose onto or write back, so skipping it
/// is exact while it stores no depth, writes no guest
/// memory through a store window, and no later pass
/// samples its depth. An effective pass with no target
/// but a named depth surface at a stated extent draws
/// depth-only instead where its depth is read back - a
/// store, or a later exact sample: a render pass whose
/// sole attachment is the depth-stencil surface, loading
/// and storing it as named, so that read sees what it
/// wrote. Where nothing reads its depth the pass is
/// dead and skips exact, as an unnamed pass always did.
/// Every other shape refuses by class rather than
/// skipping a side effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChainPass {
    Draw,
    Skip,
    Refuse(&'static str),
}

/// Whether `scene`'s depth-stencil FORCE_STORE would act:
/// the store a skipped pass must not lose. A load alone
/// writes nothing and does not block a skip; a later
/// sample of the attachment is the caller's chain-level
/// judgement (`retain_depth` in [`chain_pass`]).
fn depth_store_acts(scene: &RenderScene) -> bool {
    !scene.draws.is_empty()
        && scene.depth_addr != 0
        && scene.zls_control & 0x4 != 0
        && crate::gpu_state::zls_on()
}

/// Whether any draw in `scene` would rasterise, at the
/// extent the scene states: a whole primitive to
/// assemble and a region clip with area there, or any
/// clip but clip-all where it states none.
pub(super) fn scene_has_effective_draw(scene: &RenderScene) -> bool {
    scene.draws.iter().any(|draw| draw_rasterises(scene, draw))
}

/// The depth extent a depth-only pass rasterises at,
/// where the shape spells one exactly: no colour target,
/// a named depth surface, and a stated extent inside the
/// surface cap. The capture carries no multisample count
/// for a target-less pass, so it rasterises at one
/// sample, as the wgpu depth-only encoding does.
pub(super) fn depth_only_extent(scene: &RenderScene) -> Option<(u32, u32)> {
    if scene.target.is_some() || scene.depth_addr == 0 {
        return None;
    }
    let (width, height) = scene.depth_extent?;
    (width != 0
        && height != 0
        && width <= vitars_platform::gpu::MAX_SURFACE_EXTENT
        && height <= vitars_platform::gpu::MAX_SURFACE_EXTENT)
        .then_some((width, height))
}

/// [`ChainPass`] for one scene, given whether a later pass
/// samples its depth or stencil plane exactly and whether
/// a later pass reads its colour surface.
pub(super) fn chain_pass(scene: &RenderScene, retain_depth: bool, colour_read: bool) -> ChainPass {
    if scene.draws.is_empty() {
        if retain_depth
            && scene.target.is_none()
            && (scene.depth_addr != 0 || scene.stencil_addr != 0)
        {
            return if depth_only_extent(scene).is_some() {
                ChainPass::Draw
            } else {
                ChainPass::Refuse("empty-depth-sampled-extentless")
            };
        }
        return ChainPass::Skip;
    }
    let draws_anything = scene_has_effective_draw(scene);
    if !draws_anything {
        if depth_only_extent(scene).is_some() && (depth_store_acts(scene) || retain_depth) {
            return ChainPass::Draw;
        }
        if depth_store_acts(scene) {
            return ChainPass::Refuse("no-effective-draw-depth-store");
        }
        if retain_depth {
            return ChainPass::Refuse("no-effective-draw-depth-sampled");
        }
        if colour_read
            && scene
                .target
                .as_ref()
                .is_some_and(|target| target.data_addr != 0)
        {
            return ChainPass::Draw;
        }
        return ChainPass::Skip;
    }
    match scene.target.as_ref() {
        Some(target) if target.data_addr != 0 => ChainPass::Draw,
        _ => {
            let store_window = scene.draws.iter().any(|draw| {
                // The linked spec beside the captured
                // windows: a capture that missed the
                // window does not make the guest write
                // skippable.
                draw_rasterises(scene, draw)
                    && draw.gxp.as_ref().is_some_and(|gxp| {
                        !gxp.frag_store_windows.is_empty()
                            || !vitars_shader::store_windows_for_fragment_blob(&gxp.fprog)
                                .is_empty()
                    })
            });
            if store_window {
                ChainPass::Refuse("unnamed-effective-draw-store-window")
            } else if depth_only_extent(scene).is_some() {
                // Depth-only: the store and the later
                // sample are served by drawing it, at
                // the extent its depth surface states.
                // Neither standing, nothing reads its
                // depth and the skip is exact.
                if depth_store_acts(scene) || retain_depth {
                    ChainPass::Draw
                } else {
                    ChainPass::Skip
                }
            } else if depth_store_acts(scene) {
                ChainPass::Refuse("unnamed-effective-draw-depth-store")
            } else if retain_depth {
                ChainPass::Refuse("unnamed-effective-draw-depth-sampled")
            } else {
                ChainPass::Skip
            }
        }
    }
}

/// Which passes a later effective draw reads the colour
/// surface of, by fragment or vertex texture binding or
/// memory window overlapping the target's guest range,
/// or by composing onto a target overlapping it, whose
/// load or seed reads the surface whole. Only a pass
/// whose draws all skip needs the verdict: it draws its
/// clear where the read stands, and skips exact where
/// nothing reads the surface it would have cleared.
pub(super) fn colour_read_flags(scenes: &[RenderScene]) -> Vec<bool> {
    scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            let Some(target) = scene.target.as_ref().filter(|t| t.data_addr != 0) else {
                return false;
            };
            if scene.draws.is_empty() || scene_has_effective_draw(scene) {
                return false;
            }
            let bytes = target_bytes(target);
            scenes[index + 1..].iter().any(|later| {
                // Composition: a later pass drawing into a
                // target overlapping this surface loads or
                // seeds from what stands there, so the
                // clear is part of its picture.
                let composes = later.target.as_ref().is_some_and(|later_target| {
                    later_target.data_addr != 0
                        && ranges_overlap(
                            later_target.data_addr,
                            target_bytes(later_target),
                            target.data_addr,
                            bytes,
                        )
                }) && scene_has_effective_draw(later);
                composes
                    || later
                        .draws
                        .iter()
                        .filter(|draw| draw_rasterises(later, draw))
                        .any(|draw| {
                            let Some(gxp) = draw.gxp.as_ref() else {
                                return false;
                            };
                            gxp.textures
                                .iter()
                                .chain(gxp.vertex_textures.iter())
                                .any(|bound| {
                                    let tex = &bound.tex;
                                    ranges_overlap(
                                        tex.data_addr,
                                        (tex.row_bytes.max(tex.width.saturating_mul(4)) as u64)
                                            .saturating_mul(tex.height as u64),
                                        target.data_addr,
                                        bytes,
                                    )
                                })
                                || gxp
                                    .mem_windows
                                    .iter()
                                    .chain(gxp.frag_mem_windows.iter())
                                    .any(|window| {
                                        window_overlaps(window, target.data_addr, bytes)
                                    })
                        })
            })
        })
        .collect()
}

/// The extent a scene's depth and stencil planes cover:
/// the depth extent it rasterised at, else its colour
/// target's.
pub(super) fn plane_extent(scene: &RenderScene) -> (u32, u32) {
    // The stored plane extent: a multisampled plane's
    // guest rows are sample rows, whichever way the
    // colour surface stores its own samples.
    let (width, height) = scene
        .depth_extent
        .or_else(|| {
            scene
                .target
                .as_ref()
                .map(|target| (target.width, target.height))
        })
        .unwrap_or((1, 1));
    let samples = scene.target.as_ref().map_or(1, scene_samples);
    let (scale_x, scale_y) = sample_scale_for_count(samples);
    (
        width.saturating_mul(scale_x),
        height.saturating_mul(scale_y),
    )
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
    chain_shape_counted(scenes, &retain_depth_flags(scenes)).map(|_| ())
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

/// A target's shape without its address: the dedup key
/// a refusal detail carrying addresses keys on, so a
/// new allocation spelling one refusal cannot spend
/// the log cap again.
fn target_shape_key(target: &RttTarget) -> String {
    format!(
        "{}x{} stride {} format {:#x} gamma {} msaa {}/{} kind {:?} guest_bpp {:?}",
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

/// A surface's shape without its address, for a dedup key.
fn surface_shape_key(surface: &TargetSurface) -> String {
    format!(
        "{}x{} stride {} format {:#x} gamma {}",
        surface.width, surface.height, surface.stride_px, surface.format, surface.gamma
    )
}

/// The overlay's shapes without addresses, for a dedup key.
fn overlay_key(scenes: &[RenderScene], live: &[bool]) -> String {
    let surfaces: Vec<String> = scenes
        .iter()
        .zip(live)
        .filter_map(|(scene, live)| {
            scene
                .target
                .as_ref()
                .map(|target| format!("[{} live {}]", target_shape_key(target), live))
        })
        .collect();
    format!("[{}]", surfaces.join(" "))
}

/// A descriptor's shape without its address, for a dedup key.
fn texture_shape_key(texture: &GxmTexture) -> String {
    format!(
        "{}x{} faces {} levels {} format {:#x} swizzle {:#x} row {} gamma {} unwritten {} texel {:?}",
        texture.width,
        texture.height,
        texture.faces,
        texture.levels,
        texture.base_format,
        texture.swizzle,
        texture.row_bytes,
        texture.gamma,
        texture.guest_bytes_unwritten,
        texture.texel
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
    let standing = live.get(earlier_index).copied().unwrap_or(false);
    note_refusal_keyed(
        IneligibleReason::ChainShape,
        format!(
            "chain overlap relation {} delta {} overlap {} standing {} seedable {} later [{}] earlier [{}] overlay {}",
            overlap_relation(later, earlier),
            i64::from(later.data_addr) - i64::from(earlier.data_addr),
            hi.saturating_sub(lo),
            standing,
            seedable,
            target_shape_key(later),
            target_shape_key(earlier),
            overlay_key(&scenes[..index], live)
        ),
        || {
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
                standing,
                seedable,
                target_shape(later),
                target_shape(earlier),
                overlay_summary(&scenes[..index], live)
            )
        },
    );
}

/// A pass the chain cannot skip exactly, in detail, once
/// per distinct shape: its class, draw and effective-draw
/// counts, the depth hand-off it names, and its target
/// whole, so one log says which side effect skipping
/// would have lost.
pub(super) fn note_pass_refusal(
    scenes: &[RenderScene],
    index: usize,
    live: &[bool],
    class: &str,
) {
    let scene = &scenes[index];
    let effective = scene
        .draws
        .iter()
        .filter(|draw| draw_is_effective(draw))
        .count();
    let target_key = scene
        .target
        .as_ref()
        .map_or_else(|| "none".to_string(), target_shape_key);
    note_refusal_keyed(
        IneligibleReason::ChainShape,
        format!(
            "chain pass class {} draws {} effective {} depth_named {} stencil_named {} zls {:#x} target [{}] overlay {}",
            class,
            scene.draws.len(),
            effective,
            scene.depth_addr != 0,
            scene.stencil_addr != 0,
            scene.zls_control,
            target_key,
            overlay_key(&scenes[..index], live)
        ),
        || {
            let target = scene
                .target
                .as_ref()
                .map_or_else(|| "none".to_string(), target_shape);
            format!(
                "chain pass scene {}/{} class {} draws {} effective {} depth {:#x} load {:#x} stencil {:#x} zls {:#x} target [{}] overlay {}",
                index,
                scenes.len(),
                class,
                scene.draws.len(),
                effective,
                scene.depth_addr,
                scene.depth_load_addr,
                scene.stencil_addr,
                scene.zls_control,
                target,
                overlay_summary(&scenes[..index], live)
            )
        },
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

/// Work judged past the first refusal, in draws,
/// bindings and earlier-surface checks: the scene cap
/// alone let one huge scene repeat unbounded geometry
/// beside the software frame the refusal already pays.
const DRY_RUN_SHAPE_WORK: usize = 65_536;

/// Whether a chain's shape is one `draw_chain` carries exactly.
/// Per-scene eligibility stays with `plan_scene`; this is only what
/// sequencing the scenes adds: target identity, composition and
/// sampling an earlier pass. Counts its claimed bindings. A pass
/// [`chain_pass`] skips exactly contributes nothing here: no
/// surface stands, no binding is judged, no window is read.
/// Which drawn pass the caller presents is `submit_chain`'s gate.
///
/// A later target whose tight rows an earlier surface
/// wrote composes onto the surface contents the tiler
/// load holds: where the standing overlay spells its
/// descriptor exactly, the pass seeds from that
/// overlay; the exact surface and the same-extent
/// reformat keep their exemptions, and an overlap in
/// pitch padding alone writes nothing the target
/// reads. On a refusal the remaining scenes are still
/// judged, bounded in scenes and in work, under the
/// standing the guest passes would have left, so one
/// log names every refusal family the first one masks;
/// the first refusal is the verdict.
#[cfg(test)]
pub(super) fn chain_shape_counted(
    scenes: &[RenderScene],
    retain_depth: &[bool],
) -> Result<ChainShapeStats, IneligibleReason> {
    chain_shape_counted_with_specs(scenes, retain_depth, &mut SelfWindowSpecCache::default())
}

/// [`chain_shape_counted`] spelling self windows through
/// the chain's cache, which substitution then reuses.
pub(super) fn chain_shape_counted_with_specs(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    self_specs: &mut SelfWindowSpecCache,
) -> Result<ChainShapeStats, IneligibleReason> {
    if scenes.is_empty() {
        return Err(refuse_err(IneligibleReason::NoTarget));
    }
    let mut stats = ChainShapeStats::default();
    // (scene, textures Arc, vertex stage, slot) -> claimed.
    let mut memo: vitars_platform::fasthash::FxHashMap<(usize, usize, bool, usize), bool> =
        vitars_platform::fasthash::FxHashMap::default();
    let mut pins: Vec<Arc<[GxpTex]>> = Vec::new();
    // Which earlier surfaces still stand as their address's
    // colour, as `draw_chain` marks them: a depth store
    // overlapping a surface ends its standing, and a sample
    // the overlay of the live surfaces cannot cover refuses
    // here rather than reading bytes a store replaced.
    let mut live: Vec<bool> = Vec::with_capacity(scenes.len());
    // Which earlier passes drew into a named target, so a
    // superseded surface is told from one that wrote
    // nothing: only the former's bytes were replaced.
    let mut drew: Vec<bool> = Vec::with_capacity(scenes.len());
    let mut ranges: Vec<(u32, u64)> = Vec::with_capacity(scenes.len());
    let mut first: Option<(usize, IneligibleReason)> = None;
    let mut families: Vec<IneligibleReason> = Vec::new();
    let mut capped = false;
    let mut work = 0usize;
    let final_colour = scenes
        .iter()
        .rposition(|scene| scene.target.as_ref().is_some_and(|t| t.data_addr != 0));
    let colour_read = colour_read_flags(scenes);
    'chain: for (index, scene) in scenes.iter().enumerate() {
        if let Some((first_index, _)) = first
            && (index > first_index + DRY_RUN_SHAPE_SCENES || work > DRY_RUN_SHAPE_WORK)
        {
            capped = true;
            break;
        }
        // An exact skip contributes nothing: its surface
        // stands as it was, its bindings sample nothing,
        // and no depth store supersedes an earlier surface.
        // A pass that cannot skip exactly refuses by class
        // with its values, and its bindings are still
        // judged below so the dry-run names what else the
        // chain would refuse.
        let pass = chain_pass(
            scene,
            retain_depth.get(index).copied().unwrap_or(false),
            colour_read[index],
        );
        if pass == ChainPass::Skip {
            live.push(false);
            drew.push(false);
            ranges.push((0, 0));
            continue;
        }
        // A depth-only pass judges its bindings against
        // the earlier surfaces at its depth extent; the
        // extent-only target names no colour surface, so
        // no seed is owed and nothing stands for it below.
        let depth_only = depth_only_extent(scene);
        let synth;
        let target = match scene.target.as_ref() {
            Some(target) => target,
            None => match depth_only {
                Some((width, height)) => {
                    synth = RttTarget {
                        data_addr: 0,
                        width,
                        height,
                        format: 0,
                        gamma: false,
                        msaa_downscale: false,
                        multisample: 0,
                        stride_px: width,
                    };
                    &synth
                }
                None => {
                    // `chain_pass` skips every unnamed pass
                    // it can; one reaching here refused by
                    // class above.
                    let class = match pass {
                        ChainPass::Refuse(class) => class,
                        _ => "no-target",
                    };
                    note_pass_refusal(scenes, index, &live, class);
                    record_refusal(
                        &mut first,
                        &mut families,
                        index,
                        IneligibleReason::ChainShape,
                    );
                    live.push(false);
                    drew.push(false);
                    ranges.push((0, 0));
                    continue;
                }
            },
        };
        if let ChainPass::Refuse(class) = pass {
            note_pass_refusal(scenes, index, &live, class);
            record_refusal(&mut first, &mut families, index, IneligibleReason::ChainShape);
        } else {
            let earlier: Vec<(TargetSurface, bool)> = scenes[..index]
                .iter()
                .zip(&live)
                .zip(&drew)
                .filter(|(_, drew)| **drew)
                .filter_map(|((scene, standing), _)| {
                    scene
                        .target
                        .as_ref()
                        .map(|target| (TargetSurface::from(target), *standing))
                })
                .collect();
            if first.is_some() {
                work = work.saturating_add(
                    earlier
                        .len()
                        .saturating_mul(target.height.max(1) as usize),
                );
                if work > DRY_RUN_SHAPE_WORK {
                    capped = true;
                    break 'chain;
                }
            }
            if depth_only.is_none() && seed_need(target, &earlier) == SeedNeed::Required {
                let standing: Vec<TargetSurface> = earlier
                    .iter()
                    .filter(|(_, standing)| *standing)
                    .map(|(surface, _)| *surface)
                    .collect();
                let seedable = target_descriptor(target)
                    .is_some_and(|descriptor| exact_overlay_sample(&descriptor, &standing));
                if !seedable {
                    // The first surface whose tight rows
                    // wrote into the target's, for the log.
                    let tight = target_tight_descriptor(target);
                    let earlier_index = scenes[..index]
                        .iter()
                        .zip(&live)
                        .zip(&drew)
                        .position(|((scene, standing), drew)| {
                            *drew
                                && scene.target.as_ref().is_some_and(|earlier_target| {
                                    let surface = TargetSurface::from(earlier_target);
                                    !(*standing && exact_identity(surface, target))
                                        && surface_tight_intersects_descriptor(&tight, &surface)
                                })
                        })
                        .unwrap_or(index.saturating_sub(1));
                    note_overlap_refusal(scenes, index, &live, earlier_index, false);
                    record_refusal(
                        &mut first,
                        &mut families,
                        index,
                        IneligibleReason::ChainShape,
                    );
                }
            }
        }
        // One judgement a distinct claimed descriptor a
        // scene: the verdict is a pure function of the scene
        // index and the descriptor, and the capture shares
        // one textures Arc across a binding set's draws, so
        // identity (Arc, stage, slot) names the descriptor
        // exactly. The Arc clone pins the identity for the
        // chain; a descriptor no draw shares simply misses.
        let mut drawn = DrawnRects::default();
        let samples = scene_samples(target);
        let kind = ColourKind::of(target);
        for draw in &scene.draws {
            if first.is_some() {
                work += 1;
                if work > DRY_RUN_SHAPE_WORK {
                    capped = true;
                    break 'chain;
                }
            }
            if !draw_rasterises_in(draw, target.width, target.height) {
                continue;
            }
            let Some(gxp) = draw.gxp.as_ref() else {
                drawn.push_draw(draw, target.width, target.height);
                continue;
            };
            for (vertex, bound_textures) in [(false, &gxp.textures), (true, &gxp.vertex_textures)]
            {
                if first.is_some() {
                    work = work.saturating_add(bound_textures.len());
                }
                for (slot, bound) in bound_textures.iter().enumerate() {
                    if first.is_some() && work > DRY_RUN_SHAPE_WORK {
                        capped = true;
                        break 'chain;
                    }
                    let key = (
                        index,
                        Arc::as_ptr(bound_textures) as *const GxpTex as usize,
                        vertex,
                        slot,
                    );
                    // A window this pass wrote, or reads
                    // under its own pixels, converts from
                    // its own attachment: no earlier
                    // surface claims it, whatever the
                    // overlay could spell. The verdict
                    // varies by draw, so it stands outside
                    // the memo.
                    if self_specs.wins(
                        bound_textures,
                        vertex,
                        slot,
                        target,
                        samples,
                        kind,
                        false,
                        &drawn,
                        draw,
                    ) {
                        continue;
                    }
                    let claimed = match memo.get(&key) {
                        Some(claimed) => *claimed,
                        None => {
                            if first.is_some() {
                                // One judgement walks the
                                // earlier scenes whole.
                                work = work.saturating_add(index);
                            }
                            let claimed = match judge_claimed_texture(
                                &bound.tex,
                                &scenes[..index],
                                &live,
                                &drew,
                                &retain_depth[..index],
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
            drawn.push_draw(draw, target.width, target.height);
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
            .filter(|draw| draw_rasterises_in(draw, target.width, target.height))
            .filter_map(|draw| draw.gxp.as_ref())
            .flat_map(|gxp| gxp.mem_windows.iter().chain(gxp.frag_mem_windows.iter()))
        {
            for (earlier, earlier_drew) in scenes[..index].iter().zip(&drew) {
                if !earlier_drew {
                    continue;
                }
                if first.is_some() {
                    work += 1;
                    if work > DRY_RUN_SHAPE_WORK {
                        capped = true;
                        break 'chain;
                    }
                }
                let (plane_width, plane_height) = plane_extent(earlier);
                let texels = (plane_width as u64).saturating_mul(plane_height as u64);
                let depth_overlap = window_overlaps(window, earlier.depth_addr, texels * 4)
                    || window_overlaps(window, earlier.stencil_addr, texels);
                let colour_overlap = earlier.target.as_ref().is_some_and(|target| {
                    !vitars_platform::gpu::raw64_color_format(target.format)
                        && window_overlaps(
                            window,
                            target.data_addr,
                            target_bytes(target),
                        )
                });
                if depth_overlap || colour_overlap {
                    let class = if depth_overlap { "depth" } else { "colour" };
                    note_refusal_keyed(
                        IneligibleReason::MemoryWindow,
                        format!("chain window overlaps earlier {class} surface"),
                        || {
                            format!(
                                "chain window {:#x}+{} overlaps earlier {} surface depth {:#x} stencil {:#x} target {:#x}",
                                window.0,
                                window.1.len(),
                                class,
                                earlier.depth_addr,
                                earlier.stencil_addr,
                                earlier.target.as_ref().map_or(0, |t| t.data_addr)
                            )
                        },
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
        // the guest chain would have left. A depth-only
        // pass drew - a later exact sample claims it -
        // but no colour surface stands for it.
        live.push(pass == ChainPass::Draw && depth_only.is_none());
        drew.push(pass == ChainPass::Draw);
        ranges.push(if depth_only.is_some() {
            (0, 0)
        } else {
            (target.data_addr, target_bytes(target))
        });
        // The presented colour pass keeps standing over
        // its own store and over a trailing depth-only
        // store alike.
        let keep = final_colour.filter(|final_at| index >= *final_at);
        mark_depth_store_superseded(&ranges, &mut live, scene, crate::gpu_state::zls_on(), keep);
    }
    if let Some((_, reason)) = first {
        if families.len() > 1 || capped {
            let names: Vec<&str> = families.iter().map(|family| family.as_str()).collect();
            note_refusal_keyed(
                reason,
                format!(
                    "dry-run chain refusals families [{}] capped {}",
                    names.join(" "),
                    capped
                ),
                || {
                    format!(
                        "dry-run chain refusals families [{}] scenes {} judged {} capped {}",
                        names.join(" "),
                        scenes.len(),
                        live.len(),
                        capped
                    )
                },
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
    let (width, height) = stored_extent(target);
    surface.addr == target.data_addr
        && surface.width == width
        && surface.height == height
        && surface.stride_px == target.stride_px
        && surface.format == target.format
        && surface.gamma == target.gamma
}

/// What a pass's start owes the earlier surfaces:
/// nothing, where no surface wrote into its tight rows
/// past the exact image; a seed where one did, the
/// same-extent reformat alone exempt from refusing
/// where no seed spells exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SeedNeed {
    None,
    Exempt,
    Required,
}

/// The descriptor spelling `target`'s tight rows alone,
/// at its guest pitch and texel width, whatever its
/// format mapping: the rows a writer must touch to
/// change what the pass loads.
fn target_tight_descriptor(target: &RttTarget) -> GxmTexture {
    let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(target.format).unwrap_or(4);
    let (width, height) = stored_extent(target);
    GxmTexture {
        key: 0,
        data_addr: target.data_addr,
        width,
        height,
        faces: 1,
        rgba: Texels::ready(Vec::new()),
        texel: if bpp == 8 {
            TexelSeam::Rgba16Float
        } else {
            TexelSeam::Rgba8
        },
        base_format: match bpp {
            1 => 0x00,
            2 => 0x02,
            3 => 0x98,
            8 => 0x1b,
            _ => 0x0c,
        },
        swizzle: 0,
        guest_bytes_unwritten: false,
        row_bytes: target.stride_px.max(width).saturating_mul(bpp),
        min_filter_linear: false,
        mag_filter_linear: false,
        addr_mode_u: 2,
        addr_mode_v: 2,
        lod_min: 0,
        gamma: target.gamma,
        levels: 1,
        mip_filter: 0,
        compressed: None,
        raw: None,
        planar_yuv: None,
        guest_mips: None,
    }
}

/// The seed one judgement both the shape and the start
/// read, over the earlier surfaces that drew, in pass
/// order with their standing. Only a tight-row write
/// counts: a neighbour overlapping in pitch padding
/// alone wrote nothing the target reads, so the exact
/// or retained start stands and no seed supersedes it.
/// A writer the latest exact surface already composed
/// over is held by that image; a writer after it, or a
/// superseded surface whose bytes a store replaced
/// with no exact image after it, is not. The
/// same-extent reformat is exempt: it clears or loads
/// its own retained image, never composing onto the
/// earlier kind's bytes and never seeds. Every other
/// tight writer requires the seed.
fn seed_need(target: &RttTarget, earlier: &[(TargetSurface, bool)]) -> SeedNeed {
    let tight = target_tight_descriptor(target);
    let latest_exact = earlier
        .iter()
        .rposition(|(surface, standing)| *standing && exact_identity(*surface, target));
    let mut need = SeedNeed::None;
    for (at, (surface, standing)) in earlier.iter().enumerate() {
        if *standing && exact_identity(*surface, target) {
            continue;
        }
        if latest_exact.is_some_and(|exact| at < exact) {
            continue;
        }
        // Tight rows sit inside priced ranges, so a
        // priced miss is a tight miss without walking
        // rows: the steady pass pays the cheap test.
        if !ranges_overlap(
            target.data_addr,
            target_bytes(target),
            surface.addr,
            surface_bytes(
                surface.stride_px,
                surface.width,
                surface.height,
                surface.format,
            ),
        ) {
            continue;
        }
        if !surface_tight_intersects_descriptor(&tight, surface) {
            continue;
        }
        let (stored_width, stored_height) = stored_extent(target);
        let reformat = surface.addr == target.data_addr
            && surface.width == stored_width
            && surface.height == stored_height
            && surface.stride_px == target.stride_px;
        if reformat {
            if need == SeedNeed::None {
                need = SeedNeed::Exempt;
            }
        } else {
            return SeedNeed::Required;
        }
    }
    need
}

/// What the overlap seed concluded: no seed owed, the
/// seed's bytes, or a required seed no spelling serves,
/// which refuses the chain rather than rendering the
/// stale exact, retained or cleared start the shape
/// approved only because the seed would answer.
#[derive(Debug)]
pub(super) enum OverlapSeed {
    NotNeeded,
    Bytes(Arc<[u8]>),
    Refused,
}

#[cfg(test)]
impl OverlapSeed {
    pub(super) fn bytes(self) -> Option<Arc<[u8]>> {
        match self {
            OverlapSeed::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }
}

/// The CPU seed for a pass whose tight rows an earlier
/// surface wrote: the standing overlay's bytes under
/// the target's own descriptor, materialising only the
/// standing slots its tight rows touch. Only a required
/// seed is taken: an exempt same-extent reformat loads
/// its own retained image, never the earlier kind's
/// bytes reinterpreted under the new format, and never
/// pays a mid-chain materialisation for them. A
/// required seed that does not spell refuses.
pub(super) fn overlap_seed(
    target: &RttTarget,
    live: &mut [LiveColour],
    materialize: &dyn Fn(ColourRef) -> Result<Arc<[u8]>, VulkanError>,
) -> Result<OverlapSeed, VulkanError> {
    let earlier: Vec<(TargetSurface, bool)> =
        live.iter().map(|slot| (slot.surface, slot.standing)).collect();
    let need = seed_need(target, &earlier);
    if need != SeedNeed::Required {
        return Ok(OverlapSeed::NotNeeded);
    }
    let standing_count = live.iter().filter(|slot| slot.standing).count();
    // One line a class a process, on a bit: the seeded
    // path is eligible and steady, so it formats and
    // locks nothing after the first.
    let unavailable = |bit: u32, class: &'static str| {
        note_once_bit(bit, || {
            format!(
                "overlay seed unavailable class {} need {:?} target [{}] standing {}",
                class,
                need,
                target_shape(target),
                standing_count
            )
        });
        OverlapSeed::Refused
    };
    let Some(descriptor) = target_descriptor(target) else {
        return Ok(unavailable(1, "descriptor-unmapped"));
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
        return Ok(unavailable(2, "not-exact"));
    }
    for &index in &standing {
        if surface_tight_intersects_descriptor(&descriptor, &live[index].surface)
            && live[index].cpu.is_none()
        {
            let Some(gpu) = live[index].gpu else {
                return Ok(unavailable(3, "no-image"));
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
        return Ok(unavailable(4, "bytes-refused"));
    };
    note_once_bit(0, || {
        format!(
            "overlay seed need {:?} target [{}] standing {}",
            need,
            target_shape(target),
            standing_surfaces.len()
        )
    });
    Ok(OverlapSeed::Bytes(bytes.into()))
}

/// The store-window refusal in detail, as a dedup key
/// without addresses and the detail itself: the captured
/// and linked counts, each captured window's address,
/// length and word alignment, the linked lengths, and
/// the captured union span a mirror would cover. The
/// class is the validation a mirror would run first -
/// count, address, alignment, length, in that order - or
/// `valid-no-mirror` where every check passes and only
/// the mirror itself is missing here. Every class still
/// refuses: no mirror is faked. Listings cap at eight
/// windows; counts and the union stay whole.
pub(super) fn store_window_detail(
    captured: &[(u32, Arc<[u8]>)],
    linked: &[vitars_shader::module::MemWindow],
) -> (String, String) {
    let class = if captured.len() != linked.len() {
        "count-mismatch"
    } else if captured.iter().any(|(addr, _)| *addr == 0) {
        "addr-zero"
    } else if captured
        .iter()
        .any(|(addr, bytes)| addr % 4 != 0 || bytes.len() % 4 != 0)
    {
        "unaligned"
    } else if captured
        .iter()
        .zip(linked)
        .any(|((_, bytes), spec)| bytes.len() != spec.bytes as usize)
    {
        "length-mismatch"
    } else {
        "valid-no-mirror"
    };
    let (union, span) = if captured.is_empty() {
        ("none".to_string(), 0)
    } else {
        let lo = captured.iter().map(|(addr, _)| u64::from(*addr)).min().unwrap_or(0);
        let hi = captured
            .iter()
            .map(|(addr, bytes)| u64::from(*addr) + bytes.len() as u64)
            .max()
            .unwrap_or(0);
        (format!("{lo:#x}..{hi:#x}"), hi - lo)
    };
    let lens: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(_, bytes)| bytes.len().to_string())
        .collect();
    let mods: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| format!("({},{})", addr % 4, bytes.len() % 4))
        .collect();
    let linked_bytes: Vec<String> = linked
        .iter()
        .take(8)
        .map(|spec| spec.bytes.to_string())
        .collect();
    let windows: Vec<String> = captured
        .iter()
        .take(8)
        .map(|(addr, bytes)| {
            format!("{addr:#x}+{} a4 {} l4 {}", bytes.len(), addr % 4, bytes.len() % 4)
        })
        .collect();
    let key = format!(
        "store windows class {} captured {} linked {} lens [{}] mods [{}] linked_bytes [{}] span {}",
        class,
        captured.len(),
        linked.len(),
        lens.join(" "),
        mods.join(" "),
        linked_bytes.join(" "),
        span
    );
    let detail = format!(
        "store windows class {} captured {} linked {} union {} span {} windows [{}] linked_bytes [{}]",
        class,
        captured.len(),
        linked.len(),
        union,
        span,
        windows.join(" "),
        linked_bytes.join(" ")
    );
    (key, detail)
}

/// Scenes, draws and bindings the refusal dry-run
/// scans: bounded in work, not scenes alone, so naming
/// masked refusals stays cheap beside the software
/// frame the refusal already pays.
const DRY_RUN_MAX_SCENES: usize = 64;
const DRY_RUN_MAX_DRAWS: usize = 8192;
const DRY_RUN_MAX_BINDINGS: usize = 32_768;

/// The refusal families a chain's scenes spell under the
/// pure early planning gates, one line a family shape
/// with its count: a pass no exact skip serves, target
/// extent, the MSAA
/// sample count and its depth hand-off, and per draw the
/// program, primitive, store window, cull, blend,
/// viewport and sampler gates. The key drops scene and
/// draw indices and addresses, so one refused chain
/// cannot flood the log or spend its dedup cap on
/// spellings of one family. A bounded diagnostic for a
/// chain that already refused, so one log names the
/// refusals the first one masks; it plans nothing on
/// the device and judges no shader, texture-content or
/// attribute gate, and it changes no verdict. A store
/// window's linked spec resolves from the fragment blob
/// alone - the resolution the capture and the link both
/// run, memoised per program - so its counts and values
/// name without linking. Sampler
/// modes are judged on the bound units: which units the
/// linked module declares is the link's to say, and
/// linking here would compile beside the software
/// frame, so a bound unit no program samples can still
/// name its modes; a disabled fragment program's units
/// are not judged, and the vertex label is the sampler
/// state's, as planning spells it.
pub(super) fn dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) -> Vec<(IneligibleReason, String, String)> {
    // (reason, key, first detail, count), indexed by
    // family shape so counting stays cheap however
    // many spellings one family takes.
    let mut out: Vec<(IneligibleReason, String, String, usize)> = Vec::new();
    let mut index: HashMap<(IneligibleReason, String), usize> = HashMap::new();
    let mut push = |reason: IneligibleReason, key: String, detail: String| {
        match index.get(&(reason, key.clone())) {
            Some(&at) => out[at].3 += 1,
            None => {
                index.insert((reason, key.clone()), out.len());
                out.push((reason, key, detail, 1));
            }
        }
    };
    let colour_read = colour_read_flags(scenes);
    let mut draws_seen = 0usize;
    let mut bindings_seen = 0usize;
    // Linked store specs by fragment program identity:
    // the capture shares one Arc per program, and the
    // scenes outlive the scan, so identity names it.
    let mut store_specs: HashMap<(usize, usize), Vec<vitars_shader::module::MemWindow>> =
        HashMap::new();
    'scenes: for (at, scene) in scenes.iter().take(DRY_RUN_MAX_SCENES).enumerate() {
        let index = scene_offset + at;
        // An exact skip refuses nothing and judges no
        // binding; a pass no exact skip serves names its
        // class and values, and its draws are still judged
        // below where a target lets them be.
        match chain_pass(
            scene,
            retain_depth.get(at).copied().unwrap_or(false),
            colour_read.get(at).copied().unwrap_or(false),
        ) {
            ChainPass::Skip => continue,
            ChainPass::Refuse(class) => {
                let effective = scene
                    .draws
                    .iter()
                    .filter(|draw| draw_rasterises(scene, draw))
                    .count();
                let target_key = scene
                    .target
                    .as_ref()
                    .map_or_else(|| "none".to_string(), target_shape_key);
                let target = scene
                    .target
                    .as_ref()
                    .map_or_else(|| "none".to_string(), target_shape);
                push(
                    IneligibleReason::ChainShape,
                    format!(
                        "pass class {} draws {} effective {} depth_named {} zls {:#x} target [{}]",
                        class,
                        scene.draws.len(),
                        effective,
                        scene.depth_addr != 0,
                        scene.zls_control,
                        target_key
                    ),
                    format!(
                        "scene {index} pass class {} draws {} effective {} depth {:#x} stencil {:#x} zls {:#x} target [{}]",
                        class,
                        scene.draws.len(),
                        effective,
                        scene.depth_addr,
                        scene.stencil_addr,
                        scene.zls_control,
                        target
                    ),
                );
            }
            ChainPass::Draw => {}
        }
        let Some(target) = scene.target.as_ref() else {
            continue;
        };
        let (stored_width, stored_height) = stored_extent(target);
        if target.width == 0
            || target.height == 0
            || stored_width > vitars_platform::gpu::MAX_SURFACE_EXTENT
            || stored_height > vitars_platform::gpu::MAX_SURFACE_EXTENT
        {
            push(
                IneligibleReason::ResourceLimit,
                format!("target [{}]", target_shape_key(target)),
                format!("scene {index} target [{}]", target_shape(target)),
            );
        }
        let skipped =
            |draw: &GxmDraw| !draw_rasterises_in(draw, target.width, target.height);
        if scene_draws_anything(scene, target.width, target.height) {
            let samples = if vitars_platform::gpu::raw64_color_format(target.format) {
                Some(1)
            } else {
                target_sample_count(
                    target.multisample,
                    target.msaa_downscale,
                    vitars_platform::knobs::msaa_mode(),
                )
            };
            if samples.is_none() {
                push(
                    IneligibleReason::TargetMsaa,
                    format!("target [{}]", target_shape_key(target)),
                    format!("scene {index} target [{}]", target_shape(target)),
                );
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
                    "draw without gxp".to_string(),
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
                    format!("primitive {:#x}", gxp.primitive),
                    format!(
                        "scene {index} draw {draw_index} primitive {:#x}",
                        gxp.primitive
                    ),
                );
            }
            let linked_store = store_specs
                .entry((
                    Arc::as_ptr(&gxp.fprog) as *const u8 as usize,
                    gxp.fprog.len(),
                ))
                .or_insert_with(|| {
                    vitars_shader::store_windows_for_fragment_blob(&gxp.fprog)
                });
            if !gxp.frag_store_windows.is_empty() || !linked_store.is_empty() {
                let (key, detail) =
                    store_window_detail(&gxp.frag_store_windows, linked_store);
                push(
                    IneligibleReason::StoreWindow,
                    key,
                    format!("scene {index} draw {draw_index} {detail}"),
                );
            }
            if !matches!(gxp.primitive, 0x0400_0000 | 0x0800_0000 | 0x1400_0000)
                && cull_flags(effective_cull_mode(&draw.space, gxp.cull_mode)).is_none()
            {
                push(
                    IneligibleReason::BlendState,
                    format!("cull mode {}", gxp.cull_mode),
                    format!(
                        "scene {index} draw {draw_index} cull mode {}",
                        gxp.cull_mode
                    ),
                );
            }
            // The determinable unused-equation cases only:
            // a dual-source or dest blend replacing the guest
            // equations is the link's to say, and linking
            // here would compile beside the software frame.
            let colour = ColourKind::of(target);
            if !guest_blend_state_spellable(
                gxp.blend_state,
                gxp.fragment_program_enabled,
                colour == ColourKind::Raw64,
                colour.alpha_single(target),
                false,
                false,
            ) {
                push(
                    IneligibleReason::BlendState,
                    format!("blend state {:?}", gxp.blend_state),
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
                        "viewport {:?} target {}x{}",
                        gxp.viewport, target.width, target.height
                    ),
                    format!(
                        "scene {index} draw {draw_index} viewport {:?} target {}x{}",
                        gxp.viewport, target.width, target.height
                    ),
                );
            }
            for (vertex, bound) in gxp
                .textures
                .iter()
                .filter(|_| gxp.fragment_program_enabled)
                .map(|bound| (false, bound))
                .chain(gxp.vertex_textures.iter().map(|bound| (true, bound)))
            {
                bindings_seen += 1;
                if bindings_seen > DRY_RUN_MAX_BINDINGS {
                    break 'scenes;
                }
                if address_mode(bound.tex.addr_mode_u).is_none()
                    || address_mode(bound.tex.addr_mode_v).is_none()
                {
                    push(
                        IneligibleReason::SamplerState,
                        format!(
                            "vertex {} addr_modes {} {}",
                            vertex, bound.tex.addr_mode_u, bound.tex.addr_mode_v
                        ),
                        format!(
                            "scene {index} draw {draw_index} vertex {} addr_modes {} {}",
                            vertex, bound.tex.addr_mode_u, bound.tex.addr_mode_v
                        ),
                    );
                }
            }
        }
    }
    out.into_iter()
        .map(|(reason, key, detail, count)| {
            let detail = if count > 1 {
                format!("{detail} count {count}")
            } else {
                detail
            };
            (reason, key, detail)
        })
        .collect()
}

/// Note the dry-run families for `scenes` (whose first
/// scene is chain scene `scene_offset`), each once per
/// family shape.
pub(super) fn note_dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) {
    for (reason, key, detail) in dry_run_refusals(scenes, retain_depth, scene_offset) {
        note_refusal_keyed(reason, format!("dry-run {key}"), || {
            format!("dry-run {detail}")
        });
    }
}

/// The mixed byte space the earlier scenes left, in
/// pass order: each standing colour surface (the
/// overlay's surfaces, in their order) and each drawn
/// pass's planes behind its own colour, the depth store
/// being the later write within a pass. A plane writer
/// is injectable only where the chain retained it - its
/// store acts, or a later sample or mixed reader
/// retained it - and its guest form is known; otherwise
/// it stands by its spans and a byte it wrote last
/// refuses. The shape judgement and substitution build
/// the one list, so neither can spell a writer the other
/// refuses.
pub(super) fn byte_writers(
    earlier: &[RenderScene],
    live: &[bool],
    drew: &[bool],
    retain: &[bool],
) -> (Vec<TargetSurface>, Vec<ByteWriter>) {
    let mut surfaces: Vec<TargetSurface> = Vec::new();
    let mut writers: Vec<ByteWriter> = Vec::new();
    for (at, scene) in earlier.iter().enumerate() {
        if !drew.get(at).copied().unwrap_or(false) {
            continue;
        }
        if live.get(at).copied().unwrap_or(false)
            && let Some(target) = scene.target.as_ref()
        {
            writers.push(ByteWriter::Colour(surfaces.len()));
            surfaces.push(TargetSurface::from(target));
        }
        let ranges =
            depth_plane_ranges(scene).unwrap_or([(scene.depth_addr, 4), (scene.stencil_addr, 1)]);
        if ranges.iter().any(|&(addr, bytes)| addr != 0 && bytes > 0) {
            let writer = (depth_store_acts(scene)
                || retain.get(at).copied().unwrap_or(false))
            .then(|| plane_writer(scene))
            .flatten();
            writers.push(ByteWriter::Plane { ranges, writer });
        }
    }
    (surfaces, writers)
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
    drew: &[bool],
    retain: &[bool],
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
    // A plane claims at the ranges its guest format and
    // stride spell, stored or merely retained: a D16
    // plane is two bytes a sample and claims no stencil
    // plane, so the surface allocated where it ends is
    // not its to refuse. An extentless plane claims one
    // widest sample, as it did at the default extent.
    let plane_ranges = |scene: &RenderScene| {
        depth_plane_ranges(scene).unwrap_or([(scene.depth_addr, 4), (scene.stencil_addr, 1)])
    };
    let plane_claim = |scene: &RenderScene| {
        plane_ranges(scene)
            .into_iter()
            .any(|(addr, bytes)| ranges_overlap(texture.data_addr, texture_bytes, addr, bytes))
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
        .zip(drew)
        .rposition(|(scene, drew)| *drew && exact_depth_sample(texture, scene).is_some())
        .is_some_and(|at| {
            earlier[at + 1..]
                .iter()
                .zip(&drew[at + 1..])
                .all(|(later, drew)| {
                    !drew
                        || (!plane_claim(later)
                            && !later.target.as_ref().is_some_and(|target| {
                                surface_tight_intersects_descriptor(
                                    texture,
                                    &TargetSurface::from(target),
                                )
                            }))
                })
        });
    if depth_exact {
        return Ok(true);
    }
    let colour_claim = earlier
        .iter()
        .zip(drew)
        .rev()
        .filter(|(_, drew)| **drew)
        .find_map(|(scene, _)| {
        scene.target.as_ref().filter(|target| {
            ranges_overlap(
                texture.data_addr,
                texture_bytes,
                target.data_addr,
                target_bytes(target),
            )
        })
    });
    let depth_claim = earlier
        .iter()
        .zip(drew)
        .rev()
        .find(|(scene, drew)| **drew && plane_claim(scene))
        .map(|(scene, _)| scene);
    if colour_claim.is_none() && depth_claim.is_none() {
        return Ok(false);
    }
    let (live_surfaces, writers) = byte_writers(earlier, live, drew, retain);
    // A depth or stencil plane whose bytes the
    // descriptor reads, and no later colour write
    // overwrote, is not the colour overlay's to
    // answer, however exactly it covers the rest. The
    // mixed byte space answers it instead where the
    // plane writer was retained in-chain under a known
    // guest form and the intersection is small: colour
    // bytes where colour wrote last, plane guest bytes
    // where the plane did.
    let plane_unoverwritten = earlier.iter().enumerate().any(|(at, scene)| {
        if !drew[at] {
            return false;
        }
        plane_ranges(scene).into_iter().any(|(addr, bytes)| {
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
    let plane_intersects = writers.iter().any(|writer| match writer {
        ByteWriter::Plane { ranges, .. } => ranges.iter().any(|&(addr, bytes)| {
            ranges_overlap(texture.data_addr, texture_bytes, addr, bytes)
                && descriptor_tight_intersects_range(texture, addr, bytes)
        }),
        ByteWriter::Colour(_) => false,
    });
    let mixed = plane_intersects
        .then(|| mixed_overlay_plan(texture, &live_surfaces, &writers))
        .flatten();
    if !plane_shaped_colour
        && ((exact_overlay_sample(texture, &live_surfaces) && !plane_unoverwritten)
            || mixed.is_some())
    {
        return Ok(true);
    }
    if let Some(scene) =
        depth_claim.filter(|_| colour_claim.is_none() || plane_unoverwritten)
    {
        let (plane_width, plane_height) = plane_extent(scene);
        note_texture_refusal_keyed(
            format!(
                "chain depth overlap tex [{}] plane {}x{}",
                texture_shape_key(texture),
                plane_width,
                plane_height
            ),
            || {
                format!(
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
                )
            },
        );
        return Err(IneligibleReason::Texture);
    }
    let target = colour_claim.expect("a claim without a plane claim is colour");
    note_texture_refusal_keyed(
        format!(
            "chain target inexact delta {} tex [{}] target [{}] overlay {}",
            i64::from(texture.data_addr) - i64::from(target.data_addr),
            texture_shape_key(texture),
            target_shape_key(target),
            overlay_key(earlier, live)
        ),
        || {
            format!(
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
            )
        },
    );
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
    if support.shader
        && (!descriptor_is_wide(texture.base_format) || support.float_shader)
        && let Some(claiming) = claiming
    {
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
            // A byte-mapped conversion replays one
            // surface's byte space and zeroes its padding:
            // another surface whose tight rows the
            // descriptor touches may have written bytes
            // in that drift, which only the composite
            // overlay spells.
            if spec.byte_map != [0; 4]
                && surfaces.iter().enumerate().any(|(other, surface)| {
                    other != index && surface_tight_intersects_descriptor(texture, surface)
                })
            {
                return None;
            }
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
            TexelSeam::Rgba16Float if texture.base_format == 0x0d => {
                vk::Format::R8G8B8A8_SNORM
            }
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
    let offset = i64::from(texture.data_addr) - i64::from(base_addr);
    let key_surfaces: Vec<String> = touching
        .iter()
        .map(|surface| {
            format!(
                "[{} kind {:?}]",
                surface_shape_key(surface),
                surface_kind(surface)
            )
        })
        .collect();
    note_once_keyed(
        format!(
            "materialisation {site} offset {} tex [{}] selector {} mip_filter {} support shader {} byte {} surfaces [{}]",
            offset,
            texture_shape_key(texture),
            selector(texture),
            texture.mip_filter,
            support.shader,
            support.byte,
            key_surfaces.join(" ")
        ),
        || {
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
            format!(
                "materialisation {site} tex {:#x} offset {} {}x{} row {} format {:#x} selector {} texel {:?} faces {} levels {} mip_filter {} gamma {} unwritten {} support shader {} byte {} surfaces [{}]",
                texture.data_addr,
                offset,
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
            )
        },
    );
}

/// `scene` with every texture naming already-drawn targets
/// served from those surfaces instead of the stale guest
/// bytes: bound directly from the retained GPU image where
/// the descriptor spells it exactly, and carrying the
/// overlay of materialised bytes where it spells another
/// view. A descriptor crossing from the overlay into an
/// earlier plane carries the mixed reconstruction instead,
/// its plane bytes crossed through `plane_bytes` as colour
/// crosses through `materialize`; `writers` is the mixed
/// byte space [`byte_writers`] spelled for the passes
/// before this scene, its colour indices naming the
/// standing surfaces in their order. A target a later
/// depth store superseded no longer stands as the
/// surface's colour and does not substitute. Sampler
/// state - filters, address modes, gamma, declared
/// levels - is the guest binding's own and stays. The
/// scene clones only where CPU bytes or a window fill
/// replace captured state; a direct bind alone borrows it
/// whole.
#[cfg(test)]
pub(super) fn substitute_rendered<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(ColourRef) -> Result<Arc<[u8]>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds)> {
    substitute_rendered_with_specs(
        scene,
        live,
        retained,
        materialize,
        convert_ready,
        support,
        writers,
        plane_bytes,
        &mut SelfWindowSpecCache::default(),
    )
}

/// [`substitute_rendered`] spelling self windows through
/// the chain's cache, which the shape judgement filled.
#[allow(clippy::too_many_arguments)]
pub(super) fn substitute_rendered_with_specs<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(ColourRef) -> Result<Arc<[u8]>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
    self_specs: &mut SelfWindowSpecCache,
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
    let touches = scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(scene, draw))
        .filter_map(|draw| draw.gxp.as_ref())
        .any(|gxp| {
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
    // The same verdict with the bind it pushes, held a
    // binding set a scene: the standing and retained
    // surfaces do not change during the scan (only CPU
    // bytes fill in, which the first judgement already
    // materialised), so identity (Arc, stage, slot)
    // names the verdict exactly, failures included -
    // the convert and overlay memos below hold successes
    // alone, so a spelling neither answers was re-judged
    // a draw. The self-window verdict varies by draw and
    // stands outside this memo, judged before it a
    // binding; a refusal returns whole and is never held.
    #[derive(Clone)]
    enum MemoAction {
        Direct(SampleBind),
        Cpu(Texels),
        Leave,
    }
    let mut action_memo: vitars_platform::fasthash::FxHashMap<(usize, bool, usize), MemoAction> =
        vitars_platform::fasthash::FxHashMap::default();
    let mut action_pins: Vec<Arc<[GxpTex]>> = Vec::new();
    // One reconstruction per descriptor spelling a scene:
    // a lighting pass binding the same G-buffer surface in
    // many draws shares the one Texels handle, so neither
    // the per-texel reconstruction nor the texture cache's
    // byte compare repeats per binding. The standing and
    // retained surfaces do not change during this scan, so
    // the descriptor fields alone key the result; the tag
    // separates a live overlay from a retained one.
    type OverlayKey = [u64; 11];
    let mut overlay_memo: vitars_platform::fasthash::FxHashMap<OverlayKey, Texels> =
        vitars_platform::fasthash::FxHashMap::default();
    // Plane guest bytes crossed for this scene's mixed
    // reconstructions, by writer: only the ranges each
    // plan injects cross, and a later binding injecting
    // the same writer crosses only what the cache does
    // not already hold.
    let mut plane_cache: Vec<(PlaneWriter, PlaneBytes)> = Vec::new();
    // Conversions memoise the same way: one spelling a
    // scene converts once however many draws bind it, and
    // planning dedupes the converted image by its sources.
    let mut convert_memo: vitars_platform::fasthash::FxHashMap<OverlayKey, SampleBind> =
        vitars_platform::fasthash::FxHashMap::default();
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
    let mut drawn = DrawnRects::default();
    let own = scene
        .target
        .as_ref()
        .map(|target| (scene_samples(target), ColourKind::of(target)));
    for (draw_index, draw) in scene.draws.iter().enumerate() {
        if !draw_rasterises(scene, draw) {
            continue;
        }
        let Some(gxp) = draw.gxp.as_ref() else {
            if let Some(target) = scene.target.as_ref() {
                drawn.push_draw(draw, target.width, target.height);
            }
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
                // A window of this pass's own target the
                // pass wrote, or reads under its own
                // pixels, converts from the attachment:
                // no earlier answer substitutes for it,
                // and the descriptor keeps the window
                // geometry planning judges by.
                if let (Some(target), Some((samples, kind))) = (scene.target.as_ref(), own)
                    && self_specs.wins(
                        bound_textures,
                        vertex,
                        binding_index,
                        target,
                        samples,
                        kind,
                        false,
                        &drawn,
                        draw,
                    )
                {
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                    actions.push((draw_index, vertex, binding_index, Action::Leave));
                    continue;
                }
                let action_key = (
                    Arc::as_ptr(bound_textures) as *const GxpTex as usize,
                    vertex,
                    binding_index,
                );
                match action_memo.get(&action_key) {
                    Some(MemoAction::Direct(bind)) => {
                        direct.push((draw_index, vertex, bound.unit as u32, bind.clone()));
                        actions.push((draw_index, vertex, binding_index, Action::Direct));
                        continue;
                    }
                    Some(MemoAction::Cpu(bytes)) => {
                        clone_needed = true;
                        direct.push((
                            draw_index,
                            vertex,
                            bound.unit as u32,
                            SampleBind::Earlier,
                        ));
                        actions.push((
                            draw_index,
                            vertex,
                            binding_index,
                            Action::Cpu(bytes.clone()),
                        ));
                        continue;
                    }
                    Some(MemoAction::Leave) => {
                        actions.push((draw_index, vertex, binding_index, Action::Leave));
                        continue;
                    }
                    None => action_pins.push(bound_textures.clone()),
                }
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
                // A reconstruction this scene already
                // spelled answers whole, mixed tail
                // included: the writers do not change
                // during the scan, so neither does its
                // verdict, and a lighting pass binding one
                // descriptor in many draws pays the mixed
                // judgement once.
                if let Some(bytes) = overlay_memo
                    .get(&overlay_key(false, tex))
                    .or_else(|| overlay_memo.get(&overlay_key(true, tex)))
                {
                    clone_needed = true;
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                    actions.push((
                        draw_index,
                        vertex,
                        binding_index,
                        Action::Cpu(bytes.clone()),
                    ));
                    continue;
                }
                // A descriptor crossing into an earlier
                // plane is judged against the mixed byte
                // space whole, as the shape judgement
                // judged it: where a plane byte wrote last
                // and the plan injects it, no direct bind
                // or GPU conversion of the colour surfaces
                // spells those bytes, so the CPU mixed
                // reconstruction below is the one answer.
                // Where no plan spells it, the refusal
                // below names it rather than leaving stale
                // guest bytes standing.
                let plane_intersects = writers.iter().any(|writer| match writer {
                    ByteWriter::Plane { ranges, .. } => ranges.iter().any(|&(addr, bytes)| {
                        ranges_overlap(tex.data_addr, range, addr, bytes)
                            && descriptor_tight_intersects_range(tex, addr, bytes)
                    }),
                    ByteWriter::Colour(_) => false,
                });
                let mixed = if plane_intersects && (!plane_shaped || at_live_base) {
                    mixed_overlay_plan(tex, &standing_surfaces, writers)
                } else {
                    None
                };
                let mixed_cpu = mixed
                    .as_ref()
                    .is_some_and(|plan| !plan.injections.is_empty());
                // Direct binding is the first answer, over
                // every standing surface, not only the
                // claiming one: a neighbour may claim the
                // priced range through its padding while an
                // earlier surface spells the descriptor
                // exactly, and its image binds whole - no
                // conversion, copy or readback link for a
                // zero to hide in - where no later surface's
                // tight rows wrote over the descriptor.
                let direct_at = standing.iter().enumerate().rev().find_map(|(at, &index)| {
                    let gpu = live[index].gpu?;
                    (gpu.direct_view_ready()
                        && direct_sample(tex, &live[index].surface)
                        && !standing[at + 1..].iter().any(|&later| {
                            surface_tight_intersects_descriptor(tex, &live[later].surface)
                        }))
                    .then_some(gpu)
                });
                if !mixed_cpu
                    && let Some(gpu) = direct_at
                {
                    action_memo.insert(action_key, MemoAction::Direct(SampleBind::Direct(gpu)));
                    direct.push((
                        draw_index,
                        vertex,
                        bound.unit as u32,
                        SampleBind::Direct(gpu),
                    ));
                    actions.push((draw_index, vertex, binding_index, Action::Direct));
                    continue;
                }
                // A memoised conversion answers only where a
                // fresh one could: a plane-shaped descriptor
                // away from a live base is the retained
                // depth surface's to answer, however an
                // identical spelling converted before.
                if !mixed_cpu
                    && (!plane_shaped || at_live_base)
                    && let Some(bind) = convert_memo
                        .get(&overlay_key(false, tex))
                        .or_else(|| convert_memo.get(&overlay_key(true, tex)))
                {
                    action_memo.insert(action_key, MemoAction::Direct(bind.clone()));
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
                if !mixed_cpu && (!plane_shaped || at_live_base) {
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
                        action_memo.insert(action_key, MemoAction::Direct(bind.clone()));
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
                    action_memo.insert(action_key, MemoAction::Cpu(bytes.clone()));
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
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
                let desc_bpp = descriptor_bytes(tex.base_format)
                    .unwrap_or_else(|| tex.texel.bytes_per_texel())
                    as u64;
                let tight_span = (u64::from(tex.height.saturating_sub(1)))
                    .saturating_mul(u64::from(tex.row_bytes))
                    .saturating_add(u64::from(tex.width).saturating_mul(desc_bpp));
                let candidate = tex.height > 0
                    && (mixed_cpu
                        || standing.iter().any(|&index| {
                        let surface = live[index].surface;
                        let bpp = crate::gpu_state::gxm_color_bytes_per_pixel(surface.format)
                            .unwrap_or(4) as u64;
                        let pitch =
                            u64::from(surface.stride_px.max(surface.width)).saturating_mul(bpp);
                        ranges_overlap(
                            tex.data_addr,
                            tight_span,
                            surface.addr,
                            surface_bytes(
                                surface.stride_px,
                                surface.width,
                                surface.height,
                                surface.format,
                            )
                            .saturating_add(pitch),
                        )
                        }));
                // Judge the overlay on geometry alone first:
                // materialising a surface the descriptor's
                // tight rows never touch, or one whose bytes
                // the overlay then refuses, pays a chain drain
                // and a full readback for nothing.
                let overlay = if candidate
                    && (!plane_shaped || at_live_base)
                    && (mixed_cpu || exact_overlay_sample(tex, &standing_surfaces))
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
                    if mixed_cpu {
                        // Cross only the tight ranges
                        // this plan injects from each
                        // writer, less what an earlier
                        // binding already crossed; a
                        // writer no retained surface
                        // answers leaves the
                        // reconstruction unspelled and
                        // the refusal below names it.
                        let plan = mixed.as_ref().expect("mixed_cpu judged");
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
                                    injection.segments.iter().map(move |&(_, src, len)| {
                                        PlaneRange {
                                            stencil: injection.stencil,
                                            offset: src,
                                            len,
                                        }
                                    })
                                })
                                .collect();
                            let missing = match plane_cache.iter().find(|(held, _)| *held == writer)
                            {
                                Some((_, held)) => held.missing_ranges(&wanted),
                                None => coalesce_plane_ranges(&wanted),
                            };
                            if missing.is_empty() {
                                continue;
                            }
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
                        mixed_overlay_sample_bytes(tex, &surfaces, plan, &plane_cache)
                    } else {
                        overlay_sample_bytes(tex, &surfaces)
                    }
                } else {
                    None
                };
                // The bind a retained direct or conversion
                // pushes inside the match, for the memo.
                let mut final_bind: Option<SampleBind> = None;
                let action = match overlay {
                    Some(bytes) => {
                        let bytes = Texels::ready(bytes);
                        overlay_memo.insert(overlay_key(false, tex), bytes.clone());
                        Action::Cpu(bytes)
                    }
                    // A descriptor crossing an earlier plane
                    // that no mixed plan spells - unknown
                    // guest form, unretained writer, over
                    // the cap - or whose plane bytes no
                    // retained surface crossed, refuses
                    // named: the shape judgement refused it
                    // whole, and leaving the guest bytes
                    // standing here would bind what the
                    // plane replaced.
                    None if (!plane_shaped || at_live_base)
                        && (mixed_cpu || (plane_intersects && mixed.is_none())) =>
                    {
                        note_texture_refusal_keyed(
                            format!("mixed depth overlap tex [{}]", texture_shape_key(tex)),
                            || {
                                format!(
                                    "mixed depth overlap tex {:#x} {}x{} format {:#x} row {} unwritten {} writers {}",
                                    tex.data_addr,
                                    tex.width,
                                    tex.height,
                                    tex.base_format,
                                    tex.row_bytes,
                                    tex.guest_bytes_unwritten,
                                    writers.len()
                                )
                            },
                        );
                        return refuse(IneligibleReason::Texture);
                    }
                    // A claimed descriptor no exact answer
                    // spells refuses named, plane-shaped at a
                    // colour base included: that address is
                    // the colour surface's, and leaving the
                    // guest bytes standing binds the zeroes
                    // the GPU never wrote there.
                    None if claiming.is_some() && (!plane_shaped || at_live_base) => {
                        let surface = live[claiming.expect("checked")].surface;
                        note_texture_refusal_keyed(
                            format!(
                                "rendered inexact delta {} tex [{}] surface [{}] overlay [{}]",
                                i64::from(tex.data_addr) - i64::from(surface.addr),
                                texture_shape_key(tex),
                                surface_shape_key(&surface),
                                standing
                                    .iter()
                                    .map(|&index| {
                                        format!("[{}]", surface_shape_key(&live[index].surface))
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            ),
                            || {
                                format!(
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
                                )
                            },
                        );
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
                            || (plane_shaped && !held.iter().any(|key| key.0 == tex.data_addr))
                        {
                            Action::Leave
                        } else if let Some(gpu) =
                            held.iter().enumerate().rev().find_map(|(at, key)| {
                                let surface = TargetSurface {
                                    addr: key.0,
                                    width: key.1,
                                    height: key.2,
                                    stride_px: key.3,
                                    format: key.4,
                                    gamma: key.5,
                                };
                                let gpu = retained.images.get(key)?.reference(*key)?;
                                (gpu.direct_view_ready()
                                    && direct_sample(tex, &surface)
                                    && !held[at + 1..].iter().any(|later| {
                                        surface_tight_intersects_descriptor(
                                            tex,
                                            &TargetSurface {
                                                addr: later.0,
                                                width: later.1,
                                                height: later.2,
                                                stride_px: later.3,
                                                format: later.4,
                                                gamma: later.5,
                                            },
                                        )
                                    }))
                                .then_some(gpu)
                            })
                        {
                            final_bind = Some(SampleBind::Direct(gpu));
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
                                final_bind = Some(bind.clone());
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
                                            retained.images[key].cpu.as_deref().unwrap_or(&[]),
                                        )
                                    })
                                    .collect();
                                match overlay_sample_bytes(tex, &surfaces) {
                                    Some(bytes) => {
                                        let bytes = Texels::ready(bytes);
                                        overlay_memo.insert(overlay_key(true, tex), bytes.clone());
                                        Action::Cpu(bytes)
                                    }
                                    None if plane_shaped
                                        && !held.iter().any(|key| key.0 == tex.data_addr) =>
                                    {
                                        Action::Leave
                                    }
                                    None => {
                                        let key = held.last().expect("held checked");
                                        note_texture_refusal_keyed(
                                            format!(
                                                "retained inexact delta {} tex [{}] surface [{}x{} stride {} format {:#x} gamma {}]",
                                                i64::from(tex.data_addr) - i64::from(key.0),
                                                texture_shape_key(tex),
                                                key.1,
                                                key.2,
                                                key.3,
                                                key.4,
                                                key.5
                                            ),
                                            || {
                                                exact_target_refusal(
                                                    "retained inexact",
                                                    tex,
                                                    key.0,
                                                    key.1,
                                                    key.2,
                                                    key.3,
                                                    key.4,
                                                    key.5,
                                                )
                                            },
                                        );
                                        return refuse(IneligibleReason::Texture);
                                    }
                                }
                            }
                        }
                    }
                    None => Action::Leave,
                };
                action_memo.insert(
                    action_key,
                    match &action {
                        Action::Direct => MemoAction::Direct(
                            final_bind.expect("a direct verdict pushed its bind"),
                        ),
                        Action::Cpu(bytes) => MemoAction::Cpu(bytes.clone()),
                        Action::Leave => MemoAction::Leave,
                    },
                );
                if matches!(action, Action::Cpu(_)) {
                    clone_needed = true;
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                }
                actions.push((draw_index, vertex, binding_index, action));
            }
        }
        if let Some(target) = scene.target.as_ref() {
            drawn.push_draw(draw, target.width, target.height);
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
                    let offset = i64::from(window.0) - i64::from(surface.addr);
                    note_once_keyed(
                        format!(
                            "materialisation window len {} offset {} support shader {} byte {} surface [{} kind {:?}]",
                            window.1.len(),
                            offset,
                            support.shader,
                            support.byte,
                            surface_shape_key(&surface),
                            surface_kind(&surface)
                        ),
                        || {
                            format!(
                                "materialisation window {:#x}+{} offset {} support shader {} byte {} surface [{:#x} {}x{} stride {} format {:#x} gamma {} kind {:?}]",
                                window.0,
                                window.1.len(),
                                offset,
                                support.shader,
                                support.byte,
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
