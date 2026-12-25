//! What one draw and one pass contribute to a chain:
//! whether they rasterise, draw, skip exact, or refuse.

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
pub(super) fn depth_store_acts(scene: &RenderScene) -> bool {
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

/// The extent-only target a depth-only pass plans
/// through, where [`depth_only_extent`] spells one: no
/// colour surface stands behind it, so the address,
/// format and multisample mode are the dummy spelling
/// planning arithmetic alone reads, the stride is the
/// extent's own width, and the render pass created for
/// it carries no colour attachment.
pub(super) fn depth_only_target(scene: &RenderScene) -> Option<RttTarget> {
    let (width, height) = depth_only_extent(scene)?;
    Some(RttTarget {
        data_addr: 0,
        width,
        height,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: width,
    })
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

/// Whether the chain's final pass presents from its
/// retained image, dropping its readback where no small
/// writeback could name the final target. A raw64 final,
/// or a format the device cannot sample, keeps the
/// readback picture, as does a final a depth store
/// superseded, which does not stand at commit.
pub(super) fn final_presentable(
    device: &Device,
    scenes: &[RenderScene],
    final_index: usize,
    retains: &[bool],
    readbacks: &mut [bool],
    depth_writeback_texels: u32,
) -> bool {
    let final_kind = scenes[final_index]
        .target
        .as_ref()
        .map(ColourKind::of);
    // A final a depth store superseded does not stand
    // at commit, so its picture must cross by readback.
    let presentable = retains[final_index]
        && final_kind.is_some_and(|kind| {
            kind != ColourKind::Raw64
                && device
                    .format_features(kind.format())
                    .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE)
                // An image over the retained cap is destroyed
                // at commit, so its picture must cross by
                // readback instead of vanishing.
                && scenes[final_index].target.as_ref().is_some_and(|target| {
                        // A raw final's retained image is
                        // its sample grid, not the picture:
                        // the resolved readback presents.
                        !raw_msaa(target)
                            && kind.readback_size(target.width, target.height)
                                <= RETAINED_CAP as u64
                    })
        });
    if presentable {
        let small_writeback = scenes[final_index]
            .target
            .as_ref()
            .is_some_and(|target| {
                !raw_msaa(target)
                    && depth_writeback_texels != 0
                    && ((target.width as u64).saturating_mul(target.height as u64)
                        <= depth_writeback_texels as u64
                        || painted_region_small(scenes, target, depth_writeback_texels))
            });
        if !small_writeback {
            readbacks[final_index] = false;
        }
    }
    presentable
}

impl GxmSceneRenderer {
    /// Skip the passes no side effect makes load-bearing
    /// (see `chain_pass`), as on the wgpu chain, where a
    /// measured title's every frame opens with such a
    /// pass. A pass no exact skip serves refuses whole
    /// by class with its values, wherever it sits, as
    /// does a chain whose presented pass cannot present
    /// the drawn picture: either notes its refusal,
    /// invalidates the chain and answers `None`.
    pub(super) fn drawn_passes(
        &mut self,
        named: &[RenderScene],
    ) -> Option<Vec<ChainPass>> {
        // The depth-sample and colour-read judgements scan
        // every binding, so they run only where a pass
        // could flip under them: a skip or a refusal class
        // either judgement can move, which needs draws to
        // read a clear or a plane a sample can name. The
        // steady all-drawn chain pays the disposition scan
        // alone.
        let mut passes: Vec<ChainPass> = named
            .iter()
            .map(|scene| chain_pass(scene, false, false))
            .collect();
        let mut retain_named: Option<Vec<bool>> = None;
        if passes.iter().zip(named).any(|(pass, scene)| {
            *pass != ChainPass::Draw
                && (!scene.draws.is_empty()
                    || scene.depth_addr != 0
                    || scene.stencil_addr != 0)
        }) {
            let retain = retain_depth_flags(named);
            let colour_read = colour_read_flags(named);
            for (((scene, pass), retain), colour_read) in
                named.iter().zip(&mut passes).zip(&retain).zip(&colour_read)
            {
                if *pass != ChainPass::Draw {
                    *pass = chain_pass(scene, *retain, *colour_read);
                }
            }
            retain_named = Some(retain);
        }
        let standing: Vec<bool> = passes
            .iter()
            .map(|pass| *pass == ChainPass::Draw)
            .collect();
        if let Some((index, ChainPass::Refuse(class))) = passes
            .iter()
            .enumerate()
            .find(|(_, pass)| matches!(pass, ChainPass::Refuse(_)))
            .map(|(index, pass)| (index, *pass))
        {
            note_pass_refusal(named, index, &standing, class);
            // Name what else the chain would refuse, so
            // one log carries every family it masks.
            note_dry_run_refusals(
                named,
                retain_named.get_or_insert_with(|| retain_depth_flags(named)),
                0,
            );
            self.invalidate_chain(named);
            return None;
        }
        // The presented pass must draw colour. Trailing
        // passes present the last drawn colour pass only
        // where they paint no colour and name that same
        // surface whole, no surface at all, or a depth
        // surface alone, which draws depth-only behind
        // the picture: a trailing pass naming another
        // colour surface leaves that surface's old
        // contents on screen, and one drawing into no
        // named surface is the guest's presented pass with
        // its surface unresolved - neither is the drawn
        // picture.
        let Some(last_drawn) = passes.iter().zip(named).rposition(|(pass, scene)| {
            *pass == ChainPass::Draw
                && scene
                    .target
                    .as_ref()
                    .is_some_and(|target| target.data_addr != 0)
        }) else {
            if let Some(index) = named.len().checked_sub(1) {
                note_pass_refusal(named, index, &standing, "no-drawn-pass");
            }
            note_dry_run_refusals(
                named,
                retain_named.get_or_insert_with(|| retain_depth_flags(named)),
                0,
            );
            self.invalidate_chain(named);
            return None;
        };
        let presented = named[last_drawn]
            .target
            .as_ref()
            .expect("a drawn pass names its target");
        if let Some((index, class)) = (last_drawn + 1..named.len()).find_map(|index| {
            let scene = &named[index];
            let unnamed = scene
                .target
                .as_ref()
                .is_none_or(|target| target.data_addr == 0);
            if unnamed
                && passes[index] != ChainPass::Draw
                && scene_has_effective_draw(scene)
            {
                Some((index, "trailing-unnamed-effective-draw"))
            } else if scene.target.as_ref().is_some_and(|target| {
                target.data_addr != 0
                    && !(target.data_addr == presented.data_addr
                        && target.width == presented.width
                        && target.height == presented.height
                        && target.stride_px == presented.stride_px
                        && target.format == presented.format
                        && target.gamma == presented.gamma
                        && target.multisample == presented.multisample
                        && target.msaa_downscale == presented.msaa_downscale)
            }) {
                Some((index, "trailing-skip-different-target"))
            } else {
                None
            }
        }) {
            note_pass_refusal(named, index, &standing, class);
            note_dry_run_refusals(
                named,
                retain_named.get_or_insert_with(|| retain_depth_flags(named)),
                0,
            );
            self.invalidate_chain(named);
            return None;
        }
        Some(passes)
    }
}
