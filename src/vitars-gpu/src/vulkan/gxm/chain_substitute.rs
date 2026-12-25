//! Substituting rendered surfaces a later pass samples or
//! composes onto: direct binds, CPU byte windows and the
//! materialisation claims behind them.

use super::*;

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
/// standing surfaces in their order; `earlier_planes`
/// spells those passes' planes for the window, exact
/// depth and unanswered-claim judgements. A target a
/// later depth store superseded no longer stands as the
/// surface's colour and does not substitute: a claim
/// only it answers refuses. Sampler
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
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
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
        &[],
        plane_bytes,
        &mut |_, _| None,
        &mut |_| false,
        &mut |_| false,
        &mut SelfWindowSpecCache::default(),
    )
    .map(|(scene, direct, _, _)| (scene, direct))
}

/// [`substitute_rendered`] spelling self windows through
/// the chain's cache, shared across its scenes.
#[allow(clippy::too_many_arguments)]
pub(super) fn substitute_rendered_with_specs<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
    retained: &mut RetainedTargets,
    materialize: &dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    convert_ready: &mut dyn FnMut(ColourConvertSpec) -> bool,
    support: ConvertSupport,
    writers: &[ByteWriter],
    earlier_planes: &[EarlierPlane],
    plane_bytes: &dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
    plane_source: &mut dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource>,
    decode_ready: &mut dyn FnMut(GuestDecodeSpec) -> bool,
    encode_ready: &mut dyn FnMut(GuestEncodeSpec) -> bool,
    self_specs: &mut SelfWindowSpecCache,
) -> PlanResult<(std::borrow::Cow<'a, RenderScene>, DirectBinds, WindowFills, ClaimedStats)> {
    // Standing surfaces in pass order, by live index.
    let standing: Vec<usize> = live
        .iter()
        .enumerate()
        .filter(|(_, slot)| slot.standing)
        .map(|(index, _)| index)
        .collect();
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
        });
    if !touches {
        return Ok((
            std::borrow::Cow::Borrowed(scene),
            Vec::new(),
            Vec::new(),
            ClaimedStats::default(),
        ));
    }
    // Claimed bindings this scene serves from an earlier
    // surface, and the binding sets among them.
    let mut claimed = ClaimedStats::default();
    // A claimed binding counts whole; its binding set
    // counts distinct where the scan first memoises it.
    macro_rules! count_claimed {
        ($flag:expr, $distinct:expr) => {
            if $flag {
                claimed.claimed_bindings += 1;
                if $distinct {
                    claimed.distinct_claimed += 1;
                }
            }
        };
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
        Direct(SampleBind, bool),
        Cpu(Texels, bool),
        Leave(bool),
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
    type OverlayKey = [u64; 12];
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
            // The guest chain below level 0, by shape:
            // a spelling carrying one keeps the CPU
            // reconstruction where the same spelling
            // without it converts and generates, so the
            // memo must not serve either verdict for both.
            tex.guest_mips
                .as_ref()
                .map_or(0, |mips| ((mips.levels as u64) << 32) | mips.bytes as u64),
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
                    Some(MemoAction::Direct(bind, claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
                        direct.push((draw_index, vertex, bound.unit as u32, bind.clone()));
                        actions.push((draw_index, vertex, binding_index, Action::Direct));
                        continue;
                    }
                    Some(MemoAction::Cpu(bytes, claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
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
                    Some(MemoAction::Leave(claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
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
                // A reconstruction this scene already
                // spelled answers whole, mixed tail
                // included: the writers do not change
                // during the scan, so neither does its
                // verdict, and a lighting pass binding one
                // descriptor in many draws pays the mixed
                // judgement once.
                if let Some((bytes, claimed_flag)) = overlay_memo
                    .get(&overlay_key(false, tex))
                    .map(|bytes| (bytes, true))
                    .or_else(|| {
                        overlay_memo
                            .get(&overlay_key(true, tex))
                            .map(|bytes| (bytes, false))
                    })
                {
                    count_claimed!(claimed_flag, true);
                    clone_needed = true;
                    action_memo.insert(
                        action_key,
                        MemoAction::Cpu(bytes.clone(), claimed_flag),
                    );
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
                // space whole: where a plane byte wrote last
                // and the plan injects it, no direct bind
                // or GPU conversion of the colour surfaces
                // spells those bytes, so the mixed
                // reconstruction - patched byte view where
                // one spells it, CPU below otherwise - is
                // the one answer.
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
                let mixed_injects = mixed
                    .as_ref()
                    .is_some_and(|plan| !plan.injections.is_empty());
                // A plane byte in the descriptor's tight
                // rows that no mixed plan spells refuses
                // before any colour answer: a direct bind,
                // conversion or overlay of the colour
                // surfaces alone would ignore the byte the
                // plane wrote last.
                if plane_intersects && mixed.is_none() && (!plane_shaped || at_live_base) {
                    note_mixed_depth_overlap(tex, range, writers);
                    return refuse(IneligibleReason::Texture);
                }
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
                if !mixed_injects
                    && let Some(gpu) = direct_at
                {
                    count_claimed!(true, true);
                    action_memo.insert(
                        action_key,
                        MemoAction::Direct(SampleBind::Direct(gpu), true),
                    );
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
                // identical spelling converted before. A
                // mixed spelling memoises its patched byte
                // view the same way: the writers do not
                // change during the scan, so an identical
                // descriptor crosses the same plane bytes.
                if (!plane_shaped || at_live_base)
                    && let Some((bind, claimed_flag)) = convert_memo
                        .get(&overlay_key(false, tex))
                        .map(|bind| (bind, true))
                        .or_else(|| {
                            convert_memo
                                .get(&overlay_key(true, tex))
                                .map(|bind| (bind, false))
                        })
                {
                    count_claimed!(claimed_flag, true);
                    action_memo.insert(
                        action_key,
                        MemoAction::Direct(bind.clone(), claimed_flag),
                    );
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
                // crossed to the CPU. A mixed descriptor
                // converts the same way where its colour part
                // is a byte view: the copies land the colour
                // byte space and the patch writes the plane
                // bytes over it from the retained depth
                // image, so neither surface crosses to the
                // CPU for a boundary tail.
                if !plane_shaped || at_live_base {
                    let claiming_at =
                        claiming.and_then(|index| standing.iter().position(|&held| held == index));
                    let convert = if mixed_injects {
                        mixed.as_ref().and_then(|plan| {
                            mixed_byte_bind(
                                tex,
                                &standing_surfaces,
                                &standing_gpus,
                                plan,
                                support,
                                plane_source,
                                decode_ready,
                                encode_ready,
                            )
                        })
                    } else {
                        convert_bind(
                            tex,
                            &standing_surfaces,
                            &standing_gpus,
                            claiming_at,
                            support,
                            convert_ready,
                            decode_ready,
                            encode_ready,
                        )
                    };
                    if let Some(convert) = convert {
                        let bind = SampleBind::Convert(convert);
                        convert_memo.insert(overlay_key(false, tex), bind.clone());
                        count_claimed!(true, true);
                        action_memo.insert(
                            action_key,
                            MemoAction::Direct(bind.clone(), true),
                        );
                        direct.push((draw_index, vertex, bound.unit as u32, bind));
                        actions.push((draw_index, vertex, binding_index, Action::Direct));
                        continue;
                    }
                }
                if let Some((bytes, claimed_flag)) = overlay_memo
                    .get(&overlay_key(false, tex))
                    .map(|bytes| (bytes, true))
                    .or_else(|| {
                        overlay_memo
                            .get(&overlay_key(true, tex))
                            .map(|bytes| (bytes, false))
                    })
                {
                    count_claimed!(claimed_flag, true);
                    clone_needed = true;
                    action_memo.insert(
                        action_key,
                        MemoAction::Cpu(bytes.clone(), claimed_flag),
                    );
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
                    && (mixed_injects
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
                    && (mixed_injects || exact_overlay_sample(tex, &standing_surfaces))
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
                            mixed_overlay_sample_bytes(tex, &surfaces, plan, &plane_cache);
                        claimed.split.recon += recon_started.elapsed();
                        bytes
                    } else {
                        let recon_started = std::time::Instant::now();
                        let bytes = overlay_sample_bytes(tex, &surfaces);
                        claimed.split.recon += recon_started.elapsed();
                        bytes
                    }
                } else {
                    None
                };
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
                enum EarlierClaim {
                    StandingPlaneShaped(usize),
                    SupersededColour(usize),
                    EarlierPlane(usize, u64),
                }
                let unanswered_claim: Option<EarlierClaim> =
                    if overlay.is_none() && !depth_exact {
                        if plane_shaped
                            && !at_live_base
                            && let Some(index) = claiming
                        {
                            Some(EarlierClaim::StandingPlaneShaped(index))
                        } else if claiming.is_none()
                            && let Some((index, _)) =
                                live.iter().enumerate().rev().find(|(_, slot)| {
                                    !slot.standing
                                        && overlaps(tex.data_addr, range, &slot.surface)
                                })
                        {
                            Some(EarlierClaim::SupersededColour(index))
                        } else {
                            earlier_planes.iter().enumerate().find_map(|(at, plane)| {
                                plane
                                    .ranges
                                    .iter()
                                    .find(|&&(addr, bytes)| {
                                        ranges_overlap(tex.data_addr, range, addr, bytes)
                                    })
                                    .map(|&(_, bytes)| EarlierClaim::EarlierPlane(at, bytes))
                            })
                        }
                    } else {
                        None
                    };
                // The bind a retained direct or conversion
                // pushes inside the match, for the memo.
                let mut final_bind: Option<SampleBind> = None;
                let mut final_claimed = depth_exact;
                let action = match overlay {
                    Some(bytes) => {
                        final_claimed = true;
                        claimed.split.cpu_distinct += 1;
                        let bytes = Texels::ready(bytes);
                        overlay_memo.insert(overlay_key(false, tex), bytes.clone());
                        Action::Cpu(bytes)
                    }
                    // A descriptor crossing an earlier plane
                    // that no mixed plan spells - unknown
                    // guest form, unretained writer, over
                    // the cap - or whose plane bytes no
                    // retained surface crossed, refuses
                    // named: leaving the guest bytes
                    // standing here would bind what the
                    // plane replaced.
                    None if (!plane_shaped || at_live_base)
                        && (mixed_injects || (plane_intersects && mixed.is_none())) =>
                    {
                        note_mixed_depth_overlap(tex, range, writers);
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
                    None if unanswered_claim.is_some() => {
                        let (kind, claimer_shape) = match unanswered_claim.expect("guard checked")
                        {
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
                                        plane.width, plane.height, plane.scale_x, plane.scale_y,
                                        bytes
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
                                                i64::from(tex.data_addr)
                                                    - i64::from(surface.addr)
                                            )
                                        },
                                    )
                                } else {
                                    "none".to_string()
                                };
                                let superseded: Vec<String> = live
                                    .iter()
                                    .filter(|slot| {
                                        !slot.standing
                                            && overlaps(
                                                tex.data_addr,
                                                range,
                                                &slot.surface,
                                            )
                                    })
                                    .take(4)
                                    .map(|slot| {
                                        format!(
                                            "[{} delta {}]",
                                            surface_detail(&slot.surface),
                                            i64::from(tex.data_addr)
                                                - i64::from(slot.surface.addr)
                                        )
                                    })
                                    .collect();
                                let superseded_total = live
                                    .iter()
                                    .filter(|slot| {
                                        !slot.standing
                                            && overlaps(
                                                tex.data_addr,
                                                range,
                                                &slot.surface,
                                            )
                                    })
                                    .count();
                                let mut planes: Vec<String> = Vec::new();
                                let mut planes_total = 0usize;
                                for plane in earlier_planes {
                                    for &(addr, bytes) in &plane.ranges {
                                        if !ranges_overlap(
                                            tex.data_addr,
                                            range,
                                            addr,
                                            bytes,
                                        ) {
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
                                decode_ready,
                                encode_ready,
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
                                    let needed: Vec<RetainedKey> = held
                                        .iter()
                                        .zip(&geometries)
                                        .filter(|(key, surface)| {
                                            surface_tight_intersects_descriptor(tex, surface)
                                                && retained.images[key].cpu.is_none()
                                                && retained.images[key]
                                                    .reference(**key)
                                                    .is_some()
                                        })
                                        .map(|(key, _)| *key)
                                        .collect();
                                    if !needed.is_empty() {
                                        claimed.split.mat_retained += needed.len() as u64;
                                        let colours: Vec<ColourRef> = needed
                                            .iter()
                                            .map(|key| {
                                                retained.images[key]
                                                    .reference(*key)
                                                    .expect("filtered above")
                                            })
                                            .collect();
                                        for (key, bytes) in
                                            needed.iter().zip(materialize(&colours)?)
                                        {
                                            retained
                                                .images
                                                .get_mut(key)
                                                .expect("key listed")
                                                .cpu = Some(bytes);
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
                                let recon_started = std::time::Instant::now();
                                let reconstructed = overlay_sample_bytes(tex, &surfaces);
                                claimed.split.recon += recon_started.elapsed();
                                match reconstructed {
                                    Some(bytes) => {
                                        claimed.split.cpu_distinct += 1;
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
                count_claimed!(final_claimed, true);
                action_memo.insert(
                    action_key,
                    match &action {
                        Action::Direct => MemoAction::Direct(
                            final_bind.expect("a direct verdict pushed its bind"),
                            final_claimed,
                        ),
                        Action::Cpu(bytes) => {
                            MemoAction::Cpu(bytes.clone(), final_claimed)
                        }
                        Action::Leave => MemoAction::Leave(final_claimed),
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
    // A memory window naming an earlier pass's surface
    // reads bytes that pass rendered on the GPU, not the
    // captured guest bytes. Where every surface it meets
    // stands on the GPU in the identity byte layout -
    // raw64 and the four-byte formats at selector zero -
    // its tight rows copy into the packed window block in
    // this scene's command buffer, in pass order, and no
    // fence, readback or clone stands between the passes.
    // A standing raw64 window no copy spells whole keeps
    // the CPU fill below; a window over any other earlier
    // colour surface, standing or superseded, or over an
    // earlier plane at the ranges its guest format and
    // stride spell, refuses whole rather than binding
    // stale bytes. Judged after the bindings, as the
    // shape preflight judged them, so a texture refusal
    // keeps its name.
    let mut window_fills: WindowFills = Vec::new();
    // One verdict a captured allocation: the same window
    // bound by two draws under spellings only one of
    // which a copy can align fills by the weaker verdict
    // whole, never half on the GPU and half stale.
    let mut window_verdicts: Vec<(usize, u32, bool)> = Vec::new();
    for draw in scene
        .draws
        .iter()
        .filter(|draw| draw_rasterises(scene, draw))
        .filter_map(|draw| draw.gxp.as_ref())
    {
      for set in [&draw.mem_windows, &draw.frag_mem_windows] {
        // A per-draw span places its windows by guest
        // address: a set naming a window off the word
        // grid cannot promise a copy's destination
        // alignment, so its windows keep the old verdict.
        let set_aligned = set.iter().all(|window| window.0 % 4 == 0);
        for window in set {
        let depth_overlap = earlier_planes.iter().any(|plane| {
            plane
                .ranges
                .iter()
                .any(|&(addr, bytes)| window_overlaps(window, addr, bytes))
        });
        let touching: Vec<usize> = live
            .iter()
            .enumerate()
            .filter(|(_, slot)| overlaps(window.0, window.1.len() as u64, &slot.surface))
            .map(|(index, _)| index)
            .collect();
        let gpu_fill = if depth_overlap || touching.is_empty() || !set_aligned {
            None
        } else {
            let mut copies = Vec::new();
            let mut spelled = true;
            for &index in &touching {
                let slot = &live[index];
                match (slot.standing, slot.gpu) {
                    (true, Some(source)) => {
                        match window_fill_copies(window, &slot.surface, source) {
                            Some(mut part) => copies.append(&mut part),
                            None => spelled = false,
                        }
                    }
                    _ => spelled = false,
                }
                if !spelled {
                    break;
                }
            }
            spelled.then_some(copies)
        };
        let key = (Arc::as_ptr(&window.1) as *const u8 as usize, window.0);
        let held = window_verdicts
            .iter()
            .find(|held| held.0 == key.0 && held.1 == key.1)
            .map(|held| held.2);
        if let Some(copies) = gpu_fill.filter(|_| held != Some(false)) {
            if held.is_none() {
                window_verdicts.push((key.0, key.1, true));
                claimed.split.window_fills += 1;
                window_fills.push(WindowFill {
                    captured: window.1.clone(),
                    addr: window.0,
                    copies,
                });
            }
            continue;
        }
        if held == Some(true) {
            // A later spelling of a GPU-filled window no
            // copy aligns: the fill leaves whole and the
            // old verdict below answers every spelling.
            window_verdicts
                .iter_mut()
                .find(|held| held.0 == key.0 && held.1 == key.1)
                .expect("held checked")
                .2 = false;
            claimed.split.window_fills -= 1;
            window_fills.retain(|fill| {
                !(Arc::ptr_eq(&fill.captured, &window.1) && fill.addr == window.0)
            });
        } else if held.is_none() && !touching.is_empty() {
            window_verdicts.push((key.0, key.1, false));
        }
        let colour_overlap = touching.iter().any(|&index| {
            !vitars_platform::gpu::raw64_color_format(live[index].surface.format)
        });
        if !depth_overlap
            && !colour_overlap
            && touching.iter().any(|&index| live[index].standing)
        {
            // The raw64 CPU fill below, in the clone it
            // forces.
            clone_needed = true;
        }
        if depth_overlap || colour_overlap {
            let class = if depth_overlap { "depth" } else { "colour" };
            // Both claim families count into the key: a
            // window crossing a plane and a colour
            // surface refuses for both, and the class
            // alone named only the first.
            let depth_claims = earlier_planes
                .iter()
                .flat_map(|plane| plane.ranges.iter())
                .filter(|&&(addr, bytes)| window_overlaps(window, addr, bytes))
                .count();
            let colour_claims = live
                .iter()
                .filter(|slot| {
                    !vitars_platform::gpu::raw64_color_format(slot.surface.format)
                        && overlaps(window.0, window.1.len() as u64, &slot.surface)
                })
                .count();
            note_refusal_keyed(
                IneligibleReason::MemoryWindow,
                format!(
                    "chain window overlaps earlier {class} surface len {} depth-claims {} colour-claims {}",
                    window.1.len(),
                    depth_claims,
                    colour_claims
                ),
                || {
                    let mut planes: Vec<String> = Vec::new();
                    for plane in earlier_planes {
                        for &(addr, bytes) in &plane.ranges {
                            if window_overlaps(window, addr, bytes) && planes.len() < 4 {
                                planes.push(format!(
                                    "[range {:#x}+{} delta {} depth {:#x} stencil {:#x} colour {:#x} {}x{} scale {}x{}]",
                                    addr,
                                    bytes,
                                    i64::from(window.0) - i64::from(addr),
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
                    let colour: Vec<String> = live
                        .iter()
                        .filter(|slot| {
                            !vitars_platform::gpu::raw64_color_format(slot.surface.format)
                                && overlaps(
                                    window.0,
                                    window.1.len() as u64,
                                    &slot.surface,
                                )
                        })
                        .take(4)
                        .map(|slot| {
                            format!(
                                "[{} standing {} delta {}]",
                                surface_detail(&slot.surface),
                                slot.standing,
                                i64::from(window.0) - i64::from(slot.surface.addr)
                            )
                        })
                        .collect();
                    format!(
                        "chain window {:#x}+{} overlaps earlier {} surface depth-claims {} [{}] colour-claims {} [{}]",
                        window.0,
                        window.1.len(),
                        class,
                        depth_claims,
                        planes.join(" "),
                        colour_claims,
                        colour.join(" ")
                    )
                },
            );
            return refuse(IneligibleReason::MemoryWindow);
        }
        }
      }
    }
    if !clone_needed {
        return Ok((std::borrow::Cow::Borrowed(scene), direct, window_fills, claimed));
    }
    // The clone the CPU actions force, timed in segments
    // around the window materialisations inside it: their
    // fence wait is the caller's mat-wait, and counting
    // it here too would double it in the split.
    claimed.split.clone_draws += scene.draws.len() as u64;
    let mut clone_started = std::time::Instant::now();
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
    claimed.split.clone += clone_started.elapsed();
    Ok((std::borrow::Cow::Owned(scene), direct, window_fills, claimed))
}
