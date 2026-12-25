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
    let touches = substitute_touches(
        scene,
        live,
        retained,
        writers,
        earlier_planes,
        &overlaps,
    );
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
    let mut memo = SubstituteMemo::default();
    // Standing surfaces and their GPU images, collected
    // once: neither changes during the scan (only a slot's
    // materialised CPU bytes fill in), so rebuilding these
    // vectors per binding was pure allocation.
    let standing_surfaces: Vec<TargetSurface> =
        standing.iter().map(|&index| live[index].surface).collect();
    let standing_gpus: Vec<Option<ColourRef>> =
        standing.iter().map(|&index| live[index].gpu).collect();
    let mut direct: DirectBinds = Vec::new();
    let mut actions: Vec<(usize, bool, usize, SubstituteAction)> = Vec::new();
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
                    actions.push((draw_index, vertex, binding_index, SubstituteAction::Leave));
                    continue;
                }
                let action_key = (
                    Arc::as_ptr(bound_textures) as *const GxpTex as usize,
                    vertex,
                    binding_index,
                );
                match memo.action.get(&action_key) {
                    Some(MemoAction::Direct(bind, claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
                        direct.push((draw_index, vertex, bound.unit as u32, bind.clone()));
                        actions.push((draw_index, vertex, binding_index, SubstituteAction::Direct));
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
                            SubstituteAction::Cpu(bytes.clone()),
                        ));
                        continue;
                    }
                    Some(MemoAction::Leave(claimed_flag)) => {
                        count_claimed!(*claimed_flag, false);
                        actions.push((draw_index, vertex, binding_index, SubstituteAction::Leave));
                        continue;
                    }
                    None => memo.pins.push(bound_textures.clone()),
                }
                let (plane_shaped, range, claiming, at_live_base, depth_exact) =
                    substitute_claim_shape(
                        tex,
                        &standing,
                        live,
                        earlier_planes,
                        &standing_surfaces,
                        &overlaps,
                    )?;
                // A reconstruction this scene already
                // spelled answers whole, mixed tail
                // included: the writers do not change
                // during the scan, so neither does its
                // verdict, and a lighting pass binding one
                // descriptor in many draws pays the mixed
                // judgement once.
                if let Some((bytes, claimed_flag)) = memo.overlay(tex) {
                    count_claimed!(claimed_flag, true);
                    clone_needed = true;
                    memo.action.insert(
                        action_key,
                        MemoAction::Cpu(bytes.clone(), claimed_flag),
                    );
                    direct.push((draw_index, vertex, bound.unit as u32, SampleBind::Earlier));
                    actions.push((
                        draw_index,
                        vertex,
                        binding_index,
                        SubstituteAction::Cpu(bytes),
                    ));
                    continue;
                }
                let (plane_intersects, mixed, mixed_injects) = judge_mixed_plane(
                    tex,
                    range,
                    plane_shaped,
                    at_live_base,
                    &standing_surfaces,
                    writers,
                )?;
                let direct_at = direct_standing_bind(tex, &standing, live);
                if !mixed_injects
                    && let Some(gpu) = direct_at
                {
                    count_claimed!(true, true);
                    memo.action.insert(
                        action_key,
                        MemoAction::Direct(SampleBind::Direct(gpu), true),
                    );
                    direct.push((
                        draw_index,
                        vertex,
                        bound.unit as u32,
                        SampleBind::Direct(gpu),
                    ));
                    actions.push((draw_index, vertex, binding_index, SubstituteAction::Direct));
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
                    && let Some((bind, claimed_flag)) = memo.convert(tex)
                {
                    count_claimed!(claimed_flag, true);
                    memo.action.insert(
                        action_key,
                        MemoAction::Direct(bind.clone(), claimed_flag),
                    );
                    direct.push((draw_index, vertex, bound.unit as u32, bind));
                    actions.push((draw_index, vertex, binding_index, SubstituteAction::Direct));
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
                        memo.insert_convert(false, tex, bind.clone());
                        count_claimed!(true, true);
                        memo.action.insert(
                            action_key,
                            MemoAction::Direct(bind.clone(), true),
                        );
                        direct.push((draw_index, vertex, bound.unit as u32, bind));
                        actions.push((draw_index, vertex, binding_index, SubstituteAction::Direct));
                        continue;
                    }
                }
                let overlay = substitute_overlay(
                    tex,
                    plane_shaped,
                    at_live_base,
                    mixed.as_ref(),
                    mixed_injects,
                    &standing,
                    &standing_surfaces,
                    live,
                    claiming,
                    support,
                    materialize,
                    plane_bytes,
                    &mut memo.plane_cache,
                    &mut claimed,
                )?;
                let unanswered_claim = substitute_unanswered_claim(
                    tex,
                    range,
                    plane_shaped,
                    at_live_base,
                    claiming,
                    overlay.is_some(),
                    depth_exact,
                    live,
                    earlier_planes,
                    &overlaps,
                );
                // The bind a retained direct or conversion
                // pushes inside the match, for the memo.
                let mut final_bind: Option<SampleBind> = None;
                let mut final_claimed = depth_exact;
                let action = match overlay {
                    Some(bytes) => {
                        final_claimed = true;
                        claimed.split.cpu_distinct += 1;
                        let bytes = Texels::ready(bytes);
                        memo.insert_overlay(false, tex, bytes.clone());
                        SubstituteAction::Cpu(bytes)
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
                        note_unanswered_claim(
                            tex,
                            range,
                            plane_shaped,
                            at_live_base,
                            claiming,
                            &standing,
                            live,
                            earlier_planes,
                            &overlaps,
                            unanswered_claim.expect("guard checked"),
                        );
                        return refuse(IneligibleReason::Texture);
                    }
                    None if tex.guest_bytes_unwritten => {
                        let (action, bind) = substitute_retained(
                            tex,
                            range,
                            plane_shaped,
                            retained,
                            support,
                            convert_ready,
                            decode_ready,
                            encode_ready,
                            materialize,
                            &mut claimed,
                            &mut memo,
                            &mut direct,
                            draw_index,
                            vertex,
                            bound.unit as u32,
                        )?;
                        final_bind = bind;
                        action
                    }
                    None => SubstituteAction::Leave,
                };
                count_claimed!(final_claimed, true);
                memo.action.insert(
                    action_key,
                    match &action {
                        SubstituteAction::Direct => MemoAction::Direct(
                            final_bind.expect("a direct verdict pushed its bind"),
                            final_claimed,
                        ),
                        SubstituteAction::Cpu(bytes) => {
                            MemoAction::Cpu(bytes.clone(), final_claimed)
                        }
                        SubstituteAction::Leave => MemoAction::Leave(final_claimed),
                    },
                );
                if matches!(action, SubstituteAction::Cpu(_)) {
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
    let (window_fills, window_clone) =
        judge_substitute_windows(scene, live, earlier_planes, &overlaps, &mut claimed)?;
    clone_needed |= window_clone;
    if !clone_needed {
        return Ok((std::borrow::Cow::Borrowed(scene), direct, window_fills, claimed));
    }
    apply_substitute_clone(
        scene,
        live,
        &standing,
        support,
        materialize,
        &overlaps,
        actions,
        direct,
        window_fills,
        claimed,
    )
}
