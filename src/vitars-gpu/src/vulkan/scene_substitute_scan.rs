//! The substitution scan: every binding of a scene
//! judged against the standing surfaces in pass order,
//! earning a direct bind, a GPU conversion, a CPU
//! reconstruction, or leaving the captured binding
//! standing, with each verdict memoised for the
//! bindings behind it.
//!
//! Recorded split of `scene.rs` (the restructure's
//! record-sequencing and sampled-surface slice,
//! `docs/vulkan-restructure.md`, gate 3).

use super::VulkanError;
use super::refusal::IneligibleReason;
use super::refusal::note_texture_refusal_keyed;
use super::scene_chain_shape::ClaimedStats;
use super::scene_convert_bind::convert_bind;
use super::scene_convert_bind::mixed_byte_bind;
use super::scene_convert_support::ConvertSupport;
use super::scene_draw_loop::DrawnRects;
use super::scene_earlier_pass::EarlierPlane;
use super::scene_gates::PlanResult;
use super::scene_gates::refuse;
use super::scene_mixed_overlay::ByteWriter;
use super::scene_mixed_overlay::judge_mixed_plane;
use super::scene_plan_plane::PlaneSource;
use super::scene_plan_plane::PlaneWriter;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::colour_surface_overlaps;
use super::scene_plan_shape::draw_rasterises;
use super::scene_plan_shape::scene_samples;
use super::scene_plan_surface::ColourConvertSpec;
use super::scene_plan_surface::ColourRef;
use super::scene_plan_surface::DirectBind;
use super::scene_plan_surface::DirectBinds;
use super::scene_plan_surface::GuestDecodeSpec;
use super::scene_plan_surface::GuestEncodeSpec;
use super::scene_plan_surface::SampleBind;
use super::scene_plane_geometry::PlaneBytes;
use super::scene_plane_geometry::PlaneRequest;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_targets::RetainedTargets;
use super::scene_self_window::SelfWindowSpecCache;
use super::scene_self_window::spec_wins;
use super::scene_shape_detail::note_mixed_depth_overlap;
use super::scene_shape_detail::surface_shape_key;
use super::scene_shape_detail::texture_shape_key;
use super::scene_substitute_clone::SubstituteAction;
use super::scene_substitute_memo::MemoAction;
use super::scene_substitute_memo::SubstituteMemo;
use super::scene_substitute_memo::note_judged;
use super::scene_substitute_overlay::substitute_overlay;
use super::scene_substitute_retained::substitute_retained;
use super::scene_substitute_touch::direct_standing_bind;
use super::scene_substitute_touch::note_unanswered_claim;
use super::scene_substitute_touch::substitute_claim_shape;
use super::scene_substitute_touch::substitute_unanswered_claim;
use super::scene_target_encode::exact_target_refusal;
use super::translate::ColourKind;
use std::sync::Arc;
use vitars_platform::gpu::GxpTex;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::Texels;

/// One scene's substitution scan whole: the surfaces it
/// judges against, the probes and crossings a verdict
/// may spend, and the verdicts it has earned so far.
/// The standing surfaces and their GPU images collect
/// once, since neither changes during the scan (only a
/// slot's materialised CPU bytes fill in), so
/// rebuilding them per binding was pure allocation.
pub(crate) struct SubstituteScan<'a> {
    scene: &'a RenderScene,
    live: &'a mut [LiveColour],
    retained: &'a mut RetainedTargets,
    materialize: &'a dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
    convert_ready: &'a mut (dyn FnMut(ColourConvertSpec) -> bool + 'a),
    support: ConvertSupport,
    writers: &'a [ByteWriter],
    earlier_planes: &'a [EarlierPlane],
    plane_bytes: &'a dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
    plane_source: &'a mut (dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource> + 'a),
    decode_ready: &'a mut (dyn FnMut(GuestDecodeSpec) -> bool + 'a),
    encode_ready: &'a mut (dyn FnMut(GuestEncodeSpec) -> bool + 'a),
    specs: &'a mut SelfWindowSpecCache,
    standing: Vec<usize>,
    standing_surfaces: Vec<TargetSurface>,
    standing_gpus: Vec<Option<ColourRef>>,
    memo: SubstituteMemo,
    claimed: ClaimedStats,
    direct: DirectBinds,
    actions: Vec<(usize, bool, usize, SubstituteAction)>,
    clone_needed: bool,
    drawn: DrawnRects,
    own: Option<(u32, ColourKind)>,
}

impl<'a> SubstituteScan<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        scene: &'a RenderScene,
        live: &'a mut [LiveColour],
        retained: &'a mut RetainedTargets,
        materialize: &'a dyn Fn(&[ColourRef]) -> Result<Vec<Arc<[u8]>>, VulkanError>,
        convert_ready: &'a mut (dyn FnMut(ColourConvertSpec) -> bool + 'a),
        support: ConvertSupport,
        writers: &'a [ByteWriter],
        earlier_planes: &'a [EarlierPlane],
        plane_bytes: &'a dyn Fn(&PlaneRequest<'_>) -> Result<Option<PlaneBytes>, VulkanError>,
        plane_source: &'a mut (dyn FnMut(&PlaneWriter, bool) -> Option<PlaneSource> + 'a),
        decode_ready: &'a mut (dyn FnMut(GuestDecodeSpec) -> bool + 'a),
        encode_ready: &'a mut (dyn FnMut(GuestEncodeSpec) -> bool + 'a),
        specs: &'a mut SelfWindowSpecCache,
    ) -> Self {
        // Standing surfaces in pass order, by live index.
        let standing: Vec<usize> = live
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.standing)
            .map(|(index, _)| index)
            .collect();
        let standing_surfaces: Vec<TargetSurface> =
            standing.iter().map(|&index| live[index].surface).collect();
        let standing_gpus: Vec<Option<ColourRef>> =
            standing.iter().map(|&index| live[index].gpu).collect();
        let own = scene
            .target
            .as_ref()
            .map(|target| (scene_samples(target), ColourKind::of(target)));
        Self {
            scene,
            live,
            retained,
            materialize,
            convert_ready,
            support,
            writers,
            earlier_planes,
            plane_bytes,
            plane_source,
            decode_ready,
            encode_ready,
            specs,
            standing,
            standing_surfaces,
            standing_gpus,
            memo: SubstituteMemo::default(),
            claimed: ClaimedStats::default(),
            direct: Vec::new(),
            actions: Vec::new(),
            clone_needed: false,
            drawn: DrawnRects::default(),
            own,
        }
    }

    /// A claimed binding counts whole; its binding set
    /// counts distinct where the scan first memoises it.
    fn count_claimed(ledger: &mut ClaimedStats, claimed: bool, distinct: bool) {
        if claimed {
            ledger.claimed_bindings += 1;
            if distinct {
                ledger.distinct_claimed += 1;
            }
        }
    }

    /// Answer one binding from a memoised verdict,
    /// counting it claimed as the judgement that
    /// earned it counted: distinct where the binding
    /// set is new to the scan, however its spelling was
    /// answered.
    fn push_memo(
        &mut self,
        draw_index: usize,
        vertex: bool,
        binding_index: usize,
        unit: u32,
        action: MemoAction,
        distinct: bool,
    ) {
        match action {
            MemoAction::Direct(bind, claimed_flag) => {
                Self::count_claimed(&mut self.claimed, claimed_flag, distinct);
                self.direct.push(DirectBind {
                    draw: draw_index,
                    vertex,
                    unit,
                    bind,
                });
                self.actions
                    .push((draw_index, vertex, binding_index, SubstituteAction::Direct));
            }
            MemoAction::Cpu(bytes, claimed_flag) => {
                Self::count_claimed(&mut self.claimed, claimed_flag, distinct);
                self.clone_needed = true;
                self.direct.push(DirectBind {
                    draw: draw_index,
                    vertex,
                    unit,
                    bind: SampleBind::Earlier,
                });
                self.actions.push((
                    draw_index,
                    vertex,
                    binding_index,
                    SubstituteAction::Cpu(bytes),
                ));
            }
            MemoAction::Leave(claimed_flag) => {
                Self::count_claimed(&mut self.claimed, claimed_flag, distinct);
                self.actions
                    .push((draw_index, vertex, binding_index, SubstituteAction::Leave));
            }
        }
    }

    /// Judge every binding, returning the standing
    /// surfaces, the direct binds and per-binding
    /// actions earned, whether a CPU action forces the
    /// scene clone, and the claimed ledger.
    pub(crate) fn scan(
        mut self,
    ) -> PlanResult<(
        Vec<usize>,
        DirectBinds,
        Vec<(usize, bool, usize, SubstituteAction)>,
        bool,
        ClaimedStats,
    )> {
        let scene = self.scene;
        for (draw_index, draw) in scene.draws.iter().enumerate() {
            if !draw_rasterises(self.scene, draw) {
                continue;
            }
            let Some(gxp) = draw.gxp.as_ref() else {
                if let Some(target) = self.scene.target.as_ref() {
                    self.drawn.push_draw(draw, target.width, target.height);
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
                    // geometry planning judges by. The
                    // verdict varies by draw, so it is
                    // judged fresh a binding - but its
                    // spelling against this scene's target
                    // does not, so a set the action memo
                    // already holds re-judges from the
                    // spelling held beside its verdict, and
                    // only a set new to the scan probes the
                    // chain's spelling cache.
                    let action_key = (
                        Arc::as_ptr(bound_textures) as *const GxpTex as usize,
                        vertex,
                        binding_index,
                    );
                    if let Some((action, spec)) = self.memo.action.get(&action_key).cloned() {
                        if let (Some(target), Some(spec)) = (self.scene.target.as_ref(), spec)
                            && spec_wins(spec, tex, target, &self.drawn, draw)
                        {
                            self.direct.push(DirectBind {
                                draw: draw_index,
                                vertex,
                                unit: bound.unit as u32,
                                bind: SampleBind::Earlier,
                            });
                            self.actions.push((
                                draw_index,
                                vertex,
                                binding_index,
                                SubstituteAction::Leave,
                            ));
                            continue;
                        }
                        self.push_memo(
                            draw_index,
                            vertex,
                            binding_index,
                            bound.unit as u32,
                            action,
                            false,
                        );
                        continue;
                    }
                    let (wins, spec) = match (self.scene.target.as_ref(), self.own) {
                        (Some(target), Some((samples, kind))) => self.specs.wins_spelled(
                            bound_textures,
                            vertex,
                            binding_index,
                            target,
                            samples,
                            kind,
                            false,
                            &self.drawn,
                            draw,
                        ),
                        _ => (false, None),
                    };
                    if wins {
                        self.direct.push(DirectBind {
                            draw: draw_index,
                            vertex,
                            unit: bound.unit as u32,
                            bind: SampleBind::Earlier,
                        });
                        self.actions.push((
                            draw_index,
                            vertex,
                            binding_index,
                            SubstituteAction::Leave,
                        ));
                        continue;
                    }
                    self.memo.pins.push(bound_textures.clone());
                    // A distinct set spelling a descriptor
                    // an earlier set already judged takes
                    // that verdict whole, counted distinct
                    // as its own judgement counted: the
                    // claim, mixed-plane, direct and
                    // conversion scans behind it turn on
                    // the spelling and surfaces that do
                    // not change during the scan.
                    let spelling_key = SubstituteMemo::spelling_key(tex);
                    if let Some(action) = self.memo.spelling_verdict(spelling_key) {
                        self.memo.action.insert(action_key, (action.clone(), spec));
                        self.push_memo(
                            draw_index,
                            vertex,
                            binding_index,
                            bound.unit as u32,
                            action,
                            true,
                        );
                        continue;
                    }
                    note_judged();
                    let (plane_shaped, range, claiming, at_live_base, depth_exact) =
                        substitute_claim_shape(
                            tex,
                            &self.standing,
                            self.live,
                            self.earlier_planes,
                            &self.standing_surfaces,
                            &colour_surface_overlaps,
                        )?;
                    // A reconstruction this scene already
                    // spelled answers whole, mixed tail
                    // included: the writers do not change
                    // during the scan, so neither does its
                    // verdict, and a lighting pass binding one
                    // descriptor in many draws pays the mixed
                    // judgement once.
                    if let Some((bytes, claimed_flag)) = self.memo.overlay(tex) {
                        Self::count_claimed(&mut self.claimed, claimed_flag, true);
                        self.clone_needed = true;
                        self.memo.action.insert(
                            action_key,
                            (MemoAction::Cpu(bytes.clone(), claimed_flag), spec),
                        );
                        self.memo.insert_spelling(
                            spelling_key,
                            MemoAction::Cpu(bytes.clone(), claimed_flag),
                        );
                        self.direct.push(DirectBind {
                            draw: draw_index,
                            vertex,
                            unit: bound.unit as u32,
                            bind: SampleBind::Earlier,
                        });
                        self.actions.push((
                            draw_index,
                            vertex,
                            binding_index,
                            SubstituteAction::Cpu(bytes),
                        ));
                        continue;
                    }
                    let (plane_intersects, mixed, mixed_injects, mut overlay_verdict) =
                        judge_mixed_plane(
                            tex,
                            range,
                            plane_shaped,
                            at_live_base,
                            &self.standing_surfaces,
                            self.writers,
                        )?;
                    let direct_at = direct_standing_bind(tex, &self.standing, self.live);
                    if !mixed_injects && let Some(gpu) = direct_at {
                        Self::count_claimed(&mut self.claimed, true, true);
                        self.memo.action.insert(
                            action_key,
                            (MemoAction::Direct(SampleBind::Direct(gpu), true), spec),
                        );
                        self.memo.insert_spelling(
                            spelling_key,
                            MemoAction::Direct(SampleBind::Direct(gpu), true),
                        );
                        self.direct.push(DirectBind {
                            draw: draw_index,
                            vertex,
                            unit: bound.unit as u32,
                            bind: SampleBind::Direct(gpu),
                        });
                        self.actions.push((
                            draw_index,
                            vertex,
                            binding_index,
                            SubstituteAction::Direct,
                        ));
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
                        && let Some((bind, claimed_flag)) = self.memo.convert(tex)
                    {
                        Self::count_claimed(&mut self.claimed, claimed_flag, true);
                        self.memo.action.insert(
                            action_key,
                            (MemoAction::Direct(bind.clone(), claimed_flag), spec),
                        );
                        self.memo.insert_spelling(
                            spelling_key,
                            MemoAction::Direct(bind.clone(), claimed_flag),
                        );
                        self.direct.push(DirectBind {
                            draw: draw_index,
                            vertex,
                            unit: bound.unit as u32,
                            bind,
                        });
                        self.actions.push((
                            draw_index,
                            vertex,
                            binding_index,
                            SubstituteAction::Direct,
                        ));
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
                    // The judgement's overlay verdict,
                    // seeded by the mixed plan's covers
                    // spelling where a plan stands and
                    // carried through the conversion, the
                    // exact overlay and the reconstruction
                    // behind it: whichever stage spells
                    // coverage first, the rest answer from
                    // it. A mixed judgement's verdict names
                    // the plan's injections and answers the
                    // mixed parts alone; the exact overlay
                    // behind it is short-circuited by the
                    // injections, never answered from it.
                    if !plane_shaped || at_live_base {
                        let claiming_at = claiming
                            .and_then(|index| self.standing.iter().position(|&held| held == index));
                        let convert = if mixed_injects {
                            mixed.as_ref().and_then(|plan| {
                                mixed_byte_bind(
                                    tex,
                                    &self.standing_surfaces,
                                    &self.standing_gpus,
                                    plan,
                                    self.support,
                                    &mut overlay_verdict,
                                    &mut *self.plane_source,
                                    &mut *self.decode_ready,
                                    &mut *self.encode_ready,
                                )
                            })
                        } else {
                            convert_bind(
                                tex,
                                &self.standing_surfaces,
                                &self.standing_gpus,
                                claiming_at,
                                self.support,
                                &mut overlay_verdict,
                                &mut *self.convert_ready,
                                &mut *self.decode_ready,
                                &mut *self.encode_ready,
                            )
                        };
                        if let Some(convert) = convert {
                            let bind = SampleBind::Convert(convert);
                            self.memo.insert_convert(false, tex, bind.clone());
                            Self::count_claimed(&mut self.claimed, true, true);
                            self.memo
                                .action
                                .insert(action_key, (MemoAction::Direct(bind.clone(), true), spec));
                            self.memo.insert_spelling(
                                spelling_key,
                                MemoAction::Direct(bind.clone(), true),
                            );
                            self.direct.push(DirectBind {
                                draw: draw_index,
                                vertex,
                                unit: bound.unit as u32,
                                bind,
                            });
                            self.actions.push((
                                draw_index,
                                vertex,
                                binding_index,
                                SubstituteAction::Direct,
                            ));
                            continue;
                        }
                    }
                    let overlay = substitute_overlay(
                        tex,
                        plane_shaped,
                        at_live_base,
                        mixed.as_ref(),
                        mixed_injects,
                        &self.standing,
                        &self.standing_surfaces,
                        self.live,
                        claiming,
                        self.support,
                        &mut overlay_verdict,
                        self.materialize,
                        self.plane_bytes,
                        &mut self.memo.plane_cache,
                        &mut self.claimed,
                    )?;
                    let unanswered_claim = substitute_unanswered_claim(
                        tex,
                        range,
                        plane_shaped,
                        at_live_base,
                        claiming,
                        overlay.is_some(),
                        depth_exact,
                        self.live,
                        self.earlier_planes,
                        &colour_surface_overlaps,
                    );
                    // The bind a retained direct or conversion
                    // pushes inside the match, for the memo.
                    let mut final_bind: Option<SampleBind> = None;
                    let mut final_claimed = depth_exact;
                    let action = match overlay {
                        Some(bytes) => {
                            final_claimed = true;
                            self.claimed.split.cpu_distinct += 1;
                            let bytes = Texels::ready(bytes);
                            self.memo.insert_overlay(false, tex, bytes.clone());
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
                            note_mixed_depth_overlap(tex, range, self.writers);
                            return refuse(IneligibleReason::Texture);
                        }
                        // A claimed descriptor no exact answer
                        // spells refuses named, plane-shaped at a
                        // colour base included: that address is
                        // the colour surface's, and leaving the
                        // guest bytes standing binds the zeroes
                        // the GPU never wrote there.
                        None if claiming.is_some() && (!plane_shaped || at_live_base) => {
                            let surface = self.live[claiming.expect("checked")].surface;
                            note_texture_refusal_keyed(
                                format!(
                                    "rendered inexact delta {} tex [{}] surface [{}] overlay [{}]",
                                    i64::from(tex.data_addr) - i64::from(surface.addr),
                                    texture_shape_key(tex),
                                    surface_shape_key(&surface),
                                    self.standing
                                        .iter()
                                        .map(|&index| {
                                            format!(
                                                "[{}]",
                                                surface_shape_key(&self.live[index].surface)
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                ),
                                || {
                                    format!(
                                        "{} overlay [{}]",
                                        exact_target_refusal("rendered inexact", tex, &surface,),
                                        self.standing
                                            .iter()
                                            .map(|&index| {
                                                let surface = self.live[index].surface;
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
                                &self.standing,
                                self.live,
                                self.earlier_planes,
                                &colour_surface_overlaps,
                                unanswered_claim.expect("guard checked"),
                            );
                            return refuse(IneligibleReason::Texture);
                        }
                        None if tex.guest_bytes_unwritten => {
                            let (action, bind) = substitute_retained(
                                tex,
                                range,
                                plane_shaped,
                                self.retained,
                                self.support,
                                &mut *self.convert_ready,
                                &mut *self.decode_ready,
                                &mut *self.encode_ready,
                                self.materialize,
                                &mut self.claimed,
                                &mut self.memo,
                                &mut self.direct,
                                draw_index,
                                vertex,
                                bound.unit as u32,
                            )?;
                            final_bind = bind;
                            action
                        }
                        None => SubstituteAction::Leave,
                    };
                    Self::count_claimed(&mut self.claimed, final_claimed, true);
                    let memo_action = match &action {
                        SubstituteAction::Direct => MemoAction::Direct(
                            final_bind.expect("a direct verdict pushed its bind"),
                            final_claimed,
                        ),
                        SubstituteAction::Cpu(bytes) => {
                            MemoAction::Cpu(bytes.clone(), final_claimed)
                        }
                        SubstituteAction::Leave => MemoAction::Leave(final_claimed),
                    };
                    self.memo
                        .action
                        .insert(action_key, (memo_action.clone(), spec));
                    self.memo.insert_spelling(spelling_key, memo_action);
                    if matches!(action, SubstituteAction::Cpu(_)) {
                        self.clone_needed = true;
                        self.direct.push(DirectBind {
                            draw: draw_index,
                            vertex,
                            unit: bound.unit as u32,
                            bind: SampleBind::Earlier,
                        });
                    }
                    self.actions
                        .push((draw_index, vertex, binding_index, action));
                }
            }
            if let Some(target) = self.scene.target.as_ref() {
                self.drawn.push_draw(draw, target.width, target.height);
            }
        }
        Ok((
            self.standing,
            self.direct,
            self.actions,
            self.clone_needed,
            self.claimed,
        ))
    }
}
