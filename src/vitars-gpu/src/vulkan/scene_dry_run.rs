//! The refusal dry-run: naming the refusal families a
//! refused chain's first refusal masks, planning nothing.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::refusal::IneligibleReason;
use super::refusal::note_refusal_keyed;
use super::scene_draw_gate::store_window_detail;
use super::scene_draw_shape::effective_cull_mode;
use super::scene_draw_state_plan::planned_viewport;
use super::scene_pass_shape::ChainPass;
use super::scene_pass_shape::chain_pass;
use super::scene_pass_shape::colour_read_flags;
use super::scene_plan_shape::draw_rasterises;
use super::scene_plan_shape::draw_rasterises_in;
use super::scene_plan_shape::scene_draws_anything;
use super::scene_plan_shape::stored_extent;
use super::scene_shape_detail::target_shape;
use super::scene_shape_detail::target_shape_key;
use super::translate::ColourKind;
use super::translate::address_mode;
use super::translate::cull_flags;
use super::translate::guest_blend_state_spellable;
use super::translate::primitive_has_faces;
use super::translate::primitive_topology;
use super::translate::target_sample_count;
use std::collections::HashMap;
use std::sync::Arc;
use vitars_platform::gpu::GxmDraw;
use vitars_platform::gpu::RenderScene;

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
pub(crate) fn dry_run_refusals(
    scenes: &[RenderScene],
    retain_depth: &[bool],
    scene_offset: usize,
) -> Vec<(IneligibleReason, String, String)> {
    // (reason, key, first detail, count), indexed by
    // family shape so counting stays cheap however
    // many spellings one family takes.
    let mut out: Vec<(IneligibleReason, String, String, usize)> = Vec::new();
    let mut index: HashMap<(IneligibleReason, String), usize> = HashMap::new();
    let mut push = |reason: IneligibleReason, key: String, detail: String| match index
        .get(&(reason, key.clone()))
    {
        Some(&at) => out[at].3 += 1,
        None => {
            index.insert((reason, key.clone()), out.len());
            out.push((reason, key, detail, 1));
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
        let skipped = |draw: &GxmDraw| !draw_rasterises_in(draw, target.width, target.height);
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
            if primitive_topology(gxp.primitive).is_none() {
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
                .or_insert_with(|| vitars_shader::store_windows_for_fragment_blob(&gxp.fprog));
            if !gxp.frag_store_windows.is_empty() || !linked_store.is_empty() {
                let (key, detail) = store_window_detail(&gxp.frag_store_windows, linked_store);
                push(
                    IneligibleReason::StoreWindow,
                    key,
                    format!("scene {index} draw {draw_index} {detail}"),
                );
            }
            if primitive_has_faces(gxp.primitive)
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
pub(crate) fn note_dry_run_refusals(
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
