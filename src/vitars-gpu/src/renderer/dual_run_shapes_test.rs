//! The dual-run verdict shapes on a real device, written
//! from zero for the refounded renderer: guest descriptors
//! the proven renderer judges whole, against the facts
//! extraction derives from the same descriptors. The
//! clear/triangle pixel shapes live in
//! `dual_run_device_test.rs`. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one
//! (through the oracle fixtures' shared open), so a gate
//! run never reads green on a host that drew nothing.
//!
//! Sixteen refusal families spell in one scene on
//! lavapipe; each stands alone and against every other
//! family a single descriptor can spell beside it, the
//! full feasible pair matrix. Pairs no descriptor spells
//! together are named in [`INCOMPATIBLE_PAIRS`] with the
//! reason, and the five families a single scene cannot
//! spell stand in [`super::REMAINING`]. Facts come from
//! extraction, never spelled by hand beside a shape: a
//! family extraction cannot decide tallies undecided by
//! shape, and the precedence list in `eligibility` is
//! judged against the proven names the matrix measures.

use std::sync::Arc;

use vitars_platform::gpu::{GxmDraw, RenderScene};

use super::super::facts::{ExtractedFacts, ExtractionContext, ExtractionDevice, extract};
use super::*;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, dest_kill_fragment, draw, knob_read_lock, mem_vertex_program, open_device,
    sampler_fragment, sampler_vertex_program_coords, scene, textured_draw,
};
use crate::vulkan::refusal::diagnostic_knob_set;
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};

/// One verdict shape: the guest scene the proven renderer
/// judges, and the facts extraction derives from it under
/// the single-scene entry's stated context.
struct Shape {
    name: String,
    scene: RenderScene,
    extracted: ExtractedFacts,
}

fn extraction_device(device: &Device) -> ExtractionDevice {
    let limits = device.limits();
    let counts = |flags: ash::vk::SampleCountFlags| {
        let mut mask = 0;
        for (flag, count) in [
            (ash::vk::SampleCountFlags::TYPE_1, 1),
            (ash::vk::SampleCountFlags::TYPE_2, 2),
            (ash::vk::SampleCountFlags::TYPE_4, 4),
        ] {
            if flags.contains(flag) {
                mask |= 1 << count;
            }
        }
        mask
    };
    ExtractionDevice {
        max_target_width: limits
            .max_image_dimension2_d
            .min(limits.max_framebuffer_width)
            .min(limits.max_viewport_dimensions[0]),
        max_target_height: limits
            .max_image_dimension2_d
            .min(limits.max_framebuffer_height)
            .min(limits.max_viewport_dimensions[1]),
        max_bound_descriptor_sets: limits.max_bound_descriptor_sets,
        max_vertex_input_attributes: limits.max_vertex_input_attributes,
        max_per_stage_samplers: limits.max_per_stage_descriptor_samplers,
        max_per_stage_sampled_images: limits.max_per_stage_descriptor_sampled_images,
        max_set_samplers: limits.max_descriptor_set_samplers,
        max_set_sampled_images: limits.max_descriptor_set_sampled_images,
        max_per_stage_uniform_buffers: limits.max_per_stage_descriptor_uniform_buffers,
        max_set_uniform_buffers: limits.max_descriptor_set_uniform_buffers,
        max_uniform_buffer_range: limits.max_uniform_buffer_range,
        framebuffer_colour_counts: counts(limits.framebuffer_color_sample_counts),
        framebuffer_depth_counts: counts(limits.framebuffer_depth_sample_counts),
        framebuffer_stencil_counts: counts(limits.framebuffer_stencil_sample_counts),
        shader_float16: Some(device.shader_float16()),
        dual_source_blend: Some(device.dual_src_blend()),
        sample_rate_shading: Some(device.sample_rate_shading()),
    }
}

fn shape(name: String, scene: RenderScene, device: &Device) -> Shape {
    let context = ExtractionContext {
        msaa_mode: vitars_platform::knobs::msaa_mode(),
        diagnostic_knob: diagnostic_knob_set(),
        single_scene: true,
        depth_has_stencil: None,
        device: Some(extraction_device(device)),
        depth_handoff: None,
        retained_colour: None,
    };
    let extracted = extract(&scene, &context);
    Shape {
        name,
        scene,
        extracted,
    }
}

/// One refusal family as a descriptor fault, applied to a
/// base scene. Faults compose in list order within a
/// pair, so a textured base stands before the mutations
/// that ride it and scene gates apply last.
struct Fault {
    name: &'static str,
    family: IneligibleReason,
    apply: fn(&mut RenderScene),
}

fn first_draw(scene: &mut RenderScene) -> &mut GxmDraw {
    &mut scene.draws[0]
}

/// Give the first draw a bound fragment texture where it
/// carries none, preserving the faults already applied to
/// its shader pair by reapplying their spellings is the
/// pair builder's ordering job: textured faults stand
/// first in the fault list.
fn ensure_textured(scene: &mut RenderScene) {
    if first_draw(scene)
        .gxp
        .as_ref()
        .is_some_and(|gxp| gxp.textures.is_empty() && gxp.vertex_textures.is_empty())
    {
        scene.draws[0] = textured_draw(2, 0.0, 1.0);
    }
}

const FAULTS: &[Fault] = &[
    Fault {
        name: "vertex sampler",
        family: IneligibleReason::VertexSampler,
        apply: |scene| {
            ensure_textured(scene);
            let gxp = first_draw(scene).gxp.as_mut().expect("gxp");
            gxp.vprog = sampler_vertex_program_coords(3, false).into();
            gxp.fprog = colour_fragment().into();
            gxp.vertex_textures = gxp.textures.clone();
            gxp.textures = Arc::from([]);
        },
    },
    Fault {
        name: "texture",
        family: IneligibleReason::Texture,
        apply: |scene| {
            ensure_textured(scene);
            first_draw(scene).gxp.as_mut().expect("gxp").fprog = sampler_fragment(3, false).into();
        },
    },
    Fault {
        name: "sampler state",
        family: IneligibleReason::SamplerState,
        apply: |scene| {
            ensure_textured(scene);
            let gxp = first_draw(scene).gxp.as_mut().expect("gxp");
            for bound in Arc::make_mut(&mut gxp.textures)
                .iter_mut()
                .chain(Arc::make_mut(&mut gxp.vertex_textures).iter_mut())
            {
                bound.tex.addr_mode_u = 8;
            }
        },
    },
    Fault {
        name: "draw without gxp",
        family: IneligibleReason::DrawWithoutGxp,
        apply: |scene| {
            let draw = first_draw(scene);
            draw.gxp = None;
            draw.index_count = 3;
        },
    },
    Fault {
        name: "primitive",
        family: IneligibleReason::Primitive,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
        },
    },
    Fault {
        name: "memory window",
        family: IneligibleReason::MemoryWindow,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
        },
    },
    Fault {
        name: "store window",
        family: IneligibleReason::StoreWindow,
        apply: |scene| {
            first_draw(scene)
                .gxp
                .as_mut()
                .expect("gxp")
                .frag_store_windows = vec![(0x9000, vec![0u8; 16].into())];
        },
    },
    Fault {
        name: "link failed",
        family: IneligibleReason::LinkFailed,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
        },
    },
    Fault {
        name: "attribute",
        family: IneligibleReason::Attribute,
        apply: |scene| {
            let gxp = first_draw(scene).gxp.as_mut().expect("gxp");
            Arc::make_mut(&mut gxp.attributes)[0].gxm_format = 11;
        },
    },
    Fault {
        name: "index",
        family: IneligibleReason::Index,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").index_count += 3;
        },
    },
    Fault {
        name: "blend state",
        family: IneligibleReason::BlendState,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
        },
    },
    Fault {
        name: "viewport",
        family: IneligibleReason::Viewport,
        apply: |scene| {
            let draw = first_draw(scene);
            draw.gxp.as_mut().expect("gxp").viewport =
                [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
            draw.viewport = draw.gxp.as_ref().expect("gxp").viewport;
        },
    },
    Fault {
        name: "destination blend",
        family: IneligibleReason::DestinationBlend,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
            scene.target = None;
            scene.depth_addr = 0x4000;
            scene.stencil_addr = 0x5000;
            scene.depth_extent = Some((8, 4));
            scene.zls_control = 0x0006_6000 | 0x4;
        },
    },
    Fault {
        name: "no target",
        family: IneligibleReason::NoTarget,
        apply: |scene| {
            scene.target = None;
        },
    },
    Fault {
        name: "target msaa",
        family: IneligibleReason::TargetMsaa,
        apply: |scene| {
            scene.target.as_mut().expect("target").multisample = 3;
        },
    },
    Fault {
        name: "resource limit",
        family: IneligibleReason::ResourceLimit,
        apply: |scene| {
            let target = scene.target.as_mut().expect("target");
            target.width = 1_000_000;
            target.stride_px = 1_000_000;
        },
    },
];

/// Pairs no single descriptor spells together, by fault
/// name, with the reason each cannot stand: the matrix
/// covers every other pair, and a pair silently dropped
/// would read as coverage it does not have.
const INCOMPATIBLE_PAIRS: &[(&str, &str, &str)] = &[
    (
        "no target",
        "target msaa",
        "no target carries no multisample mode",
    ),
    ("no target", "resource limit", "no target carries no extent"),
    (
        "no target",
        "destination blend",
        "the depth-only extent that spells destination blend is a target",
    ),
    (
        "target msaa",
        "destination blend",
        "a depth-only pass captures no multisample mode",
    ),
    (
        "resource limit",
        "destination blend",
        "a depth-only extent past the cap spells no pass at all",
    ),
    (
        "memory window",
        "vertex sampler",
        "one vertex program spells one of the two",
    ),
    (
        "memory window",
        "link failed",
        "one vertex program spells one of the two",
    ),
    (
        "vertex sampler",
        "link failed",
        "one vertex program spells one of the two",
    ),
    (
        "texture",
        "destination blend",
        "one fragment program spells one of the two",
    ),
];

/// Whether two faults can stand in one descriptor. A draw
/// without a shader pair carries no per-draw fault, so it
/// pairs with the scene gates alone.
fn compatible(a: &Fault, b: &Fault) -> bool {
    let scene_gate = |fault: &Fault| {
        matches!(
            fault.family,
            IneligibleReason::NoTarget
                | IneligibleReason::TargetMsaa
                | IneligibleReason::ResourceLimit
        )
    };
    if (a.family == IneligibleReason::DrawWithoutGxp && !scene_gate(b))
        || (b.family == IneligibleReason::DrawWithoutGxp && !scene_gate(a))
    {
        return false;
    }
    !INCOMPATIBLE_PAIRS
        .iter()
        .any(|(x, y, _)| (*x == a.name && *y == b.name) || (*x == b.name && *y == a.name))
}

fn fault_scene(faults: &[&Fault]) -> RenderScene {
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    for fault in faults {
        (fault.apply)(&mut scene);
    }
    scene
}

/// The eligible shapes, every family alone, and every
/// feasible pair: the matrix the precedence list is
/// judged against.
fn verdict_shapes(device: &Device) -> Vec<Shape> {
    let mut shapes = vec![
        shape(
            "eligible solid".to_string(),
            scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
            device,
        ),
        shape("eligible empty".to_string(), scene(vec![]), device),
    ];
    for fault in FAULTS {
        shapes.push(shape(fault.name.to_string(), fault_scene(&[fault]), device));
    }
    for (index, a) in FAULTS.iter().enumerate() {
        for b in &FAULTS[index + 1..] {
            if compatible(a, b) {
                shapes.push(shape(
                    format!("{} and {}", a.name, b.name),
                    fault_scene(&[a, b]),
                    device,
                ));
            }
        }
    }
    shapes
}

fn proven_reason(device: &Device, shape: &Shape) -> Option<IneligibleReason> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, &shape.scene, [0.0, 0.0, 0.0, 1.0])
        .expect("dual-run proven scene")
    {
        GxmSceneOutcome::Drawn(_) => None,
        GxmSceneOutcome::Ineligible(reason) => Some(reason),
    }
}

#[test]
fn verdict_matrix_agrees_where_extraction_decides() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let shapes = verdict_shapes(&device);
    // Two eligible, sixteen families alone, and the
    // feasible pairs of sixteen: 120 pairs less the 21 no
    // descriptor spells together (nine named above and
    // twelve a draw without a shader pair cannot carry).
    assert_eq!(shapes.len(), 117, "dual-run verdict shape count");

    let mut report = DualRunReport::new();
    for shape in &shapes {
        let proven = proven_reason(&device, shape);
        report.record_extracted(&shape.name, &shape.extracted, proven);
    }

    eprintln!("{}", report.summary());
    for difference in report.precedence_differences() {
        eprintln!(
            "dual-run precedence difference: {} proven {:?} refounded {:?}",
            difference.shape, difference.proven, difference.refounded
        );
    }
    for difference in report.undecided() {
        eprintln!(
            "dual-run undecided: {} proven {:?} refounded {:?}",
            difference.shape, difference.proven, difference.refounded
        );
    }
    assert!(
        report.eligibility_differences().is_empty(),
        "eligibility differences: {:?}",
        report.eligibility_differences()
    );
    // The precedence differences the matrix measures,
    // pinned exactly: a new difference, or one of these
    // closing, fails here and is decided in the open,
    // never by editing this list to match whatever
    // happened. See EXPECTED_PRECEDENCE_DIFFERENCES.
    assert_eq!(
        report
            .precedence_differences()
            .iter()
            .map(|difference| (
                difference.shape.as_str(),
                difference.proven,
                difference.refounded
            ))
            .collect::<Vec<_>>(),
        EXPECTED_PRECEDENCE_DIFFERENCES,
        "{}",
        report.summary()
    );
    assert_eq!(report.shapes(), 117);
    assert_eq!(
        report.agreements() + report.precedence_differences().len() + report.undecided().len(),
        117
    );
    // The undecided tally extraction honestly carries:
    // the two eligible shapes, whose resource limit
    // remainder (cache and format features) no stated
    // context prices, pinned so a slice closing it moves
    // this count in the open.
    assert_eq!(
        report.undecided().len(),
        EXPECTED_UNDECIDED,
        "{}",
        report.summary()
    );
}

/// No precedence difference stands in the measured
/// matrix (2026-12-28): extraction links each draw and
/// judges its verdict at the first refusing site in
/// proven order, so the multi-site families (blend
/// state at cull judgement and at the equation, link
/// failed at the link and at pipeline judgement) name
/// the site that fires, never a family list's guess.
const EXPECTED_PRECEDENCE_DIFFERENCES: &[(
    &str,
    Option<IneligibleReason>,
    Option<IneligibleReason>,
)] = &[];

/// Undecided shapes in the measured matrix, pinned with
/// the difference above: the two eligible shapes alone,
/// whose resource limit remainder extraction leaves to
/// the cache and format features no context states.
/// Every refusing shape's family extraction decides.
const EXPECTED_UNDECIDED: usize = 2;

#[test]
fn multi_draw_verdicts_name_the_first_refusing_draw() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let fault = |name: &str| {
        FAULTS
            .iter()
            .find(|fault| fault.name == name)
            .expect("fault")
    };
    let two = |a: &str, b: &str| {
        let mut first = draw([1.0, 0.0, 0.0, 1.0]);
        let mut second = draw([0.0, 1.0, 0.0, 1.0]);
        // Apply each fault to its own draw through a
        // one-draw scene, then stand them in guest order.
        let mut one = scene(vec![first.clone()]);
        (fault(a).apply)(&mut one);
        first = one.draws.remove(0);
        let mut other = scene(vec![second.clone()]);
        (fault(b).apply)(&mut other);
        second = other.draws.remove(0);
        shape(format!("{a} then {b}"), scene(vec![first, second]), &device)
    };
    for (a, b, proven) in [
        ("viewport", "primitive", IneligibleReason::Viewport),
        ("primitive", "viewport", IneligibleReason::Primitive),
        ("blend state", "link failed", IneligibleReason::BlendState),
        ("link failed", "blend state", IneligibleReason::LinkFailed),
        ("texture", "attribute", IneligibleReason::Texture),
        ("attribute", "texture", IneligibleReason::Attribute),
        ("index", "store window", IneligibleReason::Index),
        ("store window", "index", IneligibleReason::StoreWindow),
    ] {
        let shape = two(a, b);
        assert_eq!(
            proven_reason(&device, &shape),
            Some(proven),
            "{a} then {b} proven"
        );
        let mut report = DualRunReport::new();
        assert_eq!(
            report.record_extracted(&shape.name, &shape.extracted, Some(proven)),
            Agreement::Agree,
            "{a} then {b}: {}",
            report.summary()
        );
    }
}
