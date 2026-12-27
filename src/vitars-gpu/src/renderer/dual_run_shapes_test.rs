//! The first comparable dual-run shapes on a real device,
//! written from zero for the refounded renderer: verdict
//! shapes through the proven renderer against the
//! foundation's judgement of the same shape's facts. The
//! clear/triangle pixel shapes live in
//! `dual_run_device_test.rs`. Skips where
//! no Vulkan device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one (through the oracle fixtures' shared open),
//! so a gate run never reads green on a host that drew
//! nothing.
//!
//! Fixtures reuse the oracle scene spellings: no raw
//! logged-descriptor files live in this repository, and
//! those spellings are the descriptor shapes the proven
//! renderer's tests pin. Facts beside each shape are
//! spelled by hand from the same descriptor values, which
//! is exactly the extraction step [`super::REMAINING`]
//! names as not yet built.

use std::sync::Arc;

use vitars_platform::gpu::RenderScene;

use super::super::eligibility::SceneFacts;
use super::*;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, dest_kill_fragment, draw, knob_read_lock, mem_vertex_program, open_device,
    sampler_vertex_program_coords, scene, textured_draw,
};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};

/// One verdict shape: the guest scene the proven renderer
/// judges, and the facts the foundation judges, spelled
/// from the same descriptor values.
struct Shape {
    name: &'static str,
    scene: RenderScene,
    facts: SceneFacts,
}

fn shape(name: &'static str, scene: RenderScene, facts: SceneFacts) -> Shape {
    Shape { name, scene, facts }
}

/// The single-family refusal shapes both sides can spell
/// today, plus the two eligible shapes. Families with no
/// fixture spelling are named in [`super::REMAINING`].
fn verdict_shapes() -> Vec<Shape> {
    let mut shapes = Vec::new();

    shapes.push(shape(
        "eligible solid",
        scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
        SceneFacts::default(),
    ));
    shapes.push(shape(
        "eligible empty",
        scene(vec![]),
        SceneFacts::default(),
    ));

    let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    no_target.target = None;
    shapes.push(shape(
        "no target",
        no_target,
        SceneFacts {
            no_target: Some(0),
            ..SceneFacts::default()
        },
    ));

    let mut unknown_msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    unknown_msaa.target.as_mut().expect("target").multisample = 3;
    shapes.push(shape(
        "target msaa",
        unknown_msaa,
        SceneFacts {
            target_msaa: Some(3),
            ..SceneFacts::default()
        },
    ));

    let mut without_gxp = draw([1.0, 0.0, 0.0, 1.0]);
    without_gxp.gxp = None;
    without_gxp.index_count = 3;
    shapes.push(shape(
        "draw without gxp",
        scene(vec![without_gxp]),
        SceneFacts {
            draw_without_gxp: Some(3),
            ..SceneFacts::default()
        },
    ));

    let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
    primitive.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    shapes.push(shape(
        "primitive",
        scene(vec![primitive]),
        SceneFacts {
            primitive: Some(0x1800_0000),
            ..SceneFacts::default()
        },
    ));

    let mut missing_window = draw([1.0, 0.0, 0.0, 1.0]);
    missing_window.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    shapes.push(shape(
        "memory window",
        scene(vec![missing_window]),
        SceneFacts {
            memory_window: Some(0),
            ..SceneFacts::default()
        },
    ));

    let mut volume = textured_draw(2, 0.0, 1.0);
    {
        let gxp = volume.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program_coords(3, false).into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    shapes.push(shape(
        "vertex sampler",
        scene(vec![volume]),
        SceneFacts {
            vertex_sampler: Some(3),
            ..SceneFacts::default()
        },
    ));

    let mut dest_kill = draw([1.0, 0.0, 0.0, 1.0]);
    dest_kill.gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
    let mut depth_only = scene(vec![dest_kill]);
    depth_only.target = None;
    depth_only.depth_addr = 0x4000;
    depth_only.stencil_addr = 0x5000;
    depth_only.depth_extent = Some((8, 4));
    depth_only.zls_control = 0x0006_6000 | 0x4;
    shapes.push(shape(
        "destination blend",
        depth_only,
        SceneFacts {
            destination_blend: Some(0x4000),
            ..SceneFacts::default()
        },
    ));

    let mut unlinked = draw([1.0, 0.0, 0.0, 1.0]);
    unlinked.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    shapes.push(shape(
        "link failed",
        scene(vec![unlinked]),
        SceneFacts {
            link_failed: Some(64),
            ..SceneFacts::default()
        },
    ));

    let mut attribute = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut attribute.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    shapes.push(shape(
        "attribute",
        scene(vec![attribute]),
        SceneFacts {
            attribute: Some(11),
            ..SceneFacts::default()
        },
    ));

    let mut index = draw([1.0, 0.0, 0.0, 1.0]);
    index.gxp.as_mut().expect("gxp").index_count = 6;
    shapes.push(shape(
        "index",
        scene(vec![index]),
        SceneFacts {
            index: Some(6),
            ..SceneFacts::default()
        },
    ));

    shapes.push(shape(
        "sampler state",
        scene(vec![textured_draw(8, 0.25, 0.75)]),
        SceneFacts {
            sampler_state: Some(8),
            ..SceneFacts::default()
        },
    ));

    let mut blend = draw([1.0, 0.0, 0.0, 1.0]);
    blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
    shapes.push(shape(
        "blend state",
        scene(vec![blend]),
        SceneFacts {
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));

    let mut viewport = draw([1.0, 0.0, 0.0, 1.0]);
    viewport.gxp.as_mut().expect("gxp").viewport = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    viewport.viewport = viewport.gxp.as_ref().expect("gxp").viewport;
    shapes.push(shape(
        "viewport",
        scene(vec![viewport]),
        SceneFacts {
            viewport: Some(20000),
            ..SceneFacts::default()
        },
    ));

    let mut huge = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let target = huge.target.as_mut().expect("target");
    target.width = 1_000_000;
    target.stride_px = 1_000_000;
    shapes.push(shape(
        "resource limit",
        huge,
        SceneFacts {
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));

    shapes
}

/// Shapes refusing under two families at once: where the
/// foundation's contract-order precedence and the proven
/// renderer's distributed order can name the same scene
/// differently. Every difference found is pinned in the
/// test's expected list, reported by shape, never hidden
/// and never claimed away.
fn precedence_shapes() -> Vec<Shape> {
    let mut shapes = Vec::new();

    let mut huge_primitive = scene(vec![{
        let mut d = draw([1.0, 0.0, 0.0, 1.0]);
        d.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
        d
    }]);
    let target = huge_primitive.target.as_mut().expect("target");
    target.width = 1_000_000;
    target.stride_px = 1_000_000;
    shapes.push(shape(
        "primitive and resource limit",
        huge_primitive,
        SceneFacts {
            primitive: Some(0x1800_0000),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));

    let mut huge_msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let target = huge_msaa.target.as_mut().expect("target");
    target.width = 1_000_000;
    target.stride_px = 1_000_000;
    target.multisample = 3;
    shapes.push(shape(
        "target msaa and resource limit",
        huge_msaa,
        SceneFacts {
            target_msaa: Some(3),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));

    let mut primitive_blend = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = primitive_blend.gxp.as_mut().expect("gxp");
        gxp.primitive = 0x1800_0000;
        gxp.blend_state = [15, 1, 1, 11, 5, 4, 5];
    }
    shapes.push(shape(
        "primitive and blend state",
        scene(vec![primitive_blend]),
        SceneFacts {
            primitive: Some(0x1800_0000),
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));

    let mut attribute_sampler = textured_draw(8, 0.25, 0.75);
    Arc::make_mut(&mut attribute_sampler.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    shapes.push(shape(
        "attribute and sampler state",
        scene(vec![attribute_sampler]),
        SceneFacts {
            attribute: Some(11),
            sampler_state: Some(8),
            ..SceneFacts::default()
        },
    ));

    let mut index_viewport = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = index_viewport.gxp.as_mut().expect("gxp");
        gxp.index_count = 6;
        gxp.viewport = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    }
    index_viewport.viewport = index_viewport.gxp.as_ref().expect("gxp").viewport;
    shapes.push(shape(
        "index and viewport",
        scene(vec![index_viewport]),
        SceneFacts {
            index: Some(6),
            viewport: Some(20000),
            ..SceneFacts::default()
        },
    ));

    let mut no_target_primitive = scene(vec![{
        let mut d = draw([1.0, 0.0, 0.0, 1.0]);
        d.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
        d
    }]);
    no_target_primitive.target = None;
    shapes.push(shape(
        "no target and primitive",
        no_target_primitive,
        SceneFacts {
            no_target: Some(0),
            primitive: Some(0x1800_0000),
            ..SceneFacts::default()
        },
    ));

    let mut unlinked_attribute = draw([1.0, 0.0, 0.0, 1.0]);
    unlinked_attribute.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    Arc::make_mut(&mut unlinked_attribute.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    shapes.push(shape(
        "link failed and attribute",
        scene(vec![unlinked_attribute]),
        SceneFacts {
            link_failed: Some(64),
            attribute: Some(11),
            ..SceneFacts::default()
        },
    ));

    let mut msaa_primitive = scene(vec![{
        let mut d = draw([1.0, 0.0, 0.0, 1.0]);
        d.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
        d
    }]);
    msaa_primitive.target.as_mut().expect("target").multisample = 3;
    shapes.push(shape(
        "target msaa and primitive",
        msaa_primitive,
        SceneFacts {
            target_msaa: Some(3),
            primitive: Some(0x1800_0000),
            ..SceneFacts::default()
        },
    ));

    let mut sampler_blend = textured_draw(8, 0.25, 0.75);
    sampler_blend.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
    shapes.push(shape(
        "sampler state and blend state",
        scene(vec![sampler_blend]),
        SceneFacts {
            sampler_state: Some(8),
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));

    let mut window_primitive = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = window_primitive.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.primitive = 0x1800_0000;
    }
    shapes.push(shape(
        "memory window and primitive",
        scene(vec![window_primitive]),
        SceneFacts {
            memory_window: Some(0),
            primitive: Some(0x1800_0000),
            ..SceneFacts::default()
        },
    ));

    // Where ResourceLimit and BlendState sit against the
    // families between them in contract order: the first
    // run showed both fire earlier in the proven renderer
    // than contract order names them, so these pairs pin
    // how much earlier, pair by pair.
    let huge_with = |name: &'static str, d: vitars_platform::gpu::GxmDraw, facts: SceneFacts| {
        let mut sc = scene(vec![d]);
        let target = sc.target.as_mut().expect("target");
        target.width = 1_000_000;
        target.stride_px = 1_000_000;
        shape(name, sc, facts)
    };
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp = None;
    d.index_count = 3;
    shapes.push(huge_with(
        "draw without gxp and resource limit",
        d,
        SceneFacts {
            draw_without_gxp: Some(3),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    shapes.push(huge_with(
        "link failed and resource limit",
        d,
        SceneFacts {
            link_failed: Some(64),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut d.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    shapes.push(huge_with(
        "attribute and resource limit",
        d,
        SceneFacts {
            attribute: Some(11),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
    shapes.push(huge_with(
        "blend state and resource limit",
        d,
        SceneFacts {
            blend_state: Some(11),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));
    shapes.push(huge_with(
        "sampler state and resource limit",
        textured_draw(8, 0.25, 0.75),
        SceneFacts {
            sampler_state: Some(8),
            resource_limit: Some(1_000_000),
            ..SceneFacts::default()
        },
    ));

    let blend_with =
        |name: &'static str, mut d: vitars_platform::gpu::GxmDraw, facts: SceneFacts| {
            d.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
            shape(name, scene(vec![d]), facts)
        };
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut d.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    shapes.push(blend_with(
        "attribute and blend state",
        d,
        SceneFacts {
            attribute: Some(11),
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").index_count = 6;
    shapes.push(blend_with(
        "index and blend state",
        d,
        SceneFacts {
            index: Some(6),
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    shapes.push(blend_with(
        "link failed and blend state",
        d,
        SceneFacts {
            link_failed: Some(64),
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    shapes.push(blend_with(
        "memory window and blend state",
        d,
        SceneFacts {
            memory_window: Some(0),
            blend_state: Some(11),
            ..SceneFacts::default()
        },
    ));
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").viewport = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    d.viewport = d.gxp.as_ref().expect("gxp").viewport;
    shapes.push(blend_with(
        "blend state and viewport",
        d,
        SceneFacts {
            blend_state: Some(11),
            viewport: Some(20000),
            ..SceneFacts::default()
        },
    ));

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
fn verdict_shapes_agree_and_precedence_differences_are_named() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut report = DualRunReport::new();

    let shapes = verdict_shapes();
    assert_eq!(shapes.len(), 16, "dual-run verdict shape count");
    for shape in &shapes {
        let proven = proven_reason(&device, shape);
        let agreement = report.record_verdict(shape.name, &shape.facts, proven);
        assert_eq!(
            agreement,
            Agreement::Agree,
            "dual-run {}: proven {proven:?} against refounded {:?}",
            shape.name,
            refounded_reason(&shape.facts)
        );
    }

    let precedence = precedence_shapes();
    assert_eq!(precedence.len(), 20, "dual-run precedence shape count");
    for shape in &precedence {
        let proven = proven_reason(&device, shape);
        report.record_verdict(shape.name, &shape.facts, proven);
    }

    eprintln!("{}", report.summary());
    for difference in report.precedence_differences() {
        eprintln!(
            "dual-run precedence difference: {} proven {:?} refounded {:?}",
            difference.shape, difference.proven, difference.refounded
        );
    }
    assert!(
        report.eligibility_differences().is_empty(),
        "eligibility differences: {:?}",
        report.eligibility_differences()
    );
    // The precedence differences the proven renderer's
    // distributed order actually produces on these shapes,
    // pinned exactly: a new difference, or one of these
    // closing, fails here and is decided in the open, by
    // reordering the foundation's list, never by editing
    // this list to match whatever happened.
    assert_eq!(
        report.precedence_differences(),
        EXPECTED_PRECEDENCE_DIFFERENCES,
        "{}",
        report.summary()
    );
    assert_eq!(report.shapes(), 36);
    assert_eq!(
        report.agreements() + report.precedence_differences().len(),
        36
    );
}

/// The precedence differences measured on lavapipe
/// (2026-12-27), pinned exactly: ResourceLimit fires in
/// the proven renderer before every family probed against
/// it (target setup precedes per-draw judgement there),
/// and BlendState before MemoryWindow, Attribute, Index
/// and SamplerState, while Primitive and LinkFailed still
/// precede BlendState. That is a partial order over 21
/// families, not the proven precedence whole: reordering
/// `eligibility` on partial evidence would trade measured
/// differences for guessed ones, so the differences stand
/// reported here until the pair matrix is complete enough
/// to reorder once, correctly. See the assertion above.
const EXPECTED_PRECEDENCE_DIFFERENCES: &[Difference] = &[
    Difference {
        shape: "primitive and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::Primitive),
    },
    Difference {
        shape: "target msaa and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::TargetMsaa),
    },
    Difference {
        shape: "sampler state and blend state",
        proven: Some(IneligibleReason::BlendState),
        refounded: Some(IneligibleReason::SamplerState),
    },
    Difference {
        shape: "draw without gxp and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::DrawWithoutGxp),
    },
    Difference {
        shape: "link failed and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::LinkFailed),
    },
    Difference {
        shape: "attribute and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::Attribute),
    },
    Difference {
        shape: "blend state and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::BlendState),
    },
    Difference {
        shape: "sampler state and resource limit",
        proven: Some(IneligibleReason::ResourceLimit),
        refounded: Some(IneligibleReason::SamplerState),
    },
    Difference {
        shape: "attribute and blend state",
        proven: Some(IneligibleReason::BlendState),
        refounded: Some(IneligibleReason::Attribute),
    },
    Difference {
        shape: "index and blend state",
        proven: Some(IneligibleReason::BlendState),
        refounded: Some(IneligibleReason::Index),
    },
    Difference {
        shape: "memory window and blend state",
        proven: Some(IneligibleReason::BlendState),
        refounded: Some(IneligibleReason::MemoryWindow),
    },
];
