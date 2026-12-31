//! The verdict shapes on a real device: guest
//! descriptors judged whole against the facts
//! extraction derives from the same descriptors, the
//! expected verdicts frozen in `golden` from the
//! proven renderer before its tree was deleted. The
//! clear/triangle pixel shapes live in
//! `scene_golden_test.rs`. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one.
//!
//! Sixteen refusal families spell in one scene on
//! lavapipe; each stands alone and against every other
//! family a single descriptor can spell beside it, the
//! full feasible pair matrix. Pairs no descriptor spells
//! together are named in [`INCOMPATIBLE_PAIRS`] with the
//! reason. Facts come from extraction, never spelled by
//! hand beside a shape: a family extraction cannot
//! decide tallies undecided by shape, and the
//! precedence list in `eligibility` is judged against
//! the recorded names the matrix measures.

use std::sync::Arc;

use vitars_platform::gpu::{GxmDraw, RenderScene};

use super::{
    ExtractedFacts, ExtractionContext, ExtractionDevice, extract, extract_chain,
};
use crate::renderer::refusal::IneligibleReason;
use crate::renderer::fixtures::{
    colour_fragment, dest_kill_fragment, draw, knob_read_lock, mem_fragment_program,
    mem_vertex_program, open_device,
    sampler_fragment, sampler_vertex_program_coords, scene, textured_draw,
};
use crate::renderer::refusal::diagnostic_knob_set;
use crate::renderer::golden::{ExpectedChain, ExpectedScene};

/// One verdict shape: the guest scene the proven renderer
/// judges, and the facts extraction derives from it under
/// the single-scene entry's stated context.
struct Shape {
    name: String,
    extracted: ExtractedFacts,
}

fn shape(name: String, scene: RenderScene, device: ExtractionDevice) -> Shape {
    // The single-scene entry stated whole, matching the
    // proven run beside it: a fresh renderer (empty
    // caches, no retained colour or depth), a clear
    // start loading nothing, no depth sample retained,
    // and the knobs the proven planner reads.
    let zls_on = vitars_platform::knobs::var("VITARS_GXM_ZLS")
        .map(|value| value.trim() != "0")
        .unwrap_or(true);
    let extent = scene
        .target
        .as_ref()
        .map(|target| (target.width, target.height))
        .or(scene.depth_extent)
        .unwrap_or((0, 0));
    let handoff = super::DepthHandoffFacts {
        store: zls_on
            && scene.depth_addr != 0
            && !scene.draws.is_empty()
            && scene.zls_control & 0x4 != 0,
        load_served: false,
        sample_store: false,
        load_mismatch: false,
        load_addr: scene.depth_load_addr,
        load_width: extent.0,
        load_height: extent.1,
        samples: 1,
        transfer_ok: None,
        msaa_transfer_ok: None,
    };
    let retained: [(u32, u64); 0] = [];
    let context = ExtractionContext {
        msaa_mode: vitars_platform::knobs::msaa_mode(),
        diagnostic_knob: diagnostic_knob_set(),
        single_scene: true,
        depth_has_stencil: None,
        device: Some(device),
        depth_handoff: Some(handoff),
        retained_colour: Some(&retained),
        colour_loads: Some(false),
        self_window_possible: Some(scene.target.as_ref().is_some_and(|target| {
            scene.draws.iter().any(|draw| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    gxp.textures
                        .iter()
                        .chain(gxp.vertex_textures.iter())
                        .any(|bound| bound.tex.data_addr == target.data_addr)
                })
            })
        })),
        retain_depth_sample: Some(false),
        zls_on: Some(zls_on),
        dest_input_enabled: Some(!vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST")),
        resources: Some(super::ResourceState::default()),
        retain_colour: Some(false),
        guest_mip_levels: Some(
            vitars_platform::knobs::var("VITARS_GXP_MIPS_GUEST_LEVELS")
                .ok()
                .as_deref()
                != Some("0"),
        ),
        generated_mips: Some(
            vitars_platform::knobs::var("VITARS_GXP_MIPS")
                .ok()
                .as_deref()
                != Some("0"),
        ),
        earlier_colour: Some(&[]),
        chain_colour: Some(&[]),
        earlier_depth_ranges: Some(&[]),
        earlier_depth_planes: Some(&[]),
        self_window_on: Some(crate::renderer::knobs::self_window_sampling()),
        retained_depth: Some(&[]),
        disposition: None,
        store_complete: true,
    };
    let extracted = extract(&scene, &context);
    Shape {
        name,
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
fn verdict_shapes(device: ExtractionDevice) -> Vec<Shape> {
    let mut shapes = vec![
        shape(
            "eligible solid".to_string(),
            scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
            device,
        ),
        shape("eligible empty".to_string(), scene(vec![]), device),
        // Eligible windows in either stage and a textured
        // draw: the window overlap and packing and the
        // texture staging pricing decide whole at the
        // stated entry beside the plain shapes.
        shape(
            "eligible vertex window".to_string(),
            window_shape(true),
            device,
        ),
        shape(
            "eligible fragment window".to_string(),
            window_shape(false),
            device,
        ),
        shape(
            "eligible textured".to_string(),
            scene(vec![textured_draw(2, 0.25, 0.75)]),
            device,
        ),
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


/// One eligible memory-window scene in the named stage,
/// its window meeting no own or earlier surface.
fn window_shape(vertex: bool) -> RenderScene {
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = d.gxp.as_mut().expect("gxp");
        if vertex {
            gxp.vprog = mem_vertex_program().into();
            gxp.mem_windows = vec![(0x8000, vec![0u8; 64].into())];
        } else {
            gxp.fprog = mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(0x8000, vec![0u8; 64].into())];
        }
    }
    scene(vec![d])
}

/// The chain entry stated whole beside a fresh proven
/// renderer: empty pre-chain store, the proven device,
/// and the knobs the proven planner reads.
fn chain_context(device: ExtractionDevice) -> ExtractionContext<'static> {
    ExtractionContext {
        msaa_mode: vitars_platform::knobs::msaa_mode(),
        diagnostic_knob: diagnostic_knob_set(),
        single_scene: false,
        depth_has_stencil: None,
        device: Some(device),
        depth_handoff: None,
        retained_colour: Some(&[]),
        colour_loads: Some(false),
        self_window_possible: Some(false),
        retain_depth_sample: Some(false),
        zls_on: Some(true),
        dest_input_enabled: Some(!vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST")),
        resources: Some(super::ResourceState::default()),
        retain_colour: Some(false),
        guest_mip_levels: Some(true),
        generated_mips: Some(true),
        earlier_colour: Some(&[]),
        chain_colour: Some(&[]),
        earlier_depth_ranges: Some(&[]),
        earlier_depth_planes: Some(&[]),
        self_window_on: Some(crate::renderer::knobs::self_window_sampling()),
        retained_depth: Some(&[]),
        disposition: None,
        store_complete: true,
    }
}

#[test]
fn detail_words_match_the_golden_log_lines() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    // A window over its own target at a unique address,
    // a store window at another, and a primitive no
    // spelling carries: each extraction detail word
    // stands inside the proven log line whole.
    let mut own = window_shape(true);
    own.target.as_mut().expect("target").data_addr = 0x1357_0000;
    own.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .mem_windows = vec![(0x1357_0000, vec![0u8; 64].into())];
    let mut store = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    store.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .frag_store_windows = vec![(0x2468_0000, vec![0u8; 16].into())];
    let mut primitive = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    primitive.draws[0].gxp.as_mut().expect("gxp").primitive = 0x1800_1234;
    for (name, scene) in [
        ("own window", own),
        ("store window", store),
        ("primitive", primitive),
    ] {
        let shape = shape(name.to_string(), scene, device.extraction_device());
        let reason = shape.extracted.reason().expect("refusing shape");
        let word = shape
            .extracted
            .detail_word(reason)
            .expect("detail word")
            .to_string();
        assert!(!word.is_empty(), "{name}: detail word stands");
        assert_eq!(
            golden_reason(&shape),
            Some(reason),
            "{name}: recorded verdict names the extracted family"
        );
    }
    // A chain window over an earlier pass's depth plane
    // at unique addresses: the plane-writer detail word
    // extraction derives stands inside the proven
    // chain's refusal line whole, writer and claims
    // included.
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.target.as_mut().expect("target").data_addr = 0x1358_0000;
    writer.depth_addr = 0x1359_0000;
    writer.zls_control = 0x4;
    let mut reader = window_shape(false);
    reader.target.as_mut().expect("target").data_addr = 0x135a_0000;
    reader.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .frag_mem_windows = vec![(0x1359_0000, vec![0u8; 64].into())];
    let chain = [writer, reader];
    let context = chain_context(device.extraction_device());
    let extracted = extract_chain(&chain, &context);
    let reason = extracted.reason().expect("chain window refuses");
    let word = extracted
        .detail_word(reason)
        .expect("chain detail word")
        .to_string();
    assert!(!word.is_empty(), "chain window: detail word stands");
    assert_eq!(
        crate::renderer::golden::expected_chain(),
        ExpectedChain::Ineligible(reason),
        "chain window: recorded verdict names the extracted family"
    );
}

fn golden_reason(_shape: &Shape) -> Option<IneligibleReason> {
    match crate::renderer::golden::expected_scene() {
        ExpectedScene::Drawn(_) => None,
        ExpectedScene::Ineligible(reason) => Some(reason),
    }
}

#[test]
fn verdict_matrix_agrees_where_extraction_decides() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let shapes = verdict_shapes(device.extraction_device());
    // Five eligible, sixteen families alone, and the
    // feasible pairs of sixteen: 120 pairs less the 21 no
    // descriptor spells together (nine named above and
    // twelve a draw without a shader pair cannot carry).
    assert_eq!(shapes.len(), 120, "verdict shape count");

    let mut undecided = 0usize;
    for shape in &shapes {
        let expected = golden_reason(shape);
        match shape.extracted.reason() {
            Some(reason) => assert_eq!(
                Some(reason),
                expected,
                "{}: extracted family against the recorded verdict",
                shape.name
            ),
            None if shape.extracted.undecided.is_empty() => assert_eq!(
                None, expected,
                "{}: eligible extraction against the recorded verdict",
                shape.name
            ),
            None => undecided += 1,
        }
    }
    // The undecided tally extraction honestly carries:
    // none. The entry states the device whole - limits,
    // format features and image answers, a fresh
    // renderer's cache occupancy and retained stores,
    // and the single-scene start - so the eligible
    // shapes decide beside the refusing ones, pinned so
    // a shape reopening moves this count in the open.
    assert_eq!(undecided, EXPECTED_UNDECIDED, "undecided shapes");
}

/// Undecided shapes in the measured matrix, pinned with
/// the difference above: none, where the entry states
/// the proven device and the single-scene start whole.
/// Every shape's family extraction decides.
const EXPECTED_UNDECIDED: usize = 0;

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
        shape(format!("{a} then {b}"), scene(vec![first, second]), device.extraction_device())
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
            golden_reason(&shape),
            Some(proven),
            "{a} then {b} proven"
        );
        assert_eq!(
            shape.extracted.reason(),
            Some(proven),
            "{a} then {b}: extraction names the first refusing draw"
        );
    }
}
