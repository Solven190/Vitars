//! The five verdict families no single scene spells,
//! written from zero for the refounded renderer:
//! DepthLoad, ClipFixup, StencilState, DiagnosticKnob
//! and ChainShape. A single descriptor on lavapipe
//! cannot spell them - the depth format transfers and
//! carries stencil there, the linker always spells the
//! clip assignment, the diagnostic judgement is
//! process-cached, and chain shape is composition
//! state - so each stands here at the entry that does
//! spell it: the judgement gates against the proven
//! gates, the linked module against the proven clip
//! fixup, and chains against the proven chain, pixels
//! exact where a shape draws. A divergence is pinned
//! by shape and named, never averaged away. Skips
//! where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::gxm::{ZFix, inject_clip_fixup as proven_clip_fixup};
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene, textured_draw};
use crate::vulkan::scene_surface_gates::{DepthHandoffGate, SampleCount, SampleCountGate};
use crate::vulkan::shader::wgsl_to_spirv_entry;
use crate::vulkan::translate::{
    ColourKind as ProvenColour, has_stencil as proven_has_stencil,
    stencil_is_default as proven_stencil_default, target_sample_count,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, RegionClip, Texels};
use vitars_platform::knobs::MsaaMode;

use super::super::eligibility::judge_final;
use super::super::facts::{ExtractionContext, extract};
use super::super::msaa::{SceneSampleFacts, Setting};
use super::super::shader::{DepthClamp, DestInput, ShaderDevice, Spelling, translate_guest};
use super::super::state::{
    ColourKind, DepthFormat, DepthHandoff, GuestState, SceneState, judge_state,
};


fn blended(colour: [f32; 4]) -> GxmDraw {
    let mut draw = eligible(draw(colour));
    draw.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    draw
}

fn proven_chain(
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    clear: [f32; 4],
) -> GxmChainOutcome {
    renderer
        .draw_chain(device, chain, clear, 64)
        .expect("proven chain")
}

/// Both chains drawn, target for target and byte for
/// byte at this cap, where every target names bytes.
fn assert_same_chain(
    guest: &mut GuestRecorder,
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    clear: [f32; 4],
    what: &str,
) {
    let proven = match proven_chain(renderer, device, chain, clear) {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("{what}: proven chain refused {}", reason.as_str())
        }
    };
    let ours = guest
        .execute_chain(chain, clear, 64)
        .unwrap_or_else(|why| panic!("{what}: refounded chain refused {why:?}"));
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    for (ours, proven) in ours.iter().zip(&proven) {
        assert_eq!(ours.data_addr, proven.data_addr, "{what} addr");
        assert_eq!(
            ours.rgba.as_slice(),
            &*proven.rgba,
            "{what} bytes at {:#x}",
            proven.data_addr
        );
        assert_eq!(
            ours.depth_writeback.len(),
            proven.depth_writeback.len(),
            "{what} depth writeback count"
        );
        for (ours, proven) in ours.depth_writeback.iter().zip(&proven.depth_writeback) {
            assert_eq!(ours.depth, proven.depth, "{what} depth bytes");
            assert_eq!(ours.stencil, proven.stencil, "{what} stencil bytes");
        }
    }
}

fn refused_family(guest: &mut GuestRecorder, chain: &[RenderScene], clear: [f32; 4]) -> GuestError {
    guest
        .execute_chain(chain, clear, 64)
        .expect_err("refounded chain refuses whole")
}

#[test]
fn diagnostic_knob_judges_at_the_gate_and_in_extraction() {
    // The gate whole: a drawing scene under a diagnostic
    // knob refuses by name on both spellings, a clear
    // draws at one sample whatever knob stands, and an
    // unknown mode beside the knob names the knob first.
    for draws_anything in [false, true] {
        for guest_mode in [0u32, 3] {
            let facts = SceneSampleFacts {
                draws_anything,
                depth_only: false,
                raw64: false,
                guest_mode,
                downscale: false,
            };
            let mine = facts.judge(|| true, || Setting::Native);
            let theirs = SampleCountGate::assemble(draws_anything, false, ProvenColour::Unorm8)
                .verdict(
                    || true,
                    || target_sample_count(guest_mode, false, MsaaMode::Native),
                );
            match (mine, theirs) {
                (Ok(samples), SampleCount::Samples(theirs)) => {
                    assert_eq!(samples, theirs, "draws {draws_anything} mode {guest_mode}")
                }
                (Err(refusal), SampleCount::RefuseDiagnostic) => assert_eq!(
                    refusal.reason,
                    IneligibleReason::DiagnosticKnob,
                    "draws {draws_anything} mode {guest_mode}"
                ),
                (mine, theirs) => {
                    panic!("draws {draws_anything} mode {guest_mode}: {mine:?} {theirs:?}")
                }
            }
        }
    }
    // Extraction decides the family from the stated
    // context: a drawing scene carries the fact ahead
    // of target MSAA in precedence, an empty scene
    // carries none, and no knob stated carries none.
    let mut unknown = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    unknown.target.as_mut().expect("target").multisample = 3;
    let context = ExtractionContext {
        diagnostic_knob: true,
        single_scene: true,
        ..ExtractionContext::default()
    };
    let extracted = extract(&unknown, &context);
    assert_eq!(extracted.facts.diagnostic_knob, Some(1));
    assert_eq!(
        judge_final(&extracted.facts).reason(),
        Some(IneligibleReason::DiagnosticKnob)
    );
    let empty = extract(&scene(vec![]), &context);
    assert_eq!(empty.facts.diagnostic_knob, None);
    let unset = extract(
        &unknown,
        &ExtractionContext {
            single_scene: true,
            ..ExtractionContext::default()
        },
    );
    assert_eq!(unset.facts.diagnostic_knob, None);

    // The drawn counterpart with no knob standing in
    // this process, pixel-exact against the proven
    // chain: the refusal above is the knob, not the
    // shape.
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = vec![at_addr(
        scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]),
        0x1000,
    )];
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        "diagnostic drawn counterpart",
    );
}

#[test]
fn depth_load_judges_at_the_handoff_gate_and_draws_where_it_transfers() {
    // The gate whole: a hand-off present in any arm
    // refuses DepthLoad where the format cannot
    // transfer both ways, and draws where it can, in
    // the proven order behind the multisample arm.
    for samples in [1u32, 4] {
        for store in [false, true] {
            for load in [false, true] {
                for sample_store in [false, true] {
                    for transfer_ok in [false, true] {
                        let gate = DepthHandoffGate {
                            samples,
                            depth_store: store,
                            depth_load: load,
                            depth_sample_store: sample_store,
                        };
                        let features = if transfer_ok {
                            ash::vk::FormatFeatureFlags::TRANSFER_SRC
                                | ash::vk::FormatFeatureFlags::TRANSFER_DST
                        } else {
                            ash::vk::FormatFeatureFlags::TRANSFER_SRC
                        };
                        let proven = if gate.refuses_msaa_transfer(|| true) {
                            Some(IneligibleReason::TargetMsaa)
                        } else if gate.refuses_transfer_features(features) {
                            Some(IneligibleReason::DepthLoad)
                        } else {
                            None
                        };
                        let mine = DepthHandoff {
                            samples,
                            store,
                            load_served: load,
                            sample_store,
                            load_mismatch: false,
                            load_addr: 0x4000,
                        }
                        .judge(|| true, transfer_ok)
                        .map_err(|refusal| refusal.reason)
                        .err();
                        assert_eq!(
                            mine, proven,
                            "samples {samples} store {store} load {load} \
                             sample {sample_store} transfer {transfer_ok}"
                        );
                    }
                }
            }
        }
    }
    // Extraction leaves the family undecided where a
    // hand-off is named: the retained store and the
    // device's transfer features decide it, and the
    // descriptor alone proves neither arm.
    let mut handoff = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    handoff.depth_addr = 0x4000;
    handoff.zls_control = 0x0006_6000 | 0x6;
    let extracted = extract(
        &handoff,
        &ExtractionContext {
            single_scene: true,
            ..ExtractionContext::default()
        },
    );
    assert_eq!(extracted.facts.depth_load, None);
    assert!(extracted.undecided.contains(IneligibleReason::DepthLoad));

    // Where the format transfers, as lavapipe's does,
    // the split hand-off draws pixel-exact on both.
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut writer = at_addr(scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), 0x1000);
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    writer.zls_control = 0x0006_6000 | 0x4;
    let mut load = at_addr(scene(vec![draw([0.0, 1.0, 0.0, 1.0])]), 0x2000);
    load.depth_addr = 0x6000;
    load.stencil_addr = 0x7000;
    load.depth_load_addr = 0x4000;
    load.zls_control = 0x0006_6000 | 0x6;
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &[writer, load],
        [0.0, 0.0, 0.0, 1.0],
        "depth split hand-off",
    );
}

#[test]
fn stencil_state_judges_against_the_chosen_format_and_draws_with_one() {
    // The gate whole: a non-default stencil state
    // refuses StencilState exactly where the chosen
    // depth format carries no stencil plane, the
    // proven gate's own expression over every format
    // and both faces.
    let default_stencil = [
        7 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        0xff,
        7 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        0xff,
    ];
    for format in [
        DepthFormat::D16,
        DepthFormat::D32,
        DepthFormat::D24S8,
        DepthFormat::D32S8,
    ] {
        for two_sided in [false, true] {
            for stencil in [
                default_stencil,
                [
                    0,
                    0,
                    0,
                    2,
                    0xff,
                    0xff,
                    0xff,
                    7 << 25,
                    0,
                    0,
                    0,
                    0xff,
                    0xff,
                    0xff,
                ],
                [
                    7 << 25,
                    0,
                    0,
                    0,
                    0xff,
                    0xff,
                    0xff,
                    0,
                    0,
                    0,
                    2,
                    0xff,
                    0xff,
                    0xff,
                ],
            ] {
                let guest = GuestState {
                    blend_state: [15, 1, 1, 4, 5, 4, 5],
                    fragment_enabled: true,
                    depth_write: true,
                    depth_func: 1 << 22,
                    depth_bias: (0, 0),
                    cull_mode: 0,
                    primitive: 0,
                    stencil,
                    two_sided,
                };
                let scene_state = SceneState {
                    colour: ColourKind::Unorm8,
                    alpha_single: false,
                    alpha_fix: false,
                    depth_format: format,
                    depth_only: false,
                    depthless: false,
                    dual_source: false,
                    dest_blend: None,
                    device_depth_clamp: true,
                };
                let proven_refuses =
                    !proven_has_stencil(ash::vk::Format::from_raw(format.word() as i32))
                        && !proven_stencil_default(&stencil, two_sided);
                let mine = judge_state(&guest, &scene_state)
                    .map_err(|refusal| refusal.reason)
                    .err();
                assert_eq!(
                    mine,
                    proven_refuses.then_some(IneligibleReason::StencilState),
                    "format {format:?} two-sided {two_sided} stencil {stencil:?}"
                );
            }
        }
    }
    // Extraction decides the family only where the
    // caller states the chosen format's stencil plane.
    let mut stencil_draw = draw([1.0, 0.0, 0.0, 1.0]);
    stencil_draw.gxp.as_mut().expect("gxp").stencil =
        [0, 0, 0, 2, 0xff, 0xff, 0xff, 0, 0, 0, 2, 0xff, 0xff, 0xff];
    let shape = scene(vec![stencil_draw]);
    for (stated, fact, undecided) in [
        (Some(false), true, false),
        (Some(true), false, false),
        (None, false, true),
    ] {
        let extracted = extract(
            &shape,
            &ExtractionContext {
                single_scene: true,
                depth_has_stencil: stated,
                ..ExtractionContext::default()
            },
        );
        assert_eq!(
            extracted.facts.stencil_state.is_some(),
            fact,
            "stated {stated:?}"
        );
        assert_eq!(
            extracted.undecided.contains(IneligibleReason::StencilState),
            undecided,
            "stated {stated:?}"
        );
    }

    // Where a stencil format stands, as lavapipe
    // offers, the same state draws pixel-exact: the
    // stencil test rejects the whole draw on both.
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let chain = vec![at_addr(shape, 0x1000)];
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &chain,
        [0.0, 0.0, 0.0, 1.0],
        "stencil drawn counterpart",
    );
}

#[test]
fn clip_fixup_judges_the_linked_module_whole() {
    // The module the linker spells: one clip assignment,
    // translated word for word as the proven pipeline
    // cache translates it.
    let guest_module = "struct GxpDepth { range: vec4<f32>, fit: vec4<f32>, \
         vp: vec4<f32>, tex_bias: array<vec4<f32>, 4> };\n\
         @group(3) @binding(0) var<uniform> gxp_depth: GxpDepth;\n\
         struct VsOut { @builtin(position) position: vec4<f32>, \
                        @location(0) colour: vec4<f32> }\n\
         @vertex fn vs_main(@location(0) position: vec4<f32>) -> VsOut {\n\
         \x20 var out: VsOut;\n\
         \x20 out.position = position;\n\
         \x20 out.colour = vec4<f32>(1.0, 0.5, 0.25, 1.0);\n\
         \x20 return out;\n}\n\
         struct FsIn { @location(0) colour: vec4<f32> }\n\
         @fragment fn fs_main(in: FsIn) -> @location(0) vec4<f32> { return in.colour; }";
    let spelling = Spelling {
        depth_clamp: DepthClamp::Rasteriser,
        fragment_elided: false,
        dest: DestInput::None,
    };
    let device = ShaderDevice {
        shader_float16: true,
        depth_clamp: true,
        spirv_1_3: true,
    };
    let proven_patched = proven_clip_fixup(
        guest_module,
        ZFix::Viewport,
        true,
        false,
        None,
        true,
        Some(false),
    )
    .expect("proven clip fixup");
    let proven_words = wgsl_to_spirv_entry(
        &vitars_shader::wgsl::hoist_diagnostics(&proven_patched),
        None,
    )
    .expect("proven words");
    assert_eq!(
        translate_guest(guest_module, spelling, device).expect("refounded words"),
        proven_words,
        "exact clip assignment words"
    );

    // No clip assignment to wrap refuses ClipFixup on
    // both spellings: the proven fixup answers none,
    // which its pipeline cache names under the family.
    let missing = guest_module.replace("out.position = position;", "out.colour = position;");
    assert!(
        proven_clip_fixup(
            &missing,
            ZFix::Viewport,
            true,
            false,
            None,
            true,
            Some(false)
        )
        .is_none(),
        "proven missing assignment"
    );
    let refusal = translate_guest(&missing, spelling, device).expect_err("missing refuses");
    assert_eq!(refusal.family(), IneligibleReason::ClipFixup);

    // A repeated assignment wraps its first and leaves
    // the second as written, both paths whole: the
    // words agree exactly. The linker spells exactly
    // one assignment, so no guest descriptor reaches
    // this arm; the judgement matches regardless.
    let repeated = guest_module.replace(
        "out.position = position;",
        "out.position = position;\n  out.position = position;",
    );
    let proven_patched = proven_clip_fixup(
        &repeated,
        ZFix::Viewport,
        true,
        false,
        None,
        true,
        Some(false),
    )
    .expect("proven wraps the first assignment");
    let proven_words = wgsl_to_spirv_entry(
        &vitars_shader::wgsl::hoist_diagnostics(&proven_patched),
        None,
    )
    .expect("proven words");
    assert_eq!(
        translate_guest(&repeated, spelling, device).expect("repeated wraps first"),
        proven_words,
        "repeated clip words"
    );

    // Extraction links the clean draw and decides the
    // family: the assignment stands in the linker's
    // spelling, wrapped whole.
    let extracted = extract(
        &scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
        &ExtractionContext {
            single_scene: true,
            ..ExtractionContext::default()
        },
    );
    assert_eq!(extracted.facts.clip_fixup, None);
    assert!(!extracted.undecided.contains(IneligibleReason::ClipFixup));
}

#[test]
fn chain_shape_judges_composition_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);

    // Exact composition loads the retained picture and
    // blends over it, pixel-exact on both.
    let exact = vec![
        red.clone(),
        at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1000),
    ];
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_same_chain(
        &mut guest,
        &mut renderer,
        &device,
        &exact,
        clear,
        "exact compose",
    );

    // An overlapping target the exact identity does not
    // name - offset into the retained surface or
    // smaller at its address - starts from the overlay
    // seed on both chains and blends over the retained
    // picture pixel-exact; wider in stride, the seed
    // covers short and both refuse ChainShape whole.
    // The seed shapes stand whole in the seed tests.
    let offset = at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1010);
    let mut smaller = at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1000);
    {
        let target = smaller.target.as_mut().expect("target");
        target.width = 4;
        target.stride_px = 4;
    }
    for (what, second) in [("offset compose", offset), ("smaller compose", smaller)] {
        let chain = vec![red.clone(), second];
        let mut guest = GuestRecorder::open().expect("guest opens");
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_same_chain(&mut guest, &mut renderer, &device, &chain, clear, what);
    }
    let mut wider = at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1000);
    wider.target.as_mut().expect("target").stride_px = 16;
    let chain = vec![red, wider];
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_eq!(
        proven_chain(&mut renderer, &device, &chain, clear),
        GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
        "wider stride proven family"
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    assert!(
        matches!(
            refused_family(&mut guest, &chain, clear),
            GuestError::Refused {
                reason: IneligibleReason::ChainShape,
                ..
            }
        ),
        "wider stride refounded refuses ChainShape named"
    );
}

#[test]
fn plane_refusals_name_the_texture_family_whole() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    // The plane writer marks its left half at depth 0.5
    // and stencil 255, stored whole; the reader names a
    // descriptor no plane spelling serves exact.
    let writer = {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil = [
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
            7 << 25,
            0,
            0,
            2,
            0xff,
            0xff,
            0xff,
        ];
        let mut writer = at_addr(scene(vec![strip]), 0x1000);
        writer.depth_addr = 0x4000;
        writer.stencil_addr = 0x5000;
        writer.zls_control = 0x0006_6000 | 0x4;
        writer
    };
    let reader = |addr: u32, width: u32, height: u32, row: u32, base: u32, selector: u32| {
        let mut sample = eligible(textured_draw(2, 0.0625, 0.9375));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = row;
        tex.base_format = base;
        tex.swizzle = selector << 12;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([255, 255, 0, 255].repeat((width * height) as usize));
        at_addr(scene(vec![sample]), 0x8000)
    };
    for (addr, width, height, row, base, selector, what) in [
        (0x4000, 8, 4, 32, 0x15, 2, "x8u24 selector 2"),
        (0x4000, 8, 4, 32, 0x0c, 0, "colour over depth"),
        (0x4010, 4, 4, 32, 0x15, 0, "window into depth"),
        (0x4000, 8, 4, 8, 0x00, 0, "stencil at depth"),
        (0x4000, 8, 2, 32, 0x15, 0, "extent mismatch"),
        (0x5000, 8, 4, 32, 0x15, 0, "depth at stencil"),
    ] {
        let chain = vec![
            writer.clone(),
            reader(addr, width, height, row, base, selector),
        ];
        let mut renderer = GxmSceneRenderer::new(&device);
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear),
            GxmChainOutcome::Ineligible(IneligibleReason::Texture),
            "{what} proven family"
        );
        let mut guest = GuestRecorder::open().expect("guest opens");
        assert!(
            matches!(
                refused_family(&mut guest, &chain, clear),
                GuestError::Refused {
                    reason: IneligibleReason::Texture,
                    ..
                }
            ),
            "{what} refounded family"
        );
    }
}

/// The refused-shape memo's signature stands exact:
/// the same chain shape signs the same words whole, a
/// changed state word or a rebuilt allocation signs
/// differently, and a draw with no guest payload earns
/// no memo at all rather than a signature a recycled
/// fixed-function buffer could counterfeit.
#[test]
fn a_refusal_memo_signature_names_the_chain_shape_exact() {
    let chain = vec![scene(vec![eligible(textured_draw(2, 0.25, 0.75))])];
    let sign = |chain: &[RenderScene]| {
        chain_signature(chain, [0.0, 0.0, 0.0, 1.0], 64, (0, 1), false)
            .map(|(words, _, _, _)| words)
    };
    let first = sign(&chain).expect("guest payload signs");
    assert_eq!(sign(&chain).expect("same shape signs"), first);
    let mut changed = chain.clone();
    changed[0].draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .blend_state[0] ^= 1;
    assert_ne!(
        sign(&changed).expect("changed state signs"),
        first,
        "a changed state word signs differently"
    );
    let mut rebuilt = chain.clone();
    {
        let gxp = rebuilt[0].draws[0].gxp.as_mut().expect("gxp");
        gxp.vertices = std::sync::Arc::from(gxp.vertices.as_ref());
    }
    assert_ne!(
        sign(&rebuilt).expect("rebuilt allocation signs"),
        first,
        "a rebuilt allocation signs differently"
    );
    let mut bare = chain.clone();
    bare[0].draws[0].gxp = None;
    assert!(sign(&bare).is_none(), "no guest payload, no memo");
}

/// The refounded guest path compiles through the
/// driver pipeline cache whole: a cold recorder in a
/// cache directory persists its guest pipelines at
/// drop, and the next recorder loads those exact
/// bytes as initial data instead of recompiling from
/// a null cache every launch.
#[test]
fn guest_pipelines_persist_through_the_driver_cache() {
    let _knob = knob_read_lock();
    if open_device().is_none() {
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "vitars-guest-driver-cache-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("cache dir");
    let chain = vec![scene(vec![eligible(textured_draw(2, 0.25, 0.75))])];
    let mut cold = GuestRecorder::open_with_cache_dir(&dir).expect("cold guest opens");
    assert_eq!(cold.driver_cache_loaded_bytes(), 0);
    cold.execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
        .expect("cold chain draws");
    drop(cold);
    let saved = std::fs::read(dir.join("vitars-pipeline-cache.bin"))
        .expect("persisted guest cache");
    assert!(!saved.is_empty(), "guest cache file stands whole");
    let mut warm = GuestRecorder::open_with_cache_dir(&dir).expect("warm guest opens");
    assert_eq!(warm.driver_cache_loaded_bytes(), saved.len());
    warm.execute_chain(&chain, [0.0, 0.0, 0.0, 1.0], 64)
        .expect("warm chain draws");
    drop(warm);
    let _ = std::fs::remove_dir_all(&dir);
}
