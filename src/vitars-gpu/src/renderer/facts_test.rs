//! Extraction tests over the oracle descriptor spellings:
//! every positive fact with its exact detail, every
//! undecided family named, and the skipped draws that
//! contribute nothing. No device: extraction is the
//! descriptor judgement alone, and the dual-run shapes
//! prove it against the proven renderer on lavapipe.

use std::sync::Arc;

use vitars_platform::gpu::{DrawSpace, RegionClip};
use vitars_platform::knobs::MsaaMode;

use super::*;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, dest_fragment, dest_kill_fragment, draw, mem_vertex_program, scene,
    textured_draw,
};

fn single() -> ExtractionContext {
    ExtractionContext {
        single_scene: true,
        ..ExtractionContext::default()
    }
}

fn families(extracted: &ExtractedFacts) -> Vec<IneligibleReason> {
    extracted.undecided.families().collect()
}

#[test]
fn a_clean_draw_proves_no_fact_and_names_what_the_link_decides() {
    let extracted = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &single());
    assert_eq!(extracted.facts, SceneFacts::default());
    // The descriptor alone cannot prove this scene draws:
    // the link, its clip fixup, the sampler units it
    // declares, the attribute locations it feeds, a
    // destination read and the device limits all stand
    // undecided, named in contract order.
    assert_eq!(
        families(&extracted),
        [
            IneligibleReason::VertexSampler,
            IneligibleReason::DestinationBlend,
            IneligibleReason::LinkFailed,
            IneligibleReason::ClipFixup,
            IneligibleReason::Attribute,
            IneligibleReason::Texture,
            IneligibleReason::ResourceLimit,
        ]
    );
}

#[test]
fn an_empty_scene_decides_everything_but_the_device() {
    let extracted = extract(&scene(vec![]), &single());
    assert_eq!(extracted.facts, SceneFacts::default());
    assert_eq!(families(&extracted), [IneligibleReason::ResourceLimit]);
    // Inside a chain the shape judgement stands undecided
    // beside it; stated single, it decides.
    let chained = extract(&scene(vec![]), &ExtractionContext::default());
    assert!(chained.undecided.contains(IneligibleReason::ChainShape));
    assert!(!extracted.undecided.contains(IneligibleReason::ChainShape));
}

#[test]
fn scene_gates_spell_their_details_exactly() {
    let mut no_target = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    no_target.target = None;
    let extracted = extract(&no_target, &single());
    assert_eq!(extracted.facts.no_target, Some(0));

    let mut unknown_msaa = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    unknown_msaa.target.as_mut().expect("target").multisample = 3;
    let extracted = extract(&unknown_msaa, &single());
    assert_eq!(extracted.facts.target_msaa, Some(3));
    assert!(!extracted.undecided.contains(IneligibleReason::TargetMsaa));

    // A known multisample count is the device's to attach:
    // undecided, and a raw stored grid past the cap refuses
    // by its stored extent.
    let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.width = 3000;
        target.stride_px = 3000;
    }
    let extracted = extract(&raw, &single());
    assert_eq!(extracted.facts.target_msaa, Some(6000));
    let mut downscale = raw.clone();
    downscale.target.as_mut().expect("target").msaa_downscale = true;
    let extracted = extract(&downscale, &single());
    assert_eq!(extracted.facts.target_msaa, None);
    assert!(extracted.undecided.contains(IneligibleReason::TargetMsaa));
    // Forced single-sample decides the count whole.
    let extracted = extract(
        &raw,
        &ExtractionContext {
            msaa_mode: MsaaMode::Off,
            ..single()
        },
    );
    assert_eq!(extracted.facts.target_msaa, None);
    assert!(!extracted.undecided.contains(IneligibleReason::TargetMsaa));

    let mut huge = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    huge.target.as_mut().expect("target").width = 1_000_000;
    let extracted = extract(&huge, &single());
    assert_eq!(extracted.facts.resource_limit, Some(1_000_000));
    assert!(
        !extracted
            .undecided
            .contains(IneligibleReason::ResourceLimit)
    );

    // The diagnostic knob refuses a drawing scene and no
    // clear: a scene drawing nothing is its clear.
    let knob = ExtractionContext {
        diagnostic_knob: true,
        ..single()
    };
    assert_eq!(
        extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &knob)
            .facts
            .diagnostic_knob,
        Some(1)
    );
    assert_eq!(extract(&scene(vec![]), &knob).facts.diagnostic_knob, None);
}

#[test]
fn facts_accumulate_whole_with_first_details() {
    // One draw refusing under four families carries all
    // four facts: precedence is the judgement's list, not
    // the extractor stopping at its first find.
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.primitive = 0x1800_0000;
        gxp.frag_store_windows = vec![(0x9000, vec![0u8; 16].into())];
        gxp.blend_state = [15, 1, 1, 11, 5, 4, 5];
        gxp.viewport = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    }
    d.viewport = d.gxp.as_ref().expect("gxp").viewport;
    let extracted = extract(&scene(vec![d]), &single());
    assert_eq!(extracted.facts.primitive, Some(0x1800_0000));
    assert_eq!(extracted.facts.store_window, Some(0x9000));
    assert_eq!(extracted.facts.blend_state, Some(11));
    assert_eq!(extracted.facts.viewport, Some(20000));
}

#[test]
fn draw_facts_spell_their_details_exactly() {
    let mut without_gxp = draw([1.0, 0.0, 0.0, 1.0]);
    without_gxp.gxp = None;
    without_gxp.index_count = 3;
    let extracted = extract(&scene(vec![without_gxp]), &single());
    assert_eq!(extracted.facts.draw_without_gxp, Some(3));
    // No shader pair, no link to leave undecided.
    assert!(!extracted.undecided.contains(IneligibleReason::LinkFailed));

    let mut missing_window = draw([1.0, 0.0, 0.0, 1.0]);
    missing_window.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    let extracted = extract(&scene(vec![missing_window]), &single());
    assert_eq!(extracted.facts.memory_window, Some(0));

    let mut index = draw([1.0, 0.0, 0.0, 1.0]);
    index.gxp.as_mut().expect("gxp").index_count = 6;
    let extracted = extract(&scene(vec![index]), &single());
    assert_eq!(extracted.facts.index, Some(6));

    // A zero vertex stride refuses under attribute from
    // the descriptor; an unknown guest format stays
    // undecided, the linked locations being the link's.
    let mut stride = draw([1.0, 0.0, 0.0, 1.0]);
    stride.gxp.as_mut().expect("gxp").vertex_stride = 0;
    let extracted = extract(&scene(vec![stride]), &single());
    assert_eq!(extracted.facts.attribute, Some(0));
    assert!(!extracted.undecided.contains(IneligibleReason::Attribute));
    let mut format = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut format.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    let extracted = extract(&scene(vec![format]), &single());
    assert_eq!(extracted.facts.attribute, None);
    assert!(extracted.undecided.contains(IneligibleReason::Attribute));

    // A bound address mode past the guest's eight refuses
    // only where a linked unit samples it: undecided, and
    // spellable modes decide the family.
    let extracted = extract(&scene(vec![textured_draw(8, 0.25, 0.75)]), &single());
    assert_eq!(extracted.facts.sampler_state, None);
    assert!(extracted.undecided.contains(IneligibleReason::SamplerState));
    let extracted = extract(&scene(vec![textured_draw(2, 0.25, 0.75)]), &single());
    assert!(!extracted.undecided.contains(IneligibleReason::SamplerState));
}

#[test]
fn blend_and_stencil_need_their_stated_context() {
    // An unknown cull mode refuses only a facing draw: the
    // same mode on a clip-space draw culls nothing.
    let mut cull = draw([1.0, 0.0, 0.0, 1.0]);
    cull.gxp.as_mut().expect("gxp").cull_mode = 9;
    let extracted = extract(&scene(vec![cull.clone()]), &single());
    assert_eq!(extracted.facts.blend_state, None);
    cull.space = DrawSpace::Mvp([0.0; 16]);
    let extracted = extract(&scene(vec![cull]), &single());
    assert_eq!(extracted.facts.blend_state, Some(9));

    // An unspellable equation beside a destination read
    // may blend through the lowering that replaces it:
    // undecided, where the same equation without the read
    // is the fact.
    let mut dest = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = dest.gxp.as_mut().expect("gxp");
        gxp.fprog = dest_fragment().into();
        gxp.blend_state = [15, 1, 1, 11, 5, 4, 5];
    }
    let extracted = extract(&scene(vec![dest]), &single());
    assert_eq!(extracted.facts.blend_state, None);
    assert!(extracted.undecided.contains(IneligibleReason::BlendState));

    // A masked-off equation refuses nothing, and the alpha
    // saturate factor spells one in the alpha equation.
    let mut masked = draw([1.0, 0.0, 0.0, 1.0]);
    masked.gxp.as_mut().expect("gxp").blend_state = [1, 1, 1, 11, 5, 11, 5];
    let extracted = extract(&scene(vec![masked]), &single());
    assert_eq!(extracted.facts.blend_state, None);
    assert!(!extracted.undecided.contains(IneligibleReason::BlendState));

    // Non-default stencil: undecided until the caller
    // states the depth format, the fact where it carries
    // no stencil plane, decided where it does.
    let mut stencil = draw([1.0, 0.0, 0.0, 1.0]);
    stencil.gxp.as_mut().expect("gxp").stencil[0] = 1 << 25;
    let extracted = extract(&scene(vec![stencil.clone()]), &single());
    assert_eq!(extracted.facts.stencil_state, None);
    assert!(extracted.undecided.contains(IneligibleReason::StencilState));
    let no_stencil = ExtractionContext {
        depth_has_stencil: Some(false),
        ..single()
    };
    let extracted = extract(&scene(vec![stencil.clone()]), &no_stencil);
    assert_eq!(extracted.facts.stencil_state, Some(1 << 25));
    let has_stencil = ExtractionContext {
        depth_has_stencil: Some(true),
        ..single()
    };
    let extracted = extract(&scene(vec![stencil]), &has_stencil);
    assert_eq!(extracted.facts.stencil_state, None);
    assert!(!extracted.undecided.contains(IneligibleReason::StencilState));
}

#[test]
fn a_depth_only_destination_read_is_the_fact() {
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    d.gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
    let mut depth_only = scene(vec![d]);
    depth_only.target = None;
    depth_only.depth_addr = 0x4000;
    depth_only.stencil_addr = 0x5000;
    depth_only.depth_extent = Some((8, 4));
    depth_only.zls_control = 0x0006_6000 | 0x4;
    let extracted = extract(&depth_only, &single());
    assert_eq!(extracted.facts.no_target, None);
    assert_eq!(extracted.facts.destination_blend, Some(0x4000));
    // The hand-off bits leave the depth load undecided.
    assert!(extracted.undecided.contains(IneligibleReason::DepthLoad));

    // The same fragment into a colour target is no fact:
    // the copy that serves it is the device's to spell.
    let mut colour = draw([1.0, 0.0, 0.0, 1.0]);
    colour.gxp.as_mut().expect("gxp").fprog = colour_fragment().into();
    let extracted = extract(&scene(vec![colour]), &single());
    assert_eq!(extracted.facts.destination_blend, None);
}

#[test]
fn skipped_draws_contribute_nothing() {
    // A partial primitive and a clip-all draw rasterise
    // nothing whatever their state: no fact, no undecided
    // family, and the scene is its clear for the knob and
    // multisample gates too.
    let mut partial = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = partial.gxp.as_mut().expect("gxp");
        gxp.index_count = 2;
        gxp.blend_state = [15, 1, 1, 11, 5, 4, 5];
    }
    let mut clipped = draw([1.0, 0.0, 0.0, 1.0]);
    clipped.region_clip = RegionClip {
        mode: RegionClip::ALL,
        rect: [0; 4],
    };
    clipped.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    let mut sc = scene(vec![partial, clipped]);
    sc.target.as_mut().expect("target").multisample = 3;
    let knob = ExtractionContext {
        diagnostic_knob: true,
        ..single()
    };
    let extracted = extract(&sc, &knob);
    assert_eq!(extracted.facts, SceneFacts::default());
    assert_eq!(families(&extracted), [IneligibleReason::ResourceLimit]);
}

/// Speed shape, run explicitly. Synthetic: extraction over
/// one clean descriptor on this host only, blob window
/// scans included. It prices the extractor, not a
/// renderer: nothing records through the foundation yet,
/// so there is no old-against-new speed to measure, and
/// this bench must not be read as one.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_extract_one_scene_synthetic() {
    let sc = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let context = single();
    let rounds = 20_000;
    let start = std::time::Instant::now();
    let mut undecided = 0usize;
    for _ in 0..rounds {
        undecided += extract(&sc, &context).undecided.count();
    }
    eprintln!(
        "fact extraction (synthetic): one scene x{rounds} {:?}",
        start.elapsed()
    );
    assert_eq!(undecided, rounds * 7);
}
