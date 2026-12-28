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
    colour_fragment, dest_fragment, dest_kill_fragment, draw, dual_dest_fragment,
    mem_vertex_program, sampler_fragment, sampler_vertex_program_coords, scene, textured_draw,
};

fn single() -> ExtractionContext<'static> {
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
    assert_eq!(extracted.reason(), None);
    // The link decides its own families whole: link,
    // clip fixup, sampler units, attribute locations and
    // the destination read stand decided, and only the
    // cache and format-feature remainder of the resource
    // limit stands undecided.
    assert_eq!(families(&extracted), [IneligibleReason::ResourceLimit]);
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
    // The detail words spell the proven formats whole.
    assert_eq!(
        extracted.detail_word(IneligibleReason::Primitive),
        Some("primitive 0x18000000")
    );
    assert!(
        extracted
            .detail_word(IneligibleReason::StoreWindow)
            .is_some_and(|word| word.starts_with("store windows class ")),
        "{:?}",
        extracted.detail_words
    );
    assert_eq!(extracted.reason(), Some(IneligibleReason::Primitive));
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
    // the descriptor; an unknown guest format at a linked
    // lane refuses there too, the link naming the lane.
    let mut stride = draw([1.0, 0.0, 0.0, 1.0]);
    stride.gxp.as_mut().expect("gxp").vertex_stride = 0;
    let extracted = extract(&scene(vec![stride]), &single());
    assert_eq!(extracted.facts.attribute, Some(0));
    assert!(!extracted.undecided.contains(IneligibleReason::Attribute));
    let mut format = draw([1.0, 0.0, 0.0, 1.0]);
    Arc::make_mut(&mut format.gxp.as_mut().expect("gxp").attributes)[0].gxm_format = 11;
    let extracted = extract(&scene(vec![format]), &single());
    assert_eq!(extracted.facts.attribute, Some(11));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Attribute),
        Some("attribute format 11 at lane 0")
    );
    assert!(!extracted.undecided.contains(IneligibleReason::Attribute));

    // A bound address mode past the guest's eight refuses
    // where a linked unit samples it, with the proven
    // detail word; spellable modes decide the family, and
    // a declared unit nothing binds fetches the zero
    // texel, no texture fact or undecided family.
    let extracted = extract(&scene(vec![textured_draw(8, 0.25, 0.75)]), &single());
    assert_eq!(extracted.facts.sampler_state, Some(8));
    assert_eq!(
        extracted.detail_word(IneligibleReason::SamplerState),
        Some("addr modes 8 2 format 0x0")
    );
    let extracted = extract(&scene(vec![textured_draw(2, 0.25, 0.75)]), &single());
    assert!(!extracted.undecided.contains(IneligibleReason::SamplerState));
    let mut unbound = textured_draw(2, 0.25, 0.75);
    unbound.gxp.as_mut().expect("gxp").textures = Arc::from([]);
    let extracted = extract(&scene(vec![unbound]), &single());
    assert_eq!(extracted.facts.texture, None);
    assert!(!extracted.undecided.contains(IneligibleReason::Texture));
}

#[test]
fn a_bound_textures_retained_claim_decides_where_the_store_is_stated() {
    let mut unwritten = textured_draw(2, 0.25, 0.75);
    Arc::make_mut(&mut unwritten.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .guest_bytes_unwritten = true;
    // Unstated, the claim stands undecided beside the
    // format features; stated ranges meeting the priced
    // span refuse whole with the proven detail word.
    let extracted = extract(&scene(vec![unwritten.clone()]), &single());
    assert_eq!(extracted.facts.texture, None);
    assert!(extracted.undecided.contains(IneligibleReason::Texture));
    let ranges = [(0x2004, 16)];
    let stated = ExtractionContext {
        single_scene: true,
        retained_colour: Some(&ranges),
        ..ExtractionContext::default()
    };
    let extracted = extract(&scene(vec![unwritten.clone()]), &stated);
    assert_eq!(extracted.reason(), Some(IneligibleReason::Texture));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Texture),
        Some("unwritten retained claim addr 0x2000 2x1")
    );
    assert!(!extracted.undecided.contains(IneligibleReason::Texture));
    // A range past the priced span claims nothing, and
    // a written descriptor is a recycled allocation's
    // own bytes whatever the store holds.
    let past = [(0x2008, 16)];
    let stated = ExtractionContext {
        retained_colour: Some(&past),
        ..stated
    };
    let extracted = extract(&scene(vec![unwritten]), &stated);
    assert_eq!(extracted.facts.texture, None);
    let extracted = extract(&scene(vec![textured_draw(2, 0.25, 0.75)]), &stated);
    assert_eq!(extracted.facts.texture, None);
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
    // no lowering replaces is the fact whole: the link
    // names the replacement, or its absence.
    let mut dest = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = dest.gxp.as_mut().expect("gxp");
        gxp.fprog = dest_fragment().into();
        gxp.blend_state = [15, 1, 1, 11, 5, 4, 5];
    }
    let extracted = extract(&scene(vec![dest]), &single());
    assert_eq!(extracted.facts.blend_state, Some(11));
    assert_eq!(
        extracted.detail_word(IneligibleReason::BlendState),
        Some("blend state [15, 1, 1, 11, 5, 4, 5]")
    );
    // A dual-source lowering the stated device serves
    // replaces the equation whole; unstated, the same
    // equation stands undecided beside the destination.
    let mut dual = draw([0.0, 1.0, 0.0, 0.0]);
    {
        let gxp = dual.gxp.as_mut().expect("gxp");
        gxp.fprog = dual_dest_fragment().into();
        gxp.blend_state = [15, 1, 1, 11, 5, 4, 5];
    }
    // The device opening raises the linker's plan gate
    // before any draw is classified; extraction judges
    // the lowering from it.
    vitars_shader::module::set_dual_source_blend(true);
    let extracted = extract(&scene(vec![dual.clone()]), &single());
    assert_eq!(extracted.facts.blend_state, None);
    assert!(extracted.undecided.contains(IneligibleReason::BlendState));
    let stated = ExtractionContext {
        device: Some(ExtractionDevice {
            dual_source_blend: Some(true),
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    let extracted = extract(&scene(vec![dual]), &stated);
    assert_eq!(extracted.facts.blend_state, None);
    assert!(!extracted.undecided.contains(IneligibleReason::BlendState));
    assert!(
        !extracted
            .undecided
            .contains(IneligibleReason::DestinationBlend)
    );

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
fn link_and_binding_families_decide_with_their_words() {
    // A fragment the linker refuses is the link fact,
    // its detail word the proven spelling.
    let mut broken = draw([1.0, 0.0, 0.0, 1.0]);
    broken.gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
    let extracted = extract(&scene(vec![broken]), &single());
    assert!(extracted.facts.link_failed.is_some());
    assert_eq!(extracted.reason(), Some(IneligibleReason::LinkFailed));
    assert!(
        extracted
            .detail_word(IneligibleReason::LinkFailed)
            .is_some_and(|word| word.starts_with("link failed: ")),
        "{:?}",
        extracted.detail_words
    );
    assert!(!extracted.undecided.contains(IneligibleReason::LinkFailed));

    // A declared plain sampler past two coordinates is
    // the binding fact in its stage, word exact.
    let mut coords = textured_draw(2, 0.25, 0.75);
    coords.gxp.as_mut().expect("gxp").fprog = sampler_fragment(3, false).into();
    let extracted = extract(&scene(vec![coords]), &single());
    assert_eq!(
        extracted.detail_word(IneligibleReason::Texture),
        Some("binding unit 0 raw false coords 3 cube false")
    );
    let mut vertex = draw([1.0, 0.0, 0.0, 1.0]);
    vertex.gxp.as_mut().expect("gxp").vprog = sampler_vertex_program_coords(3, false).into();
    let extracted = extract(&scene(vec![vertex]), &single());
    assert_eq!(
        extracted.detail_word(IneligibleReason::VertexSampler),
        Some("binding unit 0 raw false coords 3 cube false")
    );
}

#[test]
fn stated_device_limits_decide_and_unstated_floors_stay_open() {
    // An attribute location past the stated device is
    // the attribute fact; inside the Vulkan floor the
    // same draw decides unstated.
    let stated = ExtractionContext {
        device: Some(ExtractionDevice {
            max_vertex_input_attributes: 1,
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    let extracted = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &stated);
    assert_eq!(extracted.facts.attribute, Some(1));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Attribute),
        Some("attribute location 1 past device limit 1")
    );

    // Sampler counts past the stated per-stage limit
    // are the resource fact, word exact.
    let stated = ExtractionContext {
        device: Some(ExtractionDevice {
            max_per_stage_samplers: 0,
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    let extracted = extract(&scene(vec![textured_draw(2, 0.25, 0.75)]), &stated);
    assert_eq!(
        extracted.detail_word(IneligibleReason::ResourceLimit),
        Some("samplers fragment 1 vertex 0 per-stage 0 set 32")
    );

    // A target past the stated extent is the resource
    // fact; the same target inside the floor decides.
    let stated = ExtractionContext {
        device: Some(ExtractionDevice {
            max_target_width: 4,
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    let extracted = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &stated);
    assert_eq!(extracted.reason(), Some(IneligibleReason::ResourceLimit));
    assert_eq!(
        extracted.detail_word(IneligibleReason::ResourceLimit),
        Some("target extent 8x4 past device limit 4x4096")
    );
}

#[test]
fn a_stated_depth_handoff_decides_its_arms() {
    let mut load = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    load.depth_load_addr = 0x9000;
    let handoff = |transfer_ok, load_mismatch| ExtractionContext {
        depth_handoff: Some(DepthHandoffFacts {
            store: false,
            load_served: true,
            sample_store: false,
            load_mismatch,
            load_addr: 0x9000,
            load_width: 8,
            load_height: 4,
            samples: 1,
            transfer_ok,
            msaa_transfer_ok: Some(true),
        }),
        ..single()
    };
    // A transfer that cannot serve the load refuses
    // under depth load, word exact.
    let extracted = extract(&load, &handoff(Some(false), false));
    assert_eq!(extracted.reason(), Some(IneligibleReason::DepthLoad));
    assert_eq!(
        extracted.detail_word(IneligibleReason::DepthLoad),
        Some("depth hand-off store false load true sample false format cannot transfer")
    );
    // A mismatched load target refuses under target
    // MSAA, earlier than the transfer.
    let extracted = extract(&load, &handoff(Some(false), true));
    assert_eq!(extracted.reason(), Some(IneligibleReason::TargetMsaa));
    // A served transfer decides both families.
    let extracted = extract(&load, &handoff(Some(true), false));
    assert_eq!(extracted.facts.depth_load, None);
    assert!(!extracted.undecided.contains(IneligibleReason::DepthLoad));
    assert!(!extracted.undecided.contains(IneligibleReason::TargetMsaa));
    // An unanswered transfer stays undecided, named.
    let extracted = extract(&load, &handoff(None, false));
    assert!(extracted.undecided.contains(IneligibleReason::DepthLoad));
}

#[test]
fn multi_draw_verdicts_follow_guest_order() {
    let mut viewport = draw([1.0, 0.0, 0.0, 1.0]);
    viewport.gxp.as_mut().expect("gxp").viewport = [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
    viewport.viewport = viewport.gxp.as_ref().expect("gxp").viewport;
    let mut primitive = draw([1.0, 0.0, 0.0, 1.0]);
    primitive.gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
    let extracted = extract(&scene(vec![viewport.clone(), primitive.clone()]), &single());
    assert_eq!(extracted.reason(), Some(IneligibleReason::Viewport));
    let extracted = extract(&scene(vec![primitive, viewport]), &single());
    assert_eq!(extracted.reason(), Some(IneligibleReason::Primitive));
}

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
    assert_eq!(undecided, rounds);
}

/// A stated device serving every format extraction
/// names, as a lavapipe-class device answers.
fn serving_device() -> ExtractionDevice {
    let features = FormatFacts {
        sampled: true,
        colour_attachment: true,
        colour_blend: true,
        depth_stencil_attachment: true,
        transfer_src: true,
        transfer_dst: true,
        filter_linear: true,
        blit_src: true,
        blit_dst: true,
    };
    let counts = Some((1 << 1) | (1 << 2) | (1 << 4));
    let image_limits = Some(UploadImageLimits {
        max_width: 16384,
        max_height: 16384,
        max_levels: 15,
        max_layers: 256,
    });
    ExtractionDevice {
        shader_float16: Some(true),
        dual_source_blend: Some(true),
        sample_rate_shading: Some(true),
        colour_formats: [ColourFormatFacts {
            features: Some(features),
            attachment_counts: counts,
            sampled_counts: counts,
            dest_input_offered: Some(true),
        }; 4],
        depth_formats: [DepthFormatFacts {
            features: Some(features),
            attachment_counts: counts,
            transfer_counts: counts,
        }; 4],
        upload_formats: [UploadFormatFacts {
            features: Some(features),
            image_limits,
            cube_image_limits: image_limits,
            generating_image_limits: image_limits,
            generating_cube_image_limits: image_limits,
        }; 5],
        ..ExtractionDevice::FLOORS
    }
}

/// The single-scene entry stated whole: clear start, no
/// retained arms, fresh caches, knobs on.
fn stated_entry(device: ExtractionDevice) -> ExtractionContext<'static> {
    ExtractionContext {
        single_scene: true,
        device: Some(device),
        depth_handoff: Some(DepthHandoffFacts::default()),
        retained_colour: Some(&[]),
        colour_loads: Some(false),
        self_window_possible: Some(false),
        retain_depth_sample: Some(false),
        zls_on: Some(true),
        dest_input_enabled: Some(true),
        resources: Some(ResourceState::default()),
        retain_colour: Some(false),
        guest_mip_levels: Some(true),
        generated_mips: Some(true),
        ..ExtractionContext::default()
    }
}

#[test]
fn a_stated_device_decides_the_eligible_shapes_whole() {
    // The two matrix shapes that stood undecided: with
    // the device, format answers, cache occupancy and
    // single-scene start stated, a clean draw and an
    // empty scene prove no fact and leave no family
    // undecided.
    let context = stated_entry(serving_device());
    for scene in [scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), scene(vec![])] {
        let extracted = extract(&scene, &context);
        assert_eq!(extracted.facts, SceneFacts::default());
        assert_eq!(families(&extracted), []);
    }
    // A textured draw decides its texture whole too.
    let extracted = extract(&scene(vec![textured_draw(2, 0.25, 0.75)]), &context);
    assert_eq!(extracted.facts.texture, None);
    assert!(!extracted.undecided.contains(IneligibleReason::Texture));
    // Near a cache hard cap the bound stands undecided,
    // never a guessed refusal: a hit could serve it.
    let near_cap = ExtractionContext {
        resources: Some(ResourceState {
            pipeline_cache: 4096,
            ..ResourceState::default()
        }),
        ..context
    };
    let extracted = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &near_cap);
    assert_eq!(extracted.facts.resource_limit, None);
    assert!(
        extracted
            .undecided
            .contains(IneligibleReason::ResourceLimit)
    );
}

#[test]
fn format_features_refuse_at_their_proven_sites() {
    // A colour format that cannot blend refuses the
    // scene whole under the resource limit.
    let mut device = serving_device();
    device.colour_formats[0].features = Some(FormatFacts {
        colour_blend: false,
        ..device.colour_formats[0].features.expect("features")
    });
    let extracted = extract(
        &scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
        &stated_entry(device),
    );
    assert_eq!(extracted.reason(), Some(IneligibleReason::ResourceLimit));
    assert_eq!(
        extracted.detail_word(IneligibleReason::ResourceLimit),
        Some("colour format R8G8B8A8_UNORM cannot attach, blend and read back")
    );

    // A destination reader whose format cannot sample
    // or copy refuses under destination blend where the
    // in-place spelling is denied, word exact; where
    // the gate allows it in place, the same format
    // decides absent.
    let mut dest = draw([1.0, 0.0, 0.0, 1.0]);
    dest.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let mut device = serving_device();
    device.colour_formats[0].features = Some(FormatFacts {
        sampled: false,
        ..device.colour_formats[0].features.expect("features")
    });
    let denied = ExtractionContext {
        dest_input_enabled: Some(false),
        ..stated_entry(device)
    };
    let extracted = extract(&scene(vec![dest.clone()]), &denied);
    assert_eq!(extracted.reason(), Some(IneligibleReason::DestinationBlend));
    assert_eq!(
        extracted.detail_word(IneligibleReason::DestinationBlend),
        Some(
            "colour format R8G8B8A8_UNORM cannot be sampled and copied \
             for a destination read"
        )
    );
    let in_place = stated_entry(device);
    let extracted = extract(&scene(vec![dest]), &in_place);
    assert_eq!(extracted.facts.destination_blend, None);
    assert!(
        !extracted
            .undecided
            .contains(IneligibleReason::DestinationBlend)
    );

    // A bound texture whose upload format cannot sample
    // refuses under texture at its first binding, word
    // exact; a cube past the stated dimension limit
    // refuses at the shape.
    let mut device = serving_device();
    device.upload_formats[0].features = Some(FormatFacts {
        sampled: false,
        ..device.upload_formats[0].features.expect("features")
    });
    let extracted = extract(
        &scene(vec![textured_draw(2, 0.25, 0.75)]),
        &stated_entry(device),
    );
    assert_eq!(extracted.reason(), Some(IneligibleReason::Texture));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Texture),
        Some("format R8G8B8A8_UNORM not usable linear false")
    );
    let mut device = serving_device();
    device.max_image_dimension_2d = 1;
    let extracted = extract(
        &scene(vec![textured_draw(2, 0.25, 0.75)]),
        &stated_entry(device),
    );
    assert_eq!(extracted.reason(), Some(IneligibleReason::Texture));
}

#[test]
fn the_depth_choice_decides_stencil_and_transfer() {
    // No depth candidate attaching refuses as the
    // resource limit at one sample.
    let mut device = serving_device();
    for candidate in &mut device.depth_formats {
        candidate.features = Some(FormatFacts {
            depth_stencil_attachment: false,
            ..candidate.features.expect("features")
        });
    }
    let extracted = extract(
        &scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
        &stated_entry(device),
    );
    assert_eq!(extracted.reason(), Some(IneligibleReason::ResourceLimit));

    // A non-default stencil state beside a device whose
    // stencil candidates do not attach chooses float
    // depth alone and refuses under stencil state, the
    // choice derived from the stated answers whole.
    let mut stencil = draw([1.0, 0.0, 0.0, 1.0]);
    stencil.gxp.as_mut().expect("gxp").stencil[0] = 1 << 25;
    let mut device = serving_device();
    for candidate in &mut device.depth_formats[..2] {
        candidate.features = Some(FormatFacts {
            depth_stencil_attachment: false,
            ..candidate.features.expect("features")
        });
    }
    let extracted = extract(&scene(vec![stencil]), &stated_entry(device));
    assert_eq!(extracted.reason(), Some(IneligibleReason::StencilState));

    // A hand-off arm beside a chosen format that cannot
    // transfer refuses under depth load, the transfer
    // derived where the caller left it open.
    let mut device = serving_device();
    for candidate in &mut device.depth_formats {
        candidate.features = Some(FormatFacts {
            transfer_src: false,
            ..candidate.features.expect("features")
        });
    }
    let context = ExtractionContext {
        depth_handoff: Some(DepthHandoffFacts {
            store: true,
            ..DepthHandoffFacts::default()
        }),
        ..stated_entry(device)
    };
    let mut load = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    load.depth_addr = 0x9000;
    load.zls_control = 0x4;
    let extracted = extract(&load, &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::DepthLoad));
}
