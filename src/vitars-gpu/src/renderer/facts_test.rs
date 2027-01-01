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
use crate::renderer::fixtures::{
    colour_fragment, dest_fragment, dest_kill_fragment, draw, dual_dest_fragment,
    mem_fragment_program, mem_vertex_program, sampler_fragment, sampler_vertex_program_coords,
    scene, textured_draw,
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
fn a_far_viewport_judges_its_far_edge_at_the_stated_limits() {
    // A narrow rectangle far right: origin and extent
    // alone stood inside every floor, its far edge past
    // them whole.
    let mut far = draw([1.0, 0.0, 0.0, 1.0]);
    far.gxp.as_mut().expect("gxp").viewport = [20000.0, 4.0, 2.0, -2.0, 0.5, 0.5];
    far.viewport = far.gxp.as_ref().expect("gxp").viewport;
    let extracted = extract(&scene(vec![far.clone()]), &single());
    assert_eq!(extracted.facts.viewport, Some(20000));
    // A stated device whose bounds carry the far edge
    // carries the draw; one whose bounds end short of
    // it refuses under the same family.
    let wide = ExtractionContext {
        device: Some(ExtractionDevice {
            viewport_limits: super::super::transform::ViewportLimits {
                max_width: 32768,
                max_height: 32768,
                bounds_min: -32768,
                bounds_max: 32767,
            },
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    assert_eq!(
        extract(&scene(vec![far.clone()]), &wide).facts.viewport,
        None
    );
    let narrow = ExtractionContext {
        device: Some(ExtractionDevice {
            viewport_limits: super::super::transform::ViewportLimits {
                max_width: 8192,
                max_height: 8192,
                bounds_min: -8192,
                bounds_max: 8191,
            },
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    assert_eq!(
        extract(&scene(vec![far]), &narrow).facts.viewport,
        Some(20000)
    );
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
        Some(
            "samplers fragment 1 vertex 0 per-stage 0 set 32 \
             dest-sampled 0 stage-sampled 16"
        )
    );

    // A submitted 32-bit index past the stated device
    // limit is the index fact, word exact.
    let stated = ExtractionContext {
        device: Some(ExtractionDevice {
            max_draw_indexed_index_value: 1,
            ..ExtractionDevice::FLOORS
        }),
        ..single()
    };
    let extracted = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &stated);
    assert_eq!(extracted.facts.index, Some(2));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Index),
        Some("index value 2 past device limit 1 vertex_count 3 index_count 3")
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
fn a_window_over_its_own_target_is_the_fact_whole() {
    // The descriptor alone prices the own colour range:
    // a captured window meeting it refuses under the
    // memory-window family with the proven detail word,
    // never undecided behind planning.
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.mem_windows = vec![(0x1000, vec![0u8; 64].into())];
    }
    let extracted = extract(&scene(vec![d]), &single());
    assert_eq!(extracted.reason(), Some(IneligibleReason::MemoryWindow));
    assert_eq!(
        extracted.detail_word(IneligibleReason::MemoryWindow),
        Some("stage 0 window 0x1000+64 overlaps own target 0x1000 depth 0x0 stencil 0x0")
    );
    assert!(!extracted.undecided.contains(IneligibleReason::MemoryWindow));
}


fn window_scene(vertex: bool, addr: u32) -> vitars_platform::gpu::RenderScene {
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = d.gxp.as_mut().expect("gxp");
        if vertex {
            gxp.vprog = mem_vertex_program().into();
            gxp.mem_windows = vec![(addr, vec![0u8; 64].into())];
        } else {
            gxp.fprog = mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(addr, vec![0u8; 64].into())];
        }
    }
    scene(vec![d])
}

#[test]
fn eligible_windows_decide_whole_at_a_stated_entry() {
    // A window meeting no own or earlier surface, packed
    // inside its binding range, proves no fact and
    // leaves no family undecided - the resource bound
    // priced at its block length whole beside it.
    let context = stated_entry(serving_device());
    for vertex in [true, false] {
        let extracted = extract(&window_scene(vertex, 0x8000), &context);
        assert_eq!(extracted.facts, SceneFacts::default(), "vertex {vertex}");
        assert_eq!(families(&extracted), [], "vertex {vertex}");
    }
    // Unstated, the earlier store stands undecided.
    let extracted = extract(&window_scene(false, 0x8000), &single());
    assert!(extracted.undecided.contains(IneligibleReason::MemoryWindow));
}

#[test]
fn earlier_surfaces_judge_a_window_whole() {
    let base = stated_entry(serving_device());
    let surface = |format: u32, gamma: bool, standing: bool| EarlierColourSurface {
        addr: 0x8000,
        width: 4,
        height: 4,
        stride_px: 4,
        format,
        gamma,
        standing,
        chain_written: true,
        claims: true,
    };
    // An identity-packed standing surface fills whole.
    let earlier = [surface(0, false, true)];
    let context = ExtractionContext {
        earlier_colour: Some(&earlier),
        ..base
    };
    let extracted = extract(&window_scene(false, 0x8000), &context);
    assert_eq!(extracted.facts.memory_window, None);
    assert!(!extracted.undecided.contains(IneligibleReason::MemoryWindow));
    // A float surface no identity fill spells refuses
    // by name rather than binding stale bytes.
    let earlier = [surface(0x2100_0000, false, true)];
    let context = ExtractionContext {
        earlier_colour: Some(&earlier),
        ..base
    };
    let extracted = extract(&window_scene(false, 0x8000), &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::MemoryWindow));
    assert!(
        extracted
            .detail_word(IneligibleReason::MemoryWindow)
            .is_some_and(|word| word.contains("overlaps earlier colour surface")),
        "{:?}",
        extracted.detail_words
    );
    // An earlier depth plane refuses whole.
    let ranges = [(0x8000, 64)];
    let context = ExtractionContext {
        earlier_depth_ranges: Some(&ranges),
        ..base
    };
    let extracted = extract(&window_scene(false, 0x8000), &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::MemoryWindow));
    assert!(
        extracted
            .detail_word(IneligibleReason::MemoryWindow)
            .is_some_and(|word| word.contains("overlaps earlier depth surface")),
        "{:?}",
        extracted.detail_words
    );
    // A superseded raw64 surface alone draws the captured
    // bytes, decided absent as the proven chain does.
    let earlier = [surface(0x0100_0000, false, false)];
    let context = ExtractionContext {
        earlier_colour: Some(&earlier),
        ..base
    };
    let extracted = extract(&window_scene(false, 0x8000), &context);
    assert_eq!(extracted.facts.memory_window, None);
    assert!(!extracted.undecided.contains(IneligibleReason::MemoryWindow));
}

#[test]
fn packing_past_the_binding_range_refuses_by_name() {
    // A stated uniform range short of the block refuses
    // with the proven word; unstated, past the floor it
    // stands undecided, never a guessed refusal.
    let mut device = serving_device();
    device.max_uniform_buffer_range = 16;
    let extracted = extract(&window_scene(true, 0x8000), &stated_entry(device));
    assert_eq!(extracted.reason(), Some(IneligibleReason::MemoryWindow));
    assert!(
        extracted
            .detail_word(IneligibleReason::MemoryWindow)
            .is_some_and(|word| word.contains("past 16-byte binding range")),
        "{:?}",
        extracted.detail_words
    );
}

#[test]
fn the_depth_hand_off_derives_from_the_stated_store() {
    // A load naming a retained surface exact is served;
    // the same load against a surface at another count
    // refuses under the target count family.
    let mut load = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    load.depth_addr = 0x4000;
    load.zls_control = 0x2;
    let held = |samples: u32| RetainedDepthSurface {
        addr: 0x4000,
        width: 8,
        height: 4,
        format_word: 130,
        samples,
        stencil_addr: 0,
        pending: false,
    };
    let base = stated_entry(serving_device());
    let retained = [held(1)];
    let context = ExtractionContext {
        retained_depth: Some(&retained),
        ..base
    };
    let extracted = extract(&load, &context);
    assert_eq!(extracted.facts.depth_load, None);
    assert!(!extracted.undecided.contains(IneligibleReason::DepthLoad));
    assert!(!extracted.undecided.contains(IneligibleReason::TargetMsaa));
    let retained = [held(4)];
    let context = ExtractionContext {
        retained_depth: Some(&retained),
        ..base
    };
    let extracted = extract(&load, &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::TargetMsaa));
    // Unstated, the hand-off stands undecided.
    let extracted = extract(&load, &single());
    assert!(extracted.undecided.contains(IneligibleReason::DepthLoad));
}

#[test]
fn chain_disposition_and_seed_decide_at_the_entry() {
    let base = ExtractionContext {
        single_scene: false,
        ..stated_entry(serving_device())
    };
    let clean = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    // A refusing disposition is the chain-shape fact
    // whole, word exact; a stated draw decides absent;
    // unstated stands undecided.
    let context = ExtractionContext {
        disposition: Some(PassDisposition::Refuse("depth store would be lost")),
        ..base
    };
    let extracted = extract(&clean, &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::ChainShape));
    assert_eq!(
        extracted.detail_word(IneligibleReason::ChainShape),
        Some("depth store would be lost")
    );
    let context = ExtractionContext {
        disposition: Some(PassDisposition::Draw),
        ..base
    };
    let extracted = extract(&clean, &context);
    assert_eq!(extracted.facts.chain_shape, None);
    assert!(!extracted.undecided.contains(IneligibleReason::ChainShape));
    let extracted = extract(&clean, &base);
    assert!(extracted.undecided.contains(IneligibleReason::ChainShape));
    // A chain of two clean passes extracts whole: the
    // second pass's window over the first surface fills,
    // and no family the chain spells stands undecided
    // past the pre-chain store it cannot state.
    let writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut reader = window_scene(false, 0x1000);
    reader.target.as_mut().expect("target").data_addr = 0x2000;
    let chained = extract_chain(
        &[writer, reader],
        &ExtractionContext {
            retain_depth_sample: Some(false),
            zls_on: Some(true),
            ..base
        },
    );
    assert_eq!(chained.reason(), None, "{:?}", chained.detail_words);
    assert_eq!(chained.facts.memory_window, None);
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
            dest_input_counts: counts,
            dest_input_raw_counts: counts,
            retained_offered: Some(true),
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
            convert_image_limits: image_limits,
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
        depth_handoff: None,
        retained_colour: Some(&[]),
        earlier_colour: Some(&[]),
        chain_colour: Some(&[]),
        earlier_depth_ranges: Some(&[]),
        earlier_depth_planes: Some(&[]),
        self_window_on: Some(true),
        retained_depth: Some(&[]),
        disposition: None,
        store_complete: true,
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

    // A retained picture stands sampled and
    // transferring both ways beside its attachment
    // whole: a format short sampling refuses where
    // the pass retains, however whole it attaches,
    // blends and reads back.
    let mut device = serving_device();
    device.colour_formats[0].features = Some(FormatFacts {
        sampled: false,
        ..device.colour_formats[0].features.expect("features")
    });
    let retaining = ExtractionContext {
        retain_colour: Some(true),
        ..stated_entry(device)
    };
    let extracted = extract(&scene(vec![draw([1.0, 0.0, 0.0, 1.0])]), &retaining);
    assert_eq!(extracted.reason(), Some(IneligibleReason::ResourceLimit));
    assert_eq!(
        extracted.detail_word(IneligibleReason::ResourceLimit),
        Some(
            "colour format R8G8B8A8_UNORM cannot stand retained sampled \
             and transferring both ways"
        )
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

    // A destination copy stands one sampled image in
    // the fragment stage beside the sampler pairs: at
    // a stated stage limit the pairs alone meet, the
    // copy past it is the resource fact whole, while
    // the in-place spelling and a limit carrying the
    // copy both decide absent.
    let mut dest = draw([1.0, 0.0, 0.0, 1.0]);
    dest.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let mut device = serving_device();
    device.max_per_stage_sampled_images = 0;
    let denied = ExtractionContext {
        dest_input_enabled: Some(false),
        ..stated_entry(device)
    };
    let extracted = extract(&scene(vec![dest.clone()]), &denied);
    assert_eq!(extracted.reason(), Some(IneligibleReason::ResourceLimit));
    assert_eq!(
        extracted.detail_word(IneligibleReason::ResourceLimit),
        Some(
            "samplers fragment 0 vertex 0 per-stage 16 set 32 \
             dest-sampled 1 stage-sampled 0"
        )
    );
    let in_place = stated_entry(device);
    let extracted = extract(&scene(vec![dest.clone()]), &in_place);
    assert_eq!(extracted.facts.resource_limit, None);
    device.max_per_stage_sampled_images = 1;
    let denied = ExtractionContext {
        dest_input_enabled: Some(false),
        ..stated_entry(device)
    };
    let extracted = extract(&scene(vec![dest]), &denied);
    assert_eq!(extracted.facts.resource_limit, None);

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

    // A flat binding whose format uploads whole but
    // cannot attach as a conversion destination
    // stands undecided, never decided on the upload
    // spelling alone: the serving spelling extraction
    // cannot see decides it at planning.
    let mut device = serving_device();
    device.upload_formats[0].features = Some(FormatFacts {
        colour_attachment: false,
        ..device.upload_formats[0].features.expect("features")
    });
    let extracted = extract(
        &scene(vec![textured_draw(2, 0.25, 0.75)]),
        &stated_entry(device),
    );
    assert_eq!(extracted.facts.texture, None);
    assert!(extracted.undecided.contains(IneligibleReason::Texture));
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

#[test]
fn own_target_and_reconstruction_decide_past_the_exact_answer() {
    // A descriptor naming its own target at no window
    // spelling refuses whole, an exact window decides
    // where the knob stands stated, and the knob
    // unstated leaves the exact window open.
    let base = stated_entry(serving_device());
    let textured_at = |addr: u32, row_bytes: u32| {
        let mut d = textured_draw(2, 0.25, 0.75);
        let tex = &mut Arc::make_mut(&mut d.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.base_format = 0x0c;
        tex.row_bytes = row_bytes;
        tex.guest_bytes_unwritten = true;
        d
    };
    let extracted = extract(&scene(vec![textured_at(0x1000, 8)]), &base);
    assert_eq!(extracted.reason(), Some(IneligibleReason::Texture));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Texture),
        Some("texture samples the scene's own target")
    );
    assert!(!extracted.undecided.contains(IneligibleReason::Texture));
    let extracted = extract(&scene(vec![textured_at(0x1000, 32)]), &base);
    assert_eq!(
        extracted.facts.texture, None,
        "{:?}",
        extracted.detail_words
    );
    assert!(!extracted.undecided.contains(IneligibleReason::Texture));
    let unstated = ExtractionContext {
        self_window_on: None,
        ..base
    };
    let extracted = extract(&scene(vec![textured_at(0x1000, 32)]), &unstated);
    assert_eq!(extracted.facts.texture, None);
    assert!(extracted.undecided.contains(IneligibleReason::Texture));
    let denied = ExtractionContext {
        self_window_on: Some(false),
        ..base
    };
    let extracted = extract(&scene(vec![textured_at(0x1000, 32)]), &denied);
    assert_eq!(extracted.reason(), Some(IneligibleReason::Texture));

    // In a chain, a standing surface the descriptor
    // meets inexactly reconstructs where the overlay
    // covers it whole past the exact standing answer,
    // and refuses inexact where it covers short.
    let chain = ExtractionContext {
        single_scene: false,
        ..base
    };
    let surface = |width: u32, height: u32| EarlierColourSurface {
        addr: 0x2000,
        width,
        height,
        stride_px: width,
        format: 0,
        gamma: false,
        standing: true,
        chain_written: true,
        claims: true,
    };
    let earlier = [surface(4, 4)];
    let context = ExtractionContext {
        earlier_colour: Some(&earlier),
        ..chain
    };
    let extracted = extract(&scene(vec![textured_at(0x2000, 8)]), &context);
    assert_eq!(extracted.facts.texture, None, "{:?}", extracted.detail_words);
    assert!(!extracted.undecided.contains(IneligibleReason::Texture));
    // A seam that does not spell its base format over
    // the meeting surface refuses whole named, where
    // the reconstruction judgement stood undecided.
    let earlier = [surface(4, 4)];
    let context = ExtractionContext {
        earlier_colour: Some(&earlier),
        ..chain
    };
    let mut wrong_seam = textured_at(0x2000, 8);
    Arc::make_mut(&mut wrong_seam.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .base_format = 0x1b;
    let extracted = extract(&scene(vec![wrong_seam]), &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::Texture));
    assert_eq!(
        extracted.detail_word(IneligibleReason::Texture),
        Some("texture seam does not spell its base format over a retained surface")
    );
}

#[test]
fn a_chain_window_refusal_spells_its_plane_writer_whole() {
    // The detail word past the class and claim counts:
    // each claiming plane range with its delta and
    // writer, each claiming colour surface with its
    // standing and delta, as the proven chain logs it.
    let base = stated_entry(serving_device());
    let planes = [EarlierDepthPlane {
        ranges: [(0x8000, 64), (0x9000, 16)],
        depth_addr: 0x8000,
        stencil_addr: 0x9000,
        colour_addr: 0x7000,
        width: 8,
        height: 4,
        scale_x: 2,
        scale_y: 1,
    }];
    let earlier = [EarlierColourSurface {
        addr: 0x8010,
        width: 4,
        height: 4,
        stride_px: 4,
        format: 0x2100_0000,
        gamma: false,
        standing: true,
        chain_written: true,
        claims: true,
    }];
    let context = ExtractionContext {
        earlier_colour: Some(&earlier),
        earlier_depth_planes: Some(&planes),
        ..base
    };
    let extracted = extract(&window_scene(false, 0x8008), &context);
    assert_eq!(extracted.reason(), Some(IneligibleReason::MemoryWindow));
    assert_eq!(
        extracted.detail_word(IneligibleReason::MemoryWindow),
        Some(
            "chain window 0x8008+64 overlaps earlier depth surface \
             depth-claims 1 [[range 0x8000+64 delta 8 depth 0x8000 \
             stencil 0x9000 colour 0x7000 8x4 scale 2x1]] colour-claims 1 \
             [[[0x8010 4x4 stride 4 format 0x21000000 gamma false] \
             standing true delta -8]]"
        )
    );
}

#[test]
fn a_declared_pre_chain_store_decides_a_shadow_chain_whole() {
    // A window meeting only a pre-chain plane refuses
    // whole where the store stands declared, and the
    // same chain beside an empty declared store
    // decides its absence; unstated, both stand open.
    let base = ExtractionContext {
        single_scene: false,
        retain_depth_sample: Some(false),
        zls_on: Some(true),
        ..stated_entry(serving_device())
    };
    let reader = window_scene(false, 0x8000);
    let planes = [EarlierDepthPlane {
        ranges: [(0x8000, 64), (0, 0)],
        depth_addr: 0x8000,
        stencil_addr: 0,
        colour_addr: 0x7000,
        width: 8,
        height: 4,
        scale_x: 1,
        scale_y: 1,
    }];
    let context = ExtractionContext {
        earlier_depth_planes: Some(&planes),
        ..base
    };
    let chained = extract_chain(std::slice::from_ref(&reader), &context);
    assert_eq!(chained.reason(), Some(IneligibleReason::MemoryWindow));
    assert!(
        chained
            .detail_word(IneligibleReason::MemoryWindow)
            .is_some_and(|word| word.contains("depth 0x8000")),
        "{:?}",
        chained.detail_words
    );
    let chained = extract_chain(std::slice::from_ref(&reader), &base);
    assert_eq!(chained.reason(), None, "{:?}", chained.detail_words);
    assert!(!chained.undecided.contains(IneligibleReason::MemoryWindow));
    let unstated = ExtractionContext {
        earlier_colour: None,
        earlier_depth_ranges: None,
        earlier_depth_planes: None,
        retained_depth: None,
        store_complete: false,
        ..base
    };
    let chained = extract_chain(std::slice::from_ref(&reader), &unstated);
    assert_eq!(chained.reason(), None);
    assert!(chained.undecided.contains(IneligibleReason::MemoryWindow));
}

#[test]
fn destination_answers_decode_once_per_fragment_blob() {
    // A fresh allocation no earlier test memoised: the
    // first ask decodes, every later ask over the same
    // allocation answers from the memo whole, where
    // extraction recompiled the fragment per draw.
    let fprog: Arc<[u8]> = dual_dest_fragment().into();
    let (hits_before, _) = dest_answers_counts();
    let first = dest_answers(&fprog);
    let second = dest_answers(&fprog);
    assert_eq!(first, second);
    let (hits_after, _) = dest_answers_counts();
    assert!(hits_after > hits_before, "second ask hits the memo");
    // A distinct allocation of the same bytes answers
    // the same whole, decoded on its own identity.
    let twin: Arc<[u8]> = dual_dest_fragment().into();
    assert_eq!(dest_answers(&twin), first);
}

#[test]
fn a_repeated_draw_replays_its_facts_at_its_own_rank() {
    // One refusing shape bound three times: the sampler
    // address mode past the guest's eight and a cull
    // mode past the enum, so facts at two offsets and
    // the undecided remainder replay whole. The scene
    // of three spells the same facts, detail words and
    // verdict as the scene of one, at the first draw's
    // rank, where re-judging each draw spelled the same.
    let mut refusing = textured_draw(2, 0.25, 0.75);
    refusing.gxp.as_mut().expect("gxp").cull_mode = 9;
    {
        let tex =
            &mut Arc::make_mut(&mut refusing.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.addr_mode_u = 8;
    }
    refusing.space = DrawSpace::Mvp([0.0; 16]);
    let one = extract(&scene(vec![refusing.clone()]), &single());
    assert!(one.facts.sampler_state.is_some(), "{:?}", one.detail_words);
    let three = extract(
        &scene(vec![refusing.clone(), refusing.clone(), refusing.clone()]),
        &single(),
    );
    assert_eq!(three.facts, one.facts);
    assert_eq!(three.detail_words, one.detail_words);
    assert_eq!(three.verdict, one.verdict);
    assert_eq!(families(&three), families(&one));
    for reason in families(&one) {
        assert_eq!(three.undecided.rank_of(reason), one.undecided.rank_of(reason));
    }
    // A draw differing in one state word judges on its
    // own: the clean cull mode beside the refusing one
    // keeps the sampler fact and drops nothing else.
    let mut clean_cull = refusing.clone();
    clean_cull.gxp.as_mut().expect("gxp").cull_mode = 0;
    let mixed = extract(&scene(vec![clean_cull]), &single());
    assert!(mixed.facts.sampler_state.is_some());
    assert_eq!(mixed.facts.blend_state, None);
}
#[test]
fn linked_scans_answer_once_per_program() {
    // The word scans are a pure function of the linked
    // words, and the link memo hands every draw over
    // one program the same allocation: the first ask
    // scans, every later ask answers from the memo
    // whole, where extraction rescanned the shader
    // text up to six times a draw.
    let scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let gxp = scene.draws[0].gxp.as_ref().expect("gxp");
    let judgement = linked_judgement(
        &gxp.vprog,
        &gxp.fprog,
        vitars_shader::LinkOptions::default(),
    );
    let linked = judgement.linked().expect("linked stands").clone();
    let first = linked_scans(&linked);
    assert_eq!(linked_scans(&linked), first);
    // A distinct allocation spelling other words
    // answers its own scans whole and moves nothing
    // beside it.
    let mut other = (*linked).clone();
    other.wgsl = "enable f16; discard; out.position = a; out.position = b;".to_string();
    let other = Arc::new(other);
    assert_eq!(linked_scans(&other), (true, true, false, 2));
    assert_eq!(linked_scans(&other), (true, true, false, 2));
    assert_eq!(linked_scans(&linked), first);
    // The wrapped clip spelling counts no assignments
    // beside it, as the judgement spelled it.
    let mut wrapped = (*linked).clone();
    wrapped.wgsl = "\n  out.position = a;".to_string();
    assert_eq!(linked_scans(&Arc::new(wrapped)), (false, false, true, 0));
}

#[test]
fn window_answers_decode_once_per_fragment_blob() {
    // A fresh allocation no earlier test memoised: the
    // first ask decodes, every later ask over the same
    // allocation answers from the memo whole, where the
    // scale gate recompiled the fragment per draw. A
    // plain colour fragment reads no window position.
    let fprog: Arc<[u8]> = colour_fragment().into();
    assert_eq!(reads_window_position(&fprog), (false, false));
    assert_eq!(reads_window_position(&fprog), (false, true));
    // A distinct allocation of the same bytes answers
    // the same whole, decoded on its own identity.
    let twin: Arc<[u8]> = colour_fragment().into();
    assert_eq!(reads_window_position(&twin), (false, false));
    assert_eq!(reads_window_position(&twin), (false, true));
    // A blob that does not parse answers true whole -
    // the gate keeps the native extent - and that answer
    // memoises beside the false one, never softening.
    let broken: Arc<[u8]> = vec![0u8; 64].into();
    assert_eq!(reads_window_position(&broken), (true, false));
    assert_eq!(reads_window_position(&broken), (true, true));
}

#[test]
fn draw_identity_buckets_by_shape_and_the_key_separates_whole() {
    // The same shape over fresh bank and texture-set
    // allocations mixes equal and matches the standing
    // key whole, so extraction replays it.
    let one = textured_draw(2, 0.25, 0.75);
    let mut fresh = one.clone();
    {
        let gxp = fresh.gxp.as_mut().expect("gxp");
        let mut vert_sa = gxp.vert_sa.to_vec();
        if let Some(byte) = vert_sa.get_mut(0) {
            *byte ^= 0xff;
        }
        gxp.vert_sa = vert_sa.into();
        let mut frag_sa = gxp.frag_sa.to_vec();
        if let Some(byte) = frag_sa.get_mut(0) {
            *byte ^= 0xff;
        }
        gxp.frag_sa = frag_sa.into();
        gxp.textures = Arc::from(&*gxp.textures);
        gxp.vertex_textures = Arc::from(&*gxp.vertex_textures);
        gxp.vertices = Arc::from(&*gxp.vertices);
        gxp.indices = Arc::from(&*gxp.indices);
    }
    let epoch = vitars_shader::emission_epoch();
    let mut gates = DualGateCache::default();
    let dual = gates.dual_asked(one.gxp.as_ref().expect("gxp"), epoch);
    assert_eq!(
        dual,
        dual_asked(one.gxp.as_ref().expect("gxp")),
        "the scene gate cache answers as the shared memo"
    );
    assert_eq!(
        gates.dual_asked(fresh.gxp.as_ref().expect("gxp"), epoch),
        dual_asked(fresh.gxp.as_ref().expect("gxp")),
        "a fresh bank judges its own gate bytes beside the cached gates"
    );
    assert_eq!(
        draw_identity(&one, epoch, dual, (1 << 24) - 1),
        draw_identity(&fresh, epoch, dual, (1 << 24) - 1),
        "fresh allocations mix as the standing shape"
    );
    let key = draw_key(&one, epoch, dual, (1 << 24) - 1);
    assert!(
        key_matches(&key, &fresh, epoch, dual, (1 << 24) - 1),
        "fresh shape matches"
    );
    assert!(
        !key_matches(&key, &fresh, epoch, !dual, (1 << 24) - 1),
        "the dual answer stands in the key whole"
    );
    // Past a narrow indexed-index limit the index
    // allocation names itself whole: a fresh allocation
    // with the same values never replays the standing
    // draw's submitted-value judgement.
    let wide_key = draw_key(&one, epoch, dual, 1);
    assert!(
        !key_matches(&wide_key, &fresh, epoch, dual, 1),
        "wide indexed shape separates"
    );
    // A draw differing in one state or descriptor word
    // never matches the standing key, however the mix
    // buckets it: the replay beside it would spell the
    // neighbour's judgement over its own shape.
    let mut stencil = fresh.clone();
    stencil.gxp.as_mut().expect("gxp").stencil[3] ^= 1;
    assert!(
        !key_matches(&key, &stencil, epoch, dual, (1 << 24) - 1),
        "stencil separates"
    );
    let mut viewport = fresh.clone();
    viewport.gxp.as_mut().expect("gxp").viewport[1] += 1.0;
    assert!(
        !key_matches(&key, &viewport, epoch, dual, (1 << 24) - 1),
        "viewport separates"
    );
    let mut mode = fresh.clone();
    Arc::make_mut(&mut mode.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .addr_mode_u = 9;
    assert!(
        !key_matches(&key, &mode, epoch, dual, (1 << 24) - 1),
        "descriptor separates"
    );
    let mut bias = fresh.clone();
    Arc::make_mut(&mut bias.gxp.as_mut().expect("gxp").textures)[0].lod_bias = 0.5;
    assert!(
        !key_matches(&key, &bias, epoch, dual, (1 << 24) - 1),
        "zero-bias answer separates"
    );
}
