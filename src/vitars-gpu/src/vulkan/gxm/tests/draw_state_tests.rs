use super::*;

/// The scene half of a draw-state key at the test
/// scene's shape, for the key tests below.
fn key_scene() -> DrawStateScene {
    DrawStateScene {
        colour: ColourKind::Unorm8,
        alpha_single: false,
        samples: 1,
        depth_only: false,
        dest_input: false,
        depth_format: vk::Format::D32_SFLOAT_S8_UINT,
        render_pass: 1,
        width: 8,
        height: 4,
        scale: 1,
        depth_min_bits: 0.0f32.to_bits(),
        depth_scale_bits: 1.0f32.to_bits(),
        colour_features: 0,
        dual_src_blend: false,
        depth_clamp: false,
        shader_float16: false,
        sample_rate_shading: false,
        limits: [16; 7],
    }
}

fn key_of(draw: &GxmDraw) -> DrawStateKey {
    DrawStateKey::of(draw, draw.gxp.as_ref().expect("gxp"), key_scene())
}

/// The scene half of the bucket hash is constant
/// across a scene, so a scene's draws spell it once
/// between them, never once a draw: ten probes under
/// one scene spend one scene spelling whole, and the
/// bucket each probe names is the held key's own.
#[test]
fn draw_state_probes_spell_the_scene_hash_once_a_scene() {
    let base = draw([1.0, 0.0, 0.0, 1.0]);
    let gxp = base.gxp.as_ref().expect("gxp");
    let bucket = key_of(&base).index_hash();
    reset_scene_hash_spellings();
    let scene_hash = key_scene().index_hash();
    for _ in 0..10 {
        assert_eq!(
            DrawStateKey::hash_of(&base, gxp, scene_hash),
            bucket,
            "the probe bucket is the held key's bucket"
        );
    }
    assert_eq!(
        scene_hash_spelling_count(),
        1,
        "ten probes, one scene spelling"
    );
}

/// Every field `plan_draw` reads through pipeline
/// selection is in the draw-state key: a draw differing
/// from the base in exactly one of them is a different
/// entry, never a hit on the base's pipeline, and an
/// identical draw hits. A field dropped from the key
/// fails here by name.
#[test]
fn draw_state_key_names_every_field_plan_reads() {
    let mut base = draw([1.0, 0.0, 0.0, 1.0]);
    // MVP space, so the cull mode is effective.
    base.space = DrawSpace::Mvp([0.0; 16]);
    let base_key = key_of(&base);
    let gxp = base.gxp.as_ref().expect("gxp");
    let linked = vitars_shader::link_programs_memo_arc(
        &gxp.vprog,
        &gxp.fprog,
        vitars_shader::LinkOptions::default(),
    )
    .expect("base pair links");
    let mut cache = DrawStateCache::default();
    cache.insert(DrawStateEntry {
        key: key_of(&base),
        dual_source: false,
        dual_possible: false,
        state: PlannedDrawState {
            state_id: 0,
            pipeline: 7,
            linked,
            guest_attrs: Vec::new(),
            packed: Vec::new(),
            layout_key: Vec::new(),
            layout_hash: layout_hash(&[]),
            packed_stride: 16,
            pair_key: 0,
            viewport: None,
            stencil_refs: StencilRefs {
                front: 0,
                back: 0,
            },
            viewport_enabled: true,
            needs_dest: false,
            depth_head: [0; 12],
        },
    });
    let hits = |cache: &DrawStateCache, key: &DrawStateKey| {
        cache
            .candidates(key.index_hash())
            .iter()
            .any(|&candidate| cache.entries[candidate].key == *key)
    };
    assert!(hits(&cache, &key_of(&base.clone())), "identical draw hits");
    // Spellings the plan itself cannot tell apart hit:
    // an empty patched-against program from another
    // allocation, and a cull mode a non-MVP draw never
    // rasterises under.
    let mut empty_patched = base.clone();
    empty_patched.gxp.as_mut().expect("gxp").fprog_patched_vprog = Arc::from([]);
    assert!(hits(&cache, &key_of(&empty_patched)), "empty patched hits");
    let mut ndc = base.clone();
    ndc.space = DrawSpace::Ndc;
    assert!(hits(&cache, &key_of(&ndc)), "ineffective cull hits");

    let variant = |name: &'static str, mutate: &dyn Fn(&mut GxmDraw)| {
        let mut draw = base.clone();
        mutate(&mut draw);
        (name, draw)
    };
    let variants = [
        variant("vprog allocation", &|draw| {
            let gxp = draw.gxp.as_mut().expect("gxp");
            gxp.vprog = Arc::from(&gxp.vprog[..]);
        }),
        variant("fprog allocation", &|draw| {
            let gxp = draw.gxp.as_mut().expect("gxp");
            gxp.fprog = Arc::from(&gxp.fprog[..]);
        }),
        variant("patched program", &|draw| {
            let gxp = draw.gxp.as_mut().expect("gxp");
            gxp.fprog_patched_vprog = gxp.vprog.clone();
        }),
        variant("attributes allocation", &|draw| {
            let gxp = draw.gxp.as_mut().expect("gxp");
            gxp.attributes = Arc::from(&gxp.attributes[..]);
        }),
        variant("attribute offset", &|draw| {
            let gxp = draw.gxp.as_mut().expect("gxp");
            let mut attrs = gxp.attributes.to_vec();
            attrs[0].offset += 4;
            gxp.attributes = attrs.into();
        }),
        variant("primitive", &|draw| {
            draw.gxp.as_mut().expect("gxp").primitive = 0x0C00_0000;
        }),
        variant("blend function", &|draw| {
            draw.gxp.as_mut().expect("gxp").blend_state[1] = 1;
        }),
        variant("colour mask", &|draw| {
            draw.gxp.as_mut().expect("gxp").blend_state[0] = 0;
        }),
        variant("fragment program enabled", &|draw| {
            draw.gxp.as_mut().expect("gxp").fragment_program_enabled = false;
        }),
        variant("depth write", &|draw| {
            draw.gxp.as_mut().expect("gxp").depth_write = false;
        }),
        variant("depth func", &|draw| {
            draw.gxp.as_mut().expect("gxp").depth_func = 7 << 22;
        }),
        variant("depth bias", &|draw| {
            draw.gxp.as_mut().expect("gxp").depth_bias = (1, 0);
        }),
        variant("cull mode", &|draw| {
            draw.gxp.as_mut().expect("gxp").cull_mode = 1;
        }),
        variant("stencil ref", &|draw| {
            draw.gxp.as_mut().expect("gxp").stencil[6] = 1;
        }),
        variant("stencil func", &|draw| {
            draw.gxp.as_mut().expect("gxp").stencil[0] = 6 << 25;
        }),
        variant("two sided", &|draw| {
            draw.gxp.as_mut().expect("gxp").two_sided = true;
        }),
        variant("viewport", &|draw| {
            draw.gxp.as_mut().expect("gxp").viewport[0] += 1.0;
        }),
        variant("viewport enable", &|draw| {
            draw.gxp.as_mut().expect("gxp").viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
        }),
        variant("region clip mode", &|draw| {
            draw.region_clip = RegionClip {
                mode: RegionClip::INSIDE,
                rect: [0, 0, 3, 3],
            };
        }),
        variant("region clip rect", &|draw| {
            draw.region_clip.rect = [1, 0, 0, 0];
        }),
        variant("vertex window count", &|draw| {
            draw.gxp
                .as_mut()
                .expect("gxp")
                .mem_windows
                .push((0x8000, Arc::from([0u8; 4])));
        }),
        variant("fragment window count", &|draw| {
            draw.gxp
                .as_mut()
                .expect("gxp")
                .frag_mem_windows
                .push((0x8000, Arc::from([0u8; 4])));
        }),
    ];
    for (name, draw) in &variants {
        let key = key_of(draw);
        assert!(key != base_key, "{name} is its own key");
        assert!(!hits(&cache, &key), "{name} does not hit the base entry");
    }

    // The scene and device half, one field at a time.
    let scene_variants: [(&str, DrawStateScene); 17] = [
        ("colour", DrawStateScene { colour: ColourKind::Srgb8, ..key_scene() }),
        ("alpha single", DrawStateScene { alpha_single: true, ..key_scene() }),
        ("samples", DrawStateScene { samples: 2, ..key_scene() }),
        ("depth only", DrawStateScene { depth_only: true, ..key_scene() }),
        ("dest input", DrawStateScene { dest_input: true, ..key_scene() }),
        (
            "depth format",
            DrawStateScene { depth_format: vk::Format::D16_UNORM, ..key_scene() },
        ),
        ("render pass", DrawStateScene { render_pass: 2, ..key_scene() }),
        ("width", DrawStateScene { width: 9, ..key_scene() }),
        ("height", DrawStateScene { height: 5, ..key_scene() }),
        ("scale", DrawStateScene { scale: 2, ..key_scene() }),
        (
            "depth min",
            DrawStateScene { depth_min_bits: 0.5f32.to_bits(), ..key_scene() },
        ),
        (
            "depth scale",
            DrawStateScene { depth_scale_bits: 2.0f32.to_bits(), ..key_scene() },
        ),
        ("colour features", DrawStateScene { colour_features: 1, ..key_scene() }),
        ("dual source blend", DrawStateScene { dual_src_blend: true, ..key_scene() }),
        ("depth clamp", DrawStateScene { depth_clamp: true, ..key_scene() }),
        ("shader float16", DrawStateScene { shader_float16: true, ..key_scene() }),
        (
            "sample rate shading",
            DrawStateScene { sample_rate_shading: true, ..key_scene() },
        ),
    ];
    for (name, scene) in scene_variants {
        let key = DrawStateKey::of(&base, base.gxp.as_ref().expect("gxp"), scene);
        assert!(key != base_key, "scene {name} is its own key");
        assert!(!hits(&cache, &key), "scene {name} does not hit");
    }
    for at in 0..7 {
        let mut scene = key_scene();
        scene.limits[at] += 1;
        let key = DrawStateKey::of(&base, base.gxp.as_ref().expect("gxp"), scene);
        assert!(key != base_key, "limit {at} is its own key");
        assert!(!hits(&cache, &key), "limit {at} does not hit");
    }
}

/// A repeated draw state hits the draw-state cache
/// and selects the same pipeline, in one scene and
/// across scenes: the cache holds across frames, so
/// the next scene's base draw hits the entry the
/// first scene spelled. A draw differing in one state
/// field misses, selects its own pipeline where the
/// field is pipeline state, and spells its own
/// viewport or scissor where it is not. Hosts without
/// Vulkan skip, unless the gate requires it.
#[test]
fn repeated_draw_state_hits_and_variants_miss() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let base = draw([1.0, 0.0, 0.0, 1.0]);
    let plan = |renderer: &mut GxmSceneRenderer, draws: Vec<GxmDraw>| {
        renderer
            .plan_scene(
                &device,
                &scene(draws),
                ColourStart::Clear([0.0; 4]),
                intent,
                &Vec::new(),
                &Vec::new(),
            )
            .expect("scene plans")
    };

    let before = (renderer.state.draw_state_hits, renderer.state.draw_state_misses);
    let planned = plan(&mut renderer, vec![base.clone(), base.clone(), base.clone()]);
    assert_eq!(
        (
            renderer.state.draw_state_hits - before.0,
            renderer.state.draw_state_misses - before.1,
        ),
        (2, 1),
        "identical draws hit after the first"
    );
    assert!(
        planned.draws.iter().all(|draw| draw.pipeline == planned.draws[0].pipeline),
        "identical draws select one pipeline"
    );
    drop(planned);

    // Pipeline-state variants select their own pipeline.
    // Spellings creation cannot tell apart share one
    // instead; see the canonical-spellings test below.
    let pipeline_variants: [(&str, GxmDraw); 3] = [
        ("blend", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 4, 5];
            draw
        }),
        ("depth write", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").depth_write = false;
            draw
        }),
        ("fragment disabled", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").fragment_program_enabled = false;
            draw
        }),
    ];
    for (name, variant) in pipeline_variants {
        let before = (renderer.state.draw_state_hits, renderer.state.draw_state_misses);
        let planned = plan(&mut renderer, vec![base.clone(), variant, base.clone()]);
        assert_eq!(
            (
                renderer.state.draw_state_hits - before.0,
                renderer.state.draw_state_misses - before.1,
            ),
            (2, 1),
            "{name} misses beside the held base"
        );
        assert_ne!(
            planned.draws[0].pipeline, planned.draws[1].pipeline,
            "{name} selects its own pipeline"
        );
        assert_eq!(
            planned.draws[0].pipeline, planned.draws[2].pipeline,
            "{name} leaves the base pipeline standing"
        );
        drop(planned);
    }

    // Viewport and region clip are not pipeline state:
    // the pipeline stands, the rectangle is the
    // variant's own, and the entry still misses.
    let mut viewport = base.clone();
    viewport.gxp.as_mut().expect("gxp").viewport = [2.0, 2.0, 2.0, -2.0, 0.5, 0.5];
    let before = (renderer.state.draw_state_hits, renderer.state.draw_state_misses);
    let planned = plan(&mut renderer, vec![base.clone(), viewport, base.clone()]);
    assert_eq!(
        (
            renderer.state.draw_state_hits - before.0,
            renderer.state.draw_state_misses - before.1,
        ),
        (2, 1),
        "viewport variant misses beside the held base"
    );
    assert_eq!(planned.draws[0].pipeline, planned.draws[1].pipeline);
    assert_ne!(planned.draws[0].viewport.width, planned.draws[1].viewport.width);
    assert_eq!(planned.draws[0].viewport.width, planned.draws[2].viewport.width);
    drop(planned);

    let mut clipped = base.clone();
    clipped.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let before = (renderer.state.draw_state_hits, renderer.state.draw_state_misses);
    let planned = plan(&mut renderer, vec![base.clone(), clipped, base.clone()]);
    assert_eq!(
        (
            renderer.state.draw_state_hits - before.0,
            renderer.state.draw_state_misses - before.1,
        ),
        (2, 1),
        "region clip variant misses beside the held base"
    );
    assert_eq!(planned.draws[0].pipeline, planned.draws[1].pipeline);
    assert_ne!(planned.draws[0].scissor.extent.width, planned.draws[1].scissor.extent.width);
    assert_eq!(planned.draws[0].scissor.extent.width, planned.draws[2].scissor.extent.width);
}

/// Held draw states stand across scenes under the
/// device and emission epoch they were spelled on,
/// and drop whole where either moves: an arm flip or
/// another device must never answer from an entry
/// planned under the old spelling.
#[test]
fn draw_state_cache_restamps_on_device_or_epoch_move() {
    let base = draw([1.0, 0.0, 0.0, 1.0]);
    let gxp = base.gxp.as_ref().expect("gxp");
    let linked = vitars_shader::link_programs_memo_arc(
        &gxp.vprog,
        &gxp.fprog,
        vitars_shader::LinkOptions::default(),
    )
    .expect("base pair links");
    let mut cache = DrawStateCache::default();
    cache.restamp(11, 3);
    cache.insert(DrawStateEntry {
        key: key_of(&base),
        dual_source: false,
        dual_possible: false,
        state: PlannedDrawState {
            state_id: 0,
            pipeline: 7,
            linked,
            guest_attrs: Vec::new(),
            packed: Vec::new(),
            layout_key: Vec::new(),
            layout_hash: layout_hash(&[]),
            packed_stride: 16,
            pair_key: 0,
            viewport: None,
            stencil_refs: StencilRefs {
                front: 0,
                back: 0,
            },
            viewport_enabled: true,
            needs_dest: false,
            depth_head: [0; 12],
        },
    });
    cache.restamp(11, 3);
    assert_eq!(cache.entries.len(), 1, "same device and epoch stands");
    cache.restamp(11, 4);
    assert!(cache.entries.is_empty(), "an epoch move drops the entries");
    cache.restamp(12, 4);
    assert_eq!((cache.device, cache.epoch), (12, 4));
}

/// Spellings pipeline creation cannot tell apart share
/// one pipeline however often the draw state misses:
/// the stencil reference is dynamic state, the triangle
/// primitives spell one topology, depth-func bits past
/// the compare code and blend equations no written
/// channel blends with never reach the pipeline, and a
/// guest attribute's format repacks geometry without
/// moving the vertex layout's locations. Each variant
/// still misses the draw-state cache, whose entry
/// carries the per-draw spelling whole. Hosts without
/// Vulkan skip.
#[test]
fn pipeline_spellings_creation_cannot_tell_apart_share_one_pipeline() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let base = draw([1.0, 0.0, 0.0, 1.0]);
    let variants: [(&str, GxmDraw); 6] = [
        ("stencil reference", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").stencil[6] = 5;
            draw
        }),
        ("triangle primitive class", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").primitive = 0x0C00_0000;
            draw
        }),
        ("depth func stray bits", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").depth_func |= 0x003F_FFFF;
            draw
        }),
        ("blend factors under replace", {
            let mut draw = base.clone();
            draw.gxp.as_mut().expect("gxp").blend_state = [15, 0, 0, 4, 5, 6, 7];
            draw
        }),
        ("blend equation no channel writes", {
            let mut draw = base.clone();
            // Alpha alone written: the colour equation is
            // never evaluated.
            draw.gxp.as_mut().expect("gxp").blend_state = [1, 1, 0, 4, 5, 0, 0];
            draw
        }),
        // A guest format change packing to the same
        // spelling (f32x4 and untyped x4 fetch the one
        // format) shares; one packing differently is a
        // different fetch and splits, as it must.
        ("guest attribute format, same packed spelling", {
            let mut draw = base.clone();
            let gxp = draw.gxp.as_mut().expect("gxp");
            let mut attrs = gxp.attributes.to_vec();
            attrs[1].gxm_format = 10;
            gxp.attributes = attrs.into();
            draw
        }),
    ];
    // The alpha-only variant writes no colour channel, so
    // it shares the pipeline of its own base spelling,
    // not the fully-written base: plan it against that.
    let mut alpha_base = base.clone();
    alpha_base.gxp.as_mut().expect("gxp").blend_state = [1, 0, 0, 0, 0, 0, 0];
    for (name, variant) in variants {
        let held = if name == "blend equation no channel writes" {
            alpha_base.clone()
        } else {
            base.clone()
        };
        let created_before = renderer.state.pipelines_created;
        let planned = renderer
            .plan_scene(
                &device,
                &scene(vec![held, variant]),
                ColourStart::Clear([0.0; 4]),
                intent,
                &Vec::new(),
                &Vec::new(),
            )
            .expect("scene plans");
        assert_eq!(
            planned.draws[0].pipeline, planned.draws[1].pipeline,
            "{name} shares the held pipeline"
        );
        assert!(
            renderer.state.pipelines_created - created_before <= 1,
            "{name} creates at most the held pipeline"
        );
        drop(planned);
    }
}

/// Synthetic variant churn at the phone chain's shape:
/// 99 draws a chain whose spellings differ only where
/// pipeline creation cannot tell them apart (stencil
/// reference, triangle primitive class, depth-func
/// stray bits, blend factors under replace), the
/// viewport moving a chain so every draw state misses
/// and pipeline selection runs whole. Ignored: a
/// bench, run explicitly, median plan a chain and the
/// pipelines created over the measured chains.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_pipeline_variant_churn() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let intent = PassIntent {
        retain_depth_sample: false,
        readback: true,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    };
    let base = draw([1.0, 0.0, 0.0, 1.0]);
    let chain = |at: usize| {
        let draws: Vec<GxmDraw> = (0..99usize)
            .map(|i| {
                let mut draw = base.clone();
                let gxp = draw.gxp.as_mut().expect("gxp");
                gxp.stencil[0] = 6 << 25;
                gxp.stencil[6] = (i % 32) as u32;
                gxp.primitive = if i % 2 == 0 { 0 } else { 0x0C00_0000 };
                gxp.depth_func |= (i as u32) & 0x3f_ffff;
                gxp.blend_state = [15, 0, 0, (i % 11) as u8, ((i / 11) % 11) as u8, 0, 0];
                gxp.viewport[0] = 4.0 + at as f32 * 0.001;
                draw.viewport = gxp.viewport;
                draw
            })
            .collect();
        scene(draws)
    };
    for at in 0..3 {
        drop(
            renderer
                .plan_scene(&device, &chain(at), ColourStart::Clear([0.0; 4]), intent, &Vec::new(), &Vec::new())
                .expect("warm chain plans"),
        );
    }
    let mut plan_ms = Vec::new();
    for at in 3..34 {
        let started = std::time::Instant::now();
        let planned = renderer
            .plan_scene(&device, &chain(at), ColourStart::Clear([0.0; 4]), intent, &Vec::new(), &Vec::new())
            .expect("bench chain plans");
        plan_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(planned.draws.len(), 99);
        drop(planned);
    }
    plan_ms.sort_by(f64::total_cmp);
    eprintln!(
        "bench pipeline variant churn: plan median {:.3}ms/chain, {} pipelines created whole, {} measured chains, {} held",
        plan_ms[plan_ms.len() / 2],
        renderer.state.pipelines_created,
        plan_ms.len(),
        renderer.state.pipelines.len(),
    );
}
