use super::*;

/// The measured steady chain's shape, spelled with the
/// test helpers: eight 720x408 float passes, 37 draws
/// each (296 whole), the reader passes binding an early
/// G-buffer surface exactly or as a translated window
/// 123 times over 32 distinct binding sets, and every
/// other draw binding a window of its own target the
/// left-half viewport neither wrote nor covers, so the
/// self-window judgement runs whole and wins nowhere.
/// Ignored: a bench, run explicitly in the debug
/// profile the 561-draw bench runs in, median of the
/// shape and substitute splits a chain. The counters
/// pin the shape the timing names.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_measured_chain_shape_and_substitute() {
    let _knob = knob_read_lock();
    const BASE: u32 = 0x8000_0000;
    const FORMAT: u32 = 0x4100_0000;
    let target = |scene_at: usize| RttTarget {
        data_addr: BASE + scene_at as u32 * 0x20_0000,
        width: 720,
        height: 408,
        format: FORMAT,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 720,
    };
    // One binding set spelling `addr` at `width`x`height`
    // over the 720-wide guest pitch, as a fresh Arc: the
    // capture shares one Arc across a set's draws, and a
    // second set spelling one descriptor is its own.
    let binding = |addr: u32, width: u32, height: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let gxp = bound.gxp.as_mut().expect("gxp");
        gxp.viewport = [180.0, 180.0, 204.0, -204.0, 0.5, 0.5];
        bound.viewport = gxp.viewport;
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.rgba = Texels::ready(vec![0; 16]);
        tex.base_format = 0x9a;
        tex.row_bytes = 720 * 4;
        tex.guest_bytes_unwritten = true;
        tex.gamma = false;
        bound
    };
    // Claimed bindings and distinct claimed sets a reader
    // scene: 123 over 32 whole.
    let claimed = [18usize, 18, 18, 18, 17, 17, 17];
    let distinct = [5usize, 5, 5, 5, 4, 4, 4];
    let mut scenes = Vec::new();
    for scene_at in 0..8usize {
        let own = target(scene_at).data_addr;
        // Own-target windows in the right half, four sets
        // a scene, shared round-robin.
        let self_draws: Vec<GxmDraw> = (0..4)
            .map(|k| {
                let (x, y) = (360 + (k % 2) * 64, (k / 2) * 204);
                binding(own + (y * 720 + x) * 4, 256, 204)
            })
            .collect();
        let mut draws = Vec::new();
        if scene_at == 0 {
            for at in 0..37 {
                draws.push(self_draws[at % 4].clone());
            }
        } else {
            // Claimed sets alternate the early surface
            // whole (direct, past every later standing
            // surface) and a translated window of it
            // (converted); each set is one Arc.
            let claimed_draws: Vec<GxmDraw> = (0..distinct[scene_at - 1])
                .map(|k| {
                    if k % 2 == 0 {
                        binding(BASE, 720, 408)
                    } else {
                        binding(BASE + (102 * 720 + 64 + k as u32 * 32) * 4, 360, 204)
                    }
                })
                .collect();
            for at in 0..37 {
                if at < claimed[scene_at - 1] {
                    draws.push(claimed_draws[at % claimed_draws.len()].clone());
                } else {
                    draws.push(self_draws[at % 4].clone());
                }
            }
        }
        let mut scene = scene(draws);
        scene.target = Some(target(scene_at));
        scenes.push(scene);
    }
    assert_eq!(scenes.len(), 8);
    assert_eq!(
        scenes.iter().map(|scene| scene.draws.len()).sum::<usize>(),
        296
    );

    // One chain: the shape judgement whole, then
    // substitution a scene over the standing surfaces
    // before it, GPU-resident as the chain holds them.
    // Returns (shape, substitute, stats, direct kinds).
    let run = |scenes: &[RenderScene]| {
        let mut self_specs = SelfWindowSpecCache::default();
        let shape_started = std::time::Instant::now();
        let stats = chain_shape_counted_with_specs(scenes, &[false; 8], &mut self_specs)
            .expect("bench chain shape");
        let shape = shape_started.elapsed();
        let mut live: Vec<LiveColour> = scenes
            .iter()
            .map(|scene| {
                let target = scene.target.as_ref().expect("target");
                let mut slot = LiveColour::new(TargetSurface::from(target));
                slot.standing = true;
                let mut gpu = null_colour(720, 408).reference(FORMAT);
                gpu.kind = ColourKind::Float16;
                slot.gpu = Some(gpu);
                slot
            })
            .collect();
        let mut retained = RetainedTargets::new();
        let substitute_started = std::time::Instant::now();
        let mut kinds = [0u64; 3];
        for scene_at in 0..scenes.len() {
            let (scene_out, direct) = substitute_rendered_with_specs(
                &scenes[scene_at],
                &mut live[..scene_at],
                &mut retained,
                &|_| panic!("bench chain must not materialise"),
                &mut |_| true,
                ConvertSupport {
                    shader: true,
                    float_shader: true,
                    byte: true,
                },
                &[],
                &|_| Ok(None),
                &mut self_specs,
            )
            .expect("bench substitute");
            assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
            for (_, _, _, bind) in &direct {
                kinds[match bind {
                    SampleBind::Direct(_) => 0,
                    SampleBind::Convert(_) => 1,
                    SampleBind::Earlier => 2,
                }] += 1;
            }
        }
        (shape, substitute_started.elapsed(), stats, kinds)
    };
    for _ in 0..5 {
        std::hint::black_box(run(&scenes));
    }
    let mut shape_ms = Vec::new();
    let mut substitute_ms = Vec::new();
    let mut combined_ms = Vec::new();
    for _ in 0..101 {
        let (shape, substitute, stats, kinds) = run(&scenes);
        assert_eq!(
            stats,
            ChainShapeStats {
                claimed_bindings: 123,
                distinct_claimed: 32,
            }
        );
        assert_eq!(kinds, [71, 52, 0], "direct, convert, earlier binds");
        shape_ms.push(shape.as_secs_f64() * 1000.0);
        substitute_ms.push(substitute.as_secs_f64() * 1000.0);
        combined_ms.push((shape + substitute).as_secs_f64() * 1000.0);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "bench measured chain: shape median {:.3}ms, substitute median {:.3}ms, combined median {:.3}ms",
        median(&mut shape_ms),
        median(&mut substitute_ms),
        median(&mut combined_ms),
    );
}

/// A draw whose viewport is the rectangle
/// `(x, y, width, height)` of a 720x408 target.
fn viewport_draw(x: f32, y: f32, width: f32, height: f32) -> GxmDraw {
    let mut draw = draw([1.0, 0.0, 0.0, 1.0]);
    let viewport = [
        x + width / 2.0,
        width / 2.0,
        y + height / 2.0,
        -height / 2.0,
        0.5,
        0.5,
    ];
    draw.gxp.as_mut().expect("gxp").viewport = viewport;
    draw.viewport = viewport;
    draw
}

/// The union fast-reject in `DrawnRects::wrote` answers
/// as the scan it skips: a window in the gap the union
/// spans still misses, a window past the union misses,
/// and touching edges do not cover.
#[test]
fn drawn_rects_union_reject_matches_the_scan() {
    let mut drawn = DrawnRects::default();
    assert!(!drawn.wrote(0, 0, 720, 408));
    drawn.push_draw(&viewport_draw(0.0, 0.0, 180.0, 102.0), 720, 408);
    drawn.push_draw(&viewport_draw(0.0, 306.0, 180.0, 102.0), 720, 408);
    assert!(drawn.wrote(0, 0, 180, 102));
    assert!(drawn.wrote(179, 101, 1, 1));
    assert!(drawn.wrote(0, 306, 180, 102));
    // The gap between the tiles, inside the union.
    assert!(!drawn.wrote(0, 102, 180, 204));
    // Past the union whole, and touching its edge.
    assert!(!drawn.wrote(360, 0, 360, 408));
    assert!(!drawn.wrote(180, 0, 180, 102));
}

/// The spec cache holds the spelling alone, keyed by
/// binding set, stage, slot and target: another target,
/// slot or stage is judged its own spelling, a repeat
/// is not, and whether the window wins still varies by
/// the reader and the pass before it.
#[test]
fn self_window_spec_cache_keys_and_draw_verdict() {
    let target = RttTarget {
        data_addr: 0x8b1d_7b00,
        width: 256,
        height: 512,
        format: 0x2100_0000,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 256,
    };
    // Slot 0 windows the target at (128, 384); slot 1
    // names no window of it.
    let mut bound = textured_draw(2, 0.0, 1.0);
    let gxp = bound.gxp.as_mut().expect("gxp");
    let mut window = gxp.textures[0].clone();
    window.tex.data_addr = 0x8b23_7d00;
    window.tex.width = 128;
    window.tex.height = 64;
    window.tex.base_format = 0x1a;
    window.tex.row_bytes = 1024;
    window.tex.guest_bytes_unwritten = true;
    let mut plain = window.clone();
    plain.unit = 1;
    plain.tex.data_addr = 0x2000;
    gxp.textures = Arc::from([window, plain]);
    let textures = gxp.textures.clone();
    // A reader in the left half neither covers the
    // window nor follows a draw that wrote it.
    let reader = viewport_draw(0.0, 0.0, 128.0, 512.0);
    let mut cache = SelfWindowSpecCache::default();
    let empty = DrawnRects::default();
    assert!(!cache.wins(
        &textures,
        false,
        0,
        &target,
        1,
        ColourKind::Float16,
        false,
        &empty,
        &reader,
    ));
    assert_eq!(cache.judged(), 1);
    // The same binding after a draw wrote the window
    // wins on the held spelling: the verdict is the
    // draw's, not the cache's.
    let mut drawn = DrawnRects::default();
    drawn.push_draw(&viewport_draw(128.0, 384.0, 128.0, 64.0), 256, 512);
    assert!(cache.wins(
        &textures,
        false,
        0,
        &target,
        1,
        ColourKind::Float16,
        false,
        &drawn,
        &reader,
    ));
    assert_eq!(cache.judged(), 1, "a repeat spells through the cache");
    // Another slot, the vertex stage, and another target
    // are each judged their own spelling.
    assert!(!cache.wins(
        &textures,
        false,
        1,
        &target,
        1,
        ColourKind::Float16,
        false,
        &drawn,
        &reader,
    ));
    assert!(cache.wins(
        &textures,
        true,
        0,
        &target,
        1,
        ColourKind::Float16,
        false,
        &drawn,
        &reader,
    ));
    let elsewhere = RttTarget {
        data_addr: target.data_addr + 0x10_0000,
        ..target
    };
    assert!(!cache.wins(
        &textures,
        false,
        0,
        &elsewhere,
        1,
        ColourKind::Float16,
        false,
        &drawn,
        &reader,
    ));
    // The same address at another extent is its own
    // spelling too: the window no longer fits.
    let narrower = RttTarget {
        width: 128,
        stride_px: 128,
        ..target
    };
    assert!(!cache.wins(
        &textures,
        false,
        0,
        &narrower,
        1,
        ColourKind::Float16,
        false,
        &drawn,
        &reader,
    ));
    assert_eq!(cache.judged(), 5);
}

/// Substitution's action memo holds the earlier answer
/// a binding set, never the self-window verdict: the
/// first reader takes the conversion, a reader over
/// the window takes its own attachment despite the
/// memo, and a later reader the pass wrote for does
/// too.
#[test]
fn substitute_action_memo_excludes_self_window_verdict() {
    const BASE: u32 = 0x8000_0000;
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = BASE + 360 * 4;
        tex.width = 360;
        tex.height = 408;
        tex.rgba = Texels::ready(vec![0; 16]);
        tex.base_format = 0x9a;
        tex.row_bytes = 720 * 4;
        tex.guest_bytes_unwritten = true;
        tex.gamma = false;
    }
    let reader = |x: f32| {
        let mut draw = bound.clone();
        let viewport = [x + 180.0, 180.0, 204.0, -204.0, 0.5, 0.5];
        draw.gxp.as_mut().expect("gxp").viewport = viewport;
        draw.viewport = viewport;
        draw
    };
    let mut scene = scene(vec![reader(0.0), reader(360.0), reader(0.0)]);
    scene.target = Some(RttTarget {
        data_addr: BASE,
        width: 720,
        height: 408,
        format: 0x4100_0000,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 720,
    });
    let mut slot = LiveColour::new(TargetSurface::from(scene.target.as_ref().expect("target")));
    slot.standing = true;
    let mut gpu = null_colour(720, 408).reference(0x4100_0000);
    gpu.kind = ColourKind::Float16;
    slot.gpu = Some(gpu);
    let (_, direct) = substitute_rendered(
        &scene,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("converted window must not materialise"),
        &mut |_| true,
        ConvertSupport {
            shader: true,
            float_shader: true,
            byte: true,
        },
        &[],
        &|_| Ok(None),
    )
    .expect("window substitution");
    let kinds: Vec<&str> = direct
        .iter()
        .map(|(_, _, _, bind)| match bind {
            SampleBind::Direct(_) => "direct",
            SampleBind::Convert(_) => "convert",
            SampleBind::Earlier => "earlier",
        })
        .collect();
    assert_eq!(kinds, ["convert", "earlier", "earlier"]);
}

/// The descriptor-row judgements walk rows a row at a
/// time and answer as the collected rows did: tight
/// rows only, pitch padding alone never, a pitch under
/// the tight row, and coverage a surface at a time.
#[test]
fn descriptor_row_judgements_match_collected_rows() {
    let descriptor = |addr: u32, width: u32, height: u32, row_bytes: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.base_format = 0x0c;
        tex.row_bytes = row_bytes;
        tex.clone()
    };
    let surface = |addr: u32, width: u32, height: u32, stride_px: u32| TargetSurface {
        addr,
        width,
        height,
        stride_px,
        format: 0,
        gamma: false,
    };
    // Brute force over both row lists, as collected.
    let brute = |tex: &GxmTexture, surface: &TargetSurface| {
        let desc: Vec<(u128, u128)> = (0..tex.height)
            .map(|y| {
                let start = tex.data_addr as u128 + y as u128 * tex.row_bytes as u128;
                (start, start + tex.width as u128 * 4)
            })
            .collect();
        let pitch = surface.stride_px.max(surface.width) as u128 * 4;
        (0..surface.height).any(|y| {
            let start = surface.addr as u128 + y as u128 * pitch;
            let end = start + surface.width as u128 * 4;
            desc.iter().any(|&(lo, hi)| start < hi && lo < end)
        })
    };
    for (tex, held) in [
        // The surface whole.
        (descriptor(0x1000, 8, 4, 32), surface(0x1000, 8, 4, 8)),
        // Pitch padding alone: the descriptor sits in
        // the padding of every row.
        (descriptor(0x1020, 8, 4, 64), surface(0x1000, 8, 4, 16)),
        // A descriptor pitch under its tight row.
        (descriptor(0x1000, 8, 4, 16), surface(0x1040, 8, 4, 8)),
        // Disjoint, before and after.
        (descriptor(0x1000, 8, 4, 32), surface(0x2000, 8, 4, 8)),
        (descriptor(0x2000, 8, 4, 32), surface(0x1000, 8, 4, 8)),
        // One row of overlap at the last row.
        (descriptor(0x1000, 8, 4, 32), surface(0x1060, 8, 4, 8)),
        // A zero pitch descriptor: every row one row.
        (descriptor(0x1000, 8, 4, 0), surface(0x1020, 8, 4, 8)),
    ] {
        assert_eq!(
            surface_tight_intersects_descriptor(&tex, &held),
            brute(&tex, &held),
            "tex {:#x} {}x{} row {} surface {:#x}",
            tex.data_addr,
            tex.width,
            tex.height,
            tex.row_bytes,
            held.addr,
        );
    }
    let tex = descriptor(0x1000, 8, 4, 64);
    assert!(descriptor_tight_intersects_range(&tex, 0x10c0, 32));
    assert!(!descriptor_tight_intersects_range(&tex, 0x1020, 32));
    assert!(!descriptor_tight_intersects_range(&tex, 0, 32));
    assert!(descriptor_range_covered_by_surfaces(
        &tex,
        &[surface(0x1000, 16, 4, 16)],
        0x1000,
        256,
    ));
    assert!(!descriptor_range_covered_by_surfaces(
        &tex,
        &[surface(0x1000, 16, 2, 16)],
        0x1000,
        256,
    ));
    // Nothing of the descriptor in range is covered.
    assert!(descriptor_range_covered_by_surfaces(
        &tex,
        &[],
        0x2000,
        256,
    ));
}
