use super::*;

/// Seven live surfaces a window judgement stands
/// against, the first at the measured shape's base.
fn window_verdict_live(format: u32, kind: ColourKind) -> Vec<LiveColour> {
    (0..7u32)
        .map(|at| {
            let mut slot = LiveColour::new(TargetSurface {
                addr: 0x8000_0000 + at * 0x20_0000,
                width: 64,
                height: 64,
                stride_px: 64,
                format,
                gamma: false,
            });
            let mut gpu = null_colour(64, 64).reference(format);
            gpu.kind = kind;
            slot.gpu = Some(gpu);
            slot
        })
        .collect()
}

/// Seven earlier planes clear of the window shape.
fn window_verdict_planes() -> Vec<EarlierPlane> {
    (0..7u32)
        .map(|at| EarlierPlane {
            ranges: [
                (0x8100_0000 + at * 0x20_0000, 64 * 64 * 4),
                (0x8110_0000 + at * 0x20_0000, 64 * 64),
            ],
            depth_addr: 0x8100_0000 + at * 0x20_0000,
            stencil_addr: 0x8110_0000 + at * 0x20_0000,
            width: 64,
            height: 64,
            scale_x: 1,
            scale_y: 1,
            colour_addr: 0,
            live_after: 0,
        })
        .collect()
}

/// The measured clone shape's windows: 296 draws
/// naming 32 captured raw64 windows in both stages,
/// over seven live surfaces and seven earlier planes.
fn window_verdict_shape() -> (RenderScene, Vec<LiveColour>, Vec<EarlierPlane>) {
    let windows: Vec<Arc<[u8]>> = (0..32).map(|_| vec![9u8; 64 * 64 * 8].into()).collect();
    let draws: Vec<GxmDraw> = (0..296)
        .map(|at| {
            let mut bound = draw([1.0, 0.0, 0.0, 1.0]);
            let gxp = bound.gxp.as_mut().expect("gxp");
            gxp.mem_windows = vec![(0x8000_0000, windows[at % 32].clone())];
            gxp.frag_mem_windows = vec![(0x8000_0000, windows[at % 32].clone())];
            bound
        })
        .collect();
    (
        scene(draws),
        window_verdict_live(0x0100_0000, ColourKind::Raw64),
        window_verdict_planes(),
    )
}

/// One captured window, one judgement a scene: 296
/// draws naming 32 captured raw64 windows in both
/// stages judge 32 windows whole, not 592, and every
/// repeat answers from the verdict the first spelling
/// earned. The verdict's own semantics stand whole: a
/// set no copy aligns withdraws a GPU fill to the CPU
/// fill, or to the refusal where a non-raw64 surface
/// stands under it; a weak first spelling keeps the
/// weaker verdict under a later aligned set; a window
/// touching nothing stays untouched.
#[test]
fn substitute_window_verdict_answers_repeats() {
    const BASE: u32 = 0x8000_0000;
    const BYTES: usize = 64 * 64 * 8;
    let live = window_verdict_live;
    let planes = window_verdict_planes();
    let judge = |scene: &RenderScene, live: &[LiveColour], planes: &[EarlierPlane]| {
        reset_window_judged();
        let mut claimed = ClaimedStats::default();
        let judged = judge_substitute_windows(
            scene,
            live,
            planes,
            &colour_surface_overlaps,
            &mut claimed,
        );
        (judged, claimed.split.window_fills, window_judged_count())
    };
    let windowed = |sets: Vec<Vec<(u32, Arc<[u8]>)>>| {
        scene(
            sets.into_iter()
                .map(|set| {
                    let mut bound = draw([1.0, 0.0, 0.0, 1.0]);
                    bound.gxp.as_mut().expect("gxp").mem_windows = set;
                    bound
                })
                .collect(),
        )
    };
    let (shape, shape_live, shape_planes) = window_verdict_shape();
    let (judged, fills, count) = judge(&shape, &shape_live, &shape_planes);
    let (window_fills, clone_forced) = judged.expect("window shape judges");
    assert_eq!(window_fills.len(), 32, "one fill a captured window");
    assert_eq!(fills, 32, "one counted fill a captured window");
    assert!(!clone_forced, "GPU fills force no clone");
    assert_eq!(count, 32, "one judgement a captured window, not 592");

    // Withdraw: an aligned set fills on the GPU, a set
    // naming an unaligned window beside the same
    // captured window withdraws it to the raw64 CPU
    // fill, and a later aligned set does not refill it.
    let captured: Arc<[u8]> = vec![9u8; BYTES].into();
    let stray: Arc<[u8]> = vec![9u8; 64].into();
    let aligned = vec![(BASE, captured.clone())];
    let unaligned = vec![(BASE, captured.clone()), (BASE + 0xE0_0002, stray.clone())];
    let (judged, fills, count) = judge(
        &windowed(vec![aligned.clone(), unaligned.clone(), aligned.clone()]),
        &live(0x0100_0000, ColourKind::Raw64),
        &planes,
    );
    let (window_fills, clone_forced) = judged.expect("withdraw judges");
    assert!(window_fills.is_empty(), "the fill leaves whole");
    assert_eq!(fills, 0, "the withdrawn fill is uncounted");
    assert!(clone_forced, "the raw64 CPU fill forces its clone");
    assert_eq!(count, 2, "the captured and stray windows, judged once each");

    // Weak first: the unaligned set answers first and
    // the aligned set behind it earns no GPU fill.
    let (judged, fills, count) = judge(
        &windowed(vec![unaligned, aligned]),
        &live(0x0100_0000, ColourKind::Raw64),
        &planes,
    );
    let (window_fills, clone_forced) = judged.expect("weak first judges");
    assert!(window_fills.is_empty(), "the weaker verdict stands whole");
    assert_eq!(fills, 0);
    assert!(clone_forced);
    assert_eq!(count, 2, "the captured and stray windows, judged once each");

    // Withdraw over a non-raw64 identity surface
    // refuses, as the unaligned spelling always did.
    let captured: Arc<[u8]> = vec![9u8; 64 * 64 * 4].into();
    let aligned = vec![(BASE, captured.clone())];
    let unaligned = vec![(BASE, captured), (BASE + 0xE0_0002, stray)];
    let (judged, _, count) = judge(
        &windowed(vec![aligned, unaligned]),
        &live(0, ColourKind::Unorm8),
        &planes,
    );
    assert!(judged.is_err(), "withdrawn over colour refuses whole");
    assert_eq!(count, 1, "the refusal answers before the stray is judged");

    // Untouched repeats stay untouched: no fill, no
    // clone, one judgement however many draws name it.
    let captured: Arc<[u8]> = vec![9u8; 64].into();
    let far = vec![(BASE + 0xE0_0000, captured)];
    let (judged, fills, count) = judge(
        &windowed(vec![far.clone(), far.clone(), far]),
        &live(0x0100_0000, ColourKind::Raw64),
        &planes,
    );
    let (window_fills, clone_forced) = judged.expect("untouched judges");
    assert!(window_fills.is_empty() && !clone_forced && fills == 0);
    assert_eq!(count, 1, "one judgement for three untouched spellings");
}

/// Ignored: a bench, run explicitly. The window
/// judgement at the measured clone shape: 296 draws
/// naming 32 captured raw64 windows in both stages
/// over seven live surfaces and seven earlier planes,
/// judged fresh a spelling as the verdict list was
/// consulted only behind the depth scan, the touching
/// list and the copy spelling, against the verdict
/// answering repeats first. The old arm spells those
/// three a spelling and discards a repeat's copies;
/// the new arm is the production judgement. Median a
/// scene.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_substitute_window_verdict_repeats() {
    let (shape, live, planes) = window_verdict_shape();
    let old = || {
        let mut verdicts: Vec<(usize, u32, bool)> = Vec::new();
        let mut fills = 0usize;
        let mut judged = 0usize;
        for draw in shape.draws.iter().filter_map(|draw| draw.gxp.as_ref()) {
            for set in [&draw.mem_windows, &draw.frag_mem_windows] {
                let set_aligned = set.iter().all(|window| window.0 % 4 == 0);
                for window in set {
                    judged += 1;
                    let depth_overlap = planes.iter().any(|plane| {
                        plane
                            .ranges
                            .iter()
                            .any(|&(addr, bytes)| window_overlaps(window, addr, bytes))
                    });
                    let touching: Vec<usize> = live
                        .iter()
                        .enumerate()
                        .filter(|(_, slot)| {
                            colour_surface_overlaps(
                                window.0,
                                window.1.len() as u64,
                                &slot.surface,
                            )
                        })
                        .map(|(index, _)| index)
                        .collect();
                    let gpu_fill = if depth_overlap || touching.is_empty() || !set_aligned {
                        None
                    } else {
                        let mut copies = Vec::new();
                        let mut spelled = true;
                        for &index in &touching {
                            let slot = &live[index];
                            match (slot.standing, slot.gpu) {
                                (true, Some(source)) => {
                                    match window_fill_copies(window, &slot.surface, source) {
                                        Some(mut part) => copies.append(&mut part),
                                        None => spelled = false,
                                    }
                                }
                                _ => spelled = false,
                            }
                            if !spelled {
                                break;
                            }
                        }
                        spelled.then_some(copies)
                    };
                    let key = (Arc::as_ptr(&window.1) as *const u8 as usize, window.0);
                    let held = verdicts
                        .iter()
                        .find(|held| held.0 == key.0 && held.1 == key.1)
                        .map(|held| held.2);
                    if gpu_fill.is_some() && held != Some(false) && held.is_none() {
                        verdicts.push((key.0, key.1, true));
                        fills += 1;
                    }
                }
            }
        }
        (fills, judged)
    };
    let new = || {
        reset_window_judged();
        let mut claimed = ClaimedStats::default();
        let (fills, clone_forced) = judge_substitute_windows(
            &shape,
            &live,
            &planes,
            &colour_surface_overlaps,
            &mut claimed,
        )
        .expect("window shape judges");
        assert!(!clone_forced);
        (fills.len(), window_judged_count())
    };
    assert_eq!(old(), (32, 592), "a judgement a spelling, old");
    assert_eq!(new(), (32, 32), "a judgement a captured window, new");
    for (name, run) in [("old", &old as &dyn Fn() -> (usize, usize)), ("new", &new)] {
        let mut ms = Vec::new();
        for _ in 0..401 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench substitute window verdict {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// An identity spelling's verdict stands in the
/// spelling list, which answers every repeat before
/// the overlay and convert maps are probed, and its
/// key's identity bit keeps a non-identity probe from
/// ever naming its entries: those maps serve
/// non-identity spellings alone, so an identity
/// spelling spells no key for them, probes neither
/// and inserts into neither.
#[test]
fn identity_spelling_never_touches_overlay_or_convert_maps() {
    let draw = textured_draw(2, 0.0, 1.0);
    let tex = &draw.gxp.as_ref().expect("gxp").textures[0].tex;
    assert!(SubstituteMemo::spelling_key(tex).is_some(), "identity");
    let mut memo = SubstituteMemo::default();
    reset_map_touches();
    memo.insert_overlay(false, tex, Texels::ready(vec![0; 16]));
    memo.insert_convert(false, tex, SampleBind::Earlier);
    assert!(memo.overlay(tex).is_none(), "no overlay entry held");
    assert!(memo.convert(tex).is_none(), "no convert entry held");
    assert_eq!(map_touch_count(), 0, "no key spelled for either map");
    assert!(memo.overlay.is_empty() && memo.convert.is_empty());
}

/// Ignored: a bench, run explicitly. The overlay and
/// convert map touches at the phone chain's bound
/// count: 65 distinct identity judgements, each
/// probing both maps live and retained and inserting
/// its success, against the spelling list answering
/// repeats and neither map touched. The old arm
/// spells and hashes 65 * 5 keys a chain, the new
/// arm none. Median a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_identity_spelling_map_touches_bound() {
    let draw = textured_draw(2, 0.0, 1.0);
    let base = draw.gxp.as_ref().expect("gxp").textures[0].tex.clone();
    let texes: Vec<GxmTexture> = (0..65)
        .map(|at| {
            let mut tex = base.clone();
            tex.data_addr = 0x2000 + at * 0x1000;
            tex
        })
        .collect();
    let old = || {
        let overlay: vitars_platform::fasthash::FxHashMap<OverlayKey, u32> = Default::default();
        let mut convert: vitars_platform::fasthash::FxHashMap<OverlayKey, u32> = Default::default();
        let mut touches = 0usize;
        for tex in &texes {
            touches += overlay.contains_key(&overlay_key(false, tex)) as usize + 1;
            touches += overlay.contains_key(&overlay_key(true, tex)) as usize + 1;
            touches += convert.contains_key(&overlay_key(false, tex)) as usize + 1;
            touches += convert.contains_key(&overlay_key(true, tex)) as usize + 1;
            convert.insert(overlay_key(false, tex), 1);
            touches += 1;
        }
        std::hint::black_box((&overlay, &convert));
        touches
    };
    let new = || {
        let mut memo = SubstituteMemo::default();
        reset_map_touches();
        for tex in &texes {
            std::hint::black_box(memo.overlay(tex));
            std::hint::black_box(memo.convert(tex));
            memo.insert_convert(false, tex, SampleBind::Earlier);
        }
        map_touch_count()
    };
    assert_eq!(old(), 65 * 5, "five keys spelled a judgement, old");
    assert_eq!(new(), 0, "no key spelled a judgement, new");
    for (name, run) in [("old", &old as &dyn Fn() -> usize), ("new", &new)] {
        let mut ms = Vec::new();
        for _ in 0..401 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench identity spelling map touches {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// The measured steady chain's shape, spelled with the
/// test helpers: eight 720x408 float passes, 37 draws
/// each (296 whole), the reader passes binding an early
/// G-buffer surface exactly or as a translated window
/// 123 times over 32 distinct binding sets, and every
/// other draw binding a window of its own target the
/// left-half viewport neither wrote nor covers, so the
/// self-window judgement runs whole and wins nowhere.
/// Ignored: a bench, run explicitly in the debug
/// profile the 561-draw bench runs in, median of
/// substitution a chain: the one steady-state scan,
/// there being no shape preflight beside it. The
/// counters pin the chain the timing names.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_measured_chain_substitute() {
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

    // One chain: substitution a scene over the standing
    // surfaces before it, GPU-resident as the chain
    // holds them, its claimed counters summed.
    // Returns (substitute, stats, direct kinds).
    let run = |scenes: &[RenderScene]| {
        let mut self_specs = SelfWindowSpecCache::default();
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
        reset_judged();
        reset_wins_probes();
        let substitute_started = std::time::Instant::now();
        let mut kinds = [0u64; 3];
        let mut stats = ClaimedStats::default();
        for scene_at in 0..scenes.len() {
            let (scene_out, direct, _, claimed) = substitute_rendered_with_specs(
                &scenes[scene_at],
                &mut live[..scene_at],
                &mut retained,
                &|_| panic!("bench chain must not materialise"),
                &mut |_| true,
                ConvertSupport {
                    shader: true,
                    float_shader: true,
                    byte: true,
                    byte_lane: true,
                    byte_word_snorm: true,
                    byte_word_float: true,
                    byte_float32: true,
                    byte_decode: false,
                    byte_decode_range: 0,
                    byte_encode: false,
                    byte_encode_raw: false,
                    raw_seed: false,
                    mip_unorm: true,
                    mip_srgb: true,
                    mip_half: true,
                },
                &[],
                &[],
                &|_| Ok(None),
                &mut |_, _| None,
                &mut |_| false,
                &mut |_| false,
                &mut self_specs,
            )
            .expect("bench substitute");
            stats.add(claimed);
            assert!(matches!(scene_out, std::borrow::Cow::Borrowed(_)));
            for held in &direct {
                kinds[match &held.bind {
                    SampleBind::Direct(_) => 0,
                    SampleBind::Convert(_) => 1,
                    SampleBind::Earlier => 2,
                }] += 1;
            }
        }
        (
            substitute_started.elapsed(),
            stats,
            kinds,
            judged_count(),
            wins_probe_count(),
        )
    };
    for _ in 0..5 {
        std::hint::black_box(run(&scenes));
    }
    let mut substitute_ms = Vec::new();
    let mut judged = 0;
    let mut wins_probes = 0;
    for _ in 0..101 {
        let (substitute, stats, kinds, judged_now, wins_now) = run(&scenes);
        judged = judged_now;
        wins_probes = wins_now;
        assert_eq!(
            stats,
            ClaimedStats {
                claimed_bindings: 123,
                distinct_claimed: 32,
                ..Default::default()
            }
        );
        assert_eq!(kinds, [71, 52, 0], "direct, convert, earlier binds");
        substitute_ms.push(substitute.as_secs_f64() * 1000.0);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "bench measured chain: substitute median {:.3}ms judged {} wins-probes {}",
        median(&mut substitute_ms),
        judged,
        wins_probes,
    );
}

/// The measured chain's clone shape: 296 draws over 32
/// binding sets of four bindings, one CPU action a draw
/// forcing the scene clone. Returns the scene and the
/// actions the scan would have earned it.
fn clone_sharing_shape() -> (RenderScene, Vec<(usize, bool, usize, SubstituteAction)>) {
    let sets: Vec<GxmDraw> = (0..32)
        .map(|set| {
            let mut bound = textured_draw(2, 0.0, 1.0);
            let gxp = bound.gxp.as_mut().expect("gxp");
            gxp.viewport = [360.0, 360.0, 204.0, -204.0, 0.5, 0.5];
            bound.viewport = gxp.viewport;
            let one = gxp.textures[0].clone();
            gxp.textures = (0..4)
                .map(|unit| {
                    let mut held = one.clone();
                    held.unit = unit;
                    held.tex.data_addr = 0x8000_0000 + set * 0x1_0000 + u32::from(unit) * 0x1000;
                    held.tex.guest_bytes_unwritten = true;
                    held
                })
                .collect::<Vec<_>>()
                .into();
            bound
        })
        .collect();
    let draws: Vec<GxmDraw> = (0..296).map(|at| sets[at % 32].clone()).collect();
    let mut scene = scene(draws);
    scene.target = Some(RttTarget {
        data_addr: 0x9000_0000,
        width: 720,
        height: 408,
        format: 0x4100_0000,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 720,
    });
    let bytes = Texels::ready(vec![9; 16]);
    let actions = (0..296)
        .flat_map(|at| {
            [
                (at, false, 0, SubstituteAction::Cpu(bytes.clone())),
                (at, false, 1, SubstituteAction::Leave),
            ]
        })
        .collect();
    (scene, actions)
}

fn apply_clone_shape(
    scene: &RenderScene,
    actions: Vec<(usize, bool, usize, SubstituteAction)>,
) -> (std::borrow::Cow<'_, RenderScene>, ClaimedStats) {
    let (out, _, _, claimed) = apply_substitute_clone(
        scene,
        &mut [],
        &[],
        ConvertSupport::default(),
        &|_| panic!("clone shape must not materialise"),
        &colour_surface_overlaps,
        actions,
        Vec::new(),
        Vec::new(),
        ClaimedStats::default(),
    )
    .expect("clone shape applies");
    (out, claimed)
}

/// Draws sharing one binding set and earning one verdict
/// share the mutated list the clone builds for it, and a
/// list no action mutates keeps the captured Arc whole:
/// cloning either a draw pays the binding list 296 times
/// for 32 verdicts.
#[test]
fn substitute_clone_shares_mutated_binding_lists() {
    let (scene, actions) = clone_sharing_shape();
    let original_vertex = scene.draws[0]
        .gxp
        .as_ref()
        .expect("gxp")
        .vertex_textures
        .clone();
    let (out, claimed) = apply_clone_shape(&scene, actions);
    let first = &out.draws[0].gxp.as_ref().expect("gxp").textures;
    let repeat = &out.draws[32].gxp.as_ref().expect("gxp").textures;
    assert!(
        Arc::ptr_eq(first, repeat),
        "one set, one verdict, one mutated list"
    );
    assert!(Arc::ptr_eq(
        &out.draws[0].gxp.as_ref().expect("gxp").vertex_textures,
        &original_vertex
    ));
    assert!(!first[0].tex.guest_bytes_unwritten);
    assert_eq!(first[0].tex.rgba.resident_bytes(), Some(&[9; 16][..]));
    assert_eq!(claimed.split.clone_draws, 296);
    assert_eq!(claimed.split.clone_lists, 32);
}

/// Ignored: a bench, run explicitly. Median clone a
/// 296-draw scene over 32 binding sets, one CPU action
/// a draw.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_substitute_clone_sharing() {
    let (scene, _) = clone_sharing_shape();
    let mut clone_ms = Vec::new();
    for _ in 0..101 {
        let bytes = Texels::ready(vec![9; 16]);
        let actions = (0..296)
            .flat_map(|at| {
                [
                    (at, false, 0, SubstituteAction::Cpu(bytes.clone())),
                    (at, false, 1, SubstituteAction::Leave),
                ]
            })
            .collect();
        let started = std::time::Instant::now();
        let (out, _) = apply_clone_shape(&scene, actions);
        clone_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        std::hint::black_box(out.draws.len());
    }
    clone_ms.sort_by(f64::total_cmp);
    eprintln!(
        "bench substitute clone: median {:.3}ms",
        clone_ms[clone_ms.len() / 2]
    );
}

/// The clone's raw64 window shape: 296 draws naming 32
/// captured windows of a standing 64x64 raw64 surface in
/// both stages, as the snapshot cache hands one window
/// allocation to every draw naming it unchanged. The
/// surface's CPU bytes stand materialised, so the refill
/// alone is priced. Returns the scene and its live slot.
fn raw64_window_clone_shape() -> (RenderScene, Vec<LiveColour>) {
    const BASE: u32 = 0x8000_0000;
    const BYTES: usize = 64 * 64 * 8;
    let readback: Vec<u8> = (0..BYTES).map(|at| (at % 251) as u8).collect();
    let mut slot = LiveColour::new(TargetSurface {
        addr: BASE,
        width: 64,
        height: 64,
        stride_px: 64,
        // F16F16F16F16, a raw64 colour format.
        format: 0x0100_0000,
        gamma: false,
    });
    slot.cpu = Some(readback.into());
    let windows: Vec<Arc<[u8]>> = (0..32).map(|_| vec![9u8; BYTES].into()).collect();
    let draws: Vec<GxmDraw> = (0..296)
        .map(|at| {
            let mut bound = draw([1.0, 0.0, 0.0, 1.0]);
            let gxp = bound.gxp.as_mut().expect("gxp");
            gxp.mem_windows = vec![(BASE, windows[at % 32].clone())];
            gxp.frag_mem_windows = vec![(BASE, windows[at % 32].clone())];
            bound
        })
        .collect();
    (scene(draws), vec![slot])
}

fn apply_raw64_window_shape<'a>(
    scene: &'a RenderScene,
    live: &mut [LiveColour],
) -> (std::borrow::Cow<'a, RenderScene>, ClaimedStats) {
    let (out, _, _, claimed) = apply_substitute_clone(
        scene,
        live,
        &[0],
        ConvertSupport::default(),
        &|_| panic!("raw64 window shape must not materialise"),
        &colour_surface_overlaps,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        ClaimedStats::default(),
    )
    .expect("raw64 window shape applies");
    (out, claimed)
}

/// Draws naming one captured raw64 window at one address
/// share its refill whole, both stages included: the
/// refill is a function of the captured allocation, the
/// address and the standing surfaces, all one across
/// those draws, so rebuilding it a draw pays the window
/// bytes 592 times for 32 refills. The same allocation
/// at another address is another refill, its bytes
/// shifted by the address.
#[test]
fn substitute_clone_shares_raw64_window_refills() {
    let (scene, mut live) = raw64_window_clone_shape();
    let (out, claimed) = apply_raw64_window_shape(&scene, &mut live);
    let window = |at: usize, frag: bool| {
        let gxp = out.draws[at].gxp.as_ref().expect("gxp");
        if frag {
            &gxp.frag_mem_windows[0].1
        } else {
            &gxp.mem_windows[0].1
        }
    };
    assert!(
        Arc::ptr_eq(window(0, false), window(0, true)),
        "both stages share one refill"
    );
    assert!(
        Arc::ptr_eq(window(0, false), window(32, false)),
        "one captured window, one refill"
    );
    assert!(
        !Arc::ptr_eq(window(0, false), window(1, false)),
        "distinct captured windows keep distinct refills"
    );
    // The refill lands the surface's bytes whole, as the
    // unshared fill spelled them.
    let readback: Vec<u8> = (0..64 * 64 * 8).map(|at| (at % 251) as u8).collect();
    assert_eq!(&window(0, false)[..], &readback[..]);
    assert_eq!(claimed.split.clone_draws, 296);
    assert_eq!(claimed.split.clone_windows, 32);

    // The same allocation at another address refills
    // apart: its first bytes are the surface's at that
    // offset, not the first spelling's.
    let (mut shifted, mut live) = raw64_window_clone_shape();
    shifted.draws.truncate(1);
    let gxp = shifted.draws[0].gxp.as_mut().expect("gxp");
    gxp.frag_mem_windows[0].0 += 16;
    let (out, claimed) = apply_raw64_window_shape(&shifted, &mut live);
    let gxp = out.draws[0].gxp.as_ref().expect("gxp");
    assert!(!Arc::ptr_eq(
        &gxp.mem_windows[0].1,
        &gxp.frag_mem_windows[0].1
    ));
    assert_eq!(&gxp.frag_mem_windows[0].1[..16], &readback[16..32]);
    assert_eq!(claimed.split.clone_windows, 2);
}

/// Ignored: a bench, run explicitly. Median clone a
/// 296-draw scene naming 32 raw64 windows in both
/// stages over a standing raw64 surface.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_substitute_clone_raw64_windows() {
    let (scene, mut live) = raw64_window_clone_shape();
    let mut clone_ms = Vec::new();
    let mut clone_windows = 0;
    for _ in 0..31 {
        let started = std::time::Instant::now();
        let (out, claimed) = apply_raw64_window_shape(&scene, &mut live);
        clone_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        clone_windows = claimed.split.clone_windows;
        std::hint::black_box(out.draws.len());
    }
    clone_ms.sort_by(f64::total_cmp);
    eprintln!(
        "bench substitute clone raw64 windows: median {:.3}ms clone-windows {}",
        clone_ms[clone_ms.len() / 2],
        clone_windows
    );
}

/// The raw64 refill against its byte oracle: every
/// geometry, window placement and readback length here
/// lands exactly the bytes the per-byte spelling lands,
/// pitch padding and bytes past the surface keeping the
/// captured bytes, a short readback filling only its
/// prefix, and the touched verdict matching whole,
/// padding-only and zero-address windows included.
#[test]
fn raw64_window_refill_matches_byte_oracle() {
    const BASE: u32 = 0x8000_0000;
    // The oracle: guest byte for guest byte, as the fill
    // spelled it before row spans copied it.
    let oracle = |addr: u32,
                  captured: &[u8],
                  base: u32,
                  width: u32,
                  height: u32,
                  stride_px: u32,
                  readback: &[u8]|
     -> (bool, Vec<u8>) {
        let pitch = u64::from(stride_px.max(width)) * 8;
        let surface = pitch.saturating_mul(u64::from(height));
        let overlaps = addr != 0
            && base != 0
            && u64::from(addr) < u64::from(base).saturating_add(surface)
            && u64::from(base) < u64::from(addr).saturating_add(captured.len() as u64);
        if !overlaps {
            return (false, captured.to_vec());
        }
        let mut bytes = captured.to_vec();
        for (i, byte) in bytes.iter_mut().enumerate() {
            let guest = u64::from(addr) + i as u64;
            if guest < u64::from(base) {
                continue;
            }
            let offset = guest - u64::from(base);
            let (row, col) = (offset / pitch.max(1), offset % pitch.max(1));
            if row >= u64::from(height) || col >= u64::from(width) * 8 {
                continue;
            }
            if let Some(value) = readback.get((row * u64::from(width) * 8 + col) as usize) {
                *byte = *value;
            }
        }
        (true, bytes)
    };
    let check = |addr: u32, len: usize, base: u32, width: u32, height: u32, stride: u32, read: usize| {
        let captured: Vec<u8> = (0..len).map(|at| ((at * 37 + 11) % 251) as u8).collect();
        let readback: Vec<u8> = (0..read).map(|at| ((at * 91 + 7) % 241) as u8).collect();
        let (touched, want) = oracle(addr, &captured, base, width, height, stride, &readback);
        let mut window = (addr, Arc::<[u8]>::from(captured.as_slice()));
        let held = window.1.clone();
        assert_eq!(
            fill_window_from_raw(&mut window, base, width, height, stride, &readback),
            touched,
            "verdict addr {addr:#x} len {len} base {base:#x} {width}x{height} stride {stride} read {read}"
        );
        assert_eq!(
            &window.1[..],
            &want[..],
            "bytes addr {addr:#x} len {len} base {base:#x} {width}x{height} stride {stride} read {read}"
        );
        assert_eq!(
            Arc::ptr_eq(&window.1, &held),
            !touched,
            "allocation addr {addr:#x} len {len} base {base:#x} {width}x{height} stride {stride} read {read}"
        );
    };
    for (width, height, stride) in [
        (16, 9, 20),
        (16, 9, 16),
        (3, 5, 2),
        (1, 1, 1),
        (0, 4, 4),
        (4, 0, 4),
        (5, 3, 5),
    ] {
        let pitch = u64::from(stride.max(width)) * 8;
        let tight = u64::from(width) * 8;
        let surface = pitch * u64::from(height);
        for offset in [
            -37i64,
            -1,
            0,
            7,
            tight as i64 - 3,
            pitch as i64 - 2,
            pitch as i64 + 5,
            surface as i64 - 3,
            surface as i64,
            surface as i64 + 10,
        ] {
            for len in [0usize, 1, 17, (pitch * 2 + 13) as usize, (surface + 64) as usize] {
                for read in [
                    0usize,
                    1,
                    (tight / 2) as usize,
                    (tight * u64::from(height)).saturating_sub(1) as usize,
                    (tight * u64::from(height)) as usize,
                    (tight * u64::from(height) + 31) as usize,
                ] {
                    check(
                        (i64::from(BASE) + offset) as u32,
                        len,
                        BASE,
                        width,
                        height,
                        stride,
                        read,
                    );
                }
            }
        }
    }
    // A zero guest address on either side touches nothing.
    check(0, 64, BASE, 4, 4, 4, 128);
    check(BASE, 64, 0, 4, 4, 4, 128);
}

/// Ignored: a bench, run explicitly. Median raw64
/// refill, the captured clone included as production
/// pays it: a whole tight 720x408 surface, the same
/// surface at a padded pitch under a window shifted off
/// its rows, and the 32 shared 64x64 refills the clone
/// bench above still builds.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_raw64_window_refill() {
    const BASE: u32 = 0x8000_0000;
    // Prime the allocator at the shapes' size first: the
    // first large refill otherwise pays heap growth its
    // successors do not, whatever shape runs first.
    for _ in 0..8 {
        let warm = vec![9u8; 736 * 408 * 8 + 58];
        std::hint::black_box(&warm);
    }
    let shapes: [(&str, u32, usize, u32, u32, u32, usize); 3] = [
        ("tight-720x408", BASE, 720 * 408 * 8, 720, 408, 720, 1),
        (
            "padded-720x408",
            BASE - 29,
            736 * 408 * 8 + 58,
            720,
            408,
            736,
            1,
        ),
        ("shared-32x64x64", BASE, 64 * 64 * 8, 64, 64, 64, 32),
    ];
    for (name, addr, len, width, height, stride, refills) in shapes {
        let captured: Arc<[u8]> = vec![9u8; len].into();
        let readback: Vec<u8> = (0..width as usize * height as usize * 8)
            .map(|at| (at % 251) as u8)
            .collect();
        let mut refill_ms = Vec::new();
        for rep in 0..34 {
            let started = std::time::Instant::now();
            let mut landed = 0usize;
            for _ in 0..refills {
                let mut window = (addr, captured.clone());
                assert!(fill_window_from_raw(
                    &mut window, BASE, width, height, stride, &readback
                ));
                landed += window.1.len();
                std::hint::black_box(&window.1);
            }
            if rep >= 3 {
                refill_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            std::hint::black_box(landed);
        }
        refill_ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench raw64 window refill {name}: median {:.3}ms",
            refill_ms[refill_ms.len() / 2]
        );
    }
}

/// One float surface and a descriptor naming a window
/// of it, for the overlay reconstruction shapes below.
fn overlay_window_shape(
    x: u32,
    y: u32,
    width: u32,
    height: u32,
) -> (GxmTexture, TargetSurface, Vec<u8>) {
    const BASE: u32 = 0x8000_0000;
    let surface = TargetSurface {
        addr: BASE,
        width: 720,
        height: 408,
        stride_px: 720,
        format: 0x4100_0000,
        gamma: false,
    };
    let readback: Vec<u8> = (0..720usize * 408 * 8)
        .map(|at| ((at / 2) % 251) as u8)
        .collect();
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = BASE + (y * 720 + x) * 4;
    tex.width = width;
    tex.height = height;
    tex.base_format = 0x9a;
    tex.row_bytes = 720 * 4;
    tex.guest_bytes_unwritten = true;
    tex.gamma = false;
    (tex.clone(), surface, readback)
}

/// A window reconstruction spells the same texels the
/// whole-surface reconstruction spells at that window,
/// at every placement swept, edges and odd offsets
/// included: the paint may encode only the spans the
/// descriptor's rows touch, never different bytes.
#[test]
fn overlay_window_reconstruction_matches_the_whole_surface() {
    let (whole_tex, surface, readback) = overlay_window_shape(0, 0, 720, 408);
    let whole = overlay_sample_bytes(&whole_tex, &[(surface, &readback)])
        .expect("whole surface exact");
    for (x, y, width, height) in [
        (0, 0, 720, 408),
        (64, 102, 360, 204),
        (65, 103, 63, 61),
        (656, 344, 64, 64),
        (1, 1, 1, 1),
        (719, 407, 1, 1),
        (0, 200, 720, 8),
        (300, 0, 8, 408),
    ] {
        let (tex, surface, readback) = overlay_window_shape(x, y, width, height);
        let bytes = overlay_sample_bytes(&tex, &[(surface, &readback)])
            .expect("window exact");
        let seam = bytes.len() / (width as usize * height as usize);
        for row in 0..height as usize {
            let src = ((y as usize + row) * 720 + x as usize) * seam;
            let dst = row * width as usize * seam;
            assert_eq!(
                &bytes[dst..dst + width as usize * seam],
                &whole[src..src + width as usize * seam],
                "window {x},{y} {width}x{height} row {row}"
            );
        }
    }
}

/// Ignored: a bench, run explicitly. Median overlay
/// reconstruction of a window of one 720x408 float
/// surface, the whole surface, and a two-surface
/// overlay spelling it whole.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_overlay_window_reconstruction() {
    let shapes: [(&str, u32, u32, u32, u32, bool); 4] = [
        ("window-360x204", 64, 102, 360, 204, false),
        ("window-64x64", 656, 344, 64, 64, false),
        ("whole-720x408", 0, 0, 720, 408, false),
        ("overlay-720x408", 0, 0, 720, 408, true),
    ];
    for (name, x, y, width, height, overlay) in shapes {
        let (tex, surface, readback) = overlay_window_shape(x, y, width, height);
        let later = TargetSurface {
            width: 360,
            ..surface
        };
        let later_bytes = vec![7u8; 360 * 408 * 8];
        let run = || {
            if overlay {
                overlay_sample_bytes(
                    &tex,
                    &[(surface, &readback), (later, &later_bytes)],
                )
            } else {
                overlay_sample_bytes(&tex, &[(surface, &readback)])
            }
            .expect("bench shape exact")
        };
        for _ in 0..5 {
            std::hint::black_box(run());
        }
        let mut times = Vec::new();
        for _ in 0..31 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "bench overlay reconstruction {name}: median {:.3}ms",
            times[times.len() / 2]
        );
    }
}

/// The row-judged float encode and packed-float decode
/// spell the texel spellings whole: every float base
/// at both selectors over structured halves - zero,
/// subnormal, unit, saturation, negative and
/// non-finite lanes in every position - and every
/// packed descriptor base at both selectors over
/// structured guest words.
#[test]
fn overlay_float_rows_match_the_texel_spellings() {
    use super::guest_row_decode::decode_guest_rows;
    let lanes = [
        0x0000u16, 0x0001, 0x03ff, 0x0400, 0x3555, 0x3c00, 0x3c01, 0x4000, 0x7bff, 0x7c00,
        0x7e00, 0x8000, 0xbc00, 0xfc00, 0xfe00,
    ];
    let mut readback = Vec::new();
    for at in 0..lanes.len() {
        for shift in 0..4 {
            readback.extend_from_slice(&lanes[(at + shift) % lanes.len()].to_le_bytes());
        }
    }
    for base in [
        0xF000_0000u32,
        0x0080_0000,
        0x1080_0000,
        0x2100_0000,
        0x3100_0000,
        0x4100_0000,
    ] {
        for sel in [0u32, 1] {
            let format = base | (sel << 20);
            let guest_bpp = guest_bytes_per_pixel(format).expect("float guest width");
            let mut rows = vec![0u8; lanes.len() * guest_bpp];
            encode_guest_texels(
                ColourKind::Float16,
                format,
                guest_bpp,
                &readback,
                &mut rows,
            );
            let mut texels = vec![0u8; lanes.len() * guest_bpp];
            for (px, dst) in readback
                .chunks_exact(8)
                .zip(texels.chunks_exact_mut(guest_bpp))
            {
                encode_texel(ColourKind::Float16, format, px, dst);
            }
            assert_eq!(rows, texels, "encode base {base:#x} sel {sel}");
        }
    }
    let words = [
        0x0000_0000u32,
        0x0000_0001,
        0x3ff0_03ff,
        0x7c00_7c00,
        0xffff_ffff,
        0x8000_0000,
        0x1234_5678,
        0xdead_beef,
    ];
    let guest: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    for base_format in [0x19u32, 0x1a, 0x9a] {
        for sel in [0u32, 1] {
            let (mut tex, _, _) = overlay_window_shape(0, 0, words.len() as u32, 1);
            tex.base_format = base_format;
            tex.swizzle = sel << 12;
            let rows = decode_guest_rows(&tex, guest.clone(), 4).expect("packed rows decode");
            let mut texels = Vec::new();
            for word in &guest.chunks_exact(4).collect::<Vec<_>>() {
                for lane in decode_wide_descriptor_texel(base_format, sel, word) {
                    texels.extend_from_slice(&lane.to_le_bytes());
                }
            }
            assert_eq!(rows, texels, "decode base {base_format:#x} sel {sel}");
        }
    }
}

/// The filled guest rows spell the texel encode whole
/// at every supported shape: each kind at each base it
/// serves and both selectors over structured readback
/// bytes, against the texel encode landed on two
/// different sentinels - the sentinels agreeing proves
/// every guest chunk is written whole, which is the
/// filled buffer's contract, and the rows agreeing
/// with them proves no uninitialised byte survives.
#[test]
fn filled_guest_rows_write_every_guest_byte() {
    let shapes: &[(ColourKind, &[u32])] = &[
        (ColourKind::Raw64, &[0x0100_0000, 0x1100_0000]),
        (
            ColourKind::Float16,
            &[
                0xF000_0000, 0x0080_0000, 0x1080_0000, 0x2100_0000, 0x3100_0000, 0x4100_0000,
            ],
        ),
        (
            ColourKind::Unorm8,
            &[
                0x0000_0000, 0xD080_0000, 0xE080_0000, 0x1000_0000, 0x3000_0000, 0x4000_0000,
                0x5000_0000, 0x6000_0000, 0xF000_0000, 0x0080_0000, 0x1080_0000, 0x2080_0000,
                0x3080_0000, 0x4080_0000, 0x5080_0000, 0x6080_0000, 0x8080_0000, 0x9080_0000,
                0xA080_0000, 0xB080_0000, 0xC080_0000, 0x2100_0000, 0x3100_0000, 0x4100_0000,
            ],
        ),
    ];
    let (width, height) = (37u32, 3u32);
    for &(kind, bases) in shapes {
        let seam = kind.bytes_per_texel();
        let readback: Vec<u8> = (0..width as usize * height as usize * seam)
            .map(|at| (at as u8).wrapping_mul(37).wrapping_add(11))
            .collect();
        for &base in bases {
            for sel in [0u32, 1, 2, 3] {
                let format = base | (sel << 20);
                let guest_bpp = guest_bytes_per_pixel(format).expect("supported guest width");
                let rows = encode_guest_rows(kind, format, width, height, &readback)
                    .expect("supported shape encodes");
                let texels = |sentinel: u8| {
                    let mut out = vec![sentinel; width as usize * height as usize * guest_bpp];
                    for (px, dst) in readback
                        .chunks_exact(seam)
                        .zip(out.chunks_exact_mut(guest_bpp))
                    {
                        encode_texel(kind, format, px, dst);
                    }
                    out
                };
                assert_eq!(
                    texels(0xA5),
                    texels(0x5A),
                    "whole chunk {kind:?} base {base:#x} sel {sel}"
                );
                assert_eq!(
                    rows,
                    texels(0xA5),
                    "filled rows {kind:?} base {base:#x} sel {sel}"
                );
            }
        }
    }
}

/// The overlay span scratch fills unzeroed across a
/// narrow span between wide ones: each fill lands
/// whole over the last, the scratch keeps its widest
/// length and allocation once grown, and a growth that
/// cannot be allocated refuses without filling, as the
/// guest rows' filled buffer refuses. The encode that
/// fills it in the paint writes every byte whole, as
/// the sentinel oracle above spells it.
#[test]
fn overlay_span_scratch_fills_unzeroed_across_spans() {
    let mut scratch: Vec<u8> = Vec::new();
    let mut grown: *const u8 = std::ptr::null();
    for (seed, bytes) in [(11u8, 720 * 4), (23, 64 * 4), (37, 720 * 4), (41, 4)] {
        // SAFETY: the fill writes every byte it is
        // given and reads none of it.
        unsafe {
            fill_scratch(&mut scratch, bytes, |out| {
                for (at, byte) in out.iter_mut().enumerate() {
                    *byte = seed.wrapping_add((at as u8).wrapping_mul(37));
                }
            })
        }
        .expect("scratch fills");
        assert_eq!(scratch.len(), 720 * 4, "widest span kept");
        for (at, byte) in scratch[..bytes].iter().enumerate() {
            assert_eq!(
                *byte,
                seed.wrapping_add((at as u8).wrapping_mul(37)),
                "span seed {seed} byte {at}"
            );
        }
        if grown.is_null() {
            grown = scratch.as_ptr();
        }
        assert_eq!(scratch.as_ptr(), grown, "one allocation reused");
    }
    // SAFETY: the fill never runs on a refused growth.
    let refused = unsafe {
        fill_scratch(&mut scratch, usize::MAX, |_| panic!("not filled"))
    };
    assert!(refused.is_none());
    assert_eq!(scratch.len(), 720 * 4);
}

/// The filled decode and seed surfaces spell the texel
/// decodes whole: the wide packed-float and S8 arms and
/// the byte seam over exact guest rows against the
/// texel spellings, a row set short of the descriptor
/// reading its missing texels as zero as the zeroed
/// buffer spelled them, and both seed arms - a float
/// target and a wide descriptor over a byte attachment
/// - against their texel decodes of the encoded guest
/// rows. Exact rows agreeing proves no uninitialised
/// byte survives the filled buffer.
#[test]
fn filled_decode_and_seed_rows_write_every_byte() {
    use super::guest_row_decode::decode_guest_rows;
    use super::overlay_seed::overlay_seed_bytes;
    use super::texture::texel_decode::{decode_rgba8, decode_texel};
    let (width, height) = (37u32, 3u32);
    let texels = width as usize * height as usize;
    let guest: Vec<u8> = (0..texels * 4)
        .map(|at| (at as u8).wrapping_mul(37).wrapping_add(11))
        .collect();
    for base_format in [0x9au32, 0x0d] {
        for sel in [0u32, 1] {
            let (mut tex, _, _) = overlay_window_shape(0, 0, width, height);
            tex.base_format = base_format;
            tex.swizzle = sel << 12;
            tex.row_bytes = width * 4;
            let mut want = vec![0u8; texels * 8];
            for (word, dst) in guest
                .chunks_exact(4)
                .zip(want.chunks_exact_mut(8))
            {
                for (lane, at) in decode_wide_descriptor_texel(base_format, sel, word)
                    .iter()
                    .zip(dst.chunks_exact_mut(2))
                {
                    at.copy_from_slice(&lane.to_le_bytes());
                }
            }
            assert_eq!(
                decode_guest_rows(&tex, guest.clone(), 4).expect("wide rows decode"),
                want,
                "wide decode base {base_format:#x} sel {sel}"
            );
            let short = texels / 2;
            let rows = decode_guest_rows(&tex, guest[..short * 4].to_vec(), 4)
                .expect("short wide rows decode");
            assert_eq!(rows[..short * 8], want[..short * 8], "short wide head");
            assert!(
                rows[short * 8..].iter().all(|byte| *byte == 0),
                "short wide tail zero base {base_format:#x} sel {sel}"
            );
        }
    }
    // The byte seam under a permuting selector.
    let (mut tex, _, _) = overlay_window_shape(0, 0, width, height);
    tex.base_format = 0x0c;
    tex.swizzle = 1 << 12;
    tex.row_bytes = width * 4;
    let mut want = vec![0u8; texels * 4];
    for (word, dst) in guest
        .chunks_exact(4)
        .zip(want.chunks_exact_mut(4))
    {
        decode_texel(0x0c, 1, tex.texel, word, dst);
    }
    assert_eq!(
        decode_guest_rows(&tex, guest.clone(), 4).expect("seam rows decode"),
        want,
        "seam decode"
    );
    let short = texels / 2;
    let rows = decode_guest_rows(&tex, guest[..short * 4].to_vec(), 4)
        .expect("short seam rows decode");
    assert_eq!(rows[..short * 4], want[..short * 4], "short seam head");
    assert!(
        rows[short * 4..].iter().all(|byte| *byte == 0),
        "short seam tail zero"
    );
    // Both seed arms over one standing surface each.
    let target = |format: u32| RttTarget {
        data_addr: 0x8000_0000,
        width,
        height,
        format,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: width,
    };
    let surface = |format: u32| TargetSurface {
        addr: 0x8000_0000,
        width,
        height,
        stride_px: width,
        format,
        gamma: false,
    };
    let readback: Vec<u8> = (0..texels * 8)
        .map(|at| ((at / 2) % 251) as u8)
        .collect();
    let seed = overlay_seed_bytes(&target(0x4100_0000), &[(surface(0x4100_0000), &readback)])
        .expect("float seed exact");
    let rows = encode_guest_rows(ColourKind::Float16, 0x4100_0000, width, height, &readback)
        .expect("float rows encode");
    let mut want = vec![0u8; texels * 8];
    for (word, dst) in rows
        .chunks_exact(4)
        .zip(want.chunks_exact_mut(8))
    {
        let lanes = decode_float_texel(0x9a, 0, word).expect("packed float texel");
        for (lane, at) in lanes.iter().zip(dst.chunks_exact_mut(2)) {
            at.copy_from_slice(&lane.to_le_bytes());
        }
    }
    fix_alpha_not_stored(0x4100_0000, &mut want);
    assert_eq!(seed, want, "float seed");
    let readback: Vec<u8> = (0..texels * 4)
        .map(|at| (at as u8).wrapping_mul(37).wrapping_add(11))
        .collect();
    let seed = overlay_seed_bytes(&target(0xE080_0000), &[(surface(0xE080_0000), &readback)])
        .expect("wide byte seed exact");
    let rows = encode_guest_rows(ColourKind::Unorm8, 0xE080_0000, width, height, &readback)
        .expect("wide byte rows encode");
    let mut want = vec![0u8; texels * 4];
    for (word, dst) in rows
        .chunks_exact(4)
        .zip(want.chunks_exact_mut(4))
    {
        dst.copy_from_slice(&decode_rgba8(0x0d, 0, word));
    }
    assert_eq!(seed, want, "wide byte seed");
}

/// The whole-surface reconstruction split at its two
/// passes: the float surface's encode to guest rows and
/// the descriptor's decode of those rows, the measured
/// chain's U2F10F10F10 shape read as its own descriptor.
/// Ignored: a bench, run explicitly, median of each
/// pass and the reconstruction whole.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_overlay_reconstruction_split() {
    use super::guest_row_decode::decode_guest_rows;
    let (tex, surface, readback) = overlay_window_shape(0, 0, 720, 408);
    let guest = encode_guest_rows(
        ColourKind::Float16,
        surface.format,
        surface.width,
        surface.height,
        &readback,
    )
    .expect("bench shape encodes");
    let bench = |name: &str, mut run: Box<dyn FnMut() -> usize>| {
        for _ in 0..5 {
            std::hint::black_box(run());
        }
        let mut times = Vec::new();
        for _ in 0..31 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "bench overlay split 720x408 {name}: median {:.3}ms",
            times[times.len() / 2]
        );
    };
    let readback_encode = readback.clone();
    bench(
        "encode",
        Box::new(move || {
            encode_guest_rows(
                ColourKind::Float16,
                0x4100_0000,
                720,
                408,
                &readback_encode,
            )
            .expect("bench shape encodes")
            .len()
        }),
    );
    let tex_decode = tex.clone();
    bench(
        "decode",
        Box::new(move || {
            decode_guest_rows(&tex_decode, guest.clone(), 4)
                .expect("bench shape decodes")
                .len()
        }),
    );
    bench(
        "whole",
        Box::new(move || {
            overlay_sample_bytes(&tex, &[(surface, &readback)])
                .expect("bench shape exact")
                .len()
        }),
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

/// A pass's draws share one viewport for long runs -
/// the phone log binds a viewport 22 times over 553
/// draws - so the rects a self-window reader's `wrote`
/// scan walks must not hold that viewport once a draw:
/// a consecutive repeat earns no entry. A viewport the
/// pass returns to after another earns its own again,
/// and every verdict stands as the full list answered.
#[test]
fn drawn_rects_hold_a_shared_viewport_once() {
    let mut drawn = DrawnRects::default();
    for _ in 0..37 {
        drawn.push_draw(&viewport_draw(0.0, 0.0, 180.0, 102.0), 720, 408);
    }
    assert_eq!(drawn.held(), 1, "one viewport, held once");
    assert!(drawn.wrote(0, 0, 180, 102));
    assert!(drawn.wrote(179, 101, 1, 1));
    assert!(!drawn.wrote(180, 0, 180, 102));
    assert!(!drawn.wrote(360, 0, 360, 408));
    // Another viewport, then back to the first: each
    // run holds its rect once.
    for _ in 0..5 {
        drawn.push_draw(&viewport_draw(0.0, 306.0, 180.0, 102.0), 720, 408);
    }
    for _ in 0..5 {
        drawn.push_draw(&viewport_draw(0.0, 0.0, 180.0, 102.0), 720, 408);
    }
    assert_eq!(drawn.held(), 3, "one rect a viewport run");
    assert!(drawn.wrote(0, 306, 180, 102));
    // The gap between the tiles, inside the union.
    assert!(!drawn.wrote(0, 102, 180, 204));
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
    reset_wins_probes();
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
            byte_lane: true,
            byte_word_snorm: true,
            byte_word_float: true,
            byte_float32: true,
            byte_decode: false,
            byte_decode_range: 0,
            byte_encode: false,
            byte_encode_raw: false,
            raw_seed: false,
            mip_unorm: true,
            mip_srgb: true,
            mip_half: true,
        },
        &[],
        &|_| Ok(None),
    )
    .expect("window substitution");
    let kinds: Vec<&str> = direct
        .iter()
        .map(|held| match &held.bind {
            SampleBind::Direct(_) => "direct",
            SampleBind::Convert(_) => "convert",
            SampleBind::Earlier => "earlier",
        })
        .collect();
    assert_eq!(kinds, ["convert", "earlier", "earlier"]);
    assert_eq!(
        wins_probe_count(),
        1,
        "one spelling probe a binding set: a memo hit \
         re-judges the held spelling, never re-probes it"
    );
}

/// A claimed binding set repeated a scene spells its
/// self-window verdict through the cache once: the
/// spelling a set names against the scene's target
/// does not change during the scan, so a repeat the
/// action memo answers was paying a second hash probe
/// - the twelve-field wins key beside the memo's own -
/// for a spelling it already held. The phone log
/// counts 190 claimed bindings over 65 distinct, so
/// 125 of those probes a chain are repeats by
/// construction, the unclaimed repeats beside them.
#[test]
fn substitute_claimed_repeats_probe_wins_once() {
    const BASE: u32 = 0x8000_0000;
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = BASE;
        tex.width = 720;
        tex.height = 408;
        tex.rgba = Texels::ready(vec![0; 16]);
        tex.base_format = 0x9a;
        tex.row_bytes = 720 * 4;
        tex.guest_bytes_unwritten = true;
        tex.gamma = false;
    }
    let mut scene = scene(vec![bound; 10]);
    scene.target = Some(RttTarget {
        data_addr: BASE + 0xE0_0000,
        width: 720,
        height: 408,
        format: 0x4100_0000,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 720,
    });
    let mut slot = LiveColour::new(TargetSurface {
        addr: BASE,
        width: 720,
        height: 408,
        stride_px: 720,
        format: 0x4100_0000,
        gamma: false,
    });
    slot.standing = true;
    let mut gpu = null_colour(720, 408).reference(0x4100_0000);
    gpu.kind = ColourKind::Float16;
    slot.gpu = Some(gpu);
    reset_wins_probes();
    let (_, direct, _, claimed) = substitute_rendered_with_specs(
        &scene,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("direct verdicts must not materialise"),
        &mut |_| true,
        ConvertSupport {
            shader: true,
            float_shader: true,
            byte: true,
            byte_lane: true,
            byte_word_snorm: true,
            byte_word_float: true,
            byte_float32: true,
            byte_decode: false,
            byte_decode_range: 0,
            byte_encode: false,
            byte_encode_raw: false,
            raw_seed: false,
            mip_unorm: true,
            mip_srgb: true,
            mip_half: true,
        },
        &[],
        &[],
        &|_| Ok(None),
        &mut |_, _| None,
        &mut |_| false,
        &mut |_| false,
        &mut SelfWindowSpecCache::default(),
    )
    .expect("claimed repeat substitution");
    assert_eq!(direct.len(), 10);
    assert!(
        direct
            .iter()
            .all(|held| matches!(held.bind, SampleBind::Direct(_)))
    );
    assert_eq!(
        claimed,
        ClaimedStats {
            claimed_bindings: 10,
            distinct_claimed: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        wins_probe_count(),
        1,
        "one spelling probe for ten claimed repeats"
    );
}

/// Distinct binding sets spelling one descriptor take
/// the first set's verdict: the standing surfaces,
/// writers and retained store do not change during a
/// scan, so re-judging the spelling a set - claim
/// shape, mixed plane, direct bind and conversion
/// scans, tight-row walks included - decided nothing
/// the first judgement had not. A repeat of one set
/// still answers by identity, and the claimed ledger
/// still counts every distinct claimed set.
#[test]
fn substitute_spelling_memo_answers_distinct_sets() {
    const BASE: u32 = 0x8000_0000;
    // One binding set spelling `addr` at `width`x`height`
    // over the 720-wide guest pitch, as a fresh Arc.
    let binding = |addr: u32, width: u32, height: u32, unwritten: bool| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.rgba = Texels::ready(vec![0; 16]);
        tex.base_format = 0x9a;
        tex.row_bytes = 720 * 4;
        tex.guest_bytes_unwritten = unwritten;
        tex.gamma = false;
        bound
    };
    // Four sets spelling the standing surface whole
    // (direct), three a window of it (converted), two
    // an ordinary texture elsewhere (leave), and a
    // repeat draw of the first set (identity).
    let direct = binding(BASE, 720, 408, true);
    let mut draws = vec![direct.clone()];
    for _ in 0..3 {
        draws.push(binding(BASE, 720, 408, true));
    }
    for _ in 0..3 {
        draws.push(binding(BASE + (102 * 720 + 64) * 4, 360, 204, true));
    }
    for _ in 0..2 {
        draws.push(binding(BASE + 0x40_0000, 256, 256, false));
    }
    draws.push(direct);
    let mut scene = scene(draws);
    scene.target = Some(RttTarget {
        data_addr: BASE + 0xE0_0000,
        width: 720,
        height: 408,
        format: 0x4100_0000,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 720,
    });
    let mut slot = LiveColour::new(TargetSurface {
        addr: BASE,
        width: 720,
        height: 408,
        stride_px: 720,
        format: 0x4100_0000,
        gamma: false,
    });
    slot.standing = true;
    let mut gpu = null_colour(720, 408).reference(0x4100_0000);
    gpu.kind = ColourKind::Float16;
    slot.gpu = Some(gpu);
    reset_judged();
    let (_, direct, _, claimed) = substitute_rendered_with_specs(
        &scene,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("direct, converted and leave verdicts must not materialise"),
        &mut |_| true,
        ConvertSupport {
            shader: true,
            float_shader: true,
            byte: true,
            byte_lane: true,
            byte_word_snorm: true,
            byte_word_float: true,
            byte_float32: true,
            byte_decode: false,
            byte_decode_range: 0,
            byte_encode: false,
            byte_encode_raw: false,
            raw_seed: false,
            mip_unorm: true,
            mip_srgb: true,
            mip_half: true,
        },
        &[],
        &[],
        &|_| Ok(None),
        &mut |_, _| None,
        &mut |_| false,
        &mut |_| false,
        &mut SelfWindowSpecCache::default(),
    )
    .expect("spelling substitution");
    assert_eq!(
        judged_count(),
        3,
        "one full judgement a spelling: direct, converted, leave"
    );
    let kinds: Vec<&str> = direct
        .iter()
        .map(|held| match &held.bind {
            SampleBind::Direct(_) => "direct",
            SampleBind::Convert(_) => "convert",
            SampleBind::Earlier => "earlier",
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "direct", "direct", "direct", "direct", "convert", "convert", "convert", "direct"
        ]
    );
    assert_eq!(
        claimed,
        ClaimedStats {
            claimed_bindings: 8,
            distinct_claimed: 7,
            ..Default::default()
        }
    );
}

/// One distinct judgement spells the surfaces its
/// tight rows touch once: the byte parts, the decode
/// parts behind them and the exact overlay's
/// materialisation scan are the one predicate over
/// the one descriptor and standing surfaces, so a
/// judgement falling through every stage - shader
/// probe refused, byte bind's encode probe refused,
/// decode probe refused, CPU overlay answering -
/// builds one touching list, not one a stage. The
/// phone log counts 65 distinct claimed judgements a
/// chain, each paying the repeat over its standing
/// surfaces where it falls through.
#[test]
fn substitute_judgement_spells_touching_once() {
    const BASE: u32 = 0x8000_0000;
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = BASE + (102 * 720 + 64) * 4;
        tex.width = 360;
        tex.height = 204;
        tex.rgba = Texels::ready(vec![0; 16]);
        tex.base_format = 0x0c;
        tex.row_bytes = 720 * 4;
        tex.guest_bytes_unwritten = true;
        tex.gamma = false;
    }
    let mut scene = scene(vec![bound]);
    scene.target = Some(RttTarget {
        data_addr: BASE + 0xE0_0000,
        width: 720,
        height: 408,
        format: 0x4100_0000,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 720,
    });
    let mut slot = LiveColour::new(TargetSurface {
        addr: BASE,
        width: 720,
        height: 408,
        stride_px: 720,
        format: 0x4100_0000,
        gamma: false,
    });
    slot.standing = true;
    let mut gpu = null_colour(720, 408).reference(0x4100_0000);
    gpu.kind = ColourKind::Float16;
    slot.gpu = Some(gpu);
    slot.cpu = Some(vec![7; 720 * 408 * 8].into());
    reset_seed_spells();
    let (_, direct, _, claimed) = substitute_rendered_with_specs(
        &scene,
        &mut [slot],
        &mut RetainedTargets::new(),
        &|_| panic!("cpu bytes held must not materialise"),
        &mut |_| false,
        ConvertSupport {
            shader: true,
            float_shader: true,
            byte: true,
            byte_lane: true,
            byte_word_snorm: true,
            byte_word_float: true,
            byte_float32: true,
            byte_decode: true,
            byte_decode_range: u64::MAX,
            byte_encode: true,
            byte_encode_raw: true,
            raw_seed: false,
            mip_unorm: true,
            mip_srgb: true,
            mip_half: true,
        },
        &[],
        &[],
        &|_| Ok(None),
        &mut |_, _| None,
        &mut |_| false,
        &mut |_| false,
        &mut SelfWindowSpecCache::default(),
    )
    .expect("fallthrough substitution");
    assert_eq!(direct.len(), 1);
    assert!(matches!(direct[0].bind, SampleBind::Earlier));
    assert_eq!(
        (claimed.claimed_bindings, claimed.distinct_claimed),
        (1, 1)
    );
    assert_eq!(
        seed_spells().2,
        1,
        "one touching list for the byte, decode and overlay stages"
    );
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
}

/// The descriptor tight-row range judgement prices its
/// arithmetic row progression whole: the same verdict
/// the row walk spelled, swept over placements, pitches
/// (zero and under the tight row included) and ranges,
/// walking no row of a tall descriptor either way.
#[test]
fn descriptor_tight_range_prices_rows_without_walking_them() {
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
    // The collected-row walk, spelled as the oracle.
    let oracle = |tex: &GxmTexture, addr: u32, bytes: u64| {
        addr != 0
            && bytes != 0
            && (0..tex.height).any(|y| {
                let start = tex.data_addr as u128 + y as u128 * tex.row_bytes as u128;
                start < addr as u128 + bytes as u128
                    && (addr as u128) < start + tex.width as u128 * 4
            })
    };
    for (addr, width, height, row_bytes) in [
        (0x1000, 8, 4, 64),
        (0x1000, 8, 4, 32),
        (0x1000, 8, 4, 16),
        (0x1000, 8, 4, 0),
        (0x1000, 1, 1, 4),
        (0x1000, 720, 408, 2880),
        (0xffff_f000, 8, 4, 64),
    ] {
        let tex = descriptor(addr, width, height, row_bytes);
        for range_addr in [
            0,
            addr.saturating_sub(64),
            addr,
            addr + 16,
            addr + 32,
            addr + 63,
            addr + 64,
            addr.saturating_add(row_bytes * height.saturating_sub(1)),
            addr.saturating_add(row_bytes * height),
            addr.saturating_add(0x10_0000),
        ] {
            for bytes in [0u64, 1, 16, 32, 64, 4096, u64::from(u32::MAX)] {
                assert_eq!(
                    descriptor_tight_intersects_range(&tex, range_addr, bytes),
                    oracle(&tex, range_addr, bytes),
                    "tex {addr:#x} {width}x{height} row {row_bytes} range {range_addr:#x}+{bytes}",
                );
            }
        }
    }
    // A tall miss and a tall hit at the last row walk
    // no rows: the row range is priced, not enumerated.
    let tex = descriptor(0x8000_0000, 720, 408, 2880);
    reset_tight_rows_walked();
    assert!(!descriptor_tight_intersects_range(
        &tex,
        0x8000_0000 + 408 * 2880,
        720 * 408 * 4
    ));
    assert!(descriptor_tight_intersects_range(
        &tex,
        0x8000_0000 + 407 * 2880 + 2876,
        4
    ));
    assert_eq!(tight_rows_walked(), 0);
}

/// One distinct judgement's stages share one overlay
/// covers verdict: the byte parts, the decode parts
/// behind them, the exact overlay behind a conversion
/// that fell through, and the reconstruction behind
/// that spell the covers judgement once between them,
/// covered or not, and the mixed byte and decode parts
/// spell their injected verdict once. Every stage
/// answers as its fresh spelling answers.
#[test]
fn overlay_covers_verdict_spelled_once_a_judgement() {
    let parts_key = |parts: Option<(Vec<ByteViewPart>, u32, u64, u32)>| {
        parts.map(|(parts, components, offset, texel_bytes)| {
            (
                parts
                    .iter()
                    .map(|part| (part.index, part.width, part.guest_bpp, part.rows, part.shift))
                    .collect::<Vec<_>>(),
                components,
                offset,
                texel_bytes,
            )
        })
    };
    // A covered window: every stage answers, one
    // covers judgement spelled.
    let (mut tex, surface, readback) = overlay_window_shape(64, 102, 360, 204);
    tex.base_format = 0x0c;
    let oracle_parts = parts_key(byte_view_parts(&tex, &[surface]));
    let oracle_decode = parts_key(guest_decode_parts(&tex, &[surface]));
    let oracle_bytes = overlay_sample_bytes(&tex, &[(surface, &readback)]);
    assert!(oracle_parts.is_some() && oracle_decode.is_some() && oracle_bytes.is_some());
    reset_covers_judged();
    let mut verdict = OverlayVerdict::default();
    assert_eq!(
        parts_key(byte_view_parts_judged(&tex, &[surface], &mut verdict)),
        oracle_parts
    );
    assert_eq!(
        parts_key(guest_decode_parts_judged(&tex, &[surface], &mut verdict)),
        oracle_decode
    );
    assert!(verdict.covers(&tex, &[surface], &[]));
    assert_eq!(
        overlay_sample_bytes_judged(&tex, &[(surface, &readback)], &mut verdict),
        oracle_bytes
    );
    assert_eq!(covers_judged(), 1, "covered stages share one verdict");
    // An uncovered window running past the surface:
    // every stage refuses, one covers judgement
    // spelled.
    let (mut tex, surface, readback) = overlay_window_shape(64, 102, 360, 408);
    tex.base_format = 0x0c;
    reset_covers_judged();
    let mut verdict = OverlayVerdict::default();
    assert!(byte_view_parts_judged(&tex, &[surface], &mut verdict).is_none());
    assert!(guest_decode_parts_judged(&tex, &[surface], &mut verdict).is_none());
    assert!(!verdict.covers(&tex, &[surface], &[]));
    assert!(
        overlay_sample_bytes_judged(&tex, &[(surface, &readback)], &mut verdict).is_none()
    );
    assert_eq!(covers_judged(), 1, "refused stages share one verdict");
    // A mixed descriptor the injections cover past
    // the colour surface: the byte and decode parts
    // spell the injected verdict once.
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 8;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    tex.gamma = false;
    let tex = tex.clone();
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let injected = [(0x1080u128, 0x1100u128)];
    assert!(byte_view_parts(&tex, &[surface]).is_none());
    reset_covers_judged();
    let mut verdict = OverlayVerdict::default();
    assert!(byte_view_parts_mixed(&tex, &[surface], &injected, &mut verdict).is_some());
    assert!(guest_decode_parts_mixed(&tex, &[surface], &injected, &mut verdict).is_some());
    assert_eq!(covers_judged(), 1, "mixed stages share one verdict");
}

/// The mixed plan's covers judgement, spelled in
/// `judge_mixed_plane` ahead of the mixed parts, is
/// the judgement's one spelling: the byte parts, the
/// decode parts behind them and the CPU mixed
/// reconstruction answer from the verdict it seeds,
/// and a plan injecting nothing seeds the plain
/// parts the same way. Every stage answers as its
/// fresh spelling answers.
#[test]
fn mixed_plan_covers_verdict_seeds_the_parts_behind_it() {
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 8;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    tex.gamma = false;
    let tex = tex.clone();
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let writer = PlaneWriter {
        depth_addr: 0x1080,
        stencil_addr: 0,
        width: 8,
        height: 4,
        stride_samples: 8,
        guest_format: 0,
        layout: PlaneLayout::Linear,
    };
    let writers = [
        ByteWriter::Colour(0),
        ByteWriter::Plane {
            ranges: writer.ranges(),
            writer: Some(writer),
        },
    ];
    let injected = [(0x1080u128, 0x1100u128)];
    let readback: Vec<u8> = (0..128).collect();
    let planes = vec![(
        writer,
        PlaneBytes {
            segments: vec![PlaneSegment {
                stencil: false,
                offset: 0,
                bytes: (128..256).map(|at| at as u8).collect(),
            }],
            copied_bytes: 0,
        },
    )];
    // The fresh spellings, as the oracle.
    let (oracle_plan, _) = mixed_overlay_plan(&tex, &[surface], &writers).expect("mixed plan");
    assert_eq!(oracle_plan.injections.len(), 1);
    let oracle_bytes =
        mixed_overlay_sample_bytes(&tex, &[(surface, &readback)], &oracle_plan, &planes)
            .expect("mixed reconstruction");
    reset_covers_judged();
    let (plane_intersects, mixed, mixed_injects, mut verdict) =
        judge_mixed_plane(&tex, 256, false, false, &[surface], &writers).expect("judged");
    assert!(plane_intersects && mixed_injects);
    let plan = mixed.expect("mixed plan");
    assert_eq!(plan.injections.len(), 1);
    assert_eq!(plan.injections[0].segments, oracle_plan.injections[0].segments);
    assert!(byte_view_parts_mixed(&tex, &[surface], &injected, &mut verdict).is_some());
    assert!(guest_decode_parts_mixed(&tex, &[surface], &injected, &mut verdict).is_some());
    assert_eq!(
        mixed_overlay_sample_bytes_judged(&tex, &[(surface, &readback)], &plan, &planes, &verdict),
        Some(oracle_bytes)
    );
    assert_eq!(covers_judged(), 1, "the plan's verdict seeds the mixed parts");
    // A plane a later colour write repainted whole:
    // the plan injects nothing, its covers judgement
    // is the plain one, and the plain parts answer
    // from it.
    let surface = TargetSurface { height: 8, ..surface };
    let writers = [
        ByteWriter::Plane {
            ranges: writer.ranges(),
            writer: Some(writer),
        },
        ByteWriter::Colour(0),
    ];
    reset_covers_judged();
    let (plane_intersects, mixed, mixed_injects, mut verdict) =
        judge_mixed_plane(&tex, 256, false, false, &[surface], &writers).expect("judged");
    assert!(plane_intersects && !mixed_injects);
    assert!(mixed.expect("mixed plan").injections.is_empty());
    assert!(byte_view_parts_judged(&tex, &[surface], &mut verdict).is_some());
    assert!(guest_decode_parts_judged(&tex, &[surface], &mut verdict).is_some());
    assert_eq!(covers_judged(), 1, "an empty plan seeds the plain parts");
}

/// A mixed plan claims each writer's bytes into the
/// sorted claimed set without re-sorting it: the
/// claimed intervals stand sorted and merged between
/// writers and a writer's clipped segments stand in
/// start order, so the two ordered lists merge
/// whole. At this shape - a far colour writer
/// clipping to nothing, seven colour writers over
/// the descriptor whole and a plane writer over its
/// last four rows, walked in reverse - the old
/// spelling pushed each writer's segments onto the
/// claimed set, sorted the whole set and allocated
/// a fresh merged vector a writer: nine sorts of
/// 68 intervals in all, the empty writer's
/// included. The plan's answer stands whole: the
/// plane's four rows inject over the colour.
#[test]
fn mixed_plan_claims_writers_without_resorting() {
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 8;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    tex.gamma = false;
    let tex = tex.clone();
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 8,
        stride_px: 8,
        format: 0,
        gamma: false,
    };
    let far = TargetSurface {
        addr: 0x8000,
        ..surface
    };
    let mut surfaces = vec![far];
    surfaces.extend([surface; 7]);
    let writer = PlaneWriter {
        depth_addr: 0x1080,
        stencil_addr: 0,
        width: 8,
        height: 4,
        stride_samples: 8,
        guest_format: 0,
        layout: PlaneLayout::Linear,
    };
    let mut writers = vec![ByteWriter::Colour(0)];
    writers.extend((1..=7).map(ByteWriter::Colour));
    writers.push(ByteWriter::Plane {
        ranges: writer.ranges(),
        writer: Some(writer),
    });
    reset_claimed_sorted();
    let (plan, _) = mixed_overlay_plan(&tex, &surfaces, &writers).expect("mixed plan");
    assert_eq!(plan.injections.len(), 1);
    assert_eq!(
        plan.injections[0].segments,
        [(128, 0, 32), (160, 32, 32), (192, 64, 32), (224, 96, 32)],
        "the plane's rows inject whole over the colour"
    );
    assert_eq!(
        claimed_sorted(),
        (0, 0),
        "no writer re-sorts the claimed set it merges into"
    );
}

/// A mixed plan's reverse walk computes no pieces
/// for a colour writer: its pieces - its segments
/// minus the bytes a later writer already claimed -
/// were spelled segment by segment and discarded,
/// the claim below it merging the segments
/// themselves and no answer reading the pieces. At
/// this shape - descriptor rows pitched past their
/// tight width, seven colour writers over the
/// descriptor whole and a plane writer over its
/// last four rows, walked in reverse - the plane
/// answers against an empty claimed set and every
/// claimed interval examined was a colour writer's:
/// 101 with one cursor carried through a writer,
/// the dead interval a segment steps over and the
/// interval covering it, and none once colour is
/// skipped whole. The plan's answer stands whole:
/// the plane's four rows inject over the colour,
/// and a plane or blocked writer's pieces still
/// carry the cursor, as the overlapping segments
/// below pin.
#[test]
fn mixed_plan_skips_colour_pieces() {
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 8;
    tex.base_format = 0x0c;
    tex.row_bytes = 64;
    tex.gamma = false;
    let tex = tex.clone();
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 8,
        stride_px: 16,
        format: 0,
        gamma: false,
    };
    let surfaces = [surface; 7];
    let writer = PlaneWriter {
        depth_addr: 0x1100,
        stencil_addr: 0,
        width: 8,
        height: 4,
        stride_samples: 16,
        guest_format: 0,
        layout: PlaneLayout::Linear,
    };
    let mut writers: Vec<ByteWriter> = (0..7).map(ByteWriter::Colour).collect();
    writers.push(ByteWriter::Plane {
        ranges: writer.ranges(),
        writer: Some(writer),
    });
    reset_piece_claimed_visits();
    let (plan, _) = mixed_overlay_plan(&tex, &surfaces, &writers).expect("mixed plan");
    assert_eq!(plan.injections.len(), 1);
    assert_eq!(
        plan.injections[0].segments,
        [(128, 0, 32), (160, 32, 32), (192, 64, 32), (224, 96, 32)],
        "the plane's rows inject whole over the colour"
    );
    assert_eq!(
        piece_claimed_visits(),
        0,
        "no colour writer's discarded pieces are computed"
    );
    // Overlapping segments of one writer keep the
    // interval a later segment still meets: the
    // cursor steps only over intervals ending at or
    // before a segment's start, never over the
    // interval that covered the segment before it.
    let claimed = [(10, 20), (30, 40)];
    let segments = [
        WriterSegment {
            start: 0,
            end: 50,
            dst: 0,
            src: 0,
        },
        WriterSegment {
            start: 15,
            end: 35,
            dst: 0,
            src: 0,
        },
        WriterSegment {
            start: 25,
            end: 45,
            dst: 0,
            src: 0,
        },
    ];
    let mut cursor = 0;
    let pieces: Vec<Vec<(u128, u128)>> = segments
        .iter()
        .map(|segment| unclaimed_pieces(segment, &claimed, &mut cursor))
        .collect();
    assert_eq!(
        pieces,
        [
            vec![(0, 10), (20, 30), (40, 50)],
            vec![(20, 30)],
            vec![(25, 30), (40, 45)],
        ],
        "a later segment re-meets the claimed interval it overlaps"
    );
}

/// A mixed plan's reverse walk stops once the
/// claimed set covers the descriptor's rows whole:
/// every segment clips to those rows, so an earlier
/// writer's pieces are empty - a plane injects
/// nothing, a blocked writer refuses nothing - and
/// its claim adds nothing, where the walk before
/// re-merged the whole claimed set a colour writer
/// at a time. At this shape - descriptor rows
/// pitched past their tight width, seven colour
/// writers over the descriptor whole and a plane
/// writer over its last four rows, walked in
/// reverse - claiming examined 112 intervals: the
/// plane's four segments, the first colour writer's
/// eight against the plane's four claimed, and each
/// of the six colour writers behind it re-merging
/// eight claimed intervals with its own eight. The
/// walk now examines 16 and stops, the plan's
/// answer standing whole. A blocked or injectable
/// writer behind the covering colour writer still
/// answers nothing, and where coverage stands
/// partial the walk still reaches a blocked writer
/// and refuses.
#[test]
fn mixed_plan_stops_claiming_once_rows_stand_covered() {
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 8;
    tex.height = 8;
    tex.base_format = 0x0c;
    tex.row_bytes = 64;
    tex.gamma = false;
    let tex = tex.clone();
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 8,
        stride_px: 16,
        format: 0,
        gamma: false,
    };
    let surfaces = [surface; 7];
    let writer = PlaneWriter {
        depth_addr: 0x1100,
        stencil_addr: 0,
        width: 8,
        height: 4,
        stride_samples: 16,
        guest_format: 0,
        layout: PlaneLayout::Linear,
    };
    let mut writers: Vec<ByteWriter> = (0..7).map(ByteWriter::Colour).collect();
    writers.push(ByteWriter::Plane {
        ranges: writer.ranges(),
        writer: Some(writer),
    });
    reset_claim_visits();
    let (plan, _) = mixed_overlay_plan(&tex, &surfaces, &writers).expect("mixed plan");
    assert_eq!(plan.injections.len(), 1);
    assert_eq!(
        plan.injections[0].segments,
        [(128, 0, 32), (160, 32, 32), (192, 64, 32), (224, 96, 32)],
        "the plane's rows inject whole over the colour"
    );
    assert_eq!(
        claim_visits(),
        16,
        "the plane and one colour writer claim, the rest stand covered"
    );
    // Writers behind the covering colour writer
    // answer nothing: an earlier plane injects
    // nothing over it and an earlier blocked span
    // refuses nothing.
    let early = PlaneWriter {
        depth_addr: 0x1000,
        height: 8,
        ..writer
    };
    let writers = [
        ByteWriter::Plane {
            ranges: [(0x1000, 512), (0, 0)],
            writer: None,
        },
        ByteWriter::Plane {
            ranges: early.ranges(),
            writer: Some(early),
        },
        ByteWriter::Colour(0),
        ByteWriter::Plane {
            ranges: writer.ranges(),
            writer: Some(writer),
        },
    ];
    let (plan, _) = mixed_overlay_plan(&tex, &surfaces, &writers).expect("mixed plan");
    assert_eq!(plan.injections.len(), 1, "only the latest plane injects");
    assert_eq!(
        plan.injections[0].segments,
        [(128, 0, 32), (160, 32, 32), (192, 64, 32), (224, 96, 32)],
        "the earlier plane and blocked span stand covered whole"
    );
    // Coverage partial: the walk still reaches the
    // blocked writer behind the colour writer and
    // refuses the byte it wrote last.
    let half = TargetSurface {
        height: 4,
        ..surface
    };
    let writers = [
        ByteWriter::Plane {
            ranges: [(0x11c0, 32), (0, 0)],
            writer: None,
        },
        ByteWriter::Colour(0),
    ];
    assert!(
        mixed_overlay_plan(&tex, &[half], &writers).is_none(),
        "a blocked byte past partial coverage still refuses"
    );
}

/// A covers judgement stands a surface whose rows
/// tile its span as the one interval they tile: an
/// anchored surface's tight rows and pitch padding
/// meet row to row and the grace row past its end
/// meets them, and an unanchored surface pitched at
/// its tight width tiles the same way, so neither
/// enumerates a row a surface into the covered set
/// the judgement then sorts and merges. At this
/// shape - seven anchored surfaces pitched past
/// their tight width over an eight-row descriptor,
/// one injected interval beside them - the old
/// spelling enumerated eight tight rows and seven
/// padding rows a surface, 106 intervals sorted and
/// merged; the tiled spelling sorts eight, the seven
/// surfaces and the injection. The verdicts stand
/// whole: the grace covers one row past the end and
/// no more, an unanchored padded surface still
/// refuses its padding gaps, and a span past the
/// interval budget still refuses whole.
#[test]
fn overlay_covers_tiles_a_surface_without_enumerating_its_rows() {
    let descriptor = |addr: u32, height: u32, row_bytes: u32| {
        let mut bound = textured_draw(2, 0.0, 1.0);
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = 8;
        tex.height = height;
        tex.base_format = 0x0c;
        tex.row_bytes = row_bytes;
        tex.gamma = false;
        tex.clone()
    };
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 8,
        stride_px: 16,
        format: 0,
        gamma: false,
    };
    let surfaces = [surface; 7];
    let tex = descriptor(0x1000, 8, 64);
    let shape = overlay_shape(&tex, &surfaces).expect("shape");
    assert!(shape.anchored);
    reset_covered_sorted();
    assert!(overlay_covers(&shape, &surfaces, &[(0x1000, 0x1020)]));
    assert_eq!(
        covered_sorted(),
        (1, 8),
        "seven tiled surfaces and the injection, no row enumerated"
    );
    // The grace row past the end covers, the row
    // past that does not.
    for (height, covered) in [(9, true), (10, false)] {
        let tex = descriptor(0x1000, height, 64);
        let shape = overlay_shape(&tex, &[surface]).expect("shape");
        assert_eq!(overlay_covers(&shape, &[surface], &[]), covered);
    }
    // Unanchored and pitched at the tight width, the
    // rows tile the span the same way.
    let tight_surface = TargetSurface {
        height: 256,
        stride_px: 8,
        ..surface
    };
    let tex = descriptor(0x1000 + 4128, 8, 32);
    let shape = overlay_shape(&tex, &[tight_surface]).expect("shape");
    assert!(!shape.anchored);
    reset_covered_sorted();
    assert!(overlay_covers(&shape, &[tight_surface], &[]));
    assert_eq!(covered_sorted(), (1, 1), "one tiled surface sorted");
    // Unanchored and pitched past it, the padding
    // gaps still refuse: rows landing on tight rows
    // cover, rows crossing or landing in the padding
    // do not.
    let padded_surface = TargetSurface {
        height: 256,
        ..surface
    };
    for (addr, row_bytes, covered) in [
        (0x1000 + 8192, 64, true),
        (0x1000 + 8192, 32, false),
        (0x1000 + 8192 + 32, 64, false),
    ] {
        let tex = descriptor(addr, 8, row_bytes);
        let shape = overlay_shape(&tex, &[padded_surface]).expect("shape");
        assert!(!shape.anchored);
        assert_eq!(overlay_covers(&shape, &[padded_surface], &[]), covered);
    }
    // A span pricing past the interval budget
    // refuses whole, tiled or not.
    let tall_surface = TargetSurface {
        height: 2_000_000,
        ..surface
    };
    let tex = descriptor(0x1000, 8, 1 << 24);
    let shape = overlay_shape(&tex, &[tall_surface]).expect("shape");
    assert!(!overlay_covers(&shape, &[tall_surface], &[]));
}

/// Ignored: a bench, run explicitly. The covers
/// judgement at the phone chain's counts: 65
/// distinct judgements, each a 360x204 descriptor
/// anchored at seven standing surfaces pitched past
/// their tight width, so a surface's tight rows and
/// padding tile its span whole. The old arm
/// enumerates every tight and padding row a surface
/// into the covered set, sorts it and allocates the
/// merged vector behind it; the new arm is the
/// production judgement, one tiled interval a
/// surface. The shape stands spelled in both arms,
/// as the verdict spells it once a judgement.
/// Median a chain of 65 judgements.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_overlay_covers_tiled_surfaces() {
    const BASE: u32 = 0x8000_0000;
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = BASE;
    tex.width = 360;
    tex.height = 204;
    tex.base_format = 0x0c;
    tex.row_bytes = 2880;
    tex.gamma = false;
    let tex = tex.clone();
    let surface = TargetSurface {
        addr: BASE,
        width: 720,
        height: 408,
        stride_px: 1440,
        format: 0,
        gamma: false,
    };
    let surfaces = [surface; 7];
    let shape = overlay_shape(&tex, &surfaces).expect("shape");
    assert!(shape.anchored);
    let old = || {
        let (mut sorts, mut intervals, mut answered) = (0usize, 0usize, 0usize);
        for _ in 0..65 {
            let lo = shape.rows.first().map_or(0, |row| row.0);
            let hi = shape.rows.last().map_or(0, |row| row.1);
            let mut budget = TARGET_SAMPLE_MAX_INTERVALS - shape.rows.len();
            let mut covered: Vec<(u128, u128)> = Vec::new();
            for (surface, geometry) in surfaces.iter().zip(&shape.geometries) {
                let geometry = geometry.as_ref().expect("geometry");
                let tight = tight_intervals(surface, Some(geometry), lo, hi, &mut budget)
                    .expect("tight rows");
                covered.extend(tight.iter().map(|&(start, end, _)| (start, end)));
                let padding = row_intervals(
                    surface.addr as u128 + geometry.tight,
                    geometry.pitch,
                    geometry.pitch - geometry.tight,
                    surface.height,
                    lo,
                    hi,
                    &mut budget,
                )
                .expect("padding rows");
                covered.extend(padding.iter().map(|&(start, end, _)| (start, end)));
            }
            sorts += 1;
            intervals += covered.len();
            covered.sort_unstable();
            let mut merged: Vec<(u128, u128)> = Vec::with_capacity(covered.len());
            for interval in covered {
                match merged.last_mut() {
                    Some(last) if interval.0 <= last.1 => last.1 = last.1.max(interval.1),
                    _ => merged.push(interval),
                }
            }
            let mut at = 0;
            answered += shape.rows.iter().all(|&(start, end, _)| {
                while at < merged.len() && merged[at].1 <= start {
                    at += 1;
                }
                at < merged.len() && merged[at].0 <= start && merged[at].1 >= end
            }) as usize;
        }
        (answered, sorts, intervals)
    };
    let new = || {
        reset_covered_sorted();
        let mut answered = 0usize;
        for _ in 0..65 {
            answered += overlay_covers(&shape, &surfaces, &[]) as usize;
        }
        let (sorts, intervals) = covered_sorted();
        (answered, sorts, intervals)
    };
    assert_eq!(old(), (65, 65, 92_820), "every row enumerated, old");
    assert_eq!(new(), (65, 65, 455), "one tiled interval a surface, new");
    for (name, run) in [
        ("old", &old as &dyn Fn() -> (usize, usize, usize)),
        ("new", &new),
    ] {
        let mut ms = Vec::new();
        for _ in 0..401 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench overlay covers tiled surfaces {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Ignored: a bench, run explicitly. The mixed
/// plan's reverse walk at the phone chain's counts:
/// 65 distinct judgements, each walking a plane
/// writer's last-row segment and seven colour
/// writers' 204 row segments apiece in reverse
/// order, the descriptor rows pitched past their
/// tight width so the claimed set stands 204
/// intervals whole. The old arm spells every colour
/// writer's pieces with one cursor carried through
/// it and discards them; the new arm spells only
/// the plane writer's pieces - the first writer
/// here - and claims colour whole, the production
/// spelling both, the claim paid either way.
/// Median a chain of 65 judgements.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_plan_colour_pieces_skip() {
    const BASE: u128 = 0x8000_0000;
    let rows: Vec<WriterSegment> = (0..204u128)
        .map(|row| WriterSegment {
            start: BASE + row * 2880,
            end: BASE + row * 2880 + 1440,
            dst: 0,
            src: 0,
        })
        .collect();
    let mut writers: Vec<Vec<WriterSegment>> = vec![vec![WriterSegment {
        start: BASE + 203 * 2880,
        end: BASE + 203 * 2880 + 1440,
        dst: 0,
        src: 0,
    }]];
    for _ in 0..7 {
        writers.push(
            rows.iter()
                .map(|segment| WriterSegment {
                    start: segment.start,
                    end: segment.end,
                    dst: 0,
                    src: 0,
                })
                .collect(),
        );
    }
    let run = |skip_colour: bool| {
        reset_piece_claimed_visits();
        let mut claimed = Vec::new();
        let mut piece_bytes = 0usize;
        for _ in 0..65 {
            claimed = Vec::new();
            let mut scratch = Vec::new();
            let mut claimed_bytes = 0;
            for (index, segments) in writers.iter().enumerate() {
                let mut cursor = 0;
                for segment in segments {
                    if skip_colour && index > 0 {
                        break;
                    }
                    let pieces = unclaimed_pieces(segment, &claimed, &mut cursor);
                    piece_bytes += pieces
                        .iter()
                        .map(|&(start, end)| usize::try_from(end - start).expect("piece"))
                        .sum::<usize>();
                }
                claimed_bytes =
                    claim_segments(&mut claimed, &mut scratch, segments, claimed_bytes);
            }
        }
        (claimed, piece_bytes, piece_claimed_visits())
    };
    let (old_claimed, old_bytes, old_visits) = run(false);
    let (new_claimed, new_bytes, new_visits) = run(true);
    assert_eq!(old_visits, 65 * 2_646, "colour pieces examined, old");
    assert_eq!(new_visits, 0, "no colour pieces examined, new");
    assert_eq!(new_bytes, 65 * 1440, "the plane row injects whole");
    assert_eq!(old_bytes, 65 * 204 * 1440, "the plane row and 203 colour rows");
    assert_eq!(new_claimed, old_claimed, "the claimed set stands whole");
    assert_eq!(old_claimed.len(), 204);
    for (name, skip_colour) in [("old", false), ("new", true)] {
        let mut ms = Vec::new();
        for _ in 0..401 {
            let started = std::time::Instant::now();
            std::hint::black_box(run(skip_colour));
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench mixed plan colour pieces skip {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Ignored: a bench, run explicitly. The mixed
/// plan's claimed set at the phone chain's counts:
/// 65 distinct judgements, each claiming a plane
/// writer's last-row segment and seven colour
/// writers' 204 row segments apiece in reverse
/// order, the descriptor rows pitched past their
/// tight width so the claimed set stands 204
/// intervals whole. The old arm pushes each
/// writer's segments onto the claimed set, sorts
/// the whole set and allocates a fresh merged
/// vector a writer; the new arm is the production
/// merge of the two ordered lists into a reused
/// buffer. Median a chain of 65 judgements.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_plan_claimed_merge() {
    const BASE: u128 = 0x8000_0000;
    let rows: Vec<WriterSegment> = (0..204u128)
        .map(|row| WriterSegment {
            start: BASE + row * 2880,
            end: BASE + row * 2880 + 1440,
            dst: 0,
            src: 0,
        })
        .collect();
    let mut writers: Vec<Vec<WriterSegment>> = vec![vec![WriterSegment {
        start: BASE + 203 * 2880,
        end: BASE + 203 * 2880 + 1440,
        dst: 0,
        src: 0,
    }]];
    for _ in 0..7 {
        writers.push(
            rows.iter()
                .map(|segment| WriterSegment {
                    start: segment.start,
                    end: segment.end,
                    dst: 0,
                    src: 0,
                })
                .collect(),
        );
    }
    let old = || {
        let (mut sorts, mut intervals) = (0usize, 0usize);
        let mut claimed = Vec::new();
        for _ in 0..65 {
            claimed = Vec::new();
            for segments in &writers {
                claimed.extend(segments.iter().map(|segment| (segment.start, segment.end)));
                sorts += 1;
                intervals += claimed.len();
                claimed.sort_unstable();
                let mut merged: Vec<(u128, u128)> = Vec::with_capacity(claimed.len());
                for interval in claimed.drain(..) {
                    match merged.last_mut() {
                        Some(last) if interval.0 <= last.1 => {
                            last.1 = last.1.max(interval.1)
                        }
                        _ => merged.push(interval),
                    }
                }
                claimed = merged;
            }
        }
        (claimed, sorts, intervals)
    };
    let new = || {
        let mut claimed = Vec::new();
        for _ in 0..65 {
            claimed = Vec::new();
            let mut scratch = Vec::new();
            let mut claimed_bytes = 0;
            for segments in &writers {
                claimed_bytes =
                    claim_segments(&mut claimed, &mut scratch, segments, claimed_bytes);
            }
        }
        (claimed, 0, 0)
    };
    let (old_claimed, sorts, intervals) = old();
    assert_eq!((sorts, intervals), (520, 172_510), "a sort a writer, old");
    assert_eq!(new().0, old_claimed, "the merge claims the sorted set whole");
    assert_eq!(old_claimed.len(), 204);
    for (name, run) in [
        ("old", &old as &dyn Fn() -> (Vec<(u128, u128)>, usize, usize)),
        ("new", &new),
    ] {
        let mut ms = Vec::new();
        for _ in 0..401 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench mixed plan claimed merge {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Ignored: a bench, run explicitly. The mixed
/// plan's reverse walk at the phone chain's counts:
/// 65 distinct judgements, each claiming a plane
/// writer's last-row segment and seven colour
/// writers' 204 row segments apiece in reverse
/// order, the descriptor rows pitched past their
/// tight width so the claimed set stands 204
/// intervals whole. The first colour writer covers
/// the rows whole beside the plane's row, so the
/// six colour writers behind it claim nothing an
/// earlier writer could answer from. The old arm
/// re-merges the whole claimed set a colour writer
/// at a time, the production merge spelled whole;
/// the new arm is the production claim, stopping
/// where the claimed bytes meet the rows'. Median
/// a chain of 65 judgements.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_plan_claimed_covered_stop() {
    const BASE: u128 = 0x8000_0000;
    let rows: Vec<WriterSegment> = (0..204u128)
        .map(|row| WriterSegment {
            start: BASE + row * 2880,
            end: BASE + row * 2880 + 1440,
            dst: 0,
            src: 0,
        })
        .collect();
    let mut writers: Vec<Vec<WriterSegment>> = vec![vec![WriterSegment {
        start: BASE + 203 * 2880,
        end: BASE + 203 * 2880 + 1440,
        dst: 0,
        src: 0,
    }]];
    for _ in 0..7 {
        writers.push(
            rows.iter()
                .map(|segment| WriterSegment {
                    start: segment.start,
                    end: segment.end,
                    dst: 0,
                    src: 0,
                })
                .collect(),
        );
    }
    let row_bytes = 204 * 1440;
    let old = || {
        let mut visits = 0usize;
        let mut claimed: Vec<(u128, u128)> = Vec::new();
        for _ in 0..65 {
            claimed = Vec::new();
            let mut scratch: Vec<(u128, u128)> = Vec::new();
            for segments in &writers {
                scratch.clear();
                let (mut held, mut next) = (0, 0);
                while held < claimed.len() || next < segments.len() {
                    visits += 1;
                    let interval = if next == segments.len()
                        || (held < claimed.len() && claimed[held].0 <= segments[next].start)
                    {
                        let interval = claimed[held];
                        held += 1;
                        interval
                    } else {
                        let segment = &segments[next];
                        next += 1;
                        (segment.start, segment.end)
                    };
                    match scratch.last_mut() {
                        Some(last) if interval.0 <= last.1 => {
                            last.1 = last.1.max(interval.1)
                        }
                        _ => scratch.push(interval),
                    }
                }
                std::mem::swap(&mut claimed, &mut scratch);
            }
        }
        (claimed, visits)
    };
    let new = || {
        reset_claim_visits();
        let mut claimed = Vec::new();
        for _ in 0..65 {
            claimed = Vec::new();
            let mut scratch = Vec::new();
            let mut claimed_bytes = 0;
            for segments in &writers {
                claimed_bytes =
                    claim_segments(&mut claimed, &mut scratch, segments, claimed_bytes);
                if claimed_bytes == row_bytes {
                    break;
                }
            }
        }
        (claimed, claim_visits())
    };
    let (old_claimed, old_visits) = old();
    let (new_claimed, new_visits) = new();
    assert_eq!(old_visits, 172_510, "the whole set re-merged a writer, old");
    assert_eq!(new_visits, 13_390, "the walk stops covered whole, new");
    assert_eq!(new_claimed, old_claimed, "the claimed set stands whole");
    assert_eq!(old_claimed.len(), 204);
    for (name, run) in [
        ("old", &old as &dyn Fn() -> (Vec<(u128, u128)>, usize)),
        ("new", &new),
    ] {
        let mut ms = Vec::new();
        for _ in 0..401 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench mixed plan claimed covered stop {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// One pass start's seed judgement spells its covers
/// verdict once: the GPU seed's exact judgement, the
/// decode parts behind it, and - where the GPU seed
/// misses and the CPU seed answers - the CPU seed's
/// exact judgement and its seed bytes all answer from
/// the one spelling, and a refused exact judgement
/// spells once between the two seeds. A start owing
/// no seed spells nothing. Every answer is the fresh
/// spelling's answer.
#[test]
fn seed_covers_verdict_spelled_once_a_pass_start() {
    let _knob = knob_read_lock();
    let target = |width: u32, height: u32| RttTarget {
        data_addr: 0x1000,
        width,
        height,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: width,
    };
    let slot = |width: u32, height: u32| {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width,
            height,
            stride_px: width,
            format: 0,
            gamma: false,
        });
        slot.gpu = Some(null_colour(width, height).reference(0));
        slot.cpu = Some(vec![7; width as usize * height as usize * 4].into());
        slot
    };
    let support = ConvertSupport {
        shader: true,
        float_shader: true,
        byte: true,
        byte_lane: true,
        byte_word_snorm: true,
        byte_word_float: true,
        byte_float32: true,
        byte_decode: true,
        byte_decode_range: u64::MAX,
        byte_encode: true,
        byte_encode_raw: true,
        raw_seed: true,
        mip_unorm: true,
        mip_srgb: true,
        mip_half: true,
    };
    let no_materialise = |_: &[ColourRef]| -> Result<Vec<Arc<[u8]>>, VulkanError> {
        panic!("seed bytes are already on the CPU")
    };
    // A required seed the GPU composite spells whole:
    // the exact judgement and the decode parts behind
    // it share one covers spelling.
    let whole = target(8, 4);
    let live = [slot(8, 4), slot(4, 4)];
    reset_covers_judged();
    assert!(matches!(
        gpu_seed_judged(
            &whole,
            &live,
            &mut SeedJudgement::new(&whole, &live),
            support,
            &mut |_| true,
            &mut |_| true,
            &mut |_| true
        ),
        Some(SeedPlan::Decode { .. })
    ));
    assert_eq!(covers_judged(), 1, "gpu composite seed spells covers once");
    // The same seed where the decode pipeline probe
    // refuses: the GPU seed misses behind its decode
    // parts and the CPU seed answers, its exact
    // judgement and seed bytes from the same spelling.
    let oracle = overlap_seed(&whole, &mut [slot(8, 4), slot(4, 4)], &no_materialise)
        .expect("seed")
        .bytes()
        .expect("oracle seed bytes");
    reset_covers_judged();
    let mut live = [slot(8, 4), slot(4, 4)];
    let mut judgement = SeedJudgement::new(&whole, &live);
    assert!(gpu_seed_judged(
        &whole,
        &live,
        &mut judgement,
        support,
        &mut |_| true,
        &mut |_| false,
        &mut |_| true
    )
    .is_none());
    let seed = overlap_seed_judged(&whole, &mut live, &mut judgement, &no_materialise)
        .expect("seed")
        .bytes()
        .expect("cpu seed bytes");
    assert_eq!(seed, oracle);
    assert_eq!(covers_judged(), 1, "gpu miss and cpu seed spell covers once");
    // Rows no standing surface covers: both seeds
    // refuse on the one exact spelling.
    let taller = target(8, 8);
    reset_covers_judged();
    let mut live = [slot(8, 4)];
    let mut judgement = SeedJudgement::new(&taller, &live);
    assert!(gpu_seed_judged(
        &taller,
        &live,
        &mut judgement,
        support,
        &mut |_| true,
        &mut |_| true,
        &mut |_| true
    )
    .is_none());
    assert!(matches!(
        overlap_seed_judged(&taller, &mut live, &mut judgement, &no_materialise).expect("seed"),
        OverlapSeed::Refused
    ));
    assert_eq!(covers_judged(), 1, "refused exact spells covers once");
    // The exact image standing alone owes no seed and
    // spells no covers judgement.
    reset_covers_judged();
    let mut live = [slot(8, 4)];
    let mut judgement = SeedJudgement::new(&whole, &live);
    assert!(gpu_seed_judged(
        &whole,
        &live,
        &mut judgement,
        support,
        &mut |_| true,
        &mut |_| true,
        &mut |_| true
    )
    .is_none());
    assert!(matches!(
        overlap_seed_judged(&whole, &mut live, &mut judgement, &no_materialise).expect("seed"),
        OverlapSeed::NotNeeded
    ));
    assert_eq!(covers_judged(), 0, "no seed spells no covers");
}

/// One pass start's seed stages spell the target
/// descriptor, the standing list and the touching
/// list once between them: the GPU seed, its decode
/// parts and - where the GPU seed misses - the CPU
/// seed and its seed bytes answer from the one
/// spelling of each, a refused exact judgement
/// spells no touching list, and a start owing no
/// seed spells none of them. Every answer is the
/// fresh spelling's answer.
#[test]
fn seed_lists_and_descriptor_spelled_once_a_pass_start() {
    let _knob = knob_read_lock();
    let target = |width: u32, height: u32| RttTarget {
        data_addr: 0x1000,
        width,
        height,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: width,
    };
    let slot = |width: u32, height: u32| {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width,
            height,
            stride_px: width,
            format: 0,
            gamma: false,
        });
        slot.gpu = Some(null_colour(width, height).reference(0));
        slot.cpu = Some(vec![7; width as usize * height as usize * 4].into());
        slot
    };
    let support = ConvertSupport {
        shader: true,
        float_shader: true,
        byte: true,
        byte_lane: true,
        byte_word_snorm: true,
        byte_word_float: true,
        byte_float32: true,
        byte_decode: true,
        byte_decode_range: u64::MAX,
        byte_encode: true,
        byte_encode_raw: true,
        raw_seed: true,
        mip_unorm: true,
        mip_srgb: true,
        mip_half: true,
    };
    let no_materialise = |_: &[ColourRef]| -> Result<Vec<Arc<[u8]>>, VulkanError> {
        panic!("seed bytes are already on the CPU")
    };
    // A required seed the GPU composite spells whole:
    // descriptor, standing and touching once, the
    // decode parts answering from the touching list
    // the GPU seed spelled.
    let whole = target(8, 4);
    let live = [slot(8, 4), slot(4, 4)];
    reset_seed_spells();
    assert!(matches!(
        gpu_seed_judged(
            &whole,
            &live,
            &mut SeedJudgement::new(&whole, &live),
            support,
            &mut |_| true,
            &mut |_| true,
            &mut |_| true
        ),
        Some(SeedPlan::Decode { .. })
    ));
    assert_eq!(seed_spells(), (1, 1, 1), "gpu composite seed spells each once");
    // The same seed where the decode pipeline probe
    // refuses: the CPU seed behind the miss and its
    // seed bytes spell none of them again.
    let oracle = overlap_seed(&whole, &mut [slot(8, 4), slot(4, 4)], &no_materialise)
        .expect("seed")
        .bytes()
        .expect("oracle seed bytes");
    reset_seed_spells();
    let mut live = [slot(8, 4), slot(4, 4)];
    let mut judgement = SeedJudgement::new(&whole, &live);
    assert!(gpu_seed_judged(
        &whole,
        &live,
        &mut judgement,
        support,
        &mut |_| true,
        &mut |_| false,
        &mut |_| true
    )
    .is_none());
    let seed = overlap_seed_judged(&whole, &mut live, &mut judgement, &no_materialise)
        .expect("seed")
        .bytes()
        .expect("cpu seed bytes");
    assert_eq!(seed, oracle);
    assert_eq!(seed_spells(), (1, 1, 1), "gpu miss and cpu seed spell each once");
    // Rows no standing surface covers: both seeds
    // refuse on the one descriptor and standing list,
    // and no touching list is spelled.
    let taller = target(8, 8);
    reset_seed_spells();
    let mut live = [slot(8, 4)];
    let mut judgement = SeedJudgement::new(&taller, &live);
    assert!(gpu_seed_judged(
        &taller,
        &live,
        &mut judgement,
        support,
        &mut |_| true,
        &mut |_| true,
        &mut |_| true
    )
    .is_none());
    assert!(matches!(
        overlap_seed_judged(&taller, &mut live, &mut judgement, &no_materialise).expect("seed"),
        OverlapSeed::Refused
    ));
    assert_eq!(seed_spells(), (1, 1, 0), "refused exact spells no touching");
    // The exact image standing alone owes no seed and
    // spells none of them.
    reset_seed_spells();
    let mut live = [slot(8, 4)];
    let mut judgement = SeedJudgement::new(&whole, &live);
    assert!(gpu_seed_judged(
        &whole,
        &live,
        &mut judgement,
        support,
        &mut |_| true,
        &mut |_| true,
        &mut |_| true
    )
    .is_none());
    assert!(matches!(
        overlap_seed_judged(&whole, &mut live, &mut judgement, &no_materialise).expect("seed"),
        OverlapSeed::NotNeeded
    ));
    assert_eq!(seed_spells(), (0, 0, 0), "no seed spells none of them");
}

/// Ignored: a bench, run explicitly. The judgement
/// stages of one required seed's pass start at a
/// 360x204 extent over two standing surfaces, 65
/// starts a run: the GPU composite's exact judgement
/// and decode parts, and the CPU seed behind a
/// refused decode probe - exact, decode parts, exact
/// again and the seed bytes - each spelled fresh a
/// stage and carried through one verdict. The stages
/// around the judgement - touching, copies, the
/// materialisation - are the same both ways and sit
/// outside the bench. Median a run.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_seed_judgement_carried() {
    let _knob = knob_read_lock();
    let target = RttTarget {
        data_addr: 0x1000,
        width: 360,
        height: 204,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 360,
    };
    let descriptor = target_descriptor(&target).expect("descriptor");
    let surface = |width: u32| TargetSurface {
        addr: 0x1000,
        width,
        height: 204,
        stride_px: width,
        format: 0,
        gamma: false,
    };
    let surfaces = [surface(360), surface(180)];
    let readbacks = [vec![7; 360 * 204 * 4], vec![9; 180 * 204 * 4]];
    let with_bytes: Vec<(TargetSurface, &[u8])> = surfaces
        .iter()
        .zip(&readbacks)
        .map(|(surface, readback)| (*surface, readback.as_slice()))
        .collect();
    let gpu_fresh = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            answered += exact_overlay_sample(&descriptor, &surfaces) as usize;
            answered += guest_decode_parts(&descriptor, &surfaces).is_some() as usize;
        }
        answered
    };
    let gpu_carried = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut verdict = OverlayVerdict::default();
            answered += verdict.covers(&descriptor, &surfaces, &[]) as usize;
            answered +=
                guest_decode_parts_judged(&descriptor, &surfaces, &mut verdict).is_some()
                    as usize;
        }
        answered
    };
    let cpu_fresh = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            answered += exact_overlay_sample(&descriptor, &surfaces) as usize;
            answered += guest_decode_parts(&descriptor, &surfaces).is_some() as usize;
            answered += exact_overlay_sample(&descriptor, &surfaces) as usize;
            answered += overlay_seed_bytes(&target, &with_bytes)
                .expect("seed bytes")
                .len();
        }
        answered
    };
    let cpu_carried = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut verdict = OverlayVerdict::default();
            answered += verdict.covers(&descriptor, &surfaces, &[]) as usize;
            answered +=
                guest_decode_parts_judged(&descriptor, &surfaces, &mut verdict).is_some()
                    as usize;
            answered += verdict.covers(&descriptor, &surfaces, &[]) as usize;
            answered += overlay_seed_bytes_judged(&target, &descriptor, &with_bytes, &mut verdict)
                .expect("seed bytes")
                .len();
        }
        answered
    };
    assert_eq!(gpu_fresh(), 65 * 2);
    assert_eq!(gpu_carried(), 65 * 2);
    assert_eq!(cpu_fresh(), cpu_carried());
    for (name, run) in [
        ("gpu fresh", &gpu_fresh as &dyn Fn() -> usize),
        ("gpu carried", &gpu_carried),
        ("cpu fresh", &cpu_fresh),
        ("cpu carried", &cpu_carried),
    ] {
        let mut ms = Vec::new();
        for _ in 0..101 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!("bench seed judgement {name}: median {:.4}ms", ms[ms.len() / 2]);
    }
}

/// Ignored: a bench, run explicitly. The descriptor
/// and list stages of one required seed's pass start
/// at a 360x204 extent over two standing surfaces,
/// 65 starts a run: the GPU composite's descriptor,
/// standing and touching lists, exact judgement and
/// decode parts, and the CPU seed behind a refused
/// decode probe spelling each again a stage - the
/// seed bytes' paint excluded both ways, as the
/// materialisation and copies are - against the
/// same stages answering from the judgement's
/// carried descriptor and lists. Median a run.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_seed_lists_carried() {
    let _knob = knob_read_lock();
    let target = RttTarget {
        data_addr: 0x1000,
        width: 360,
        height: 204,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 360,
    };
    let slot = |width: u32| {
        let mut slot = LiveColour::new(TargetSurface {
            addr: 0x1000,
            width,
            height: 204,
            stride_px: width,
            format: 0,
            gamma: false,
        });
        slot.gpu = Some(null_colour(width, 204).reference(0));
        slot.cpu = Some(vec![7; width as usize * 204 * 4].into());
        slot
    };
    let live = [slot(360), slot(180)];
    // The descriptor and lists spelled fresh a
    // stage, as the seed stages spelled them before
    // the judgement carried them; the covers verdict
    // already rode the judgement and rides both.
    let fresh_stage = |verdict: &mut OverlayVerdict, answered: &mut usize| {
        let descriptor = target_descriptor(&target).expect("descriptor");
        let standing: Vec<usize> = live
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.standing)
            .map(|(index, _)| index)
            .collect();
        let surfaces: Vec<TargetSurface> =
            standing.iter().map(|&index| live[index].surface).collect();
        *answered += verdict.covers(&descriptor, &surfaces, &[]) as usize;
        let touching: Vec<usize> = surfaces
            .iter()
            .enumerate()
            .filter(|(_, surface)| {
                surface_tight_intersects_descriptor(&descriptor, surface)
            })
            .map(|(index, _)| index)
            .collect();
        *answered += standing.len() + touching.len();
        (descriptor, surfaces)
    };
    let gpu_fresh = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let earlier: Vec<(TargetSurface, bool)> =
                live.iter().map(|slot| (slot.surface, slot.standing)).collect();
            answered += (seed_need(&target, &earlier) == SeedNeed::Required) as usize;
            let mut verdict = OverlayVerdict::default();
            let (descriptor, surfaces) = fresh_stage(&mut verdict, &mut answered);
            answered += guest_decode_parts_judged(&descriptor, &surfaces, &mut verdict)
                .is_some() as usize;
        }
        answered
    };
    let cpu_fresh = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let earlier: Vec<(TargetSurface, bool)> =
                live.iter().map(|slot| (slot.surface, slot.standing)).collect();
            answered += (seed_need(&target, &earlier) == SeedNeed::Required) as usize;
            let mut verdict = OverlayVerdict::default();
            let (descriptor, surfaces) = fresh_stage(&mut verdict, &mut answered);
            answered += guest_decode_parts_judged(&descriptor, &surfaces, &mut verdict)
                .is_some() as usize;
            fresh_stage(&mut verdict, &mut answered);
            answered += target_descriptor(&target).is_some() as usize;
        }
        answered
    };
    // The same stages answering from the carried
    // judgement: each spelling after the first reads
    // the descriptor and lists already spelled.
    let carried_stage = |judgement: &mut SeedJudgement, answered: &mut usize| {
        let SeedJudgement {
            earlier,
            verdict,
            descriptor: descriptor_slot,
            standing,
            surfaces,
            standing_spelled,
            touching,
            touching_spelled,
            ..
        } = judgement;
        let descriptor = spell_seed_descriptor(descriptor_slot, &target).expect("descriptor");
        spell_seed_standing(earlier, standing, surfaces, standing_spelled);
        *answered += verdict.covers(descriptor, surfaces, &[]) as usize;
        spell_seed_touching(descriptor, surfaces, touching, touching_spelled);
        *answered += standing.len() + touching.len();
    };
    let gpu_carried = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut judgement = SeedJudgement::new(&target, &live);
            answered += (judgement.need == SeedNeed::Required) as usize;
            carried_stage(&mut judgement, &mut answered);
            let SeedJudgement {
                verdict,
                descriptor: descriptor_slot,
                surfaces,
                touching,
                ..
            } = &mut judgement;
            let descriptor =
                spell_seed_descriptor(descriptor_slot, &target).expect("descriptor");
            answered +=
                guest_decode_parts_judged_touching(descriptor, surfaces, verdict, touching)
                    .is_some() as usize;
        }
        answered
    };
    let cpu_carried = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut judgement = SeedJudgement::new(&target, &live);
            answered += (judgement.need == SeedNeed::Required) as usize;
            carried_stage(&mut judgement, &mut answered);
            let SeedJudgement {
                verdict,
                descriptor: descriptor_slot,
                surfaces,
                touching,
                ..
            } = &mut judgement;
            let descriptor =
                spell_seed_descriptor(descriptor_slot, &target).expect("descriptor");
            answered +=
                guest_decode_parts_judged_touching(descriptor, surfaces, verdict, touching)
                    .is_some() as usize;
            carried_stage(&mut judgement, &mut answered);
            answered += spell_seed_descriptor(&mut judgement.descriptor, &target).is_some()
                as usize;
        }
        answered
    };
    assert_eq!(gpu_fresh(), gpu_carried());
    assert_eq!(cpu_fresh(), cpu_carried());
    for (name, run) in [
        ("gpu fresh", &gpu_fresh as &dyn Fn() -> usize),
        ("gpu carried", &gpu_carried),
        ("cpu fresh", &cpu_fresh),
        ("cpu carried", &cpu_carried),
    ] {
        let mut ms = Vec::new();
        for _ in 0..101 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!("bench seed lists {name}: median {:.4}ms", ms[ms.len() / 2]);
    }
}

/// Ignored: a bench, run explicitly. The overlay
/// covers stages at the phone log's bound count: 65
/// distinct judgements, each falling through the byte
/// parts and the decode parts to the exact overlay,
/// a window descriptor over one standing surface,
/// spelled fresh a stage and carried through them.
/// Median a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_overlay_covers_stages_bound() {
    let (mut tex, surface, _) = overlay_window_shape(64, 102, 360, 204);
    tex.base_format = 0x0c;
    let fresh = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            answered += byte_view_parts(&tex, &[surface]).is_some() as usize;
            answered += guest_decode_parts(&tex, &[surface]).is_some() as usize;
            answered += exact_overlay_sample(&tex, &[surface]) as usize;
        }
        answered
    };
    let carried = || {
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut verdict = OverlayVerdict::default();
            answered += byte_view_parts_judged(&tex, &[surface], &mut verdict).is_some() as usize;
            answered +=
                guest_decode_parts_judged(&tex, &[surface], &mut verdict).is_some() as usize;
            answered += verdict.covers(&tex, &[surface], &[]) as usize;
        }
        answered
    };
    assert_eq!(fresh(), 65 * 3);
    assert_eq!(carried(), 65 * 3);
    for (name, run) in [("fresh", &fresh as &dyn Fn() -> usize), ("carried", &carried)] {
        let mut ms = Vec::new();
        for _ in 0..101 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench overlay covers stages {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Ignored: a bench, run explicitly. The touching
/// list at the phone log's bound count: 65 distinct
/// judgements, each falling through the byte parts
/// to the decode parts, a window descriptor over the
/// first of seven standing surfaces, the list spelled
/// fresh a stage and carried through them. The
/// covers verdict carries in both arms, as it
/// already did. Median a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_touching_list_stages_bound() {
    let (mut tex, surface, _) = overlay_window_shape(64, 102, 360, 204);
    tex.base_format = 0x0c;
    let surfaces: Vec<TargetSurface> = (0..7u32)
        .map(|at| TargetSurface {
            addr: surface.addr + at * 0x20_0000,
            ..surface
        })
        .collect();
    let fresh = || {
        reset_seed_spells();
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut verdict = OverlayVerdict::default();
            answered += byte_view_parts_judged(&tex, &surfaces, &mut verdict).is_some() as usize;
            answered +=
                guest_decode_parts_judged(&tex, &surfaces, &mut verdict).is_some() as usize;
        }
        (answered, seed_spells().2)
    };
    let carried = || {
        reset_seed_spells();
        let mut answered = 0usize;
        for _ in 0..65 {
            let mut verdict = OverlayVerdict::default();
            let mut touching = TouchingList::default();
            answered += byte_view_parts_mixed_touching(
                &tex,
                &surfaces,
                &[],
                &mut verdict,
                &mut touching,
            )
            .is_some() as usize;
            answered += guest_decode_parts_mixed_touching(
                &tex,
                &surfaces,
                &[],
                &mut verdict,
                &mut touching,
            )
            .is_some() as usize;
        }
        (answered, seed_spells().2)
    };
    assert_eq!(fresh(), (65 * 2, 130), "a list a stage, fresh");
    assert_eq!(carried(), (65 * 2, 65), "one list a judgement, carried");
    for (name, run) in [
        ("fresh", &fresh as &dyn Fn() -> (usize, usize)),
        ("carried", &carried),
    ] {
        let mut ms = Vec::new();
        for _ in 0..101 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench touching list stages {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Ignored: a bench, run explicitly. The mixed
/// judgement at the phone log's bound count: 65
/// distinct judgements, each a 360x204 window over
/// one standing surface crossing into a plane over
/// its last sixteen rows, judged whole and falling
/// through the mixed byte parts to the decode parts,
/// the parts spelling covers fresh behind the plan
/// and answering from the verdict the plan seeds.
/// Median a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_mixed_plan_covers_bound() {
    let (mut tex, surface, _) = overlay_window_shape(64, 102, 360, 204);
    tex.base_format = 0x0c;
    let writer = PlaneWriter {
        depth_addr: tex.data_addr + 188 * tex.row_bytes,
        stencil_addr: 0,
        width: 360,
        height: 16,
        stride_samples: 360,
        guest_format: 0,
        layout: PlaneLayout::Linear,
    };
    let writers = [
        ByteWriter::Colour(0),
        ByteWriter::Plane {
            ranges: writer.ranges(),
            writer: Some(writer),
        },
    ];
    let range = u64::from(tex.height) * u64::from(tex.row_bytes);
    // One judgement whole: the plan, its injected
    // intervals as the mixed bind spells them, and
    // the byte and decode parts behind it.
    let judge = |seeded: bool| {
        let mut answered = 0usize;
        for _ in 0..65 {
            let (_, mixed, mixed_injects, verdict) =
                judge_mixed_plane(&tex, range, false, false, &[surface], &writers)
                    .expect("judged");
            let plan = mixed.expect("mixed plan");
            answered += mixed_injects as usize;
            let desc_tight = tex.width as usize * 4;
            let injected: Vec<(u128, u128)> = plan
                .injections
                .iter()
                .flat_map(|injection| &injection.segments)
                .map(|&(dst, _, len)| {
                    let start = tex.data_addr as u128
                        + (dst / desc_tight) as u128 * tex.row_bytes as u128
                        + (dst % desc_tight) as u128;
                    (start, start + len as u128)
                })
                .collect();
            let mut verdict = if seeded {
                verdict
            } else {
                OverlayVerdict::default()
            };
            answered +=
                byte_view_parts_mixed(&tex, &[surface], &injected, &mut verdict).is_some()
                    as usize;
            answered +=
                guest_decode_parts_mixed(&tex, &[surface], &injected, &mut verdict).is_some()
                    as usize;
        }
        answered
    };
    assert_eq!(judge(false), 65 * 3);
    assert_eq!(judge(true), 65 * 3);
    for (name, seeded) in [("fresh", false), ("seeded", true)] {
        let mut ms = Vec::new();
        for _ in 0..101 {
            let started = std::time::Instant::now();
            std::hint::black_box(judge(seeded));
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench mixed plan covers {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Ignored: a bench, run explicitly. The mixed-plane
/// tight-row judgement at the phone log's bound counts:
/// 65 distinct claimed judgements, each against the
/// depth and stencil ranges of seven earlier passes
/// (910 range judgements), a window descriptor and the
/// whole surface, every range missing the tight rows so
/// the walk priced every row. Median a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_descriptor_tight_range_bound() {
    for (name, width, height) in [("window-360x204", 360, 204), ("whole-720x408", 720, 408)] {
        let (tex, _, _) = overlay_window_shape(64, 102, width, height);
        let run = || {
            let mut hits = 0usize;
            for _ in 0..65 * 14 {
                hits += descriptor_tight_intersects_range(
                    &tex,
                    0x8000_0000 + 0x20_0000,
                    720 * 408 * 4,
                ) as usize;
            }
            hits
        };
        assert_eq!(run(), 0);
        let mut ms = Vec::new();
        for _ in 0..101 {
            let started = std::time::Instant::now();
            std::hint::black_box(run());
            ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "bench descriptor tight range {name}: median {:.4}ms",
            ms[ms.len() / 2]
        );
    }
}

/// Plan-rest cost of the measured chain shape: eight
/// scenes, 37 draws each (296 whole), eight draw states
/// rotating a scene (solid/textured programs, blend,
/// depth, stencil, cull, viewport and region clip), a
/// distinct SA bank and geometry allocation a draw as
/// the capture hands them. The draw-state cache holds
/// across scenes and frames, so a warmed chain plans
/// every state from it and the rest is what a steady
/// frame still pays per draw. Ignored: a bench, run
/// explicitly, median of the plan split a chain; the
/// rest is plan minus pipeline, geometry and texture,
/// as the chain timing line spells it.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_measured_chain_plan_rest() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let solid = draw([1.0, 0.0, 0.0, 1.0]);
    let textured = textured_draw(2, 0.0, 1.0);
    let mut scenes = Vec::new();
    for scene_at in 0..8usize {
        let mut draws = Vec::new();
        for at in 0..37usize {
            let variant = at % 8;
            let mut draw = if variant % 2 == 0 {
                solid.clone()
            } else {
                textured.clone()
            };
            {
                let gxp = draw.gxp.as_mut().expect("gxp");
                // Distinct allocations a draw, as captured.
                gxp.vert_sa = vec![at as u8; 128].into();
                gxp.frag_sa = vec![at as u8; 128].into();
                gxp.vertices = Arc::from(&gxp.vertices[..]);
                gxp.indices = Arc::from(&gxp.indices[..]);
                if variant & 2 != 0 {
                    gxp.blend_state = [15, 1, 1, 4, 5, 4, 5];
                }
                if variant & 4 != 0 {
                    gxp.depth_write = false;
                    gxp.depth_func = 7 << 22;
                    gxp.stencil[6] = 3;
                    gxp.cull_mode = 1;
                    draw.space = DrawSpace::Mvp([0.0; 16]);
                }
                let viewport = if variant & 1 == 0 {
                    [16.0, 16.0, 18.0, -18.0, 0.5, 0.5]
                } else {
                    [48.0, 16.0, 18.0, -18.0, 0.5, 0.5]
                };
                gxp.viewport = viewport;
                draw.viewport = viewport;
            }
            if variant & 2 != 0 {
                draw.region_clip = RegionClip {
                    mode: RegionClip::INSIDE,
                    rect: [0, 0, 31, 35],
                };
            }
            draws.push(draw);
        }
        let mut scene = scene(draws);
        let target = scene.target.as_mut().expect("target");
        target.data_addr = 0x1_0000 + scene_at as u32 * 0x1_0000;
        target.width = 64;
        target.height = 36;
        target.stride_px = 64;
        scenes.push(scene);
    }
    assert_eq!(
        scenes.iter().map(|scene| scene.draws.len()).sum::<usize>(),
        296
    );
    let clear = [0.0, 0.0, 0.0, 1.0];
    for _ in 0..5 {
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 64 * 36 * 4)
                .expect("warm chain"),
        );
    }
    let mut plan_ms = Vec::new();
    let mut pipe_ms = Vec::new();
    let mut geom_ms = Vec::new();
    let mut tex_ms = Vec::new();
    let mut rest_ms = Vec::new();
    for _ in 0..31 {
        // Cumulative fields, not the windowed chain
        // timing: the window resets every 30 chains.
        let before = (
            renderer.plan_time,
            renderer.state.plan_split.pipeline,
            renderer.state.plan_split.geometry,
            renderer.state.plan_split.texture,
            renderer.state.pipe_stats.hits,
            renderer.state.pipe_stats.misses,
            renderer.state.draw_state_hits,
            renderer.state.draw_state_misses,
        );
        reset_depth_probes();
        reset_sampler_probes();
        reset_sa_probes();
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 64 * 36 * 4)
                .expect("bench chain"),
        );
        assert_eq!(
            (
                renderer.state.pipe_stats.hits - before.4,
                renderer.state.pipe_stats.misses - before.5,
            ),
            (296, 0),
            "every draw hits a warmed pipeline"
        );
        assert_eq!(
            (
                renderer.state.draw_state_hits - before.6,
                renderer.state.draw_state_misses - before.7,
            ),
            (296, 0),
            "warmed states hit across scenes and frames"
        );
        // Eight states a scene probe the depth-block
        // map once each; the other 232 draws answer
        // from the state memo.
        assert_eq!(depth_probe_count(), 64, "depth probes a chain");
        // Eighteen textured draws a scene bind one
        // sampler state: one index probe a scene, the
        // other seventeen answering from the memo.
        assert_eq!(sampler_probe_count(), 8, "sampler probes a chain");
        // Two stage banks a draw, every allocation
        // distinct and no dedup hit: one entry probe a
        // bank, where a lookup-then-insert spelling
        // hashed each miss twice.
        assert_eq!(sa_probe_count(), 592, "SA probes a chain");
        let (plan, pipe, geom, tex) = (
            renderer.plan_time - before.0,
            renderer.state.plan_split.pipeline - before.1,
            renderer.state.plan_split.geometry - before.2,
            renderer.state.plan_split.texture - before.3,
        );
        plan_ms.push(plan.as_secs_f64() * 1000.0);
        pipe_ms.push(pipe.as_secs_f64() * 1000.0);
        geom_ms.push(geom.as_secs_f64() * 1000.0);
        tex_ms.push(tex.as_secs_f64() * 1000.0);
        rest_ms.push(plan_rest(plan, pipe, geom, tex).as_secs_f64() * 1000.0);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "bench measured chain plan: plan median {:.3}ms, pipe {:.3}ms, geom {:.3}ms, tex {:.3}ms, rest {:.3}ms",
        median(&mut plan_ms),
        median(&mut pipe_ms),
        median(&mut geom_ms),
        median(&mut tex_ms),
        median(&mut rest_ms),
    );
}

/// A flat 256x256 texture replicated onto a cube sampler,
/// a fresh cache key a scene so every scene uploads: the
/// staging a replicated face moves through planning and
/// the staging write, beside the six layer copies the GPU
/// still makes. Ignored: a bench, run explicitly, median
/// scene time with the staged bytes and the submit arena
/// write a scene beside it.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_replicated_cube_upload() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let face: Vec<u8> = (0..256 * 256 * 4).map(|at| (at % 251) as u8).collect();
    let draws: Vec<GxmDraw> = (0..56)
        .map(|at| {
            let mut draw = cube_draw([1.0, 0.0, 0.0]);
            let tex = &mut Arc::make_mut(&mut draw.gxp.as_mut().expect("gxp").textures)[0].tex;
            tex.key = 0xc100 + at;
            tex.width = 256;
            tex.height = 256;
            tex.faces = 1;
            tex.row_bytes = 1024;
            tex.levels = 1;
            tex.rgba = Texels::ready(face.clone());
            draw
        })
        .collect();
    let staged_before = renderer.state.texture_upload_bytes;
    let arena_write_before = renderer.state.submit_split.arena_write;
    let mut scene_ms = Vec::new();
    for (at, draw) in draws.into_iter().enumerate() {
        let started = std::time::Instant::now();
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![draw]), clear)
                .expect("replicated cube bench scene"),
        );
        std::hint::black_box(&pixels);
        if at >= 5 {
            scene_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        }
    }
    scene_ms.sort_by(f64::total_cmp);
    eprintln!(
        "bench replicated cube: scene median {:.3}ms, staged {} bytes a scene, submit arena write {:.3}ms a scene",
        scene_ms[scene_ms.len() / 2],
        (renderer.state.texture_upload_bytes - staged_before) / 56,
        (renderer.state.submit_split.arena_write - arena_write_before).as_secs_f64() * 1000.0
            / 56.0,
    );
}

/// The measured chain's depth shape: eight 720x408
/// float passes, each storing its depth surface for a
/// later reader and none loading one, so every pass
/// stages a retained depth image of its own. Ignored:
/// a bench, run explicitly, median submit-recording
/// time a chain beside the depth images created a
/// chain; a steady chain creates none where the pool
/// serves every store.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_depth_store_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut scenes = Vec::new();
    for scene_at in 0..8usize {
        let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0]); 4]);
        let target = scene.target.as_mut().expect("target");
        target.data_addr = 0x8000_0000 + scene_at as u32 * 0x20_0000;
        target.width = 720;
        target.height = 408;
        target.stride_px = 720;
        target.format = 0x4100_0000;
        scene.depth_addr = 0x9000_0000 + scene_at as u32 * 0x20_0000;
        scene.zls_control = 0x4;
        scenes.push(scene);
    }
    let clear = [0.0, 0.0, 0.0, 1.0];
    for _ in 0..5 {
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 0)
                .expect("warm chain"),
        );
    }
    let mut submit_ms = Vec::new();
    let mut wall_ms = Vec::new();
    let created_before = renderer.state.depth_images_created;
    for _ in 0..31 {
        let submit_before = renderer.submit_time;
        let started = std::time::Instant::now();
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 0)
                .expect("bench chain"),
        );
        assert_eq!(targets.len(), 8);
        wall_ms.push(started.elapsed().as_secs_f64() * 1000.0);
        submit_ms.push((renderer.submit_time - submit_before).as_secs_f64() * 1000.0);
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    assert_eq!(
        renderer.state.depth_images_created, created_before,
        "a steady depth-store chain creates no depth image"
    );
    eprintln!(
        "bench depth-store chain: submit median {:.3}ms, wall median {:.3}ms, depth-new 0/chain",
        median(&mut submit_ms),
        median(&mut wall_ms),
    );
}

/// The measured chain's eight float passes need eight scene
/// resource sets at once: recycle runs only at finish, so a
/// set rejected by the pool byte cap is destroyed and its
/// replacement created again next chain. Priced by the real
/// images a set holds, all eight fit the cap and a steady
/// chain creates none.
#[test]
fn measured_chain_scene_sets_all_stay_pooled() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let chain = |renderer: &mut GxmSceneRenderer, base: u32| {
        let scenes: Vec<RenderScene> = (0..8u32)
            .map(|at| {
                let mut s = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
                let target = s.target.as_mut().expect("target");
                target.data_addr = base + at * 0x20_0000;
                target.width = 720;
                target.height = 408;
                target.format = 0x4100_0000;
                target.stride_px = 720;
                s
            })
            .collect();
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 1024)
                .expect("measured chain"),
        )
    };
    // Two chains absorb load-variant render-pass shapes;
    // the third is the steady state the cap must hold.
    let _ = chain(&mut renderer, 0x8000_0000);
    let _ = chain(&mut renderer, 0x8000_0000);
    let created_before = renderer.state.resources_created;
    let targets = chain(&mut renderer, 0x8000_0000);
    assert_eq!(targets.len(), 8);
    assert_eq!(
        renderer.state.resources_created - created_before,
        0,
        "a steady measured chain creates no scene resource set, pooled {}", renderer.pooled.len()
    );
    // A fresh-address chain draws the clear variant: its
    // sets evict the oldest load-variant sets past the cap
    // instead of being destroyed whole, so returning to the
    // load variant reuses the survivors and creates only
    // the evicted share.
    let _ = chain(&mut renderer, 0x9000_0000);
    let created_before = renderer.state.resources_created;
    let _ = chain(&mut renderer, 0x8000_0000);
    assert_eq!(
        renderer.state.resources_created - created_before,
        4,
        "eviction displaced half the load sets, pooled {}", renderer.pooled.len()
    );
}

/// Bench twin of the pooled-sets test: wall a steady
/// measured-shape chain, resources created a chain beside
/// it. Ignored: run explicitly.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_measured_chain_scene_sets() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let chain = |renderer: &mut GxmSceneRenderer| {
        let scenes: Vec<RenderScene> = (0..8u32)
            .map(|at| {
                let mut s = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
                let target = s.target.as_mut().expect("target");
                target.data_addr = 0x8000_0000 + at * 0x20_0000;
                target.width = 720;
                target.height = 408;
                target.format = 0x4100_0000;
                target.stride_px = 720;
                s
            })
            .collect();
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 1024)
                .expect("measured chain"),
        )
    };
    let _ = chain(&mut renderer);
    let _ = chain(&mut renderer);
    let created_before = renderer.state.resources_created;
    let mut wall_ms = Vec::new();
    for _ in 0..30 {
        let started = std::time::Instant::now();
        let _ = chain(&mut renderer);
        wall_ms.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    wall_ms.sort_by(f64::total_cmp);
    eprintln!(
        "bench measured chain scene sets: wall median {:.3}ms, resources created {}/chain",
        wall_ms[wall_ms.len() / 2],
        (renderer.state.resources_created - created_before) / 30,
    );
}

/// Geometry landing in the arena filled in place, at
/// every sighting: the first repacks and clamps straight
/// into its reservation, the second builds the cache's
/// blob the same way and copies it in, the third copies
/// the held blob in or promotes it resident. The texels
/// are the fullscreen red triangle exact at each
/// sighting, so a reservation byte the fill left
/// unwritten - a lane, an index, the zero vertex's tail
/// - would paint from whatever the arena held before.
/// Hosts without Vulkan skip.
#[test]
fn filled_arena_geometry_draws_exact_texels_at_every_sighting() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // One allocation pair named by every round: the
    // sightings are the cache's, in order.
    let held = draw([1.0, 0.0, 0.0, 1.0]);
    for sighting in 0..4 {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(vec![held.clone()]), clear)
                .expect("filled geometry scene"),
        );
        assert_eq!(
            pixels,
            [255, 0, 0, 255].repeat(32),
            "sighting {sighting} paints the triangle exact"
        );
    }
    let (hits, misses) = renderer.state.vertices.stats();
    assert!(
        hits >= 2 && misses >= 2,
        "sightings walked miss then hit: {hits} hits {misses} misses"
    );
}

/// The arena geometry fill the logged chain pays: 296
/// placements of 12,352 bytes, 3,660 KB a chain, copied
/// over a zero-fill first as the zeroed reservation
/// spelled it, then filled in place as it spells now,
/// alternating rounds in one process so host contention
/// prices both. Ignored: a bench, run explicitly,
/// median a chain a spelling; the bytes are asserted
/// exact a round, so the cheaper spelling is the same
/// arena.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_arena_geometry_fill() {
    const PLACEMENTS: usize = 296;
    const BYTES: usize = 12_352;
    let source: Vec<u8> = (0..BYTES).map(|at| (at % 251) as u8).collect();
    let mut arena: Vec<u8> = Vec::with_capacity(PLACEMENTS * BYTES);
    let mut zeroed_ms = Vec::new();
    let mut filled_ms = Vec::new();
    for round in 0..31 {
        for filled in [false, true] {
            arena.clear();
            let started = std::time::Instant::now();
            for _ in 0..PLACEMENTS {
                if filled {
                    // SAFETY: the copy writes every
                    // reserved byte and reads none of it.
                    unsafe {
                        arena_reserve_filled(&mut arena, BYTES, 32, |dst| {
                            dst.copy_from_slice(&source)
                        })
                        .expect("filled placement");
                    }
                } else {
                    let offset = arena_reserve(&mut arena, BYTES, 32).expect("zeroed placement");
                    arena[offset as usize..offset as usize + BYTES].copy_from_slice(&source);
                }
            }
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(arena.len(), PLACEMENTS * BYTES);
            assert_eq!(&arena[..BYTES], &source[..]);
            assert_eq!(&arena[arena.len() - BYTES..], &source[..]);
            if round >= 5 {
                if filled {
                    filled_ms.push(elapsed);
                } else {
                    zeroed_ms.push(elapsed);
                }
            }
        }
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "bench arena geometry fill: zeroed median {:.3}ms, filled median {:.3}ms a chain",
        median(&mut zeroed_ms),
        median(&mut filled_ms),
    );
}

/// A steady chain's descriptor sets hold with their
/// pooled resource sets: after the load-variant shapes
/// settle, every set a chain binds is one its resource
/// set already held, so no scene resets a descriptor
/// pool or allocates sets whole. The covered texel
/// stays exact on the reused sets. Hosts without
/// Vulkan skip.
#[test]
fn steady_chain_reuses_held_descriptor_sets_exact_pixels() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let chain = |renderer: &mut GxmSceneRenderer| {
        let scenes: Vec<RenderScene> = (0..8u32)
            .map(|at| {
                let mut s = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
                let target = s.target.as_mut().expect("target");
                target.data_addr = 0x8000_0000 + at * 0x20_0000;
                target.width = 720;
                target.height = 408;
                target.format = 0x4100_0000;
                target.stride_px = 720;
                s
            })
            .collect();
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 720 * 408 * 4)
                .expect("measured chain"),
        )
    };
    // Two chains absorb load-variant shapes; the third
    // is the steady state whose sets must all be held.
    let _ = chain(&mut renderer);
    let _ = chain(&mut renderer);
    let (sets_before, reused_before) = (
        renderer.chain_timing.sets,
        renderer.chain_timing.sets_reused,
    );
    let targets = chain(&mut renderer);
    assert_eq!(targets.len(), 8);
    let sets = renderer.chain_timing.sets - sets_before;
    let reused = renderer.chain_timing.sets_reused - reused_before;
    assert!(sets > 0, "the chain binds descriptor sets");
    assert_eq!(
        reused, sets,
        "a steady chain allocates no descriptor set, {reused}/{sets} reused"
    );
    // The float surface's own spelling of the covered
    // texel: red and alpha one as halves, green and
    // blue zero, exact on the reused sets.
    assert_eq!(targets[7].rgba.len(), 720 * 408 * 8);
    assert_eq!(&targets[7].rgba[..8], &[0, 60, 0, 0, 0, 0, 0, 60]);
}

/// Submit cost of the measured chain shape at a small
/// extent, so the software rasteriser does not swamp
/// the CPU splits: eight scenes, 37 draws each (296
/// whole), eight draw states rotating a scene, a
/// distinct SA bank and geometry allocation a draw.
/// The descriptor sets a steady chain binds are the
/// ones its pooled resource sets hold, counted exact
/// beside the alloc-update split they used to pay
/// allocation in. Ignored: a bench, run explicitly,
/// median submit splits a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_measured_chain_descriptor_reuse() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let solid = draw([1.0, 0.0, 0.0, 1.0]);
    let textured = textured_draw(2, 0.0, 1.0);
    let mut scenes = Vec::new();
    for scene_at in 0..8usize {
        let mut draws = Vec::new();
        for at in 0..37usize {
            let variant = at % 8;
            let mut draw = if variant % 2 == 0 {
                solid.clone()
            } else {
                textured.clone()
            };
            {
                let gxp = draw.gxp.as_mut().expect("gxp");
                gxp.vert_sa = vec![at as u8; 128].into();
                gxp.frag_sa = vec![at as u8; 128].into();
                gxp.vertices = Arc::from(&gxp.vertices[..]);
                gxp.indices = Arc::from(&gxp.indices[..]);
                if variant & 2 != 0 {
                    gxp.blend_state = [15, 1, 1, 4, 5, 4, 5];
                }
                if variant & 4 != 0 {
                    gxp.depth_write = false;
                    gxp.depth_func = 7 << 22;
                    gxp.stencil[6] = 3;
                    gxp.cull_mode = 1;
                    draw.space = DrawSpace::Mvp([0.0; 16]);
                }
                let viewport = if variant & 1 == 0 {
                    [16.0, 16.0, 18.0, -18.0, 0.5, 0.5]
                } else {
                    [48.0, 16.0, 18.0, -18.0, 0.5, 0.5]
                };
                gxp.viewport = viewport;
                draw.viewport = viewport;
            }
            if variant & 2 != 0 {
                draw.region_clip = RegionClip {
                    mode: RegionClip::INSIDE,
                    rect: [0, 0, 31, 35],
                };
            }
            draws.push(draw);
        }
        let mut scene = scene(draws);
        let target = scene.target.as_mut().expect("target");
        target.data_addr = 0x8000_0000 + scene_at as u32 * 0x20_0000;
        target.width = 64;
        target.height = 36;
        target.stride_px = 64;
        target.format = 0x4100_0000;
        scenes.push(scene);
    }
    let clear = [0.0, 0.0, 0.0, 1.0];
    for _ in 0..5 {
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 1024)
                .expect("warm chain"),
        );
    }
    let mut submit_ms = Vec::new();
    let mut alloc_update_ms = Vec::new();
    let mut record_ms = Vec::new();
    let mut sets_total = 0u64;
    for _ in 0..24 {
        let before = (
            renderer.submit_time,
            renderer.state.submit_split.alloc_update,
            renderer.state.submit_split.record,
            renderer.chain_timing.sets,
            renderer.chain_timing.sets_reused,
            renderer.state.resources_created,
        );
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, clear, 1024)
                .expect("bench chain"),
        );
        // Warm and measured chains stay under the
        // timing window's thirty-chain reset, so its
        // deltas are this chain's own.
        let sets = renderer.chain_timing.sets - before.3;
        assert_eq!(
            sets,
            renderer.chain_timing.sets_reused - before.4,
            "every steady set is a held set"
        );
        sets_total += sets;
        assert_eq!(
            renderer.state.resources_created, before.5,
            "a steady chain creates no scene resource set"
        );
        submit_ms.push((renderer.submit_time - before.0).as_secs_f64() * 1000.0);
        alloc_update_ms.push(
            (renderer.state.submit_split.alloc_update - before.1).as_secs_f64() * 1000.0,
        );
        record_ms.push(
            (renderer.state.submit_split.record - before.2).as_secs_f64() * 1000.0,
        );
    }
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    eprintln!(
        "bench measured chain descriptor reuse: submit median {:.3}ms, alloc-update {:.3}ms, record {:.3}ms a chain, sets {}/chain all reused",
        median(&mut submit_ms),
        median(&mut alloc_update_ms),
        median(&mut record_ms),
        sets_total / 24,
    );
}

/// Depthless and discard-store spelling bench: eight
/// 960x544 passes no draw tests depth in, each superseded
/// by the next pass's depth store so its colour store is
/// unread too, then a stored final. Ignored: a bench,
/// run explicitly in release, median a chain.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_depthless_unread_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let fullscreen = |colour: [f32; 4], depthless: bool| {
        let mut draw = draw(colour);
        draw.viewport = [480.0, 272.0, 480.0, -272.0, 0.5, 0.5];
        let gxp = draw.gxp.as_mut().expect("gxp");
        gxp.viewport = draw.viewport;
        if depthless {
            gxp.depth_write = false;
            gxp.depth_func = 7 << 22;
        }
        draw
    };
    let target = |scene: &mut RenderScene, addr: u32| {
        let target = scene.target.as_mut().expect("target");
        target.data_addr = addr;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
    };
    let mut chain = Vec::new();
    for at in 0..8u32 {
        let mut pass = scene(vec![fullscreen([1.0, 0.0, 0.0, 1.0], true)]);
        target(&mut pass, 0x1000_0000 + at * 0x40_0000);
        chain.push(pass);
        let mut stored = scene(vec![fullscreen([0.0, 0.0, 1.0, 1.0], false)]);
        target(&mut stored, 0x2000_0000 + at * 0x40_0000);
        stored.depth_addr = 0x1000_0000 + at * 0x40_0000;
        stored.zls_control = 0x0244_4000 | 0x4;
        chain.push(stored);
    }
    let mut final_pass = scene(vec![fullscreen([0.0, 1.0, 0.0, 1.0], true)]);
    target(&mut final_pass, 0x3000_0000);
    chain.push(final_pass);
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut times = Vec::new();
    for round in 0..18 {
        let started = std::time::Instant::now();
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &chain, [0.0, 0.0, 0.0, 1.0], 16)
                .expect("bench chain"),
        );
        assert!(targets.last().expect("final").final_image.is_some());
        if round >= 3 {
            times.push(started.elapsed().as_secs_f64() * 1000.0);
        }
    }
    times.sort_by(f64::total_cmp);
    eprintln!(
        "bench depthless-unread chain: median {:.3}ms min {:.3}ms depth-unused {} colour-unread {}",
        times[times.len() / 2],
        times[0],
        renderer.chain_timing.depth_unused_passes,
        renderer.chain_timing.colour_store_unread_passes,
    );
}

/// Pipeline state variants of one program: 24 blend
/// equations in one scene over fresh renderers, so every
/// draw creates a pipeline and whatever beside it creation
/// makes. Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_pipeline_state_variants() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let variants: Vec<GxmDraw> = (0..24u8)
        .map(|i| {
            let mut one = draw([1.0, 0.0, 0.0, 0.5]);
            one.gxp.as_mut().expect("gxp").blend_state =
                [15, 1, 1, i % 10, (i / 10) % 10, 1, 0];
            one
        })
        .collect();
    let mut pipelines = 0usize;
    let started = std::time::Instant::now();
    for _ in 0..20 {
        let mut renderer = GxmSceneRenderer::new(&device);
        let pixels = drawn(
            renderer
                .draw_scene(&device, &scene(variants.clone()), [0.0, 0.0, 1.0, 1.0])
                .expect("variant scene"),
        );
        assert_eq!(pixels.len(), 8 * 4 * 4);
        pipelines += renderer.state.pipelines.len();
    }
    eprintln!(
        "bench pipeline variants: {} pipelines in {:.1}ms",
        pipelines,
        started.elapsed().as_secs_f64() * 1000.0
    );
}

/// Conversion window geometry is a push constant, not
/// pipeline identity: every offset and byte-map spelling
/// of one format conversion shares the one pipeline, so
/// a new window never pays a naga translation and driver
/// compile beside the draws it serves. The plain and
/// byte-mapped spellings stay apart, their loads differ.
/// Hosts without Vulkan skip.
#[test]
fn convert_window_geometry_shares_one_pipeline() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let spec = |src_offset, byte_map| ColourConvertSpec {
        surface_base: 0x2100_0000,
        colour_selector: 2,
        descriptor_base: 0x1a,
        descriptor_selector: 0,
        float_source: true,
        src_offset,
        byte_map,
        float_output: false,
    };
    let plain = renderer
        .colour_convert(&device, spec((0, 0), [0; 4]))
        .expect("plain convert");
    for offset in [(128, 384), (7, 3), (959, 543)] {
        assert_eq!(
            renderer
                .colour_convert(&device, spec(offset, [0; 4]))
                .expect("window convert"),
            plain,
            "offset {offset:?} shares the plain pipeline"
        );
    }
    let mapped = renderer
        .colour_convert(&device, spec((360, 0), [360, 384, 360, 204]))
        .expect("byte-mapped convert");
    assert_ne!(mapped, plain, "byte-mapped load is its own spelling");
    for (offset, byte_map) in [
        ((12, 0), [64, 96, 64, 48]),
        ((0, 0), [960, 960, 960, 544]),
    ] {
        assert_eq!(
            renderer
                .colour_convert(&device, spec(offset, byte_map))
                .expect("byte-mapped variant"),
            mapped,
            "byte map {byte_map:?} shares the mapped pipeline"
        );
    }
    assert_eq!(renderer.state.colour_converts.len(), 2);
}

/// Conversion window variants over fresh renderers: 24
/// offsets and byte maps of one format conversion a
/// renderer, so every variant creates a pipeline where
/// geometry stands in the key and shares two where it
/// pushes. Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_convert_window_variants() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let spec = |at: u32| ColourConvertSpec {
        surface_base: 0x2100_0000,
        colour_selector: 2,
        descriptor_base: 0x1a,
        descriptor_selector: 0,
        float_source: true,
        src_offset: if at.is_multiple_of(2) {
            (at * 37, at * 11)
        } else {
            (at * 53, 0)
        },
        byte_map: if at.is_multiple_of(2) {
            [0; 4]
        } else {
            [64 + at, 96 + at, 64 + at, 48 + at]
        },
        float_output: false,
    };
    let mut pipelines = 0usize;
    let started = std::time::Instant::now();
    for _ in 0..20 {
        let mut renderer = GxmSceneRenderer::new(&device);
        for at in 0..24 {
            renderer
                .colour_convert(&device, spec(at))
                .expect("convert variant");
        }
        pipelines += renderer.state.colour_converts.len();
    }
    eprintln!(
        "bench convert window variants: {} pipelines in {:.1}ms",
        pipelines,
        started.elapsed().as_secs_f64() * 1000.0
    );
}

/// Auxiliary pipeline variants share what their spelling
/// does not decide: set and pipeline layouts by binding
/// shape, render passes by format and dependency spelling,
/// and the module (and its naga translation) by shader
/// text, so a variant creates its pipeline alone and a
/// scene's held descriptor sets stay reusable across a
/// conversion spelling change. Spellings creation cannot
/// tell apart - a depth expand at one sample, an alpha fix
/// on a raw64 seed - are one pipeline, not two. Hosts
/// without Vulkan skip.
#[test]
fn aux_variants_share_layouts_passes_and_modules() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let convert = |descriptor_selector| ColourConvertSpec {
        surface_base: 0x2100_0000,
        colour_selector: 2,
        descriptor_base: 0x1a,
        descriptor_selector,
        float_source: true,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    };
    let first = renderer
        .colour_convert(&device, convert(0))
        .expect("convert");
    let second = renderer
        .colour_convert(&device, convert(1))
        .expect("convert");
    let (a, b) = (
        &renderer.state.colour_converts[first],
        &renderer.state.colour_converts[second],
    );
    assert_eq!(a.set_layout, b.set_layout, "convert set layout shared");
    assert_eq!(a.layout, b.layout, "convert pipeline layout shared");
    assert_eq!(
        a.render_pass, b.render_pass,
        "convert pass shared by format"
    );
    assert_eq!(
        renderer.state.aux.borrow().module_count(),
        2,
        "different shaders keep their modules"
    );
    assert_ne!(a.pipeline, b.pipeline);

    let decode = |selector| GuestDecodeSpec {
        base_format: 0,
        selector,
        float_texels: false,
        byte_texels: false,
        raw_texels: false,
    };
    let first = renderer.guest_decode(&device, decode(0)).expect("decode");
    let second = renderer.guest_decode(&device, decode(1)).expect("decode");
    let (a, b) = (
        &renderer.state.guest_decodes[first],
        &renderer.state.guest_decodes[second],
    );
    assert_eq!(a.set_layout, b.set_layout, "decode set layout shared");
    assert_eq!(a.layout, b.layout, "decode pipeline layout shared");
    assert_eq!(a.render_pass, b.render_pass, "decode pass shared by format");

    let encode = |colour_selector| GuestEncodeSpec {
        surface_base: 0x2100_0000,
        colour_selector,
        float_source: true,
        raw_halves: false,
    };
    let first = renderer.guest_encode(&device, encode(0)).expect("encode");
    let second = renderer.guest_encode(&device, encode(1)).expect("encode");
    let (a, b) = (
        &renderer.state.guest_encodes[first],
        &renderer.state.guest_encodes[second],
    );
    assert_eq!(a.set_layout, b.set_layout, "encode set layout shared");
    assert_eq!(a.layout, b.layout, "encode pipeline layout shared");

    let patch = |guest_format| PlanePatchSpec {
        guest_format,
        stencil: false,
    };
    let first = renderer
        .plane_patch(&device, patch(0x0244_4000))
        .expect("patch");
    let second = renderer
        .plane_patch(&device, patch(0x0000_0000))
        .expect("patch");
    let (a, b) = (
        &renderer.state.plane_patches[first],
        &renderer.state.plane_patches[second],
    );
    assert_eq!(a.set_layout, b.set_layout, "patch set layout shared");
    assert_eq!(a.layout, b.layout, "patch pipeline layout shared");

    // One depth spelling at two attachment formats: the
    // shader, layouts and module are one, the pass follows
    // the format. An expand at one sample spells the plain
    // load, so it is the plain pipeline.
    let depth = DepthSampleSpec {
        plane: DepthPlane::Depth,
        base_format: 0x15,
        selector: 0,
    };
    let plain = renderer
        .depth_convert(&device, depth, vk::Format::R8G8B8A8_UNORM, 1, false)
        .expect("depth convert");
    assert_eq!(
        renderer
            .depth_convert(&device, depth, vk::Format::R8G8B8A8_UNORM, 1, true)
            .expect("depth expand at one sample"),
        plain,
        "expand at one sample is the plain pipeline"
    );
    let modules = renderer.state.aux.borrow().module_count();
    let wide = renderer
        .depth_convert(
            &device,
            depth,
            vk::Format::R16G16B16A16_SFLOAT,
            1,
            false,
        )
        .expect("depth convert wide");
    assert_eq!(
        renderer.state.aux.borrow().module_count(),
        modules,
        "depth module shared across formats"
    );
    let (a, b) = (
        &renderer.state.depth_converts[plain],
        &renderer.state.depth_converts[wide],
    );
    assert_eq!(a.set_layout, b.set_layout, "depth set layout shared");
    assert_eq!(a.layout, b.layout, "depth pipeline layout shared");
    assert_ne!(a.render_pass, b.render_pass, "depth pass follows format");

    // Expands of one sample count into two kinds share the
    // shader and layouts; the pass follows the kind.
    let first = renderer
        .expand_pipeline(&device, 4, ColourKind::Unorm8)
        .expect("expand");
    let modules = renderer.state.aux.borrow().module_count();
    let second = renderer
        .expand_pipeline(&device, 4, ColourKind::Float16)
        .expect("expand");
    assert_eq!(
        renderer.state.aux.borrow().module_count(),
        modules,
        "expand module shared across kinds"
    );
    let (a, b) = (
        &renderer.state.expands[first],
        &renderer.state.expands[second],
    );
    assert_eq!(a.set_layout, b.set_layout, "expand set layout shared");
    assert_eq!(a.layout, b.layout, "expand pipeline layout shared");
    assert_ne!(a.render_pass, b.render_pass, "expand pass follows kind");
    // The expand's sampled-image shape is the convert's.
    assert_eq!(
        a.set_layout, renderer.state.colour_converts[0].set_layout,
        "one binding shape, one set layout across families"
    );

    // Seed variants of one shader across depth formats and
    // colour kinds share module and layouts; an alpha fix
    // on a raw64 seed spells nothing and is its pipeline.
    let pass = renderer.state.colour_converts[0].render_pass;
    let seed = |renderer: &mut GxmSceneRenderer, depth, colour, alpha_fix| {
        renderer
            .seed_pipeline(
                &device, 1, depth, false, colour, alpha_fix, false, pass,
            )
            .expect("seed")
    };
    let first = seed(
        &mut renderer,
        vk::Format::D32_SFLOAT,
        ColourKind::Unorm8,
        false,
    );
    let modules = renderer.state.aux.borrow().module_count();
    let second = seed(
        &mut renderer,
        vk::Format::D24_UNORM_S8_UINT,
        ColourKind::Srgb8,
        false,
    );
    assert_eq!(
        renderer.state.aux.borrow().module_count(),
        modules,
        "seed module shared across variants"
    );
    let (a, b) = (
        &renderer.state.seed_pipelines[first],
        &renderer.state.seed_pipelines[second],
    );
    assert_eq!(a.set_layout, b.set_layout, "seed set layout shared");
    assert_eq!(a.layout, b.layout, "seed pipeline layout shared");
    let raw = seed(
        &mut renderer,
        vk::Format::D32_SFLOAT,
        ColourKind::Raw64,
        false,
    );
    assert_eq!(
        seed(
            &mut renderer,
            vk::Format::D32_SFLOAT,
            ColourKind::Raw64,
            true
        ),
        raw,
        "alpha fix on raw64 is the raw pipeline"
    );
}

/// Auxiliary variants over fresh renderers: converts,
/// decodes, encodes, patches, depth converts, expands and
/// seeds in the spellings a title accumulates, so every
/// variant creates a pipeline and whatever beside it
/// creation makes. Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_aux_pipeline_variants() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut pipelines = 0usize;
    let started = std::time::Instant::now();
    for _ in 0..20 {
        let mut renderer = GxmSceneRenderer::new(&device);
        for at in 0..12u32 {
            renderer
                .colour_convert(
                    &device,
                    ColourConvertSpec {
                        surface_base: [0x2100_0000, 0x3100_0000, 0x4100_0000]
                            [at as usize % 3],
                        colour_selector: at % 4,
                        descriptor_base: 0x1a,
                        descriptor_selector: at % 2,
                        float_source: true,
                        src_offset: (0, 0),
                        byte_map: [0; 4],
                        float_output: false,
                    },
                )
                .expect("convert variant");
        }
        for selector in 0..8u32 {
            renderer
                .guest_decode(
                    &device,
                    GuestDecodeSpec {
                        base_format: selector % 4,
                        selector,
                        float_texels: false,
                        byte_texels: false,
                        raw_texels: false,
                    },
                )
                .expect("decode variant");
        }
        for at in 0..8u32 {
            renderer
                .guest_encode(
                    &device,
                    GuestEncodeSpec {
                        surface_base: [0x2100_0000, 0x3100_0000, 0x4100_0000]
                            [at as usize % 3],
                        colour_selector: at % 4,
                        float_source: true,
                        raw_halves: false,
                    },
                )
                .expect("encode variant");
        }
        for guest_format in [0x0244_4000, 0x0126_6000, 0, 0x0244_4000] {
            renderer
                .plane_patch(
                    &device,
                    PlanePatchSpec {
                        guest_format,
                        stencil: guest_format == 0,
                    },
                )
                .expect("patch variant");
        }
        for at in 0..8u32 {
            renderer
                .depth_convert(
                    &device,
                    DepthSampleSpec {
                        plane: if at % 2 == 0 {
                            DepthPlane::Depth
                        } else {
                            DepthPlane::Stencil
                        },
                        base_format: [0x15, 0x09, 0x12, 0][at as usize % 4],
                        selector: at % 8,
                    },
                    if at % 2 == 0 {
                        vk::Format::R8G8B8A8_UNORM
                    } else {
                        vk::Format::R16G16B16A16_SFLOAT
                    },
                    [1, 2, 4][at as usize % 3],
                    at % 2 == 0,
                )
                .expect("depth variant");
        }
        for samples in [2, 4] {
            for kind in [
                ColourKind::Unorm8,
                ColourKind::Srgb8,
                ColourKind::Float16,
            ] {
                renderer
                    .expand_pipeline(&device, samples, kind)
                    .expect("expand variant");
            }
        }
        let pass = renderer.state.colour_converts[0].render_pass;
        for depth in [vk::Format::D32_SFLOAT, vk::Format::D24_UNORM_S8_UINT] {
            for colour in [
                ColourKind::Unorm8,
                ColourKind::Srgb8,
                ColourKind::Float16,
                ColourKind::Raw64,
            ] {
                for alpha_fix in [false, true] {
                    renderer
                        .seed_pipeline(
                &device, 1, depth, false, colour, alpha_fix, false, pass,
            )
                        .expect("seed variant");
                }
            }
        }
        pipelines += renderer.state.colour_converts.len()
            + renderer.state.guest_decodes.len()
            + renderer.state.guest_encodes.len()
            + renderer.state.plane_patches.len()
            + renderer.state.depth_converts.len()
            + renderer.state.expands.len()
            + renderer.state.seed_pipelines.len();
    }
    eprintln!(
        "bench aux variants: {} pipelines in {:.1}ms",
        pipelines,
        started.elapsed().as_secs_f64() * 1000.0
    );
}

/// The auxiliary shaders that walk a surface texel by
/// texel carry no integer division by a runtime value:
/// the byte-mapped conversion divides its texel index
/// by the surface stride, and the guest encode divides
/// its invocation by the row's group count, and a
/// mobile GPU spells each as a software sequence per
/// texel. The conversion takes the stride's reciprocal
/// pushed beside it and corrects the quotient whole,
/// and the encode dispatches in two dimensions so the
/// invocation names its row and column itself. The
/// reciprocal quotient is exact over every stride and
/// texel a surface spells, which the mirror below
/// proves against the division it replaces.
#[test]
fn aux_surface_shaders_carry_no_runtime_division() {
    let mapped = ColourConvertSpec {
        surface_base: 0x4100_0000,
        colour_selector: 0,
        descriptor_base: 0x9a,
        descriptor_selector: 0,
        float_source: true,
        src_offset: (0, 0),
        byte_map: [360, 384, 360, 204],
        float_output: false,
    };
    let convert = colour_convert_wgsl(mapped);
    assert!(
        !convert.contains("% push.stride_px") && !convert.contains("/ push.stride_px"),
        "byte-mapped convert divides by the stride:\n{convert}"
    );
    assert!(convert.contains("push.inv_stride"), "{convert}");
    let encode = guest_encode_wgsl(GuestEncodeSpec {
        surface_base: 0x4100_0000,
        colour_selector: 0,
        float_source: true,
        raw_halves: false,
    });
    assert!(
        !encode.contains("% groups") && !encode.contains("/ groups"),
        "guest encode divides by the group count:\n{encode}"
    );
    // The quotient the shader spells: the reciprocal
    // product truncated, then corrected by the one
    // step the bound allows. A texel index a surface
    // spells stays under stride * (height + 1) with
    // height at the surface extent cap, so the true
    // quotient stays under 4097 and the float product
    // lands within a thousandth of it.
    for stride in [1u32, 2, 3, 7, 96, 360, 384, 720, 960, 1024, 4095, 4096] {
        let inv = 1.0f32 / stride as f32;
        for texel in 0..stride * 4097 {
            let mut row = (texel as f32 * inv) as u32;
            if (row + 1) * stride <= texel {
                row += 1;
            }
            if row * stride > texel {
                row -= 1;
            }
            assert_eq!(row, texel / stride, "stride {stride} texel {texel}");
        }
    }
}

/// The logged byte-mapped conversion chain whole: a
/// 360x204 writer at stride 384 and the tight-row
/// descriptor reading it back, drawn repeatedly so
/// the conversion's per-texel work stands in the
/// timing. Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_byte_mapped_convert_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = writer.target.as_mut().expect("target");
        target.data_addr = 0x8b1b_c8c0;
        target.width = 360;
        target.height = 204;
        target.stride_px = 384;
        target.format = 0x4100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x8b1b_c8c0;
        tex.width = 360;
        tex.height = 204;
        tex.base_format = 0x9a;
        tex.row_bytes = 1440;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 360 * 204 * 4]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x8d00_0000;
    let scenes = [writer, reader];
    let mut renderer = GxmSceneRenderer::new(&device);
    for _ in 0..5 {
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, [0.0, 0.0, 0.0, 1.0], 0)
                .expect("convert chain"),
        );
    }
    let started = std::time::Instant::now();
    for _ in 0..100 {
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, [0.0, 0.0, 0.0, 1.0], 0)
                .expect("convert chain"),
        );
    }
    eprintln!(
        "bench byte-mapped convert chain: 100 chains in {:.1}ms",
        started.elapsed().as_secs_f64() * 1000.0
    );
}

/// The auxiliary shaders carry no `exp2` and no
/// shared-exponent search: a packed-float lane's
/// scale is a power of two, so its biased exponent
/// field spells it whole as bits, and the SE5M9
/// encode's finest exponent follows from the
/// largest lane's own exponent - the candidate
/// `e + 16`, corrected by the one step the
/// mantissa bound allows, saturating where the
/// search fell off its end. An `exp2` a lane is a
/// special-function sequence a texel on the phone
/// GPU, and the search paid it up to thirty-two
/// times a texel beside three floors. The mirror
/// below proves the candidate spelling against
/// the CPU search it replaces, thresholds and
/// saturation included.
#[test]
fn aux_surface_shaders_carry_no_exp2_or_se5_search() {
    let convert = colour_convert_wgsl(ColourConvertSpec {
        surface_base: 0x3100_0000,
        colour_selector: 0,
        descriptor_base: 0x1a,
        descriptor_selector: 0,
        float_source: true,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    });
    assert!(!convert.contains("exp2"), "convert exp2:\n{convert}");
    assert!(
        !convert.contains("for (var exp"),
        "convert se5 search:\n{convert}"
    );
    for float_source in [true, false] {
        let encode = guest_encode_wgsl(GuestEncodeSpec {
            surface_base: 0x3100_0000,
            colour_selector: 0,
            float_source,
            raw_halves: false,
        });
        assert!(!encode.contains("exp2"), "encode exp2:\n{encode}");
        assert!(
            !encode.contains("for (var exp"),
            "encode se5 search:\n{encode}"
        );
    }
    for base_format in [0x19, 0x1a, 0x9a] {
        let decode = guest_decode_wgsl(GuestDecodeSpec {
            base_format,
            selector: 0,
            float_texels: false,
            byte_texels: false,
            raw_texels: false,
        });
        assert!(!decode.contains("exp2"), "decode {base_format:#x} exp2:\n{decode}");
    }
    // The scale bits are the power of two whole.
    for exp in 1..=31u32 {
        assert_eq!(
            f32::from_bits((exp + 112) << 23),
            ((exp as f32) - 15.0).exp2(),
            "f11/ten-bit scale exp {exp}"
        );
        assert_eq!(
            f32::from_bits((exp + 103) << 23),
            ((exp as f32) - 24.0).exp2(),
            "se5 scale exp {exp}"
        );
        assert_eq!(
            f32::from_bits((151 - exp) << 23),
            (24.0 - exp as f32).exp2(),
            "se5 encode scale exp {exp}"
        );
    }
    // The candidate spelling the shader takes,
    // against the exponent search the CPU encode
    // spelled before its bit-direct form, over lanes
    // at every exponent, both sides of the 511.5
    // mantissa threshold, and the saturation end.
    let search = |lanes: [f32; 3]| -> u32 {
        for exp in 0..=31u32 {
            let scale = f32::from_bits((151 - exp) << 23);
            let m = lanes.map(|v| (v.max(0.0) * scale).round() as u32);
            if m.iter().all(|m| *m <= 0x1ff) {
                return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
            }
        }
        (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff
    };
    let direct = |lanes: [f32; 3]| -> u32 {
        let clean = lanes.map(|v| {
            let v = v.max(0.0);
            if v >= 0.0 { v } else { 0.0 }
        });
        let top = clean[0].max(clean[1]).max(clean[2]);
        let e = ((top.to_bits() >> 23) & 0xff) as i32 - 127;
        let mut exp = (e + 16).clamp(0, 31) as u32;
        loop {
            let scale = f32::from_bits((151 - exp) << 23);
            let m = clean.map(|v| (v * scale + 0.5).floor() as u32);
            if m.iter().all(|m| *m <= 0x1ff) {
                return (exp << 27) | (m[2] << 18) | (m[1] << 9) | m[0];
            }
            if exp == 31 {
                return (31 << 27) | (0x1ff << 18) | (0x1ff << 9) | 0x1ff;
            }
            exp += 1;
            assert!(exp <= (e + 16).clamp(0, 31) as u32 + 1, "one correction step");
        }
    };
    let mut values = vec![
        0.0,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        f32::MIN_POSITIVE,
        1e-30,
        65504.0,
        65471.0,
        65472.0,
        65535.0,
        65536.0,
        1e30,
    ];
    for e in -24..=17i32 {
        for frac in [1.0f32, 1.25, 1.5, 1.9, 1.99, 1.996, 1.9999] {
            values.push(frac * f32::from_bits(((e + 127) as u32) << 23));
        }
    }
    for &a in &values {
        for lanes in [[a, a * 0.5, a * 0.25], [0.0, a, 0.0], [a, f32::NAN, -3.0]] {
            assert_eq!(
                direct(lanes),
                search(lanes),
                "lanes {lanes:?}"
            );
        }
    }
    // The byte spelling whole: every byte triple's
    // largest lane decides, so sweep the largest
    // against the CPU byte encode at each selector.
    for sel in [0u32, 1] {
        for hi in 0..=255u8 {
            for lanes in [[hi, hi / 2, hi / 3], [0, hi, 0]] {
                let floats = lanes.map(|c| c as f32 / 255.0);
                let ordered = if sel == 1 {
                    [floats[2], floats[1], floats[0]]
                } else {
                    floats
                };
                assert_eq!(
                    direct(ordered),
                    encode_se5(lanes, sel),
                    "sel {sel} lanes {lanes:?}"
                );
            }
        }
    }
}

/// A fullscreen SE5M9 writer read back under the
/// crossed F11F11F10 descriptor, so every texel
/// pays the shared-exponent encode and the three
/// packed-float decode lanes in the conversion.
/// Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_se5_convert_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut writer = scene(vec![draw([1.0, 0.5, 0.25, 1.0])]);
    {
        let target = writer.target.as_mut().expect("target");
        target.data_addr = 0x8b1b_c8c0;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
        target.format = 0x3100_0000;
    }
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x8b1b_c8c0;
        tex.width = 960;
        tex.height = 544;
        tex.base_format = 0x1a;
        tex.row_bytes = 960 * 4;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 960 * 544 * 4]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x8d00_0000;
    let scenes = [writer, reader];
    let mut renderer = GxmSceneRenderer::new(&device);
    for _ in 0..5 {
        chain_drawn(
            renderer
                .draw_chain(&device, &scenes, [0.0, 0.0, 0.0, 1.0], 0)
                .expect("se5 convert chain"),
        );
    }
    assert!(
        !renderer.state.colour_converts.is_empty(),
        "crossed spelling converts on the GPU"
    );
    let mut times = Vec::new();
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..100 {
            chain_drawn(
                renderer
                    .draw_chain(&device, &scenes, [0.0, 0.0, 0.0, 1.0], 0)
                    .expect("se5 convert chain"),
            );
        }
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    eprintln!(
        "bench se5 convert chain: 100 chains median {:.1}ms",
        times[times.len() / 2]
    );
}

/// A fullscreen 960x544 draw whose heavy fragment
/// (256 multiply-adds a pixel) is masked off whole:
/// the colour it computes lands nowhere and the draw
/// exists for its depth, so the fragment body is the
/// whole cost where it runs. Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_masked_heavy_fragment() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut masked = draw([0.5, 0.25, 0.125, 1.0]);
    {
        let gxp = masked.gxp.as_mut().expect("gxp");
        gxp.fprog = heavy_fragment().into();
        gxp.blend_state[0] = 0;
        gxp.viewport = [480.0, 272.0, 480.0, -272.0, 0.5, 0.5];
    }
    masked.viewport = [480.0, 272.0, 480.0, -272.0, 0.5, 0.5];
    let mut pass = scene(vec![masked]);
    {
        let target = pass.target.as_mut().expect("target");
        target.data_addr = 0x1000_0000;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
    }
    let mut renderer = GxmSceneRenderer::new(&device);
    for _ in 0..3 {
        chain_drawn(
            renderer
                .draw_chain(&device, std::slice::from_ref(&pass), [0.0, 0.0, 0.0, 1.0], 16)
                .expect("masked heavy bench chain"),
        );
    }
    let mut times = Vec::new();
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..20 {
            chain_drawn(
                renderer
                    .draw_chain(&device, std::slice::from_ref(&pass), [0.0, 0.0, 0.0, 1.0], 16)
                    .expect("masked heavy bench chain"),
            );
        }
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    // Fresh renderer a chain: pipeline creation for the
    // masked draw stands in this number whole.
    let mut fresh = Vec::new();
    let mut naga = std::time::Duration::ZERO;
    let mut driver = std::time::Duration::ZERO;
    for _ in 0..3 {
        let started = std::time::Instant::now();
        for _ in 0..5 {
            let mut renderer = GxmSceneRenderer::new(&device);
            chain_drawn(
                renderer
                    .draw_chain(&device, std::slice::from_ref(&pass), [0.0, 0.0, 0.0, 1.0], 16)
                    .expect("masked heavy fresh chain"),
            );
            naga = renderer.state.pipe_stats.naga;
            driver = renderer.state.pipe_stats.driver_create;
        }
        fresh.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    fresh.sort_by(f64::total_cmp);
    eprintln!(
        "bench masked heavy fragment: 20 chains median {:.1}ms min {:.1}ms; fresh renderer 5 chains median {:.1}ms min {:.1}ms",
        times[times.len() / 2],
        times[0],
        fresh[fresh.len() / 2],
        fresh[0]
    );
    eprintln!("bench masked heavy fragment: last fresh naga {naga:?} driver {driver:?}");
}

/// A textured draw bound at exactly zero LOD bias,
/// the guest default, links its samples without the
/// bias lane; the same draw bound biased keeps the
/// lane and is its own pipeline, and both paint the
/// one texel picture whole. On lavapipe.
#[test]
fn a_zero_bias_binding_draws_plain_and_a_biased_one_keeps_its_lane() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let zero = scene(vec![textured_draw(2, 0.0, 1.0)]);
    let mut biased_draw = textured_draw(2, 0.0, 1.0);
    Arc::make_mut(&mut biased_draw.gxp.as_mut().expect("gxp").textures)[0].lod_bias = 2.0;
    let biased = scene(vec![biased_draw]);
    let mut renderer = GxmSceneRenderer::new(&device);
    let draw_once = |renderer: &mut GxmSceneRenderer, pass: &RenderScene| match renderer
        .draw_scene(&device, pass, [0.0, 0.0, 0.0, 1.0])
        .expect("textured scene")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("textured scene refused: {}", reason.as_str())
        }
    };
    let zero_pixels = draw_once(&mut renderer, &zero);
    let pipelines = renderer.state.pipelines.len();
    assert_eq!(draw_once(&mut renderer, &zero), zero_pixels);
    assert_eq!(
        renderer.state.pipelines.len(),
        pipelines,
        "the zero spelling is held"
    );
    assert_eq!(draw_once(&mut renderer, &biased), zero_pixels);
    assert_eq!(
        renderer.state.pipelines.len(),
        pipelines + 1,
        "the biased spelling is its own pipeline"
    );
    assert_eq!(texel(&zero_pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&zero_pixels, 7, 0), [0, 255, 0, 255]);
}

/// A fullscreen 960x544 textured draw repeated a
/// hundred times a scene: every fragment samples its
/// one texture implicitly, the shape every textured
/// guest draw spells. Ignored bench.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_textured_fullscreen_draws() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut one = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut one.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.width = 512;
        tex.height = 512;
        tex.row_bytes = 512 * 4;
        tex.rgba = Texels::ready(vec![128; 512 * 512 * 4]);
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.mip_filter = 1;
    }
    one.viewport = [480.0, 272.0, 480.0, -272.0, 0.5, 0.5];
    one.gxp.as_mut().expect("gxp").viewport = one.viewport;
    let mut pass = scene(vec![one; 100]);
    {
        let target = pass.target.as_mut().expect("target");
        target.data_addr = 0x1000_0000;
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
    }
    let mut renderer = GxmSceneRenderer::new(&device);
    for _ in 0..3 {
        chain_drawn(
            renderer
                .draw_chain(&device, std::slice::from_ref(&pass), [0.0, 0.0, 0.0, 1.0], 16)
                .expect("textured bench chain"),
        );
    }
    let mut times = Vec::new();
    for _ in 0..5 {
        let started = std::time::Instant::now();
        for _ in 0..10 {
            chain_drawn(
                renderer
                    .draw_chain(&device, std::slice::from_ref(&pass), [0.0, 0.0, 0.0, 1.0], 16)
                    .expect("textured bench chain"),
            );
        }
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    eprintln!(
        "bench textured fullscreen draws: 10 chains of 100 draws median {:.1}ms min {:.1}ms",
        times[times.len() / 2],
        times[0]
    );
}

/// An auxiliary shader splices only the lane helpers
/// its own encode and decode call: the whole helper
/// block rode every convert, decode and encode
/// variant, and naga keeps an uncalled function in
/// the module, so a plain byte conversion compiled
/// the SE5 search's successor, the signed lanes and
/// every packed-float spelling beside its own three
/// helpers - 3117 SPIR-V words and 22 functions for
/// a texel copy and a ten-bit decode. The driver
/// compiles that module whole a variant, toward the
/// same cache cap the shared layouts relieved. A
/// spelling that calls a helper keeps it, its own
/// callees with it.
#[test]
fn aux_shaders_splice_only_the_helpers_they_call() {
    let convert = colour_convert_wgsl(ColourConvertSpec {
        surface_base: 0x0000_0000,
        colour_selector: 0,
        descriptor_base: 0x9a,
        descriptor_selector: 0,
        float_source: false,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    });
    for kept in ["fn clamped", "fn ten_bit_value", "fn pow2_scale"] {
        assert!(convert.contains(kept), "convert lost {kept}:\n{convert}");
    }
    for dead in [
        "fn se5_word",
        "fn signed5",
        "fn packed_word",
        "fn s5_byte",
        "fn quantise",
        "fn half_bits",
    ] {
        assert!(!convert.contains(dead), "convert carries {dead}:\n{convert}");
    }
    let words = wgsl_to_spirv(&convert).expect("convert spirv");
    assert!(
        words.len() < 1500,
        "convert module {} words, helpers uncalled ride it",
        words.len()
    );
    // A spelling that calls the heavy helper keeps it
    // and what it calls.
    let se5 = colour_convert_wgsl(ColourConvertSpec {
        surface_base: 0x3100_0000,
        colour_selector: 0,
        descriptor_base: 0x1a,
        descriptor_selector: 0,
        float_source: true,
        src_offset: (0, 0),
        byte_map: [0; 4],
        float_output: false,
    });
    assert!(se5.contains("fn se5_word"), "se5 convert lost its encode:\n{se5}");
    assert!(se5.contains("fn pow2_scale"), "se5 convert lost a callee:\n{se5}");
    assert!(!se5.contains("fn signed5"), "se5 convert carries signed5:\n{se5}");
    // The decode and encode twins splice the same way.
    let decode = guest_decode_wgsl(GuestDecodeSpec {
        base_format: 0x9a,
        selector: 0,
        float_texels: false,
        byte_texels: false,
        raw_texels: false,
    });
    assert!(decode.contains("fn ten_bit_value"), "decode lost its lane:\n{decode}");
    assert!(!decode.contains("fn se5_word"), "decode carries se5_word:\n{decode}");
    let encode = guest_encode_wgsl(GuestEncodeSpec {
        surface_base: 0x0000_0000,
        colour_selector: 0,
        float_source: false,
        raw_halves: false,
    });
    assert!(encode.contains("fn clamped"), "encode lost its lanes:\n{encode}");
    assert!(!encode.contains("fn se5_word"), "encode carries se5_word:\n{encode}");
    assert!(!encode.contains("fn ten_bit_value"), "encode carries ten_bit_value:\n{encode}");
}

/// The encode spelling bakes its guest texel width and
/// grouping from the surface base the spec already
/// keys on: a runtime division by the pushed group
/// count is a software sequence a thread, and the
/// grouping loop bound rides the same pushed value,
/// where the width is a function of the spelling
/// alone.
#[test]
fn guest_encode_bakes_texel_width_and_grouping() {
    for (surface_base, group, bpp) in [
        (0x8080_0000, 4, 1),
        (0x3000_0000, 2, 2),
        (0x1000_0000, 1, 3),
        (0x0000_0000, 1, 4),
    ] {
        let encode = guest_encode_wgsl(GuestEncodeSpec {
            surface_base,
            colour_selector: 0,
            float_source: false,
            raw_halves: false,
        });
        assert!(
            !encode.contains("push.guest_bpp"),
            "encode reads pushed texel width:\n{encode}"
        );
        assert!(
            encode.contains(&format!("let group = {group}u;")),
            "encode grouping not baked:\n{encode}"
        );
        assert!(
            encode.contains(&format!("count += {bpp}u;")),
            "encode texel width not baked:\n{encode}"
        );
    }
}
