use super::*;

/// A fullscreen draw at one NDC depth: -1 is the near
/// plane (window depth 0), 1 the far plane (window 1).
fn at_depth(colour: [f32; 4], z: f32) -> GxmDraw {
    let mut d = draw(colour);
    d.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, z, 1.0],
            [3.0, -1.0, z, 1.0],
            [-1.0, 3.0, z, 1.0],
        ],
        colour,
    )
    .into();
    d
}

/// A near strip over the left half, marking stencil 255.
fn near_strip() -> GxmDraw {
    let mut strip = at_depth([1.0, 0.0, 0.0, 1.0], -1.0);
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
    strip
}

/// The phone shape: an effective pass with no colour
/// target, a depth surface at 8x4, DF32_S8, FORCE_STORE.
fn depth_only(draws: Vec<GxmDraw>, zls: u32) -> RenderScene {
    let mut scene = scene(draws);
    scene.target = None;
    scene.depth_addr = 0x4000;
    scene.stencil_addr = 0x5000;
    scene.depth_extent = Some((8, 4));
    scene.zls_control = zls;
    scene
}

/// A far green pass into 0x3000 FORCE_LOADing the depth
/// at 0x4000 under strict LESS.
fn load_reader() -> RenderScene {
    let mut green = at_depth([0.0, 1.0, 0.0, 1.0], 1.0);
    green.gxp.as_mut().expect("gxp").depth_func = 3 << 22;
    let mut reader = scene(vec![green]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    reader.depth_addr = 0x4000;
    reader.stencil_addr = 0x5000;
    reader.zls_control = 0x2;
    reader
}

/// A pass binding one plane exactly as a texture.
fn plane_reader(addr: u32, base: u32, selector: u32, row: u32) -> RenderScene {
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = addr;
    tex.width = 8;
    tex.height = 4;
    tex.rgba = Texels::ready(vec![0; 8 * 4 * 4]);
    tex.guest_bytes_unwritten = true;
    tex.base_format = base;
    tex.swizzle = selector << 12;
    tex.row_bytes = row;
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    reader
}

/// The synth target a depth-only pass plans through:
/// the dummy spelling whole, and no synth where a
/// colour target stands, no depth surface is named, or
/// no extent inside the cap is stated. An empty scene
/// draws nothing, as an all-skipped one does.
#[test]
fn depth_only_synth_target_spelling() {
    assert_eq!(
        depth_only_target(&depth_only(vec![], 0)),
        Some(RttTarget {
            data_addr: 0,
            width: 8,
            height: 4,
            format: 0,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 8,
        })
    );
    assert_eq!(depth_only_target(&scene(vec![])), None);
    let mut extentless = depth_only(vec![], 0);
    extentless.depth_extent = None;
    assert_eq!(depth_only_target(&extentless), None);
    let mut unnamed = depth_only(vec![], 0);
    unnamed.depth_addr = 0;
    assert_eq!(depth_only_target(&unnamed), None);
    let mut past_cap = depth_only(vec![], 0);
    past_cap.depth_extent = Some((vitars_platform::gpu::MAX_SURFACE_EXTENT + 1, 4));
    assert_eq!(depth_only_target(&past_cap), None);
    assert!(!scene_draws_anything(&scene(vec![]), 8, 4));
}

/// A depth-only effective pass draws on direct Vulkan:
/// its near strip occludes a later pass that loads the
/// stored depth, and a later pass sampling the plane
/// exactly reads the strip's depth, not guest bytes.
/// Only the colour pass returns a target entry.
#[test]
fn depth_only_pass_writes_depth_later_pass_tests_and_samples() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    // DF32_S8, linear, FORCE_STORE: the phone shape.
    let writer = depth_only(vec![near_strip()], 0x0006_6000 | 0x4);
    match renderer
        .draw_chain(&device, &[writer.clone(), load_reader()], blue, 32)
        .expect("depth-only store then load")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 1, "depth-only pass returns no entry");
            assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 255, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
            return;
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("depth-only chain refused: {}", reason.as_str())
        }
    }
    // Sampled exactly, kept for the sample alone: the
    // strip reads black (depth 0), the clear red (depth 1).
    let writer = depth_only(vec![near_strip()], 0x0006_6000);
    match renderer
        .draw_chain(
            &device,
            &[writer, plane_reader(0x4000, 0x12, 0, 32)],
            blue,
            32,
        )
        .expect("depth-only writer sampled later")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 1);
            assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 0, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [255, 0, 0, 255]);
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot be sampled on this host - skipping");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("depth-only sample chain refused: {}", reason.as_str())
        }
    }
    // The phone shape: D16 alone, stride 1024 samples,
    // FORCE_STORE, no stencil plane. The strip still
    // occludes the load behind it.
    let mut renderer = GxmSceneRenderer::new(&device);
    let mut writer = depth_only(vec![near_strip()], 0x0244_4000 | (31 << 3) | 0x4);
    writer.stencil_addr = 0;
    let mut reader = load_reader();
    reader.stencil_addr = 0;
    match renderer
        .draw_chain(&device, &[writer, reader], blue, 32)
        .expect("d16 depth-only chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 1);
            assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 255, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("d16 depth-only chain refused: {}", reason.as_str())
        }
    }
}

/// A D16 depth-only pass sampled through its U16
/// descriptor: the half-depth strip quantises to the
/// 16-bit unorm the guest texel holds, the clear to
/// full, whether or not guest bytes were ever written.
#[test]
fn d16_depth_samples_through_unorm16_descriptor() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let blue = [0.0, 0.0, 1.0, 1.0];
    for unwritten in [true, false] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let mut strip = near_strip();
        strip.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
            ],
            [1.0, 0.0, 0.0, 1.0],
        )
        .into();
        // D16 alone, no store: retained for the sample.
        let mut writer = depth_only(vec![strip], 0x0244_4000);
        writer.stencil_addr = 0;
        let mut reader = plane_reader(0x4000, 0x09, 0, 16);
        Arc::make_mut(&mut reader.draws[0].gxp.as_mut().expect("gxp").textures)[0]
            .tex
            .guest_bytes_unwritten = unwritten;
        match renderer
            .draw_chain(&device, &[writer, reader], blue, 32)
            .expect("d16 writer sampled as u16")
        {
            GxmChainOutcome::Drawn(targets) => {
                assert_eq!(targets.len(), 1);
                assert_eq!(
                    texel(&targets[0].rgba, 0, 0),
                    [128, 0, 0, 255],
                    "half depth unwritten {unwritten}"
                );
                assert_eq!(
                    texel(&targets[0].rgba, 7, 0),
                    [255, 0, 0, 255],
                    "clear depth unwritten {unwritten}"
                );
            }
            GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
                eprintln!("depth format cannot be sampled on this host - skipping");
                return;
            }
            GxmChainOutcome::Ineligible(reason) => {
                panic!("d16 u16 sample chain refused: {}", reason.as_str())
            }
        }
    }
}

/// A depth-only pass FORCE_LOADs and FORCE_STOREs: the
/// half it does not draw keeps the depth an earlier pass
/// stored, the half it draws takes its own near depth,
/// and its stencil mark samples back exactly.
#[test]
fn depth_only_load_preserves_and_stencil_marks() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    // Earlier colour pass stores the near left strip.
    let mut first = scene(vec![near_strip()]);
    first.depth_addr = 0x4000;
    first.stencil_addr = 0x5000;
    first.zls_control = 0x0006_6000 | 0x4;
    // Depth-only pass loads it and draws the right half.
    let mut right = at_depth([1.0, 0.0, 0.0, 1.0], -1.0);
    right.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [4, 0, 7, 3],
    };
    let loader = depth_only(vec![right], 0x0006_6000 | 0x2 | 0x4);
    match renderer
        .draw_chain(&device, &[first, loader, load_reader()], blue, 32)
        .expect("depth-only load preservation chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 2, "only colour passes return entries");
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [0, 0, 255, 255]),
                "preserved left and drawn right both occlude the far pass"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
            return;
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("load preservation chain refused: {}", reason.as_str())
        }
    }
    // The stencil mark a depth-only pass writes samples
    // back through its U8 plane binding.
    let writer = depth_only(vec![near_strip()], 0x0006_6000);
    match renderer
        .draw_chain(
            &device,
            &[writer, plane_reader(0x5000, 0x00, 5, 8)],
            blue,
            32,
        )
        .expect("depth-only stencil sample chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 1);
            assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 255, 255, 255]);
            assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 0, 0, 255]);
        }
        GxmChainOutcome::Ineligible(IneligibleReason::StencilState) => {
            eprintln!("no stencil attachment on this host - named refusal stands");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("stencil sample chain refused: {}", reason.as_str())
        }
    }
}

/// A trailing depth-only pass after the presented colour
/// pass draws, presents that picture unchanged, and its
/// stored depth occludes the next chain's load. A chain
/// of depth-only passes alone presents nothing and
/// refuses, as does one naming no depth extent.
#[test]
fn trailing_depth_only_draws_and_extentless_refuses() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let presented = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let trailing = depth_only(vec![near_strip()], 0x0006_6000 | 0x4);
    match renderer
        .draw_chain(&device, &[presented, trailing], blue, 65536)
        .expect("trailing depth-only chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 1);
            assert!(
                targets[0]
                    .rgba
                    .chunks_exact(4)
                    .all(|t| t == [255, 0, 0, 255]),
                "presented picture unchanged by the trailing pass"
            );
            // Its small stored surface reads back for
            // guest memory on the presented entry, the
            // only entry it can ride.
            assert_eq!(targets[0].depth_writeback.len(), 1);
            assert_eq!(targets[0].depth_writeback[0].depth_addr, 0x4000);
            assert_eq!(
                (
                    targets[0].depth_writeback[0].width,
                    targets[0].depth_writeback[0].height
                ),
                (8, 4)
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
            return;
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("trailing depth-only refused: {}", reason.as_str())
        }
    }
    // The trailing store committed: the next chain's load
    // is occluded on the strip half alone.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load_reader()], blue, 32)
            .expect("load after trailing depth-only"),
    );
    assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 255, 255]);
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // No colour pass at all: nothing to present.
    let alone = depth_only(vec![near_strip()], 0x0006_6000 | 0x4);
    assert_eq!(
        renderer
            .draw_chain(&device, &[alone], blue, 32)
            .expect("depth-only alone"),
        GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
        "a chain with no drawn colour pass presents nothing"
    );
    // No depth extent stated: the raster extent is not
    // guessed, the chain refuses whole by shape.
    let mut extentless = depth_only(vec![near_strip()], 0x0006_6000 | 0x4);
    extentless.depth_extent = None;
    assert_eq!(
        renderer
            .draw_chain(&device, &[extentless, load_reader()], blue, 32)
            .expect("extentless depth-only chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
        "an extentless depth-only pass refuses rather than guessing"
    );
}

/// An empty depth-only pass whose depth a later pass
/// samples exactly draws its clear and retains it, as
/// the wgpu chain encodes it: the sampler reads the
/// clear depth and stencil texel for texel, not guest
/// bytes. Its FORCE_LOAD and FORCE_STORE bits act on
/// neither chain, so an earlier committed store stands
/// whole behind it and no writeback rides its entry.
/// Unsampled, empty passes still skip exact, an empty
/// named pass sampled later still skips, and an empty
/// extentless pass sampled later refuses whole rather
/// than guessing an extent or sampling guest bytes.
#[test]
fn empty_depth_only_sampled_draws_its_clear() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut empty = depth_only(vec![], 0x0006_6000 | 0x2 | 0x4);
    empty.stencil_clear = 0xff;
    // Depth clear 1 samples red whole; stencil clear
    // 255 samples white whole.
    for (addr, base, selector, row, texel_want) in [
        (0x4000, 0x12, 0, 32, [255, 0, 0, 255]),
        (0x5000, 0x00, 5, 8, [255, 255, 255, 255]),
    ] {
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[empty.clone(), plane_reader(addr, base, selector, row)],
                    blue,
                    32,
                )
                .expect("empty depth-only sampled chain"),
        );
        assert_eq!(targets.len(), 1, "only the colour pass returns a target");
        assert!(
            targets[0].rgba.chunks_exact(4).all(|t| t == texel_want),
            "the sampler reads the clear whole: {:?}",
            &targets[0].rgba[..16]
        );
    }
    assert!(
        dry_run_refusals(&[empty.clone(), plane_reader(0x4000, 0x12, 0, 32)], &[true, false], 0)
            .is_empty(),
        "the drawn clear pass names no dry-run refusal"
    );
    // FORCE_LOAD loads nothing into the sample and
    // FORCE_STORE stores nothing over the committed
    // surface: the sample reads the clear, no writeback
    // rides the presented entry, and the next chain's
    // load is still occluded by the earlier strip.
    let mut first = scene(vec![near_strip()]);
    first.depth_addr = 0x4000;
    first.stencil_addr = 0x5000;
    first.zls_control = 0x0006_6000 | 0x4;
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[first, empty.clone(), plane_reader(0x4000, 0x12, 0, 32)],
                blue,
                65536,
            )
            .expect("empty force bits chain"),
    );
    assert_eq!(targets.len(), 2);
    assert!(
        targets[1]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 0, 0, 255]),
        "the empty pass samples its clear, not the loaded strip"
    );
    assert!(
        targets[1].depth_writeback.is_empty(),
        "the empty pass harvests no writeback"
    );
    let mut load = load_reader();
    load.target.as_mut().expect("target").data_addr = 0x7200;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load], blue, 32)
            .expect("load after empty force bits"),
    );
    assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 255, 255]);
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
    // An empty store supersedes no earlier colour
    // surface standing at its depth address.
    let mut red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    red.target.as_mut().expect("target").data_addr = 0x4000;
    assert_eq!(
        chain_retains(&[red.clone(), empty.clone(), plane_reader(0x5000, 0x00, 5, 8)]),
        [true, false, true],
        "the earlier colour surface still stands"
    );
    // Unsampled, the same empty pass and an empty named
    // FORCE_STORE pass leave every surface alone; an
    // empty named pass sampled later still skips, as on
    // the wgpu chain, and the sampler reads guest bytes.
    let mut empty_named = scene(vec![]);
    empty_named.depth_addr = 0x4000;
    empty_named.zls_control = 0x0006_6000 | 0x4;
    for chain in [
        vec![empty.clone(), red.clone()],
        vec![empty_named.clone(), red.clone()],
    ] {
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &chain, blue, 32)
                .expect("empty unsampled chain"),
        );
        assert_eq!(targets.len(), 1, "only the drawn pass returns a target");
        assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
    }
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[empty_named, plane_reader(0x4000, 0x12, 0, 32)],
                blue,
                32,
            )
            .expect("empty named sampled chain"),
    );
    assert_eq!(targets.len(), 1, "the empty named pass skips");
    assert_eq!(texel(&targets[0].rgba, 0, 0), [0, 0, 0, 255]);
    // No stated extent: the clear has no raster extent
    // to draw at, so the sampled chain refuses whole.
    let mut extentless = empty;
    extentless.depth_extent = None;
    assert_eq!(
        renderer
            .draw_chain(
                &device,
                &[extentless, plane_reader(0x4000, 0x12, 0, 32)],
                blue,
                32
            )
            .expect("empty extentless sampled chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
        "an empty extentless pass sampled later refuses"
    );
}

/// A depth-only pass whose draws assemble or clip to
/// nothing is exactly its clear, and draws that clear
/// where a depth store acts or a later pass samples its
/// plane exactly, with the hand-off intent and writeback
/// harvest an effective pass gets: a FORCE_STORE stores
/// the clear, a FORCE_LOAD preserves the loaded surface
/// through the sample and the store, and a trailing
/// clear-only store presents the picture unchanged and
/// occludes the next chain. Named-target and extentless
/// clear-only passes still refuse whole.
#[test]
fn clear_only_depth_only_store_load_and_trailing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let partial = || {
        let mut d = draw([0.0, 1.0, 0.0, 1.0]);
        d.gxp.as_mut().expect("gxp").index_count = 2;
        d
    };
    let clipped = || {
        let mut d = draw([0.0, 1.0, 0.0, 1.0]);
        d.region_clip = RegionClip {
            mode: RegionClip::ALL,
            rect: [0; 4],
        };
        d
    };
    // Sampled exactly, the clear retains: depth 1 red.
    for draws in [vec![partial()], vec![clipped()]] {
        let writer = depth_only(draws, 0x0006_6000);
        let targets = chain_drawn(
            renderer
                .draw_chain(
                    &device,
                    &[writer, plane_reader(0x4000, 0x12, 0, 32)],
                    blue,
                    32,
                )
                .expect("clear-only sampled chain"),
        );
        assert_eq!(targets.len(), 1);
        assert!(
            targets[0]
                .rgba
                .chunks_exact(4)
                .all(|t| t == [255, 0, 0, 255]),
            "the sampler reads the clear whole"
        );
    }
    // FORCE_STORE stores the clear: cleared to depth 0,
    // it occludes the far load behind it whole.
    let mut storing = depth_only(vec![partial()], 0x0006_6000 | 0x4);
    storing.depth_clear = 0.0;
    assert!(
        dry_run_refusals(&[storing.clone(), load_reader()], &[false, false], 0)
            .iter()
            .all(|(reason, _, _)| *reason != IneligibleReason::ChainShape),
        "the drawn clear pass names no dry-run refusal"
    );
    let mut load = load_reader();
    load.target.as_mut().expect("target").data_addr = 0x7000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[storing, load], blue, 32)
            .expect("clear-only store chain"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "the stored clear occludes the far pass whole"
    );
    // FORCE_LOAD preserves the loaded surface through a
    // sample and through a store alike.
    let mut first = scene(vec![near_strip()]);
    first.depth_addr = 0x4000;
    first.stencil_addr = 0x5000;
    first.zls_control = 0x0006_6000 | 0x4;
    let loading = depth_only(vec![partial()], 0x0006_6000 | 0x2);
    let targets = chain_drawn(
        renderer
            .draw_chain(
                &device,
                &[first.clone(), loading, plane_reader(0x4000, 0x12, 0, 32)],
                blue,
                32,
            )
            .expect("clear-only load sample chain"),
    );
    assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 0, 0, 255]);
    assert_eq!(texel(&targets[1].rgba, 7, 0), [255, 0, 0, 255]);
    let loading_storing = depth_only(vec![partial()], 0x0006_6000 | 0x2 | 0x4);
    let mut load = load_reader();
    load.target.as_mut().expect("target").data_addr = 0x7300;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[first, loading_storing, load], blue, 32)
            .expect("clear-only load store chain"),
    );
    assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 0, 255, 255]);
    assert_eq!(texel(&targets[1].rgba, 7, 0), [0, 255, 0, 255]);
    // Trailing: the picture stands, the stored clear
    // harvests its writeback on the presented entry and
    // occludes the next chain's load whole.
    let presented = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut trailing = depth_only(vec![partial()], 0x0006_6000 | 0x4);
    trailing.depth_clear = 0.0;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[presented, trailing], blue, 65536)
            .expect("trailing clear-only chain"),
    );
    assert_eq!(targets.len(), 1);
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [255, 0, 0, 255]),
        "presented picture unchanged by the trailing pass"
    );
    assert_eq!(targets[0].depth_writeback.len(), 1);
    assert_eq!(targets[0].depth_writeback[0].depth_addr, 0x4000);
    assert_eq!(
        (
            targets[0].depth_writeback[0].width,
            targets[0].depth_writeback[0].height
        ),
        (8, 4)
    );
    assert!(
        targets[0].depth_writeback[0]
            .depth
            .iter()
            .all(|byte| *byte == 0),
        "the writeback harvests the stored clear"
    );
    let mut load = load_reader();
    load.target.as_mut().expect("target").data_addr = 0x7100;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[load], blue, 32)
            .expect("load after trailing clear-only"),
    );
    assert!(
        targets[0]
            .rgba
            .chunks_exact(4)
            .all(|t| t == [0, 0, 255, 255]),
        "the trailing stored clear occludes whole"
    );
    // Guards: a named target and an extentless pass
    // still refuse where their store or sample stands.
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut named_storing = scene(vec![partial()]);
    named_storing.depth_addr = 0x4000;
    named_storing.zls_control = 0x0006_6000 | 0x4;
    let mut named_sampled = scene(vec![partial()]);
    named_sampled.depth_addr = 0x4000;
    named_sampled.zls_control = 0x0006_6000;
    let mut extentless_storing = depth_only(vec![partial()], 0x0006_6000 | 0x4);
    extentless_storing.depth_extent = None;
    let mut extentless_sampled = depth_only(vec![partial()], 0x0006_6000);
    extentless_sampled.depth_extent = None;
    for chain in [
        vec![named_storing, red.clone()],
        vec![named_sampled, plane_reader(0x4000, 0x12, 0, 32)],
        vec![extentless_storing, red],
        vec![extentless_sampled, plane_reader(0x4000, 0x12, 0, 32)],
    ] {
        assert_eq!(
            renderer
                .draw_chain(&device, &chain, blue, 32)
                .expect("guard chain"),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "named and extentless clear-only passes refuse"
        );
    }
}

/// A pass whose draws assemble nothing still clears its
/// colour target on the wgpu chain, so a later pass
/// sampling that target reads transparent black, not the
/// guest bytes under it. The clear draws here when a
/// later pass reads the surface; unsampled, the pass
/// still skips.
#[test]
fn no_effective_colour_clear_draws_when_sampled() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut partial = draw([0.0, 1.0, 0.0, 1.0]);
    partial.gxp.as_mut().expect("gxp").index_count = 0;
    let mut writer = scene(vec![partial]);
    writer.target.as_mut().expect("target").data_addr = 0x2000;
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x2000;
    tex.width = 8;
    tex.height = 4;
    tex.rgba = Texels::ready([0u8, 255, 0, 255].repeat(8 * 4));
    tex.row_bytes = 32;
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    for _ in 0..2 {
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[writer.clone(), reader.clone()], blue, 32)
                .expect("no-effective sampled chain"),
        );
        assert_eq!(targets.len(), 2, "the clear pass returns its target");
        let sampled = texel(&targets[1].rgba, 0, 0);
        assert_eq!(
            &sampled[..3],
            [0, 0, 0],
            "the sampler reads the clear, not guest green: {sampled:?}"
        );
    }
    // Unsampled, the same pass skips and only the drawn
    // pass returns a target.
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer, red], blue, 32)
            .expect("no-effective unsampled chain"),
    );
    assert_eq!(targets.len(), 1, "unsampled clear pass still skips");
    assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
}

/// A depth-only pass sampling a retained plane exactly
/// plans against its extent-only target: no colour
/// surface stands behind it, so the low guest plane it
/// samples cannot overlap a colour range, and planning
/// must not demand a target the pass never named. Both
/// planes spell it, at an extent whose priced colour
/// range would cover the sampled plane whole.
#[test]
fn depth_only_pass_samples_retained_planes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let blue = [0.0, 0.0, 1.0, 1.0];
    // (sampled plane address, base format, selector, row)
    for (addr, base, selector, row) in [(0x4000, 0x12, 0, 32), (0x5000, 0x00, 5, 8)] {
        let mut renderer = GxmSceneRenderer::new(&device);
        let writer = depth_only(vec![near_strip()], 0x0006_6000 | 0x4);
        let mut reader = plane_reader(addr, base, selector, row);
        reader.target = None;
        reader.depth_addr = 0x8000;
        reader.stencil_addr = 0x9000;
        reader.depth_extent = Some((128, 64));
        // DF32_S8 at a 128-sample stride, FORCE_STORE, so
        // the pass draws and stores its own planes.
        reader.zls_control = 0x0006_6000 | (3 << 3) | 0x4;
        let mut presented = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
        presented.target.as_mut().expect("target").data_addr = 0x3000;
        let targets = chain_drawn(
            renderer
                .draw_chain(&device, &[writer, reader, presented], blue, 32)
                .expect("depth-only plane sample chain"),
        );
        assert_eq!(targets.len(), 1, "only the colour pass returns a target");
        assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
    }
}

/// A depth-only pass nothing reads and that stores
/// nothing is dead: skipping it is exact, so even a draw
/// planning would refuse cannot refuse the chain. The
/// same pass storing, or sampled exactly later, draws -
/// and its refusal stands. A retained depth-only pass's
/// bindings still face the shape judgement.
#[test]
fn dead_depth_only_pass_skips_and_live_ones_draw() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    // An address mode planning refuses by name.
    let dead = depth_only(vec![textured_draw(99, 0.0, 1.0)], 0x0006_6000);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[dead.clone(), red.clone()], blue, 32)
            .expect("dead depth-only chain"),
    );
    assert_eq!(targets.len(), 1, "only the drawn pass returns a target");
    assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
    assert_eq!(chain_verdict(&[dead.clone(), red.clone()]), Ok(()));
    // Storing, the same pass draws and refuses whole.
    let mut storing = dead.clone();
    storing.zls_control |= 0x4;
    assert_eq!(
        renderer
            .draw_chain(&device, &[storing, red.clone()], blue, 32)
            .expect("storing depth-only chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::SamplerState),
        "a storing depth-only pass draws, refusal and all"
    );
    // Sampled exactly later, it draws the same way.
    assert_eq!(
        renderer
            .draw_chain(
                &device,
                &[dead, plane_reader(0x4000, 0x12, 0, 32)],
                blue,
                32
            )
            .expect("sampled depth-only chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::SamplerState),
        "a sampled depth-only pass draws, refusal and all"
    );
    // Retained for a later sample, its own binding of an
    // earlier surface at a pitch no spelling covers
    // refuses in the shape judgement, not past it.
    let mut first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    first.target.as_mut().expect("target").data_addr = 0x2000;
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x2000;
    tex.width = 8;
    tex.height = 4;
    tex.row_bytes = 64;
    tex.rgba = Texels::ready([0u8, 255, 0, 255].repeat(8 * 4));
    let retained = depth_only(vec![bound], 0x0006_6000);
    assert_eq!(
        chain_verdict(&[first, retained, plane_reader(0x4000, 0x12, 0, 32)]),
        Err(IneligibleReason::Texture),
        "a retained depth-only pass's bindings are judged"
    );
}

/// The clear a no-effective pass owes its surface is
/// read by a vertex sampler, not only by a fragment
/// sampler: it reads the clear, not the guest bytes.
#[test]
fn no_effective_colour_clear_draws_for_vertex_sampler() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut partial = draw([0.0, 1.0, 0.0, 1.0]);
    partial.gxp.as_mut().expect("gxp").index_count = 0;
    let mut writer = scene(vec![partial]);
    writer.target.as_mut().expect("target").data_addr = 0x2000;
    // Vertex sampler over the writer's surface, guest
    // bytes green where the clear is black.
    let mut bound = textured_draw(2, 0.0, 1.0);
    {
        let gxp = bound.gxp.as_mut().expect("gxp");
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = 0x2000;
        tex.width = 8;
        tex.height = 4;
        tex.rgba = Texels::ready([0u8, 255, 0, 255].repeat(8 * 4));
        tex.row_bytes = 32;
        gxp.vprog = sampler_vertex_program().into();
        gxp.fprog = colour_fragment().into();
        gxp.vertex_textures = gxp.textures.clone();
        gxp.textures = Arc::from([]);
    }
    let mut reader = scene(vec![bound]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    let mut renderer = GxmSceneRenderer::new(&device);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer, reader], blue, 32)
            .expect("vertex-sampled clear chain"),
    );
    assert_eq!(targets.len(), 2, "the clear pass returns its target");
    let sampled = texel(&targets[1].rgba, 0, 0);
    assert_eq!(
        &sampled[..3],
        [0, 0, 0],
        "the vertex sampler reads the clear, not guest green: {sampled:?}"
    );
}

/// Composition onto the same target loads the surface
/// a no-effective pass cleared: that pass stands as a
/// drawn entry the composer loads, its clear the chain
/// clear the final surface is owed, and the strip
/// paints the left half red over it.
#[test]
fn no_effective_colour_clear_draws_for_composition() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut partial = draw([0.0, 1.0, 0.0, 1.0]);
    partial.gxp.as_mut().expect("gxp").index_count = 0;
    let mut writer = scene(vec![partial]);
    writer.target.as_mut().expect("target").data_addr = 0x2000;
    let mut composer = scene(vec![near_strip()]);
    composer.target.as_mut().expect("target").data_addr = 0x2000;
    let mut renderer = GxmSceneRenderer::new(&device);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer, composer], blue, 32)
            .expect("composition clear chain"),
    );
    assert_eq!(targets.len(), 2, "the clear pass returns its target");
    assert_eq!(texel(&targets[1].rgba, 0, 0), [255, 0, 0, 255]);
    assert_eq!(
        texel(&targets[1].rgba, 7, 0),
        [0, 0, 255, 255],
        "composition loads the clear the writer owed"
    );
}

/// A depth-only draw whose fragment reads the
/// destination colour draws on direct Vulkan: no
/// colour attachment stands for the read to name and
/// the colour it computes lands nowhere, so the read
/// is pure and the draw's whole effect is its depth.
/// The near strip occludes the mid-depth reader behind
/// it exactly as a plain depth writer does.
#[test]
fn depth_only_destination_reader_writes_its_depth() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let blue = [0.0, 0.0, 1.0, 1.0];
    let mut strip = near_strip();
    strip.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let writer = depth_only(vec![strip], 0x0006_6000 | 0x4);
    let mut green = at_depth([0.0, 1.0, 0.0, 1.0], 0.0);
    green.gxp.as_mut().expect("gxp").depth_func = 3 << 22;
    let mut reader = scene(vec![green]);
    reader.target.as_mut().expect("target").data_addr = 0x3000;
    reader.depth_addr = 0x4000;
    reader.stencil_addr = 0x5000;
    reader.zls_control = 0x2;
    let mut renderer = GxmSceneRenderer::new(&device);
    match renderer
        .draw_chain(&device, &[writer, reader], blue, 32)
        .expect("depth-only destination reader chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            assert_eq!(targets.len(), 1, "depth-only pass returns no entry");
            assert_eq!(
                texel(&targets[0].rgba, 0, 0),
                [0, 0, 255, 255],
                "the strip's depth occludes the reader"
            );
            assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 255, 0, 255]);
        }
        GxmChainOutcome::Ineligible(IneligibleReason::DepthLoad) => {
            eprintln!("depth format cannot transfer on this host - skipping");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("depth-only destination reader refused: {}", reason.as_str())
        }
    }
}

/// A masked-off heavy fragment still writes its depth
/// and stencil whole, and a colour draw behind it
/// paints only where the mask-off draw left depth the
/// reader passes: eliding the fragment body where its
/// colour cannot land must not elide the fixed-function
/// effects the draw exists for.
#[test]
fn masked_off_heavy_fragment_still_writes_depth() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let clear = [0.0, 0.0, 1.0, 1.0];
    let mut writer = at_depth([1.0, 0.0, 0.0, 1.0], -1.0);
    {
        let gxp = writer.gxp.as_mut().expect("gxp");
        gxp.fprog = heavy_fragment().into();
        gxp.blend_state[0] = 0;
    }
    writer.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let mut reader = at_depth([0.0, 1.0, 0.0, 1.0], 0.0);
    reader.gxp.as_mut().expect("gxp").depth_func = 3 << 22;
    let mut renderer = GxmSceneRenderer::new(&device);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![writer, reader]), clear)
            .expect("masked heavy depth scene"),
    );
    assert_eq!(
        texel(&pixels, 0, 0),
        [0, 0, 255, 255],
        "masked writer's depth occludes the reader"
    );
    assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255]);
}

/// The elision judgement whole: colour that cannot
/// land with a pure body elides; colour that lands, a
/// kill, a depth write and a store each keep the body.
#[test]
fn fragment_elision_judgement() {
    let pure = "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
    assert!(fragment_elided(true, false, 15, true, pure));
    assert!(fragment_elided(false, false, 0, true, pure));
    assert!(fragment_elided(false, false, 15, false, pure));
    assert!(fragment_elided(false, true, 0x0e, true, pure));
    assert!(!fragment_elided(false, false, 15, true, pure));
    assert!(!fragment_elided(false, true, 0x01, true, pure));
    for effect in ["discard;", "@builtin(frag_depth)", "gxp_store_word(a, v);"] {
        assert!(
            !fragment_elided(true, false, 0, true, effect),
            "{effect} keeps the body"
        );
    }
}

/// A masked-off destination reader in a colour pass
/// draws its depth without a destination copy: the
/// colour it would blend lands nowhere, so no pass
/// split serves it and the reader behind it tests
/// the depth it wrote.
#[test]
fn masked_destination_reader_writes_its_depth() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else {
        return;
    };
    let clear = [0.0, 0.0, 1.0, 1.0];
    let mut writer = at_depth([1.0, 0.0, 0.0, 1.0], -1.0);
    {
        let gxp = writer.gxp.as_mut().expect("gxp");
        gxp.fprog = dest_fragment().into();
        gxp.blend_state[0] = 0;
    }
    writer.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    let mut reader = at_depth([0.0, 1.0, 0.0, 1.0], 0.0);
    reader.gxp.as_mut().expect("gxp").depth_func = 3 << 22;
    let mut renderer = GxmSceneRenderer::new(&device);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![writer, reader]), clear)
            .expect("masked destination reader scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [0, 0, 255, 255]);
    assert_eq!(texel(&pixels, 7, 0), [0, 255, 0, 255]);
}
