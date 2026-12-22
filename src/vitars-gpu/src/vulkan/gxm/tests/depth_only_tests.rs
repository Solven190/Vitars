use super::*;

/// Open the test device, or state why this host skips.
fn device_or_skip() -> Option<Device> {
    match Device::open() {
        Ok(device) => Some(device),
        Err(VulkanError::LoaderUnavailable(why)) => {
            eprintln!("no usable Vulkan on this host - skipping: {why}");
            None
        }
        Err(VulkanError::NoGraphicsDevice) => {
            eprintln!("Vulkan present but no graphics device - skipping");
            None
        }
        Err(other) => panic!("Vulkan device open failed: {other}"),
    }
}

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

/// A depth-only effective pass draws on direct Vulkan:
/// its near strip occludes a later pass that loads the
/// stored depth, and a later pass sampling the plane
/// exactly reads the strip's depth, not guest bytes.
/// Only the colour pass returns a target entry.
#[test]
fn depth_only_pass_writes_depth_later_pass_tests_and_samples() {
    let Some(device) = device_or_skip() else {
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

/// A depth-only pass FORCE_LOADs and FORCE_STOREs: the
/// half it does not draw keeps the depth an earlier pass
/// stored, the half it draws takes its own near depth,
/// and its stencil mark samples back exactly.
#[test]
fn depth_only_load_preserves_and_stencil_marks() {
    let Some(device) = device_or_skip() else {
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
    let Some(device) = device_or_skip() else {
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
