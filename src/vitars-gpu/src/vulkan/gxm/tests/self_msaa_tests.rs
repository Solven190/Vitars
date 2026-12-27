use super::*;

/// The self-window judgement whole: an earlier answer
/// stands only where the pass neither wrote the window
/// nor reads it under its own pixels; under-own reads
/// the scene start while its knob is on; a written
/// window reads live; nothing written and nothing
/// earlier reads the attachment as found.
#[test]
fn self_window_classification_matches_the_wgpu_judgement() {
    use SelfDecision::{Convert, KeepEarlier};
    use SelfWindowSource::{Live, Start};
    assert_eq!(classify(false, false, true, true), KeepEarlier);
    assert_eq!(classify(false, true, true, true), Convert(Start));
    assert_eq!(classify(true, true, true, true), Convert(Start));
    assert_eq!(classify(true, true, true, false), Convert(Live));
    assert_eq!(classify(false, true, true, false), KeepEarlier);
    assert_eq!(classify(true, false, true, true), Convert(Live));
    assert_eq!(classify(true, false, false, true), Convert(Live));
    assert_eq!(classify(false, false, false, true), Convert(Start));
    assert!(self_wins(true, false, false));
    assert!(self_wins(false, true, true));
    assert!(!self_wins(false, true, false));
    assert!(!self_wins(false, false, true));
    // Touching edges do not cover the window.
    assert!(!rect_covers_window((4.0, 0.0, 4.0, 4.0), 0, 0, 4, 2));
    assert!(rect_covers_window((3.0, 0.0, 4.0, 4.0), 0, 0, 4, 2));
    assert!(!rect_covers_window((0.0, 2.0, 4.0, 2.0), 0, 0, 4, 2));
}

/// The logged shape spells an exact self window: a
/// 128x64 descriptor at the guest pitch over its own
/// 256x512 F11 target. Row mismatch, a cube sampler,
/// multisampling and an sRGB kind refuse the spelling.
#[test]
fn self_window_spec_spells_the_logged_shape_and_gates() {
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
    let mut bound = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut bound.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x8b23_7d00;
    tex.width = 128;
    tex.height = 64;
    tex.base_format = 0x1a;
    tex.row_bytes = 1024;
    tex.guest_bytes_unwritten = true;
    let spec = self_window_spec(tex, &target, 1, ColourKind::Float16, false)
        .expect("logged window converts");
    assert_eq!(spec.src_offset, (128, 384));
    assert!(self_window_spec(tex, &target, 4, ColourKind::Float16, false).is_none());
    assert!(self_window_spec(tex, &target, 1, ColourKind::Float16, true).is_none());
    assert!(self_window_spec(tex, &target, 1, ColourKind::Srgb8, false).is_none());
    assert!(self_window_spec(tex, &target, 1, ColourKind::Raw64, false).is_none());
    tex.row_bytes = 512;
    assert!(self_window_spec(tex, &target, 1, ColourKind::Float16, false).is_none());
    tex.row_bytes = 1024;
    tex.levels = 2;
    tex.mip_filter = 1;
    assert!(self_window_spec(tex, &target, 1, ColourKind::Float16, false).is_none());
}

/// Raw storage identity: 4x stores a 2x2 grid, 2x a
/// 2x1 grid, the downscale resolve the raster extent;
/// the retained key and guest range price the grid,
/// and sample order is row-major.
#[test]
fn raw_msaa_stored_extent_and_sample_order() {
    let _knob = knob_read_lock();
    let target = |multisample: u32, downscale: bool| RttTarget {
        data_addr: 0x1000,
        width: 360,
        height: 204,
        format: 0x2100_0000,
        gamma: false,
        msaa_downscale: downscale,
        multisample,
        stride_px: 720,
    };
    assert!(raw_msaa(&target(2, false)));
    assert_eq!(stored_extent(&target(2, false)), (720, 408));
    assert_eq!(stored_extent(&target(1, false)), (720, 204));
    assert!(!raw_msaa(&target(2, true)));
    assert_eq!(stored_extent(&target(2, true)), (360, 204));
    assert_eq!(stored_extent(&target(0, false)), (360, 204));
    // The planned raw stored facts: the grid only where
    // the scene draws into a raw target; an all-skipped
    // scene is its clear at the raster extent, as a
    // downscale or single-sample target always is.
    assert_eq!(
        RawStored::assemble(&target(2, false), true),
        RawStored { raw: true, width: 720, height: 408 }
    );
    assert_eq!(
        RawStored::assemble(&target(1, false), true),
        RawStored { raw: true, width: 720, height: 204 }
    );
    assert_eq!(
        RawStored::assemble(&target(2, false), false),
        RawStored { raw: false, width: 360, height: 204 }
    );
    assert_eq!(
        RawStored::assemble(&target(2, true), true),
        RawStored { raw: false, width: 360, height: 204 }
    );
    assert_eq!(
        RawStored::assemble(&target(0, false), true),
        RawStored { raw: false, width: 360, height: 204 }
    );
    assert_eq!(retained_key(&target(2, false)).width, 720);
    assert_eq!(retained_key(&target(2, false)).height, 408);
    assert_ne!(
        retained_key(&target(2, false)),
        retained_key(&target(2, true))
    );
    assert_eq!(target_bytes(&target(2, false)), 720 * 408 * 4);
    // A surface spelled back as a target stands whole
    // at its stored extent under the single-sample
    // mode, whatever mode stored it: keying or pricing
    // the spelling reads the surface itself, never the
    // sample grid scaled a second time.
    for (multisample, downscale) in [(2, false), (1, false), (2, true), (0, false)] {
        let original = target(multisample, downscale);
        let surface = TargetSurface::from(&original);
        let spelled = surface_target(&surface);
        assert_eq!((spelled.width, spelled.height), stored_extent(&original));
        assert_eq!(spelled.multisample, 0);
        assert!(!spelled.msaa_downscale);
        assert_eq!(retained_key(&spelled), retained_key(&original));
        assert_eq!(retained_key(&spelled), surface);
        assert_eq!(surface_kind(&surface), ColourKind::of(&original));
        assert_eq!(
            surface_kind(&surface).readback_size(surface.width, surface.height),
            ColourKind::of(&spelled).readback_size(spelled.width, spelled.height)
        );
    }
    assert_eq!(
        surface_target(&TargetSurface::from(&target(2, false))),
        RttTarget {
            data_addr: 0x1000,
            width: 720,
            height: 408,
            format: 0x2100_0000,
            gamma: false,
            msaa_downscale: false,
            multisample: 0,
            stride_px: 720,
        }
    );
    assert_eq!(sample_offset(4, 0), (0, 0));
    assert_eq!(sample_offset(4, 1), (1, 0));
    assert_eq!(sample_offset(4, 2), (0, 1));
    assert_eq!(sample_offset(4, 3), (1, 1));
    assert_eq!(sample_offset(2, 1), (1, 0));
    assert!(expand_wgsl(4).contains("texture_multisampled_2d"));
    // Depth identity splits on the sample count, and
    // its guest planes price every sample.
    let key = depth_key_samples(0x4000, 8, 4, vk::Format::D32_SFLOAT_S8_UINT, 4);
    assert_ne!(
        key,
        depth_key_samples(0x4000, 8, 4, vk::Format::D32_SFLOAT_S8_UINT, 1)
    );
    assert_eq!(depth_guest_bytes(key), 8 * 4 * 4 * 4);
    assert_eq!(stencil_guest_bytes(key), 8 * 4 * 4);
    assert_eq!(depth_bytes(8, 4, 4), 8 * 4 * 4 * 8);
}

/// Narrow a draw's viewport to a rectangle of the 8x4
/// test target, in both captures planning reads.
fn viewport(draw: &mut GxmDraw, x: f32, y: f32, width: f32, height: f32) {
    let viewport = [
        x + width / 2.0,
        width / 2.0,
        y + height / 2.0,
        -height / 2.0,
        0.5,
        0.5,
    ];
    draw.viewport = viewport;
    draw.gxp.as_mut().expect("gxp").viewport = viewport;
}

/// A reader sampling the 4x2 window at its own target's
/// base, unwritten in guest memory.
fn window_reader() -> GxmDraw {
    let mut reader = textured_draw(2, 0.0, 1.0);
    let tex = &mut Arc::make_mut(&mut reader.gxp.as_mut().expect("gxp").textures)[0].tex;
    tex.data_addr = 0x1000;
    tex.width = 4;
    tex.height = 2;
    tex.base_format = 0x0c;
    tex.row_bytes = 32;
    tex.guest_bytes_unwritten = true;
    tex.rgba = Texels::ready(vec![0; 4 * 2 * 4]);
    reader
}

/// A written window reads live and an under-own window
/// reads the scene start, in one scene each: the live
/// reader paints the red the earlier draw left, the
/// under-own reader paints the black clear the pass
/// found, not the red under it.
#[test]
fn self_window_live_and_start_draw_on_vulkan() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];

    let mut writer = draw([1.0, 0.0, 0.0, 1.0]);
    viewport(&mut writer, 0.0, 0.0, 4.0, 4.0);
    let mut reader = window_reader();
    viewport(&mut reader, 4.0, 0.0, 4.0, 4.0);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![writer.clone(), reader]), clear)
            .expect("live self-window scene"),
    );
    assert_eq!(texel(&pixels, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&pixels, 7, 0), [255, 0, 0, 255], "live window sampled");

    let mut reader = window_reader();
    viewport(&mut reader, 0.0, 0.0, 4.0, 4.0);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene(vec![writer, reader]), clear)
            .expect("start self-window scene"),
    );
    assert_eq!(
        texel(&pixels, 0, 0),
        [0, 0, 0, 255],
        "under-own window reads the scene start"
    );
}

/// An earlier pass's answer stands where this pass
/// neither wrote the window nor reads under it: the
/// chain draws whole instead of refusing the own-target
/// overlap.
#[test]
fn self_window_earlier_answer_stands_in_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let first = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut painter = draw([0.0, 0.0, 1.0, 1.0]);
    viewport(&mut painter, 4.0, 0.0, 4.0, 4.0);
    let mut reader = window_reader();
    viewport(&mut reader, 4.0, 0.0, 4.0, 4.0);
    let second = scene(vec![painter, reader]);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[first, second], clear, 32)
            .expect("earlier-answer chain"),
    );
    assert_eq!(
        texel(&targets[1].rgba, 7, 0),
        [255, 0, 0, 255],
        "earlier window answer sampled"
    );
}

/// A raw 4x target's stored grid binds a later
/// descriptor whole, and a second raw pass composes
/// onto the grid: uncovered samples keep the first
/// pass's colour through the contraction seed.
#[test]
fn raw_msaa_grid_samples_and_composes_in_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let raw_scene = |draws: Vec<GxmDraw>| {
        let mut scene = scene(draws);
        let target = scene.target.as_mut().expect("target");
        target.stride_px = 16;
        target.multisample = 2;
        target.msaa_downscale = false;
        scene
    };
    let first = raw_scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut painter = draw([0.0, 1.0, 0.0, 1.0]);
    viewport(&mut painter, 4.0, 0.0, 4.0, 4.0);
    let second = raw_scene(vec![painter]);
    let mut reader = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 16;
        tex.height = 8;
        tex.base_format = 0x0c;
        tex.row_bytes = 64;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 16 * 8 * 4]);
    }
    let mut third = scene(vec![reader]);
    third.target.as_mut().expect("target").data_addr = 0x8000;
    match renderer.draw_chain(&device, &[first, second, third], clear, 32) {
        Ok(GxmChainOutcome::Drawn(targets)) => {
            assert!(targets[0].raw_msaa && targets[1].raw_msaa);
            assert!(!targets[2].raw_msaa);
            assert_eq!(texel(&targets[2].rgba, 0, 0), [255, 0, 0, 255]);
            assert_eq!(
                texel(&targets[2].rgba, 7, 0),
                [0, 255, 0, 255],
                "stored grid sampled after composition"
            );
        }
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa)) => {
            eprintln!("device cannot carry raw 4x - skipping");
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("raw chain refused: {}", reason.as_str())
        }
        Err(error) => panic!("raw chain failed: {error}"),
    }
}

/// A multisampled depth hand-off retains per-sample
/// depth: the far pass a FORCE_LOAD names is occluded
/// whole by the near depth the earlier pass stored,
/// where a cleared depth would let it paint.
#[test]
fn msaa_depth_hand_off_occludes_in_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let blue = [0.0, 0.0, 1.0, 1.0];
    let at_depth = |colour: [f32; 4], z: f32| {
        let mut draw = draw(colour);
        draw.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, z, 1.0],
                [3.0, -1.0, z, 1.0],
                [-1.0, 3.0, z, 1.0],
            ],
            colour,
        )
        .into();
        draw
    };
    let mut store = scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], -1.0)]);
    {
        let target = store.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    store.depth_addr = 0x4000;
    store.zls_control = 0x4;
    let mut green = at_depth([0.0, 1.0, 0.0, 1.0], 1.0);
    green.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
    let mut load = scene(vec![green]);
    {
        let target = load.target.as_mut().expect("target");
        target.data_addr = 0x8000;
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    load.depth_addr = 0x4000;
    load.zls_control = 0x2;
    match renderer.draw_chain(&device, &[store, load], blue, 0) {
        Ok(GxmChainOutcome::Drawn(targets)) => {
            assert!(
                targets[1]
                    .rgba
                    .chunks_exact(4)
                    .all(|px| px == [0, 0, 255, 255]),
                "far pass occluded by the stored per-sample depth"
            );
        }
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa)) => {
            eprintln!("device cannot carry msaa depth - skipping");
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("msaa depth chain refused: {}", reason.as_str())
        }
        Err(error) => panic!("msaa depth chain failed: {error}"),
    }
}

/// A multisampled depth plane samples at its stored
/// grid extent: the far depth the writer stored reads
/// back through the per-sample conversion.
#[test]
fn msaa_depth_samples_at_the_stored_extent() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = writer.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    writer.depth_addr = 0x4000;
    writer.zls_control = 0x4;
    let mut reader_draw = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 16;
        tex.height = 8;
        tex.base_format = 0x12;
        tex.row_bytes = 64;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 16 * 8 * 4]);
    }
    let mut reader = scene(vec![reader_draw]);
    reader.target.as_mut().expect("target").data_addr = 0x8000;
    match renderer.draw_chain(&device, &[writer, reader], clear, 32) {
        Ok(GxmChainOutcome::Drawn(targets)) => {
            assert_eq!(
                texel(&targets[1].rgba, 0, 0)[0],
                128,
                "stored depth grid sampled"
            );
        }
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa)) => {
            eprintln!("device cannot carry msaa depth - skipping");
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("msaa depth sample refused: {}", reason.as_str())
        }
        Err(error) => panic!("msaa depth sample failed: {error}"),
    }
}

/// Raw 2x stores its 2x1 grid: a descriptor at the
/// stored extent binds it whole.
#[test]
fn raw_2x_grid_samples_in_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut first = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    {
        let target = first.target.as_mut().expect("target");
        target.stride_px = 16;
        target.multisample = 1;
        target.msaa_downscale = false;
    }
    let mut reader_draw = textured_draw(2, 0.0, 1.0);
    {
        let tex = &mut Arc::make_mut(&mut reader_draw.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 16;
        tex.height = 4;
        tex.base_format = 0x0c;
        tex.row_bytes = 64;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 16 * 4 * 4]);
    }
    let mut second = scene(vec![reader_draw]);
    second.target.as_mut().expect("target").data_addr = 0x8000;
    match renderer.draw_chain(&device, &[first, second], clear, 0) {
        Ok(GxmChainOutcome::Drawn(targets)) => {
            assert!(targets[0].raw_msaa);
            assert_eq!(texel(&targets[1].rgba, 0, 0), [0, 255, 0, 255]);
        }
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa)) => {
            eprintln!("device cannot carry raw 2x - skipping");
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("raw 2x chain refused: {}", reason.as_str())
        }
        Err(error) => panic!("raw 2x chain failed: {error}"),
    }
}

/// Distinct stored samples survive the whole raw round
/// trip: a CPU-seeded grid whose four samples differ
/// contracts per sample on composition (the resolved
/// picture averages them, not sample zero four times),
/// expands back to the same grid, and the resolved
/// readback never stands as the grid's CPU bytes.
#[test]
fn raw_distinct_samples_compose_expand_and_keep_identity() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Row-major samples: red, green over blue, white.
    let samples = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 255, 255],
    ];
    let mut grid = Vec::new();
    for y in 0..8usize {
        for x in 0..16usize {
            grid.extend_from_slice(&samples[(y % 2) * 2 + (x % 2)]);
        }
    }
    let raw_target = RttTarget {
        data_addr: 0x1000,
        width: 8,
        height: 4,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 2,
        stride_px: 16,
    };
    let key = retained_key(&raw_target);
    record_cpu(&mut renderer.state.retained, key, grid.into());
    let mut painter = draw([0.0, 0.0, 1.0, 1.0]);
    viewport(&mut painter, 4.0, 0.0, 4.0, 4.0);
    let mut compose = scene(vec![painter]);
    compose.target = Some(raw_target);
    let targets = match renderer.draw_chain(&device, &[compose], clear, 0) {
        Ok(GxmChainOutcome::Drawn(targets)) => targets,
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa)) => {
            eprintln!("device cannot carry raw 4x - skipping");
            return;
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("raw compose refused: {}", reason.as_str())
        }
        Err(error) => panic!("raw compose failed: {error}"),
    };
    assert!(targets[0].raw_msaa);
    let average = texel(&targets[0].rgba, 0, 0);
    assert!(
        average[..3].iter().all(|channel| (126..=129).contains(channel)),
        "distinct samples averaged, not sample zero repeated: {average:?}"
    );
    assert_eq!(texel(&targets[0].rgba, 7, 0), [0, 0, 255, 255]);
    let entry = renderer
        .state
        .retained
        .entries
        .get(&key)
        .expect("grid retained");
    assert!(
        entry.cpu.is_none()
            || entry
                .cpu
                .as_ref()
                .is_some_and(|cpu| cpu.len() == 16 * 8 * 4),
        "resolved readback is not the grid's CPU bytes"
    );
    // The expanded grid still spells the distinct
    // samples: the reader maps its left half onto the
    // grid's first row of texels.
    let mut reader = textured_draw(2, 0.0, 0.5);
    {
        let gxp = reader.gxp.as_mut().expect("gxp");
        // Centre the constant v on grid row 4, not on
        // the boundary between rows 3 and 4.
        let mut vertices = gxp.vertices.to_vec();
        for vertex in vertices.chunks_exact_mut(32) {
            vertex[20..24].copy_from_slice(&0.5625f32.to_le_bytes());
        }
        gxp.vertices = vertices.into();
        let tex = &mut Arc::make_mut(&mut gxp.textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 16;
        tex.height = 8;
        tex.base_format = 0x0c;
        tex.row_bytes = 64;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 16 * 8 * 4]);
    }
    let mut read = scene(vec![reader]);
    read.target.as_mut().expect("target").data_addr = 0x8000;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[read], clear, 32)
            .expect("grid read chain"),
    );
    assert_eq!(texel(&targets[0].rgba, 0, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&targets[0].rgba, 1, 0), [0, 255, 0, 255]);
    assert_eq!(texel(&targets[0].rgba, 2, 0), [255, 0, 0, 255]);
    assert_eq!(texel(&targets[0].rgba, 3, 0), [0, 255, 0, 255]);
    assert_eq!(texel(&targets[0].rgba, 4, 0), [255, 0, 0, 255]);
}

/// A cube sampler over a written own window refuses
/// whole: substitution cannot know the sampler is a
/// cube, so planning must not take its earlier marker
/// for an answer and bind stale guest bytes.
#[test]
fn cube_self_window_refuses_in_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut writer = draw([1.0, 0.0, 0.0, 1.0]);
    viewport(&mut writer, 0.0, 0.0, 4.0, 4.0);
    let mut reader = cube_draw([1.0, 0.0, 0.0]);
    {
        let tex = &mut Arc::make_mut(&mut reader.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x1000;
        tex.width = 4;
        tex.height = 4;
        tex.faces = 1;
        tex.base_format = 0x0c;
        tex.row_bytes = 32;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0; 4 * 4 * 4]);
    }
    viewport(&mut reader, 4.0, 0.0, 4.0, 4.0);
    match renderer.draw_chain(&device, &[scene(vec![writer, reader])], clear, 0) {
        Ok(GxmChainOutcome::Ineligible(IneligibleReason::Texture)) => {}
        Ok(GxmChainOutcome::Drawn(_)) => {
            panic!("cube self-window drew from stale guest bytes")
        }
        Ok(GxmChainOutcome::Ineligible(reason)) => {
            panic!("cube self-window refused as {}", reason.as_str())
        }
        Err(error) => panic!("cube self-window failed: {error}"),
    }
}

/// Sampled depth usage needs sampled counts at the
/// surface's count, not the format feature alone.
#[test]
fn depth_sampled_usage_needs_sampled_counts() {
    assert!(sampled_counts_carry(true, None, 1));
    assert!(!sampled_counts_carry(false, None, 1));
    assert!(!sampled_counts_carry(
        true,
        Some(vk::SampleCountFlags::TYPE_1),
        4
    ));
    assert!(sampled_counts_carry(
        true,
        Some(vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4),
        4
    ));
    assert!(!sampled_counts_carry(true, None, 2));
}
