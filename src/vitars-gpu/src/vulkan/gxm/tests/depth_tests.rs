use super::*;
use crate::vulkan::translate::{blend_factor, stencil_op};

/// A guest multisampled target rasterises at its exact
/// count and resolves: a diagonal edge blends where the
/// single-sample pass steps, a composition pass seeds its
/// samples from the retained image so uncovered texels keep
/// it, raw-sample storage and a depth hand-off draw at
/// their stored forms, and an unknown mode refuses by
/// name. Hosts without Vulkan, or without the count, skip
/// the drawing half.
#[test]
fn multisampled_targets_resolve_and_seed_on_vulkan() {
    let _knob = knob_write_lock();
    use vitars_platform::knobs::MsaaMode;
    assert_eq!(target_sample_count(0, false, MsaaMode::Native), Some(1));
    assert_eq!(target_sample_count(0, true, MsaaMode::Native), Some(1));
    assert_eq!(target_sample_count(1, true, MsaaMode::Native), Some(2));
    assert_eq!(target_sample_count(2, true, MsaaMode::Native), Some(4));
    assert_eq!(target_sample_count(1, false, MsaaMode::Native), Some(2));
    assert_eq!(target_sample_count(2, false, MsaaMode::Native), Some(4));
    assert_eq!(target_sample_count(3, true, MsaaMode::Native), None);
    assert_eq!(target_sample_count(2, false, MsaaMode::Off), Some(1));
    // A forced count replaces the guest's where the surface
    // stores the resolve, and keeps the guest count where it
    // stores raw samples at that count's grid.
    assert_eq!(target_sample_count(0, false, MsaaMode::Force2), Some(2));
    assert_eq!(target_sample_count(0, false, MsaaMode::Force4), Some(4));
    assert_eq!(target_sample_count(1, true, MsaaMode::Force4), Some(4));
    assert_eq!(target_sample_count(2, true, MsaaMode::Force2), Some(2));
    assert_eq!(target_sample_count(1, false, MsaaMode::Force4), Some(2));
    assert_eq!(target_sample_count(2, false, MsaaMode::Force2), Some(4));
    // The retained image is the resolved one either way, so
    // its identity does not split on the sample state.
    let plain = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut sampled = plain.clone();
    {
        let target = sampled.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    assert_eq!(
        retained_key(plain.target.as_ref().expect("target")),
        retained_key(sampled.target.as_ref().expect("target"))
    );
    assert_eq!(chain_verdict(&[plain, sampled]), Ok(()));

    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Raw-sample storage draws: the readback is the
    // resolved picture at the raster extent.
    let mut raw = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.stride_px = 16;
    }
    match renderer.draw_scene(&device, &raw, clear).expect("raw scene") {
        GxmSceneOutcome::Drawn(pixels) => {
            assert_eq!(pixels.len(), 8 * 4 * 4);
            assert!(pixels.chunks_exact(4).all(|px| px == [255, 0, 0, 255]));
        }
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot carry raw 4x - skipping");
            return;
        }
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("raw scene refused: {}", reason.as_str())
        }
    }
    let mut unknown = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = unknown.target.as_mut().expect("target");
        target.multisample = 3;
        target.msaa_downscale = true;
    }
    assert_eq!(
        renderer
            .draw_scene(&device, &unknown, clear)
            .expect("unknown mode scene"),
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
    );
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = stored.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    stored.depth_addr = 0x4000;
    stored.zls_control = 0x4;
    match renderer
        .draw_scene(&device, &stored, clear)
        .expect("msaa depth store scene")
    {
        GxmSceneOutcome::Drawn(_) => {}
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot carry msaa depth - skipping");
            return;
        }
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("msaa depth store refused: {}", reason.as_str())
        }
    }

    // A diagonal half-plane: its edge crosses texels, so a
    // resolved pass blends them and a single-sample pass
    // cannot.
    let diagonal = |colour: [f32; 4]| {
        let mut draw = draw(colour);
        draw.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [1.0, -1.0, 0.0, 1.0],
                [-1.0, 1.0, 0.0, 1.0],
            ],
            colour,
        )
        .into();
        draw
    };
    let mut msaa = scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])]);
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let pixels = match renderer
        .draw_scene(&device, &msaa, clear)
        .expect("msaa scene")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot attach 4x - skipping");
            return;
        }
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("msaa scene refused: {}", reason.as_str())
        }
    };
    assert!(
        pixels
            .chunks_exact(4)
            .any(|t| t[0] > 0 && t[0] < 255 && t[1] == 0 && t[3] == 255),
        "a resolved edge texel blends: {pixels:?}"
    );
    assert!(pixels.chunks_exact(4).any(|t| t == [255, 0, 0, 255]));
    assert!(pixels.chunks_exact(4).any(|t| t == [0, 0, 0, 255]));
    // The same pair at one sample is another pipeline: the
    // cache key names the count. It names the depth
    // spelling too: the stored hand-off above kept the
    // depth-stencil attachment while the plain scenes
    // attached float depth alone, where the device
    // carries it.
    let single = scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])]);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &single, clear)
            .expect("single scene"),
    );
    assert!(
        pixels
            .chunks_exact(4)
            .all(|t| t == [255, 0, 0, 255] || t == [0, 0, 0, 255]),
        "a single-sample edge steps: {pixels:?}"
    );
    let float_depth = device
        .format_features(vk::Format::D32_SFLOAT)
        .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);
    assert_eq!(renderer.cached_pipelines(), if float_depth { 3 } else { 2 });

    // The anti-aliasing setting end to end: forcing MSAA on
    // the single-sample guest target blends its diagonal edge
    // exactly as the guest's own multisample mode did above,
    // and forcing it off steps the guest multisampled target.
    for (value, scene, blended) in [
        ("4", &single, true),
        ("2", &single, true),
        ("off", &msaa, false),
    ] {
        let flip = flip_knob("VITARS_MSAA", value, "native");
        let outcome = renderer.draw_scene(&device, scene, clear);
        drop(flip);
        let pixels = match outcome.expect("forced msaa scene") {
            GxmSceneOutcome::Drawn(pixels) => pixels,
            GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
                eprintln!("device cannot attach the forced count - skipping");
                return;
            }
            GxmSceneOutcome::Ineligible(reason) => {
                panic!("forced msaa scene refused: {}", reason.as_str())
            }
        };
        let intermediate = pixels
            .chunks_exact(4)
            .any(|t| t[0] > 0 && t[0] < 255 && t[1] == 0 && t[3] == 255);
        assert_eq!(
            intermediate, blended,
            "VITARS_MSAA={value} edge blending: {pixels:?}"
        );
    }

    // Composition: a red multisampled pass, then a green
    // diagonal into the same target. The second pass seeds
    // its samples from the retained red, so uncovered
    // texels stay red and the edge blends red into green.
    let mut red = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    let mut green = scene(vec![diagonal([0.0, 1.0, 0.0, 1.0])]);
    for scene in [&mut red, &mut green] {
        let target = scene.target.as_mut().expect("target");
        target.multisample = 1;
        target.msaa_downscale = true;
    }
    // Vulkan guarantees 4x framebuffer counts, not 2x, so a
    // device without 2x skips only this half.
    match renderer
        .draw_chain(&device, &[red, green], clear, 0)
        .expect("msaa composition chain")
    {
        GxmChainOutcome::Drawn(targets) => {
            let pixels = &targets[1].rgba;
            assert!(pixels.chunks_exact(4).any(|t| t == [255, 0, 0, 255]));
            assert!(pixels.chunks_exact(4).any(|t| t == [0, 255, 0, 255]));
            assert!(
                pixels
                    .chunks_exact(4)
                    .any(|t| t[0] > 0 && t[0] < 255 && t[1] > 0 && t[1] < 255),
                "a seeded edge texel blends red into green: {pixels:?}"
            );
        }
        GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa) => {
            eprintln!("device cannot attach 2x - skipping composition half");
        }
        GxmChainOutcome::Ineligible(reason) => {
            panic!("msaa composition refused: {}", reason.as_str())
        }
    }

}

/// A small FORCE_STORE depth-stencil surface is read back
/// in guest plane form for the caller to write into guest
/// memory; over the cap it stays on the GPU alone.
#[test]
fn stored_depth_stencil_reads_back_for_guest_memory() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // A near strip over the left half, marking stencil 255
    // there; the rest keeps the cleared depth and stencil.
    let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
    strip.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [0, 0, 3, 3],
    };
    {
        let gxp = strip.gxp.as_mut().expect("gxp");
        gxp.stencil = [7 << 25, 0, 0, 2, 0xff, 0xff, 0xff, 7 << 25, 0, 0, 2, 0xff, 0xff, 0xff];
    }
    let mut writer = scene(vec![strip]);
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    // DF32_S8, linear, stride 32, FORCE_STORE.
    writer.zls_control = 0x0006_6000 | 0x4;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer.clone()], clear, 65536)
            .expect("depth writeback chain"),
    );
    let writeback = targets[0]
        .depth_writeback
        .first()
        .expect("stored surface reads back");
    assert_eq!(
        (
            writeback.depth_addr,
            writeback.stencil_addr,
            writeback.width,
            writeback.height,
            writeback.stride_samples,
            writeback.depth_sample_bytes
        ),
        (0x4000, 0x5000, 8, 4, 32, 4)
    );
    let depth_at = |x: usize, y: usize| {
        let at = (y * 8 + x) * 4;
        f32::from_le_bytes(writeback.depth[at..at + 4].try_into().expect("depth texel"))
    };
    assert_eq!(depth_at(0, 0), 0.5, "strip depth");
    assert_eq!(depth_at(7, 0), 1.0, "cleared depth beside the strip");
    assert_eq!(writeback.stencil[0], 255);
    assert_eq!(writeback.stencil[7], 0);
    // Over the cap nothing is read back.
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer], clear, 31)
            .expect("capped depth chain"),
    );
    assert!(targets[0].depth_writeback.is_empty());
}

/// A multisampled FORCE_STORE depth-stencil surface reads
/// back at its stored sample grid: 4x as 2x2 samples a
/// raster texel, 2x as 2x1, each sample's own depth and
/// stencil, priced against the cap at the stored texels.
#[test]
fn msaa_stored_depth_stencil_reads_back_at_the_sample_grid() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    // A near strip over the left half, marking stencil 255
    // there; the rest keeps the cleared depth and stencil.
    let strip_scene = |multisample: u32| {
        let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
        strip.region_clip = RegionClip {
            mode: RegionClip::INSIDE,
            rect: [0, 0, 3, 3],
        };
        strip.gxp.as_mut().expect("gxp").stencil =
            [7 << 25, 0, 0, 2, 0xff, 0xff, 0xff, 7 << 25, 0, 0, 2, 0xff, 0xff, 0xff];
        let mut writer = scene(vec![strip]);
        {
            let target = writer.target.as_mut().expect("target");
            target.multisample = multisample;
            target.msaa_downscale = true;
        }
        writer.depth_addr = 0x4000;
        writer.stencil_addr = 0x5000;
        // DF32_S8, linear, stride 32, FORCE_STORE.
        writer.zls_control = 0x0006_6000 | 0x4;
        writer
    };
    for (multisample, stored) in [(2, (16, 8)), (1, (16, 4))] {
        let writer = strip_scene(multisample);
        let targets = match renderer.draw_chain(&device, &[writer], clear, 65536) {
            Ok(GxmChainOutcome::Drawn(targets)) => targets,
            Ok(GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa))
                if multisample == 1 =>
            {
                // Vulkan guarantees 4x framebuffer counts,
                // not 2x: a device without 2x skips only
                // that half.
                eprintln!("device cannot carry 2x depth - skipping that half");
                continue;
            }
            Ok(GxmChainOutcome::Ineligible(reason)) => {
                panic!("msaa depth writeback refused: {}", reason.as_str())
            }
            Err(error) => panic!("msaa depth writeback failed: {error}"),
        };
        let writeback = targets[0]
            .depth_writeback
            .first()
            .expect("msaa stored surface reads back");
        assert_eq!(
            (writeback.width, writeback.height, writeback.stride_samples),
            (stored.0, stored.1, 32)
        );
        assert_eq!(writeback.depth.len(), (stored.0 * stored.1 * 4) as usize);
        assert_eq!(writeback.stencil.len(), (stored.0 * stored.1) as usize);
        let depth_at = |x: usize, y: usize| {
            let at = (y * stored.0 as usize + x) * 4;
            f32::from_le_bytes(writeback.depth[at..at + 4].try_into().expect("depth texel"))
        };
        // The strip covers raster texels 0..4, so stored
        // columns 0..8 hold its samples on every stored row.
        assert_eq!(depth_at(0, 0), 0.5, "strip sample depth");
        assert_eq!(depth_at(7, stored.1 as usize - 1), 0.5, "last strip sample");
        assert_eq!(depth_at(8, 0), 1.0, "cleared sample beside the strip");
        assert_eq!(depth_at(15, stored.1 as usize - 1), 1.0, "cleared far sample");
        assert_eq!(writeback.stencil[7], 255);
        assert_eq!(writeback.stencil[8], 0);
    }
    // The cap prices stored texels: 127 holds the 4x grid
    // of 128 samples back whole, 128 admits it.
    let writer = strip_scene(2);
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, std::slice::from_ref(&writer), clear, 127)
            .expect("capped msaa depth chain"),
    );
    assert!(targets[0].depth_writeback.is_empty());
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer], clear, 128)
            .expect("admitted msaa depth chain"),
    );
    assert_eq!(targets[0].depth_writeback.len(), 1);

    // A diagonal edge covers some samples of a texel and
    // not others: the grid carries that mix per sample,
    // never one sample replicated or a resolve.
    let mut diagonal = draw([1.0, 0.0, 0.0, 1.0]);
    diagonal.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
        ],
        [1.0, 0.0, 0.0, 1.0],
    )
    .into();
    diagonal.gxp.as_mut().expect("gxp").stencil =
        [7 << 25, 0, 0, 2, 0xff, 0xff, 0xff, 7 << 25, 0, 0, 2, 0xff, 0xff, 0xff];
    let mut writer = scene(vec![diagonal]);
    {
        let target = writer.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    writer.zls_control = 0x0006_6000 | 0x4;
    let targets = chain_drawn(
        renderer
            .draw_chain(&device, &[writer], clear, 65536)
            .expect("diagonal msaa depth chain"),
    );
    let writeback = targets[0]
        .depth_writeback
        .first()
        .expect("diagonal stored surface reads back");
    let depths: Vec<f32> = writeback
        .depth
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().expect("depth texel")))
        .collect();
    assert!(depths.iter().all(|depth| *depth == 0.5 || *depth == 1.0));
    for (depth, stencil) in depths.iter().zip(&writeback.stencil) {
        assert_eq!(*stencil, if *depth == 0.5 { 255 } else { 0 });
    }
    let covered = depths.iter().filter(|depth| **depth == 0.5).count();
    assert!(
        (32..96).contains(&covered),
        "the diagonal covers about half the samples: {covered} of 128"
    );
    // Some raster texel's 2x2 grid mixes covered and clear.
    let mixed = (0..4).any(|y| {
        (0..8).any(|x| {
            let grid = [
                depths[(2 * y) * 16 + 2 * x],
                depths[(2 * y) * 16 + 2 * x + 1],
                depths[(2 * y + 1) * 16 + 2 * x],
                depths[(2 * y + 1) * 16 + 2 * x + 1],
            ];
            grid.contains(&0.5) && grid.contains(&1.0)
        })
    });
    assert!(mixed, "an edge texel mixes per-sample depths");

    // A stored extent past the device frame limit - a
    // legal raster extent doubled at the grid, within the
    // texel cap - holds back by name instead of failing
    // the chain on the expansion image. The gate precedes
    // any use of the source, so none is named here.
    let over = DepthWritebackPlan {
        depth_addr: 0x4000,
        stencil_addr: 0x5000,
        width: device
            .limits()
            .max_framebuffer_width
            .saturating_add(1),
        height: 4,
        stride_samples: 32,
        samples: 4,
        write_depth: true,
        write_stencil: true,
        guest_format: 0x0006_6000,
    };
    assert!(
        renderer
            .read_msaa_depth_writeback(
                &device,
                over,
                vk::Image::null(),
                vk::Format::D32_SFLOAT_S8_UINT,
            )
            .expect("over-limit stored extent holds back, not fails")
            .is_none(),
        "stored extent past the frame limit held back whole"
    );
}

#[test]
fn retained_targets_load_across_frames() {
    let mut retained = RetainedTargets::new();
    let key = retained_surface(0x1000, 2, 1, 2, 0, false);
    // A new image clears; the drawn pass is then kept whole.
    assert!(matches!(
        retained.start(key, [1.0, 0.0, 0.0, 1.0], false),
        ColourStart::Clear([1.0, 0.0, 0.0, 1.0])
    ));
    record_cpu(&mut retained, key, [255, 0, 0, 255, 0, 255, 0, 255].into());
    // The next frame's first pass loads it, so a spinner-only
    // frame keeps the card earlier frames drew.
    retained.begin_frame(&mut |_| {});
    match retained.start(key, [0.0; 4], false) {
        ColourStart::LoadCpu(rgba) => {
            assert_eq!(&*rgba, [255, 0, 0, 255, 0, 255, 0, 255]);
        }
         _ => panic!("retained image must load"),
    }
    // The clear-every-frame A/B knob restores clearing, and a
    // different extent or pitch at the same address is a new
    // image, not a reinterpretation of the retained one.
    assert!(matches!(
        retained.start(key, [0.0; 4], true),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(retained_surface(0x1000, 2, 2, 2, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(retained_surface(0x1000, 2, 1, 4, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    // Recording an overlapping surface keeps the older image
    // for a descriptor still naming its view: both overlay in
    // record order, while a load under the older identity
    // clears rather than resurrecting overwritten rows.
    // Invalidating a named target drops what a refused
    // frame's other writer replaced.
    record_cpu(&mut retained, retained_surface(0x1000, 2, 2, 2, 0, false), [0; 16].into());
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    let held = retained.sample_overlay_keys(0x1000, 16);
    assert_eq!(held.len(), 2);
    assert_eq!(held[0], key);
    assert_eq!(held[1], retained_surface(0x1000, 2, 2, 2, 0, false));
    retained.invalidate(&RttTarget {
        data_addr: 0x1000,
        width: 2,
        height: 2,
        format: 0,
        gamma: false,
        msaa_downscale: false,
        multisample: 0,
        stride_px: 2,
    }, &mut |_| {});
    assert_eq!(retained.bytes, 0);
    // Re-recording replaces without double-counting bytes, and
    // past the cap the store clears wholesale rather than
    // growing without bound.
    record_cpu(&mut retained, key, [0; 8].into());
    record_cpu(&mut retained, key, [0; 8].into());
    assert_eq!(retained.bytes, 8);
    let big = vec![0u8; RETAINED_CAP];
    record_cpu(&mut retained, retained_surface(0x2000, 4096, 4096, 4096, 0, false), big.into());
    assert_eq!(retained.bytes, RETAINED_CAP);
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    // An image larger than the cap is never kept.
    record_cpu(
        &mut retained,
        retained_surface(0x3000, 8192, 4096, 8192, 0, false),
        vec![0u8; RETAINED_CAP + 4].into(),
    );
    assert!(matches!(
        retained.start(retained_surface(0x3000, 8192, 4096, 8192, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    // An image nothing touches past the reclaim horizon ages
    // out instead of resurrecting at a recycled address.
    record_cpu(&mut retained, key, [0; 8].into());
    for _ in 0..=RETAINED_TTL_FRAMES {
        retained.begin_frame(&mut |_| {});
    }
    assert!(matches!(
        retained.start(key, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
}

#[test]
fn depth_writeback_plan_and_encode_are_exact() {
    let _knob = knob_read_lock();
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    scene.depth_addr = 0x8000;
    scene.stencil_addr = 0x9000;
    // DF32_S8, linear, stride 32 samples, FORCE_STORE.
    scene.zls_control = 0x0006_6000 | 0x4;
    let plan = depth_writeback_plan(&scene, true, 65536).expect("df32_s8 plan");
    assert_eq!(
        (plan.width, plan.height, plan.stride_samples),
        (8, 4, 32)
    );
    assert!(plan.write_depth && plan.write_stencil);
    // The cap, the store bit, tiled layout and an unknown
    // format each hold the writeback back whole.
    assert_eq!(depth_writeback_plan(&scene, true, 31), None);
    assert_eq!(depth_writeback_plan(&scene, true, 0), None);
    assert_eq!(depth_writeback_plan(&scene, false, 65536), None);
    let mut no_store = scene.clone();
    no_store.zls_control &= !0x4;
    assert_eq!(depth_writeback_plan(&no_store, true, 65536), None);
    let mut tiled = scene.clone();
    tiled.zls_control |= 0x0001_0000;
    assert_eq!(depth_writeback_plan(&tiled, true, 65536), None);
    let mut unknown = scene.clone();
    unknown.zls_control = 0x4;
    assert_eq!(depth_writeback_plan(&unknown, true, 65536), None);
    // Every published format plans in its own form.
    for (format, depth, stencil) in [
        (0x0004_4000, true, false),
        (0x0002_2000, false, true),
        (0x0006_6000, true, true),
        (0x000C_C000, true, false),
        (0x000E_E000, true, true),
        (0x0126_6000, true, true),
        (0x0244_4000, true, false),
    ] {
        let mut shaped = scene.clone();
        shaped.zls_control = format | 0x4;
        let plan = depth_writeback_plan(&shaped, true, 65536).expect("format plan");
        assert_eq!((plan.write_depth, plan.write_stencil), (depth, stencil));
    }
    // A multisampled store plans at its stored grid, cap
    // and stride priced there; a forced count that is not
    // the guest's has no exact spelling at that grid, the
    // setting off keeps the raster extent, and a raw
    // surface keeps the guest count under a forced one.
    use vitars_platform::knobs::MsaaMode;
    let mut msaa = scene.clone();
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let plan = depth_writeback_plan_mode(&msaa, true, 65536, MsaaMode::Native)
        .expect("msaa plan");
    assert_eq!((plan.width, plan.height, plan.samples), (16, 8, 4));
    assert_eq!(depth_writeback_plan_mode(&msaa, true, 127, MsaaMode::Native), None);
    assert!(depth_writeback_plan_mode(&msaa, true, 128, MsaaMode::Native).is_some());
    assert_eq!(depth_writeback_plan_mode(&msaa, true, 65536, MsaaMode::Force2), None);
    let plan = depth_writeback_plan_mode(&msaa, true, 65536, MsaaMode::Off).expect("off plan");
    assert_eq!((plan.width, plan.height, plan.samples), (8, 4, 1));
    let mut raw = msaa.clone();
    raw.target.as_mut().expect("target").msaa_downscale = false;
    let plan =
        depth_writeback_plan_mode(&raw, true, 65536, MsaaMode::Force2).expect("raw plan");
    assert_eq!((plan.width, plan.height, plan.samples), (16, 8, 4));
    let mut two = msaa.clone();
    two.target.as_mut().expect("target").multisample = 1;
    let plan = depth_writeback_plan_mode(&two, true, 65536, MsaaMode::Native).expect("2x plan");
    assert_eq!((plan.width, plan.height, plan.samples), (16, 4, 2));
    // A stride covering the raster width but not the
    // stored grid cannot spell the planes.
    let mut narrow = msaa.clone();
    narrow.target.as_mut().expect("target").width = 24;
    assert_eq!(
        depth_writeback_plan_mode(&narrow, true, 65536, MsaaMode::Native),
        None
    );
    // Encode: float copies whole, unorm widens, packed and
    // D16 quantise, a short copy writes nothing.
    let half = 0.5f32.to_le_bytes();
    assert_eq!(
        encode_guest_depth(0x0004_4000, vk::Format::D32_SFLOAT, &half, &[], 1),
        Some(half.to_vec())
    );
    assert_eq!(
        encode_guest_depth(
            0x0126_6000,
            vk::Format::D24_UNORM_S8_UINT,
            &0x00ff_ffffu32.to_le_bytes(),
            &[0x5a],
            1
        ),
        Some(0x5aff_ffffu32.to_le_bytes().to_vec())
    );
    assert_eq!(
        encode_guest_depth(0x0244_4000, vk::Format::D32_SFLOAT, &half, &[], 1),
        Some(32768u16.to_le_bytes().to_vec())
    );
    assert_eq!(
        encode_guest_depth(0x0004_4000, vk::Format::D32_SFLOAT, &half[..2], &[], 1),
        None
    );
    // A later store whose strided rows reach the earlier
    // plane supersedes it even when its tight extent only
    // touches, and a later depth plane over the earlier
    // stencil plane supersedes across planes.
    let plan = depth_writeback_plan(&scene, true, 65536).expect("plan");
    let mut later = scene.clone();
    later.depth_addr = 0x8000 - 0x800;
    later.stencil_addr = 0;
    // Stride 256 samples: rows write through 0x8000.
    later.zls_control = 0x0004_4000 | 0x4 | (7 << 3);
    assert!(depth_writeback_superseded(&[later], true, &plan));
    let mut cross = scene.clone();
    cross.depth_addr = 0x9000;
    cross.stencil_addr = 0;
    cross.zls_control = 0x0004_4000 | 0x4;
    assert!(depth_writeback_superseded(&[cross], true, &plan));
    let mut clear = scene.clone();
    clear.depth_addr = 0x2_0000;
    clear.stencil_addr = 0x3_0000;
    assert!(!depth_writeback_superseded(&[clear], true, &plan));
}

#[test]
fn depth_intent_mirrors_the_wgpu_hand_off() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    scene.depth_addr = 0x8000;
    // Neither bit: depth clears and nothing is kept.
    assert_eq!(
        depth_intent(&scene, 8, 4, format, 1, true),
        DepthIntent {
            load: None,
            store: None
        }
    );
    // Load and store name the scene's own surface.
    scene.zls_control = 0x2 | 0x4;
    let key = depth_key(0x8000, 8, 4, format);
    assert_eq!(
        depth_intent(&scene, 8, 4, format, 1, true),
        DepthIntent {
            load: Some(key),
            store: Some(key)
        }
    );
    // A split load surface loads from its own address and
    // still stores to the scene's.
    scene.depth_load_addr = 0x9000;
    assert_eq!(
        depth_intent(&scene, 8, 4, format, 1, true),
        DepthIntent {
            load: Some(depth_key(0x9000, 8, 4, format)),
            store: Some(key),
        }
    );
    // No depth surface named: both bits are no-ops, the load
    // address included, exactly as the wgpu gates spell it.
    scene.depth_addr = 0;
    assert_eq!(
        depth_intent(&scene, 8, 4, format, 1, true),
        DepthIntent {
            load: None,
            store: None
        }
    );
    // The A/B knob off is the wgpu arm back: clear, keep
    // nothing.
    scene.depth_addr = 0x8000;
    assert_eq!(
        depth_intent(&scene, 8, 4, format, 1, false),
        DepthIntent {
            load: None,
            store: None
        }
    );
    // An empty scene produces no pass on the wgpu chain, so
    // neither bit acts; a scene whose draws all skip still
    // begins and ends its pass there and loads and stores
    // as named. The chain disposition refuses both, so
    // this distinction is `draw_scene`'s contract alone.
    let mut empty = scene.clone();
    empty.draws.clear();
    empty.depth_addr = 0x8000;
    empty.depth_load_addr = 0;
    empty.zls_control = 0x2 | 0x4;
    assert_eq!(
        depth_intent(&empty, 8, 4, format, 1, true),
        DepthIntent {
            load: None,
            store: None
        }
    );
    assert_eq!(depth_store_range(&empty, true), None);
    let mut skipped = scene.clone();
    skipped.draws[0].gxp.as_mut().expect("gxp").index_count = 0;
    skipped.depth_addr = 0x8000;
    skipped.depth_load_addr = 0;
    skipped.zls_control = 0x2 | 0x4;
    assert!(!scene_draws_anything(&skipped, 8, 4));
    assert_eq!(
        depth_intent(&skipped, 8, 4, format, 1, true),
        DepthIntent {
            load: Some(key),
            store: Some(key)
        }
    );
    assert_eq!(depth_store_range(&skipped, true), Some((0x8000, 8 * 4 * 4)));
    // Extent and format are part of the identity: another
    // extent or format at the address is another surface.
    assert_ne!(depth_key(0x8000, 8, 8, format), key);
    assert_ne!(depth_key(0x8000, 8, 4, vk::Format::D24_UNORM_S8_UINT), key);
    assert_eq!(depth_bytes(8, 4, 1), 8 * 4 * 8);
}

#[test]
fn retained_depth_store_bookkeeping_is_exact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key = depth_key(0x1000, 8, 4, format);
    let mut destroyed: Vec<u32> = Vec::new();
    let mut pending: DepthStore<u32> = DepthStore::new();
    // Staging replaces the same surface, destroying the image
    // it supersedes, without double-counting bytes.
    pending.stage(key, 0, 1, 256, &mut |p| destroyed.push(p));
    pending.stage(key, 0, 2, 256, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1]);
    assert_eq!(pending.bytes, 256);
    assert_eq!(pending.peek(&key), Some(&2));
    // Staging an overlapping surface invalidates the older
    // one; an adjacent surface is untouched.
    let overlap = depth_key(0x1040, 8, 4, format);
    pending.stage(overlap, 0, 3, 256, &mut |p| destroyed.push(p));
    assert_eq!(destroyed, [1, 2]);
    assert_eq!(pending.peek(&key), None);
    let adjacent = depth_key(0x10c0, 8, 4, format);
    pending.stage(adjacent, 0, 4, 256, &mut |p| destroyed.push(p));
    assert_eq!(pending.peek(&overlap), Some(&3));
    assert_eq!(pending.bytes, 512);
    // Discarding pending destroys everything staged and
    // leaves nothing to commit.
    pending.discard(&mut |p| destroyed.push(p));
    destroyed.sort_unstable();
    assert_eq!(destroyed, [1, 2, 3, 4]);
    assert_eq!(pending.bytes, 0);
    assert!(pending.entries.is_empty());

    // Commit moves staged surfaces into the retained store.
    let mut retained: DepthStore<u32> = DepthStore::new();
    pending.stage(key, 0, 5, 256, &mut |p| destroyed.push(p));
    for (staged_key, entry) in pending.drain() {
        retained.record(
            staged_key,
            entry.stencil_addr,
            entry.payload,
            entry.bytes,
            &mut |p| destroyed.push(p),
        );
    }
    assert_eq!(retained.peek(&key), Some(&5));
    assert_eq!(pending.bytes, 0);
    // Invalidating a named range drops what overlaps it and
    // keeps the adjacent surface.
    retained.record(adjacent, 0, 6, 256, &mut |p| destroyed.push(p));
    retained.invalidate_range(0x1000, 128, &mut |p| destroyed.push(p));
    assert_eq!(retained.peek(&key), None);
    assert_eq!(retained.peek(&adjacent), Some(&6));
    assert_eq!(destroyed.last(), Some(&5));
    // An untouched surface ages out past the reclaim horizon.
    for _ in 0..=RETAINED_TTL_FRAMES {
        retained.begin_frame(&mut |p| destroyed.push(p));
    }
    assert_eq!(retained.peek(&adjacent), None);
    assert_eq!(retained.bytes, 0);
    // Past the cap the store clears wholesale at record time,
    // and a surface larger than the cap is never kept.
    retained.record(key, 0, 7, DEPTH_RETAINED_CAP, &mut |p| destroyed.push(p));
    retained.record(adjacent, 0, 8, 256, &mut |p| destroyed.push(p));
    assert_eq!(retained.peek(&key), None);
    assert_eq!(retained.peek(&adjacent), Some(&8));
    assert_eq!(retained.bytes, 256);
    retained.record(key, 0, 9, DEPTH_RETAINED_CAP + 8, &mut |p| {
        destroyed.push(p)
    });
    assert_eq!(retained.peek(&key), None);
    assert_eq!(destroyed.last(), Some(&9));
    // The oversize record still invalidated what it
    // overwrote: the adjacent surface stands, the same-key
    // surface does not resurrect.
    retained.record(adjacent, 0, 10, 256, &mut |p| destroyed.push(p));
    retained.record(adjacent, 0, 11, DEPTH_RETAINED_CAP + 8, &mut |p| {
        destroyed.push(p)
    });
    assert_eq!(retained.peek(&adjacent), None);
    assert!(destroyed.contains(&10) && destroyed.contains(&11));
    // A commit drains in staging order, a restaged surface
    // taking its latest pass's place, never hash order.
    let mut pending: DepthStore<u32> = DepthStore::new();
    for (addr, payload) in [(0x2000, 20), (0x3000, 30), (0x4000, 40), (0x2000, 21)] {
        pending.stage(depth_key(addr, 8, 4, format), 0, payload, 256, &mut |p| {
            destroyed.push(p)
        });
    }
    let drained: Vec<u32> = pending
        .drain()
        .into_iter()
        .map(|(_, entry)| entry.payload)
        .collect();
    assert_eq!(drained, [30, 40, 21]);
}

#[test]
fn cross_surface_invalidation_is_exact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key_a = depth_key(0x1000, 8, 4, format);
    let key_b = depth_key(0x1040, 8, 4, format);
    let mut destroyed: Vec<u32> = Vec::new();
    let mut pending: DepthStore<u32> = DepthStore::new();
    let mut committed: DepthStore<u32> = DepthStore::new();
    let mut sampled: DepthStore<u32> = DepthStore::new();
    let mut retained = RetainedTargets::new();
    // A staged store overlapping a committed surface retires
    // it at stage time: a later load of the committed key in
    // the same chain starts cleared, never resurrecting the
    // shadow the store overwrote.
    committed.record(key_a, 0, 10, 256, &mut |p| destroyed.push(p));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key_b,
        0,
        11,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_a), None);
    assert_eq!(depth_load(&pending, &committed, &key_b), Some(&11));
    assert_eq!(destroyed, [10]);
    // Staging the committed key itself shadows it without
    // destroying it, and a later overlapping store then
    // retires both: the committed surface does not resurrect
    // behind the staged one it was shadowed by.
    pending.discard(&mut |p| destroyed.push(p));
    committed.record(key_a, 0, 12, 256, &mut |p| destroyed.push(p));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key_a,
        0,
        13,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_a), Some(&13));
    assert_eq!(committed.peek(&key_a), Some(&12));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        key_b,
        0,
        14,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_a), None);
    assert_eq!(depth_load(&pending, &committed, &key_b), Some(&14));
    assert!(destroyed.contains(&12) && destroyed.contains(&13));
    pending.discard(&mut |p| destroyed.push(p));

    // A depth store retires retained colour it overlaps at
    // stage time and leaves an adjacent image standing.
    let colour = retained_surface(0x2000, 8, 4, 8, 0, false);
    let adjacent_colour = retained_surface(0x20c0, 8, 4, 8, 0, false);
    record_cpu(&mut retained, colour, [255, 0, 0, 255].repeat(32).into());
    record_cpu(&mut retained, adjacent_colour, [0, 255, 0, 255].repeat(32).into());
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        depth_key(0x2040, 8, 4, format),
        0,
        15,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert!(matches!(
        retained.start(colour, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(adjacent_colour, [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    // Colour recorded at commit from a pass the store
    // followed is retired by the depth commit behind it,
    // while the adjacent image and the depth both stand.
    record_cpu(&mut retained, colour, [255, 0, 0, 255].repeat(32).into());
    commit_depth(
        &mut pending,
        &mut committed,
        &mut retained,
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert!(matches!(
        retained.start(colour, [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(adjacent_colour, [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    assert_eq!(
        committed.peek(&depth_key(0x2040, 8, 4, format)),
        Some(&15)
    );
    // Kept as the final composite, the same colour
    // survives the depth commit that aliases it.
    record_cpu(&mut retained, colour, [255, 0, 0, 255].repeat(32).into());
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        depth_key(0x2040, 8, 4, format),
        0,
        16,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    record_cpu(&mut retained, colour, [255, 0, 0, 255].repeat(32).into());
    commit_depth(
        &mut pending,
        &mut committed,
        &mut retained,
        Some(colour.addr),
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert!(matches!(
        retained.start(colour, [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));

    // A colour write retires pending and committed depth
    // and retained colour it overlaps, sparing only the
    // same pass's staged store.
    record_cpu(
        &mut retained,
        retained_surface(0x3000, 8, 4, 8, 0, false),
        [255, 0, 0, 255].repeat(32).into(),
    );
    record_cpu(
        &mut retained,
        retained_surface(0x3080, 8, 4, 8, 0, false),
        [0, 255, 0, 255].repeat(32).into(),
    );
    let key_c = depth_key(0x3000, 2, 4, format);
    let key_d = depth_key(0x3040, 8, 4, format);
    committed.record(key_c, 0, 16, 256, &mut |p| destroyed.push(p));
    pending.stage(key_d, 0, 17, 256, &mut |p| destroyed.push(p));
    colour_written(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        0x3000,
        128,
        Some(key_d),
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_c), None);
    assert_eq!(depth_load(&pending, &committed, &key_d), Some(&17));
    assert!(matches!(
        retained.start(retained_surface(0x3000, 8, 4, 8, 0, false), [0.0; 4], false),
        ColourStart::Clear(_)
    ));
    assert!(matches!(
        retained.start(retained_surface(0x3080, 8, 4, 8, 0, false), [0.0; 4], false),
        ColourStart::LoadCpu(_)
    ));
    colour_written(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        0x3000,
        128,
        None,
        None,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(depth_load(&pending, &committed, &key_d), None);

    // Recording colour at commit retires committed depth it
    // overlaps and leaves an adjacent surface standing; a
    // pending store staged after the colour pass is the
    // later write and survives the record.
    committed.record(key_c, 0, 18, 256, &mut |p| destroyed.push(p));
    let adjacent_depth = depth_key(0x3080, 8, 4, format);
    committed.record(adjacent_depth, 0, 19, 256, &mut |p| destroyed.push(p));
    stage_depth(
        &mut pending,
        &mut committed,
        &mut sampled,
        &mut retained,
        depth_key(0x4000, 8, 4, format),
        0,
        20,
        256,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    record_colour(
        &mut retained,
        &mut committed,
        retained_surface(0x3000, 8, 4, 8, 0, false),
        None,
        Some([255, 0, 0, 255].repeat(32).into()),
        128,
        &mut |p| destroyed.push(p),
        &mut |_| {},
    );
    assert_eq!(committed.peek(&key_c), None);
    assert_eq!(committed.peek(&adjacent_depth), Some(&19));
    assert_eq!(
        depth_load(&pending, &committed, &depth_key(0x4000, 8, 4, format)),
        Some(&20)
    );
    // A depth store marks the chain colour images it
    // overlaps superseded, its own pass's included, and
    // leaves an adjacent image live.
    let ranges = [(0x5000, 128), (0x50c0, 128), (0x5040, 128)];
    let mut live = [true, true, true];
    mark_superseded(&ranges, &mut live, 0x5040, 128, None);
    assert_eq!(live, [false, true, false]);
    // The final composite keeps standing over the depth
    // store that aliases it; earlier colour still ends.
    let mut live = [true, true, true];
    mark_superseded(&ranges, &mut live, 0x5040, 128, Some(2));
    assert_eq!(live, [false, true, true]);
}

#[test]
fn guest_state_tables_map_exactly() {
    assert_eq!(compare_op(0), vk::CompareOp::NEVER);
    assert_eq!(compare_op(3), vk::CompareOp::LESS_OR_EQUAL);
    assert_eq!(compare_op(7), vk::CompareOp::ALWAYS);
    assert_eq!(stencil_op(2), vk::StencilOp::REPLACE);
    assert_eq!(stencil_op(6), vk::StencilOp::INCREMENT_AND_WRAP);
    assert_eq!(
        blend_factor(10, false),
        Some(vk::BlendFactor::SRC_ALPHA_SATURATE)
    );
    assert_eq!(blend_factor(11, false), None);
    assert_eq!(blend_factor(11, true), Some(vk::BlendFactor::ONE));
    // Factor 10's alpha component is one too, so the alpha
    // equation spells it one exact, as factor 11 there.
    assert_eq!(blend_factor(10, true), Some(vk::BlendFactor::ONE));
    assert_eq!(
        blend_component(0, 11, 11, false),
        Some((
            vk::BlendFactor::ONE,
            vk::BlendFactor::ZERO,
            vk::BlendOp::ADD
        ))
    );
    assert_eq!(
        blend_component(4, 11, 11, false),
        Some((vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::MIN))
    );
    assert_eq!(blend_component(6, 1, 1, false), None);
    // Alpha is the low colour-mask bit.
    assert_eq!(colour_write_mask(0x1, true), vk::ColorComponentFlags::A);
    assert_eq!(
        colour_write_mask(0xe, true),
        vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
    );
    assert_eq!(
        colour_write_mask(0xf, false),
        vk::ColorComponentFlags::empty()
    );
    // An alpha-single target stores alpha in red, written
    // only under the guest alpha bit: RGB without alpha
    // writes nothing, alpha alone writes the channel.
    assert_eq!(
        alpha_single_write_mask(0x1, true),
        vk::ColorComponentFlags::R
    );
    assert_eq!(
        alpha_single_write_mask(0xe, true),
        vk::ColorComponentFlags::empty()
    );
    assert_eq!(
        alpha_single_write_mask(0xf, true),
        vk::ColorComponentFlags::R
    );
    assert_eq!(
        alpha_single_write_mask(0xf, false),
        vk::ColorComponentFlags::empty()
    );
    // Factor 11 in both equations refuses only where an
    // equation is blended with: replaced by a dual-source
    // or dest blend, disabled on raw64, unwritten, or
    // fragment-disabled, it is never evaluated; plain, it
    // still refuses. The colour equation alone is unused
    // on an alpha-single target and under an alpha-only
    // mask, the alpha equation under an RGB-only mask.
    // Factor 11 in the alpha equation alone spells one
    // exact, alpha-single included; only the colour
    // equation refuses it.
    let factor11 = [15, 1, 1, 11, 11, 11, 11];
    let spellable = |state, fragment, raw64, single, dual, dest| {
        guest_blend_state_spellable(state, fragment, raw64, single, dual, dest)
    };
    assert!(!spellable(factor11, true, false, false, false, false));
    assert!(spellable(factor11, true, false, false, true, false));
    assert!(spellable(factor11, true, false, false, false, true));
    assert!(spellable(factor11, true, true, false, false, false));
    assert!(spellable(
        [0, 1, 1, 11, 11, 11, 11],
        true,
        false,
        false,
        false,
        false
    ));
    assert!(spellable(factor11, false, false, false, false, false));
    assert!(spellable(
        [15, 1, 1, 11, 11, 4, 5],
        true,
        false,
        true,
        false,
        false
    ));
    assert!(spellable(factor11, true, false, true, false, false));
    assert!(spellable(
        [15, 1, 1, 1, 0, 11, 11],
        true,
        false,
        false,
        false,
        false
    ));
    assert!(spellable(
        [0xe, 1, 1, 4, 5, 11, 11],
        true,
        false,
        true,
        false,
        false
    ));
    assert!(spellable(
        [0x1, 1, 1, 11, 11, 4, 5],
        true,
        false,
        false,
        false,
        false
    ));
    assert!(spellable(
        [0xe, 1, 1, 4, 5, 11, 11],
        true,
        false,
        false,
        false,
        false
    ));
    // The blend unit runs only where an equation does
    // work: replace in any spelling, an unwritten mask
    // and raw64 disable it; a real equation, min/max, a
    // dual-source lowering and a blending dest term keep
    // it. A float destination keeps ADD one/zero
    // blending, where infinity need not agree with
    // replace, but NONE still replaces there.
    let needed = |state, colour, single, dual, dest| {
        guest_blend_needed(state, true, colour, single, dual, dest)
    };
    assert!(!needed([15, 0, 0, 0, 0, 0, 0], ColourKind::Unorm8, false, false, None));
    assert!(!needed([15, 1, 1, 1, 0, 1, 0], ColourKind::Unorm8, false, false, None));
    assert!(!needed([15, 2, 2, 1, 0, 10, 0], ColourKind::Unorm8, false, false, None));
    assert!(needed([15, 1, 1, 1, 0, 1, 0], ColourKind::Float16, false, false, None));
    assert!(!needed([15, 0, 0, 0, 0, 0, 0], ColourKind::Float16, false, false, None));
    assert!(needed([15, 1, 0, 4, 5, 0, 0], ColourKind::Unorm8, false, false, None));
    assert!(needed([15, 4, 0, 0, 0, 0, 0], ColourKind::Unorm8, false, false, None));
    assert!(!needed([0, 1, 1, 4, 5, 4, 5], ColourKind::Unorm8, false, true, None));
    assert!(needed([15, 0, 0, 0, 0, 0, 0], ColourKind::Unorm8, false, true, None));
    assert!(!needed([15, 1, 1, 4, 5, 4, 5], ColourKind::Raw64, false, false, None));
    assert!(!needed(
        [15, 1, 1, 4, 5, 1, 0],
        ColourKind::Unorm8,
        true,
        false,
        None
    ));
    let dest_replace = vitars_shader::module::DestBlend {
        color: vitars_shader::module::BlendTerm {
            src: vitars_shader::module::BlendFactor::One,
            dst: vitars_shader::module::BlendFactor::Zero,
        },
        alpha: vitars_shader::module::BlendTerm {
            src: vitars_shader::module::BlendFactor::One,
            dst: vitars_shader::module::BlendFactor::Zero,
        },
    };
    assert!(!needed(
        [15, 1, 1, 4, 5, 4, 5],
        ColourKind::Unorm8,
        false,
        false,
        Some(dest_replace)
    ));
    assert_eq!(cull_flags(1), Some(vk::CullModeFlags::BACK));
    assert_eq!(cull_flags(2), Some(vk::CullModeFlags::FRONT));
    assert_eq!(cull_flags(3), None);
    assert_eq!(
        address_mode(1),
        Some(vk::SamplerAddressMode::MIRRORED_REPEAT)
    );
    // Full-border clamp reads the border colour, the
    // ignore/half variants clamp to the edge; only an
    // out-of-range mode refuses.
    assert_eq!(address_mode(4), Some(vk::SamplerAddressMode::REPEAT));
    assert_eq!(address_mode(5), Some(vk::SamplerAddressMode::CLAMP_TO_BORDER));
    assert_eq!(address_mode(6), Some(vk::SamplerAddressMode::CLAMP_TO_EDGE));
    assert_eq!(address_mode(7), Some(vk::SamplerAddressMode::CLAMP_TO_EDGE));
    assert_eq!(address_mode(8), None);
    let attach = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
    assert_eq!(
        choose_gxm_depth_format(
            &[
                (vk::Format::D32_SFLOAT, attach),
                (vk::Format::D24_UNORM_S8_UINT, attach),
            ],
            true,
        ),
        Some(vk::Format::D24_UNORM_S8_UINT)
    );
    // Stencil-free, float depth alone wins over either
    // stencil spelling, and a device without it keeps
    // the stencil-carrying format rather than dropping
    // to sixteen-bit depth.
    assert_eq!(
        choose_gxm_depth_format(
            &[
                (vk::Format::D32_SFLOAT_S8_UINT, attach),
                (vk::Format::D32_SFLOAT, attach),
            ],
            false,
        ),
        Some(vk::Format::D32_SFLOAT)
    );
    assert_eq!(
        choose_gxm_depth_format(
            &[
                (vk::Format::D16_UNORM, attach),
                (vk::Format::D24_UNORM_S8_UINT, attach),
            ],
            false,
        ),
        Some(vk::Format::D24_UNORM_S8_UINT)
    );
}

/// Depth clamps per fragment, not per vertex: a red
/// triangle whose centroid window depth is -0.27 (vertex
/// depths -2, 0.6, 0.6 through the 0.5/0.5 viewport fit,
/// so clip z -5, 0.2, 0.2 at w 1) stores clamped 0 at
/// the centre, and a flat green triangle at depth 0.3
/// behind it fails LESS there. Clamping each vertex in
/// the shader instead bends the plane: the centre
/// interpolates (0 + 0.6 + 0.6) / 3 = 0.4 and green
/// passes. Hosts without Vulkan, or without the
/// depth-clamp feature the fix enables, skip.
#[test]
fn depth_clamp_is_per_fragment_not_per_vertex() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    if !device.depth_clamp() {
        eprintln!("device has no depth-clamp feature - skipping");
        return;
    }
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let shape = |colour: [f32; 4], positions: [[f32; 4]; 3]| {
        let mut draw = draw(colour);
        draw.viewport = [32.0, 32.0, 32.0, -32.0, 0.5, 0.5];
        let gxp = draw.gxp.as_mut().expect("gxp");
        gxp.viewport = draw.viewport;
        gxp.depth_func = 1 << 22;
        gxp.depth_write = true;
        gxp.vertices = vertices_at(positions, colour).into();
        draw
    };
    let red = shape(
        [1.0, 0.0, 0.0, 1.0],
        [
            [0.0, 1.0, -5.0, 1.0],
            [-0.866, -0.5, 0.2, 1.0],
            [0.866, -0.5, 0.2, 1.0],
        ],
    );
    let green = shape(
        [0.0, 1.0, 0.0, 1.0],
        [
            [-1.0, -1.0, -0.4, 1.0],
            [3.0, -1.0, -0.4, 1.0],
            [-1.0, 3.0, -0.4, 1.0],
        ],
    );
    let mut scene = scene(vec![red, green]);
    {
        let target = scene.target.as_mut().expect("target");
        target.width = 64;
        target.height = 64;
        target.stride_px = 64;
    }
    let pixels = drawn(
        renderer
            .draw_scene(&device, &scene, clear)
            .expect("depth clamp scene"),
    );
    let centre = (32 * 64 + 32) * 4;
    assert_eq!(
        &pixels[centre..centre + 4],
        [255, 0, 0, 255],
        "centre keeps the clamped red plane, green at 0.3 fails LESS"
    );
}

/// A scene that never touches stencil draws into a
/// stencil-free depth attachment: every draw's stencil
/// state is the guest default, no stencil surface is
/// named, and the depth neither loads, stores nor is
/// retained for a sample, so the eight-byte
/// depth-stencil texel buys nothing over the four-byte
/// float depth whose values are identical. A scene
/// whose draws use stencil, and a scene storing its
/// depth for a later load or sample, keep the
/// stencil-carrying spelling whole. Exact texels pin
/// the depth and stencil behaviour either way.
/// Hosts without Vulkan skip.
#[test]
fn stencil_free_scene_draws_into_float_depth_alone() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    if !device
        .format_features(vk::Format::D32_SFLOAT)
        .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    {
        eprintln!("device cannot attach D32_SFLOAT - skipping");
        return;
    }
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Plain: red then green at one depth under
    // LESS_OR_EQUAL with depth write, so green wins
    // every texel exactly.
    let mut renderer = GxmSceneRenderer::new(&device);
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), draw([0.0, 1.0, 0.0, 1.0])]),
                clear,
            )
            .expect("stencil-free scene"),
    );
    assert!(
        pixels.chunks_exact(4).all(|px| px == [0, 255, 0, 255]),
        "green wins the equal-depth test whole: {:?}",
        texel(&pixels, 0, 0)
    );
    assert!(
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .all(|p| p.key.depth_format == vk::Format::D32_SFLOAT),
        "stencil-free pipelines attach float depth alone: {:?}",
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .map(|p| p.key.depth_format)
            .collect::<Vec<_>>()
    );
    // Stencil in use: mark 1, green where equal to 1,
    // blue where equal to 2 must not paint.
    let stencil_draw = |colour: [f32; 4], func: u32, pass: u32, reference: u32| {
        let mut d = draw(colour);
        let words = [
            func << 25,
            0,
            0,
            pass,
            0xff,
            0xff,
            reference,
            7 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            0,
        ];
        d.stencil = words;
        let gxp = d.gxp.as_mut().expect("gxp");
        gxp.stencil = words;
        gxp.depth_write = false;
        d
    };
    let mut renderer = GxmSceneRenderer::new(&device);
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![
                    stencil_draw([1.0, 0.0, 0.0, 1.0], 7, 2, 1),
                    stencil_draw([0.0, 1.0, 0.0, 1.0], 2, 0, 1),
                    stencil_draw([0.0, 0.0, 1.0, 1.0], 2, 0, 2),
                ]),
                clear,
            )
            .expect("stencil scene"),
    );
    assert!(
        pixels.chunks_exact(4).all(|px| px == [0, 255, 0, 255]),
        "stencil probe lands green whole: {:?}",
        texel(&pixels, 0, 0)
    );
    assert!(
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .all(|p| has_stencil(p.key.depth_format)),
        "stencil pipelines keep a stencil attachment"
    );
    // Depth stored for a later load: the retained
    // spelling stands, stencil plane and all.
    let mut stored = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    stored.depth_addr = 0x4000;
    stored.zls_control = 0x4;
    let mut renderer = GxmSceneRenderer::new(&device);
    let pixels = drawn(
        renderer
            .draw_scene(&device, &stored, clear)
            .expect("depth store scene"),
    );
    assert!(
        pixels.chunks_exact(4).all(|px| px == [255, 0, 0, 255]),
        "stored scene paints red whole: {:?}",
        texel(&pixels, 0, 0)
    );
    assert!(
        renderer
            .state
            .pipeline.pipelines
            .iter()
            .all(|p| has_stencil(p.key.depth_format)),
        "depth-store pipelines keep the retained spelling"
    );
}

/// Ignored: a bench, run explicitly. One 960x544
/// scene of 24 fullscreen depth-tested, depth-writing
/// draws, spelled both ways in one process: plain,
/// which attaches float depth alone, and naming a
/// stencil surface no draw touches, which keeps the
/// depth-stencil attachment the plain scene used to
/// pay. Rounds alternate the order, median of 15
/// whole `draw_scene` calls a spelling after warm-up,
/// readback included, exact texels asserted.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_stencil_free_depth_scene() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut draws = Vec::new();
    for at in 0..24 {
        let colour = if at % 2 == 0 {
            [1.0, 0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0, 1.0]
        };
        let mut d = draw(colour);
        d.viewport = [480.0, 480.0, 272.0, -272.0, 0.5, 0.5];
        d.gxp.as_mut().expect("gxp").viewport = d.viewport;
        draws.push(d);
    }
    let mut plain = scene(draws);
    {
        let target = plain.target.as_mut().expect("target");
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
    }
    let mut named = plain.clone();
    named.stencil_addr = 0x8000;
    let scenes = [&plain, &named];
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut renderer = GxmSceneRenderer::new(&device);
    let run = |renderer: &mut GxmSceneRenderer, at: usize| {
        let started = std::time::Instant::now();
        let pixels = drawn(
            renderer
                .draw_scene(&device, scenes[at], clear)
                .expect("bench scene"),
        );
        let elapsed = started.elapsed();
        assert!(
            pixels.chunks_exact(4).all(|px| px == [0, 255, 0, 255]),
            "bench texels spelling {at}: corner {:?} len {}",
            texel(&pixels, 0, 0),
            pixels.len()
        );
        elapsed
    };
    for _ in 0..3 {
        run(&mut renderer, 0);
        run(&mut renderer, 1);
    }
    let mut times: [Vec<std::time::Duration>; 2] = [Vec::new(), Vec::new()];
    for round in 0..15 {
        for at in [round % 2, 1 - round % 2] {
            let elapsed = run(&mut renderer, at);
            times[at].push(elapsed);
        }
    }
    for at in 0..2 {
        times[at].sort();
    }
    let formats: Vec<_> = renderer
        .state
        .pipeline.pipelines
        .iter()
        .map(|p| p.key.depth_format)
        .collect();
    eprintln!(
        "bench stencil-free depth scene: float-depth median {:.3}ms, depth-stencil median {:.3}ms, formats {formats:?}",
        times[0][times[0].len() / 2].as_secs_f64() * 1000.0,
        times[1][times[1].len() / 2].as_secs_f64() * 1000.0,
    );
}

/// A depth store reuses the replaced surface's image
/// from the pool instead of creating one a frame: the
/// first two stores create (the second stages while the
/// first still stands committed), every later store of
/// the shape creates none, and the loaded surface still
/// answers exact - a green draw at the stored depth
/// fails LESS whole. A store at another extent is
/// another shape and creates its own.
#[test]
fn depth_store_reuses_the_pooled_image_exactly() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut store = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    store.depth_addr = 0x4000;
    store.zls_control = 0x4;
    for round in 0..5 {
        let pixels = drawn(
            renderer
                .draw_scene(&device, &store, clear)
                .expect("depth store scene"),
        );
        assert!(
            pixels.chunks_exact(4).all(|px| px == [255, 0, 0, 255]),
            "store round {round} paints red whole: {pixels:?}"
        );
    }
    assert_eq!(
        renderer.state.depth_images_created, 2,
        "steady stores reuse the pooled depth image"
    );
    // The stored depth loads exact: green at the same
    // depth fails LESS against it whole.
    let mut green = draw([0.0, 1.0, 0.0, 1.0]);
    green.gxp.as_mut().expect("gxp").depth_func = 1 << 22;
    let mut load = scene(vec![green]);
    load.depth_addr = 0x4000;
    load.zls_control = 0x2;
    let pixels = drawn(
        renderer
            .draw_scene(&device, &load, clear)
            .expect("depth load scene"),
    );
    assert!(
        pixels.chunks_exact(4).all(|px| px == [0, 0, 0, 255]),
        "loaded depth rejects green whole: {pixels:?}"
    );
    // Another extent is another shape.
    let mut wide = store.clone();
    {
        let target = wide.target.as_mut().expect("target");
        target.width = 16;
        target.stride_px = 16;
    }
    drawn(
        renderer
            .draw_scene(&device, &wide, clear)
            .expect("wide depth store scene"),
    );
    assert_eq!(renderer.state.depth_images_created, 3);
}

/// Depth ALWAYS with no write paints in submission
/// order and leaves the stored depth for a later LESS
/// draw to fail against: the exact picture a pipeline
/// with the depth test disabled must keep.
#[test]
fn depth_always_no_write_paints_in_order_and_stores_nothing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let mut green = draw([0.0, 1.0, 0.0, 1.0]);
    {
        let gxp = green.gxp.as_mut().expect("gxp");
        gxp.depth_func = 7 << 22;
        gxp.depth_write = false;
    }
    let mut blue = draw([0.0, 0.0, 1.0, 1.0]);
    {
        let gxp = blue.gxp.as_mut().expect("gxp");
        gxp.depth_func = 1 << 22;
        gxp.depth_write = false;
    }
    let pixels = drawn(
        renderer
            .draw_scene(
                &device,
                &scene(vec![draw([1.0, 0.0, 0.0, 1.0]), green, blue]),
                clear,
            )
            .expect("depth always scene"),
    );
    assert!(
        pixels.chunks_exact(4).all(|px| px == [0, 255, 0, 255]),
        "green paints whole over red, blue fails LESS: {pixels:?}"
    );
}

/// Ignored: a bench, run explicitly. Sixty-four
/// fullscreen draws at display extent, depth ALWAYS
/// with no write: the post and overlay shape whose
/// depth test can only pass and store nothing.
#[test]
#[ignore = "bench: run explicitly with --ignored"]
fn bench_depth_always_no_write_fullscreen() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let make_scene = || {
        let draws: Vec<GxmDraw> = (0..64)
            .map(|i| {
                let mut draw = draw([i as f32 / 64.0, 0.0, 0.0, 1.0]);
                draw.viewport = [480.0, 480.0, 272.0, -272.0, 0.5, 0.5];
                let gxp = draw.gxp.as_mut().expect("gxp");
                gxp.viewport = draw.viewport;
                gxp.depth_func = 7 << 22;
                gxp.depth_write = false;
                draw
            })
            .collect();
        let mut scene = scene(draws);
        let target = scene.target.as_mut().expect("target");
        target.width = 960;
        target.height = 544;
        target.stride_px = 960;
        scene
    };
    chain_drawn(
        renderer
            .draw_chain(&device, &[make_scene()], clear, 16)
            .expect("warm chain"),
    );
    let mut times = Vec::new();
    for _ in 0..15 {
        let started = std::time::Instant::now();
        chain_drawn(
            renderer
                .draw_chain(&device, &[make_scene()], clear, 16)
                .expect("bench chain"),
        );
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    eprintln!(
        "bench depth-always-no-write 64 fullscreen 960x544: median {:.3}ms",
        times[times.len() / 2]
    );
}

/// A load held at another format or sample count is
/// a mismatch the planner refuses, in either store;
/// another address or extent, and the exact key, are
/// not. The load adopts in place only where load and
/// store name the one surface.
#[test]
fn depth_load_identity_names_each_key_fact() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key = depth_key_samples(0x1000, 8, 4, format, 4);
    let held = |pending_key: Option<DepthKey>, committed_key: Option<DepthKey>| {
        let mut pending: DepthStore<u32> = DepthStore::new();
        let mut committed: DepthStore<u32> = DepthStore::new();
        if let Some(held_key) = pending_key {
            pending.record(held_key, 0, 10, 256, &mut |_| {});
        }
        if let Some(held_key) = committed_key {
            committed.record(held_key, 0, 11, 256, &mut |_| {});
        }
        retained_depth_mismatch(&pending, &committed, &key)
    };
    // Nothing retained starts cleared, and the exact
    // key in either store is the load itself.
    assert!(!held(None, None));
    assert!(!held(Some(key), None));
    assert!(!held(None, Some(key)));
    // The same address and extent at another format,
    // or at another sample count, is the mismatch, in
    // the pending store and the committed store alike.
    let other_format = depth_key_samples(0x1000, 8, 4, vk::Format::D16_UNORM, 4);
    let other_count = depth_key_samples(0x1000, 8, 4, format, 1);
    assert!(held(Some(other_format), None));
    assert!(held(None, Some(other_format)));
    assert!(held(Some(other_count), None));
    assert!(held(None, Some(other_count)));
    // Another address, width or height is another
    // surface, whatever its format and count.
    assert!(!held(
        Some(depth_key_samples(0x2000, 8, 4, vk::Format::D16_UNORM, 1)),
        None
    ));
    assert!(!held(
        None,
        Some(depth_key_samples(0x1000, 16, 4, vk::Format::D16_UNORM, 1))
    ));
    assert!(!held(
        Some(depth_key_samples(0x1000, 8, 8, vk::Format::D16_UNORM, 1)),
        None
    ));
    // The exact key standing beside a mismatch does
    // not hide it.
    assert!(held(Some(key), Some(other_count)));
    // Adoption is the one named surface both ways:
    // either side absent, the absent pair included,
    // adopts nothing.
    assert!(depth_load_adopts(Some(key), Some(key)));
    assert!(!depth_load_adopts(Some(key), Some(other_count)));
    assert!(!depth_load_adopts(Some(key), None));
    assert!(!depth_load_adopts(None, Some(key)));
    assert!(!depth_load_adopts(None, None));
}

/// The resolved hand-off spells intent, load and
/// mismatch together: the pending surface is newest,
/// the committed answers otherwise, nothing retained
/// starts cleared under a naming intent, another
/// spelling alone is the mismatch, and an exact
/// surface beside it, a store-only scene and the
/// knob off each mismatch nothing.
#[test]
fn depth_resolution_spells_intent_load_and_mismatch() {
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    let key = depth_key_samples(0x1000, 8, 4, format, 4);
    let other_count = depth_key_samples(0x1000, 8, 4, format, 1);
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    scene.depth_addr = 0x1000;
    scene.zls_control = 0x2 | 0x4;
    let store = |entries: &[(DepthKey, u32)]| {
        let mut store: DepthStore<u32> = DepthStore::new();
        for &(held_key, payload) in entries {
            store.record(held_key, 0, payload, 256, &mut |_| {});
        }
        store
    };
    let naming = DepthIntent {
        load: Some(key),
        store: Some(key),
    };
    // Pending exact is newest over committed exact.
    let pending = store(&[(key, 10)]);
    let committed = store(&[(key, 11)]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, true, &pending, &committed),
        DepthResolution {
            intent: naming,
            load: Some((key, &10)),
            mismatch: None,
        }
    );
    // Committed exact answers where pending holds
    // nothing at the key.
    let pending = store(&[]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, true, &pending, &committed).load,
        Some((key, &11))
    );
    // Nothing retained: the intent still names load
    // and store, the load starts cleared and no
    // mismatch refuses it.
    let committed = store(&[]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, true, &pending, &committed),
        DepthResolution {
            intent: naming,
            load: None,
            mismatch: None,
        }
    );
    // Another count alone, in either store, is the
    // mismatch the planner refuses by the load key.
    let pending = store(&[(other_count, 12)]);
    let committed = store(&[]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, true, &pending, &committed).mismatch,
        Some(key)
    );
    let pending = store(&[]);
    let committed = store(&[(other_count, 12)]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, true, &pending, &committed).mismatch,
        Some(key)
    );
    // An exact surface beside another spelling is
    // the load itself, never a mismatch.
    let pending = store(&[(key, 10)]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, true, &pending, &committed),
        DepthResolution {
            intent: naming,
            load: Some((key, &10)),
            mismatch: None,
        }
    );
    // A store-only scene mismatches nothing whatever
    // stands retained, and still names its store.
    let mut store_only = scene.clone();
    store_only.zls_control = 0x4;
    let pending = store(&[]);
    assert_eq!(
        resolve_depth(&store_only, 8, 4, format, 4, true, &pending, &committed),
        DepthResolution {
            intent: DepthIntent {
                load: None,
                store: Some(key),
            },
            load: None,
            mismatch: None,
        }
    );
    // The knob off resolves no intent at all, exact
    // surface held or not.
    let pending = store(&[(key, 10)]);
    let committed = store(&[]);
    assert_eq!(
        resolve_depth(&scene, 8, 4, format, 4, false, &pending, &committed),
        DepthResolution {
            intent: DepthIntent {
                load: None,
                store: None,
            },
            load: None,
            mismatch: None,
        }
    );
    // A split load surface resolves under its own
    // address and still stores to the scene's.
    let mut split = scene.clone();
    split.depth_load_addr = 0x2000;
    let split_key = depth_key_samples(0x2000, 8, 4, format, 4);
    let pending = store(&[(split_key, 13)]);
    assert_eq!(
        resolve_depth(&split, 8, 4, format, 4, true, &pending, &committed),
        DepthResolution {
            intent: DepthIntent {
                load: Some(split_key),
                store: Some(key),
            },
            load: Some((split_key, &13)),
            mismatch: None,
        }
    );
}
