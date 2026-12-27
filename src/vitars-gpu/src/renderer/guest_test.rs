//! Guest recording on a real device, written from zero
//! for the refounded renderer: eligible guest scenes
//! planned by the governed plans and recorded through the
//! recorder, compared byte for byte against the proven
//! renderer's picture of the same scene. Skips where no
//! Vulkan device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one (through the oracle fixtures' shared
//! open), so a gate run never reads green on a host that
//! drew nothing.

use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene, textured_draw};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, RegionClip, SCE_GXM_VIEWPORT_DISABLED};

fn proven_pixels(device: &Device, scene: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, scene, clear)
        .expect("guest proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("guest pixel shape refused: {}", reason.as_str())
        }
    }
}

/// The oracle draw brought inside this slice's shape: no
/// depth test or write, so the colour-only pass spells
/// its state whole. Everything else stands as captured.
fn eligible(mut draw: GxmDraw) -> GxmDraw {
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    draw
}

#[test]
fn the_knob_alone_opens_the_guest_recorder() {
    for value in [None, Some(""), Some("proven"), Some("Refounded")] {
        assert!(matches!(
            GuestRecorder::open_selected(value),
            Err(GuestError::NotSelected)
        ));
    }
}

#[test]
fn guest_scenes_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open_selected(Some("refounded")).expect("guest opens");
    let colour = [0.25, 0.5, 0.75, 1.0];

    // Clear only, then the solid guest triangle, then the
    // textured guest quad, then both draws in one scene:
    // guest shaders, attributes, indices, SA and clip
    // blocks, sampler and state all through the plans.
    let shapes: Vec<(&str, RenderScene, [f32; 4])> = vec![
        ("clear", scene(vec![]), [1.0, 0.0, 0.0, 1.0]),
        (
            "solid",
            scene(vec![eligible(draw(colour))]),
            [0.0, 0.0, 0.0, 1.0],
        ),
        (
            "textured",
            scene(vec![eligible(textured_draw(2, 0.0, 1.0))]),
            [0.0, 0.0, 1.0, 1.0],
        ),
        (
            "solid then textured",
            scene(vec![
                eligible(draw(colour)),
                eligible(textured_draw(2, 0.0, 1.0)),
            ]),
            [0.0, 0.0, 0.0, 1.0],
        ),
    ];
    // Judged state and transform variants: back-face
    // culling, a region-clip scissor, linear filtering
    // with repeat addressing past the edge, and window
    // pixels under a disabled viewport.
    let mut culled = eligible(draw(colour));
    culled.gxp.as_mut().expect("gxp").cull_mode = 1;
    let mut clipped = eligible(draw(colour));
    clipped.region_clip = RegionClip {
        mode: RegionClip::INSIDE,
        rect: [2, 1, 5, 2],
    };
    let mut linear = eligible(textured_draw(0, -0.5, 1.5));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut linear.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.addr_mode_v = 0;
    }
    let mut window = eligible(draw(colour));
    window.viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    window.gxp.as_mut().expect("gxp").viewport_enable = SCE_GXM_VIEWPORT_DISABLED;
    let mut shapes = shapes;
    shapes.push(("culled", scene(vec![culled]), [0.0, 0.0, 0.0, 1.0]));
    shapes.push(("region clipped", scene(vec![clipped]), [0.0, 0.0, 0.0, 1.0]));
    shapes.push(("linear repeat", scene(vec![linear]), [0.0, 0.0, 1.0, 1.0]));
    shapes.push(("window pixels", scene(vec![window]), [0.0, 0.0, 0.0, 1.0]));
    for (name, shape, clear) in &shapes {
        let proven = proven_pixels(&device, shape, *clear);
        let recorded = guest
            .execute_scene(shape, *clear)
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        assert_eq!(recorded, proven, "{name} pixels");
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), 8);
    assert_eq!(guest.draws_recorded(), 8);
    assert_eq!(guest.scenes_refused(), 0);

    // The same scene again: module words and pipelines
    // come from their caches, pixels still exact.
    let shape = scene(vec![eligible(draw(colour))]);
    let pipelines = guest.guest_pipelines_cached();
    assert!(pipelines >= 2, "{}", guest.summary());
    let recorded = guest.execute_scene(&shape, [0.0; 4]).expect("repeat");
    assert_eq!(recorded, proven_pixels(&device, &shape, [0.0; 4]));
    assert_eq!(guest.guest_pipelines_cached(), pipelines);
    assert!(guest.module_cache().hits() > 0, "{}", guest.summary());
    eprintln!("{}", guest.summary());
}

#[test]
fn a_blended_guest_draw_records_its_judged_equation() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut blended = eligible(draw([1.0, 0.0, 0.0, 0.5]));
    // Src-over: colour src alpha over one-minus-src-alpha.
    blended.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    let shape = scene(vec![blended]);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let recorded = guest
        .execute_scene(&shape, [0.0, 0.0, 1.0, 1.0])
        .expect("blended records");
    assert_eq!(recorded, proven, "blended pixels");
}

#[test]
fn scenes_outside_the_shape_refuse_whole_and_record_nothing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // The oracle draw as captured writes depth: outside
    // this slice, named, and no slot or scene stands.
    let depth = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    assert!(matches!(
        guest.execute_scene(&depth, [0.0; 4]),
        Err(GuestError::Unsupported("draw tests or writes depth"))
    ));
    // No target refuses under the eligibility contract's
    // own family, the name the proven renderer uses.
    let mut no_target = scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]);
    no_target.target = None;
    assert!(matches!(
        guest.execute_scene(&no_target, [0.0; 4]),
        Err(GuestError::Refused {
            reason: IneligibleReason::NoTarget,
            ..
        })
    ));
    // A mipmapped texture is past the single-level shape.
    let mut mipmapped = eligible(textured_draw(2, 0.0, 1.0));
    std::sync::Arc::make_mut(&mut mipmapped.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .levels = 2;
    assert!(matches!(
        guest.execute_scene(&scene(vec![mipmapped]), [0.0; 4]),
        Err(GuestError::Unsupported("texture is not single-level RGBA8"))
    ));
    assert_eq!(guest.scenes_recorded(), 0);
    assert_eq!(guest.scenes_refused(), 3);
    assert_eq!(guest.frames_held(), 0);

    // The recorder still records the next eligible scene
    // whole, pixel-exact.
    let shape = scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]);
    let recorded = guest
        .execute_scene(&shape, [0.0; 4])
        .expect("after refusals");
    assert_eq!(recorded, proven_pixels(&device, &shape, [0.0; 4]));
    assert_eq!(guest.scenes_recorded(), 1);
}

/// Speed shape, run explicitly: the same eligible guest
/// scene through the refounded guest path and the proven
/// renderer on this host, reused instances. Prices this
/// slice on lavapipe only; the guest speed gate stays
/// blocked until guest submission wires whole and the
/// phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_scene_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let shape = scene(vec![
        eligible(draw([0.25, 0.5, 0.75, 1.0])),
        eligible(textured_draw(2, 0.0, 1.0)),
    ]);
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&shape, [0.0; 4]).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_scene(&device, &shape, [0.0; 4])
            .expect("bench proven");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest scene x{rounds}: refounded {:?} ({:?}/scene), proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}
