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
use crate::vulkan::oracle_fixtures::{
    draw, flip_knob, knob_read_lock, knob_write_lock, mem_fragment_program, mem_vertex_program,
    open_device, scene, textured_draw, vertices_at,
};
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
/// One independent shape at its own retained address:
/// retained colour composes, so shapes that must not
/// compose never share a target.
pub(super) fn at_addr(mut shape: RenderScene, addr: u32) -> RenderScene {
    shape.target.as_mut().expect("target").data_addr = addr;
    shape
}

pub(super) fn eligible(mut draw: GxmDraw) -> GxmDraw {
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    draw
}

#[test]
fn the_default_or_knob_opens_the_guest_recorder() {
    for value in [Some(""), Some("proven"), Some("Refounded")] {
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
    let shapes: Vec<(&str, RenderScene, [f32; 4])> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, shape, clear))| {
            (name, at_addr(shape, 0x1000 + at as u32 * 0x1000), clear)
        })
        .collect();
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
    let shape = at_addr(scene(vec![eligible(draw(colour))]), 0x9000);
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

    // An empty scene naming a colour target beside a
    // same-extent depth plane draws its colour clear
    // whole, exact against the proven scene.
    let mut depth_extent = scene(vec![]);
    depth_extent.depth_extent = Some((8, 4));
    let recorded = guest
        .execute_scene(&depth_extent, [0.0, 0.0, 1.0, 1.0])
        .expect("empty colour clear records");
    assert_eq!(
        recorded,
        proven_pixels(&device, &depth_extent, [0.0, 0.0, 1.0, 1.0])
    );
    // An unknown multisample mode refuses under the
    // eligibility contract's own family.
    let mut unknown = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    unknown.target.as_mut().expect("target").multisample = 3;
    unknown.target.as_mut().expect("target").msaa_downscale = true;
    assert!(matches!(
        guest.execute_scene(&unknown, [0.0; 4]),
        Err(GuestError::Refused {
            reason: IneligibleReason::TargetMsaa,
            ..
        })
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
    // A face count no sampler names refuses whole
    // under Texture.
    let mut faced = eligible(textured_draw(2, 0.0, 1.0));
    std::sync::Arc::make_mut(&mut faced.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .faces = 3;
    assert!(matches!(
        guest.execute_scene(&scene(vec![faced]), [0.0; 4]),
        Err(GuestError::Refused {
            reason: IneligibleReason::Texture,
            ..
        })
    ));
    assert_eq!(guest.scenes_recorded(), 1);
    assert_eq!(guest.scenes_refused(), 3);
    assert_eq!(guest.frames_held(), 0);

    // The recorder still records the next eligible scene
    // whole, pixel-exact.
    let shape = scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]);
    let recorded = guest
        .execute_scene(&shape, [0.0; 4])
        .expect("after refusals");
    assert_eq!(recorded, proven_pixels(&device, &shape, [0.0; 4]));
    assert_eq!(guest.scenes_recorded(), 2);
}

/// Depth, stencil and MSAA guest scenes, byte for byte
/// against the proven renderer: the attachments this
/// slice wires, each shape spelled so its state decides
/// the picture (a later draw rejected by depth or
/// stencil, a diagonal edge resolved from samples), so
/// equality cannot pass on a clear alone.
#[test]
fn depth_stencil_and_msaa_scenes_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let at_depth = |colour: [f32; 4], z: f32| {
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
    };
    let diagonal = |colour: [f32; 4]| {
        let mut d = draw(colour);
        d.gxp.as_mut().expect("gxp").vertices = vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [1.0, -1.0, 0.0, 1.0],
                [-1.0, 1.0, 0.0, 1.0],
            ],
            colour,
        )
        .into();
        d
    };
    let mut shapes: Vec<(&str, RenderScene)> = Vec::new();
    // Depth order as captured: green near, red far behind
    // it, the far draw rejected whole.
    shapes.push((
        "depth order",
        scene(vec![
            at_depth([0.0, 1.0, 0.0, 1.0], -1.0),
            at_depth([1.0, 0.0, 0.0, 1.0], 1.0),
        ]),
    ));
    // Colour masked off, depth written: the near draw
    // paints nothing and still occludes the far one.
    let mut masked = at_depth([1.0, 1.0, 1.0, 1.0], -1.0);
    masked.gxp.as_mut().expect("gxp").blend_state[0] = 0;
    shapes.push((
        "masked depth write",
        scene(vec![masked, at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]),
    ));
    // Reversed clear with a greater test: the guest clear
    // value decides, not a fixed far plane.
    let mut reversed = at_depth([0.0, 0.0, 1.0, 1.0], 0.0);
    reversed.gxp.as_mut().expect("gxp").depth_func = 4 << 22;
    let mut reversed_scene = scene(vec![reversed]);
    reversed_scene.depth_clear = 0.0;
    shapes.push(("reversed depth clear", reversed_scene));
    // Depth bias on coplanar draws.
    let mut biased = at_depth([1.0, 0.0, 0.0, 1.0], 0.0);
    biased.gxp.as_mut().expect("gxp").depth_bias = (0, -8);
    shapes.push((
        "depth bias",
        scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], 0.0), biased]),
    ));
    // Stencil mark then paint only where marked, the
    // oracle shape: colour masked mark replaces the
    // stencil, paint tests equal against it.
    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut paint = draw([0.0, 1.0, 0.0, 1.0]);
    paint.gxp.as_mut().expect("gxp").stencil = [
        2 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        1,
        2 << 25,
        0,
        0,
        0,
        0xff,
        0xff,
        1,
    ];
    shapes.push(("stencil", scene(vec![mark, paint])));
    // Two-sided stencil: the paint triangle winds the
    // other way, so its back face decides, with a
    // reference only the back spelling names.
    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut back_paint = draw([0.0, 1.0, 0.0, 1.0]);
    {
        let gxp = back_paint.gxp.as_mut().expect("gxp");
        gxp.vertices = vertices_at(
            [
                [-1.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
            ],
            [0.0, 1.0, 0.0, 1.0],
        )
        .into();
        gxp.two_sided = true;
        gxp.stencil = [
            2 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            7,
            2 << 25,
            0,
            0,
            0,
            0xff,
            0xff,
            1,
        ];
    }
    back_paint.two_sided = true;
    back_paint.stencil = back_paint.gxp.as_ref().expect("gxp").stencil;
    shapes.push(("two-sided stencil", scene(vec![mark, back_paint])));
    // MSAA resolve over a diagonal edge at the count
    // this device carries, depthless so the colour count
    // alone decides, then with depth and a textured draw
    // beside. The other guest count's verdict agreement
    // stands below, where a device short of it refuses
    // on both sides.
    let mut msaa = scene(vec![eligible(diagonal([1.0, 0.0, 0.0, 1.0]))]);
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    shapes.push(("msaa 4x resolve", msaa));
    let mut msaa_depth = scene(vec![
        at_depth([0.0, 1.0, 0.0, 1.0], -1.0),
        diagonal([1.0, 0.0, 0.0, 1.0]),
    ]);
    {
        let target = msaa_depth.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    shapes.push(("msaa depth", msaa_depth));
    let mut msaa_textured = scene(vec![eligible(textured_draw(2, 0.0, 1.0))]);
    {
        let target = msaa_textured.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    shapes.push(("msaa textured", msaa_textured));

    let shapes: Vec<(&str, RenderScene)> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, shape))| (name, at_addr(shape, 0x1000 + at as u32 * 0x1000)))
        .collect();
    for (name, shape) in &shapes {
        let recorded = guest
            .execute_scene(shape, [0.0, 0.0, 0.0, 1.0])
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        let proven = proven_pixels(&device, shape, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(recorded, proven, "{name} pixels");
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), shapes.len() as u64);
    assert_eq!(guest.scenes_refused(), 0);

    // The 2x guest count, depthless and with depth, on a
    // device whose framebuffer or depth formats stop
    // short of it refuses under the same family on both
    // renderers; where the device carries it, both draw
    // the same picture. Either way the verdicts agree,
    // never one drawing alone.
    let mut renderer = GxmSceneRenderer::new(&device);
    for (name, shape) in [
        (
            "msaa 2x resolve",
            scene(vec![eligible(diagonal([1.0, 0.0, 0.0, 1.0]))]),
        ),
        ("msaa 2x depth", scene(vec![diagonal([1.0, 0.0, 0.0, 1.0])])),
    ] {
        let mut shape = at_addr(shape, 0x9000);
        {
            let target = shape.target.as_mut().expect("target");
            target.multisample = 1;
            target.msaa_downscale = true;
        }
        let proven = renderer
            .draw_scene(&device, &shape, [0.0, 0.0, 0.0, 1.0])
            .expect("proven msaa verdict");
        match guest.execute_scene(&shape, [0.0, 0.0, 0.0, 1.0]) {
            Ok(recorded) => assert_eq!(recorded, drawn_pixels(proven), "{name} pixels"),
            Err(GuestError::Refused { reason, .. }) => {
                assert_eq!(reason, IneligibleReason::TargetMsaa, "{name}");
                assert!(
                    matches!(
                        proven,
                        GxmSceneOutcome::Ineligible(IneligibleReason::TargetMsaa)
                    ),
                    "{name} proven verdict"
                );
            }
            Err(why) => panic!("{name} verdict: {why:?}"),
        }
    }
    eprintln!("{}", guest.summary());
}

fn drawn_pixels(outcome: GxmSceneOutcome) -> Vec<u8> {
    match outcome {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("guest pixel shape refused: {}", reason.as_str())
        }
    }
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

    // The same bench over the depth and MSAA attachments:
    // depth-writing draws resolving from four samples.
    let mut shape = scene(vec![
        draw([0.25, 0.5, 0.75, 1.0]),
        textured_draw(2, 0.0, 1.0),
    ]);
    {
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup msaa");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest
            .execute_scene(&shape, [0.0; 4])
            .expect("bench guest msaa");
    }
    let guest_elapsed = start.elapsed();
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_scene(&device, &shape, [0.0; 4])
            .expect("bench proven msaa");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest depth+msaa scene x{rounds}: refounded {:?} ({:?}/scene),          proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// The window bench beside the guest bench above: one
/// draw loading guest memory in both stages, old against
/// new on lavapipe only, labelled as such.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_window_scene_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut bytes = vec![0u8; 64];
    for (at, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let window: std::sync::Arc<[u8]> = bytes.into();
    let mut shape_draw = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    {
        let gxp = shape_draw.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.fprog = mem_fragment_program().into();
        gxp.mem_windows = vec![(0x8000, window.clone())];
        gxp.frag_mem_windows = vec![(0x9000, window)];
    }
    let shape = scene(vec![shape_draw]);
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup window");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&shape, [0.0; 4]).expect("bench window");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_scene(&device, &shape, [0.0; 4])
            .expect("bench proven window");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest window scene x{rounds} (lavapipe only): refounded {:?} ({:?}/scene), \
         proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// One draw's geometry stands in one planning
/// allocation whole: the packed rows, the zero vertex
/// a clamped index fetches and the clamped indices at
/// the guest's own width, recording uploading that
/// block in place. A clamped copy and a widened index
/// list beside the packed rows, cloned again at
/// record, priced every draw's geometry three times
/// over before its bytes reached the host buffer.
#[test]
fn one_draw_plans_one_geometry_allocation_at_the_guest_index_width() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    // 16-bit indices, the last past the four captured
    // vertices, clamping to the appended zero vertex.
    let mut sample = eligible(textured_draw(2, 0.0, 1.0));
    {
        let gxp = sample.gxp.as_mut().expect("gxp");
        gxp.indices = [0u16, 1, 2, 0, 2, 99]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect::<Vec<_>>()
            .into();
        gxp.index_u32 = false;
    }
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 0.0, 1.0]);
    let ours = guest
        .execute_chain(&[shape], [0.0, 0.0, 0.0, 1.0], 64)
        .expect("16-bit clamped chain");
    assert_eq!(ours[0].rgba, proven, "16-bit clamped pixels");
    let summary = guest.summary();
    // The front entry packs the one block once whole;
    // the other 63 identical draws replay it.
    assert_eq!(
        count(&summary, "geometry_allocs="),
        1,
        "one geometry allocation for identical draws: {summary}"
    );
    assert_eq!(
        count(&summary, "geometry_front_hits="),
        63,
        "identical draws replay the geometry block: {summary}"
    );
    // Four packed rows and the zero row at the 32-byte
    // stride, then six 16-bit indices whole.
    assert_eq!(
        count(&summary, "geometry_bytes="),
        5 * 32 + 6 * 2,
        "geometry bytes at the guest index width: {summary}"
    );
}

/// One distinct draw stands one linked-program
/// judgement whole: extraction links it for its facts
/// (a window draw's resource pricing asking first),
/// planning asks the same judgement for its elision
/// and bindings instead of linking through the memo
/// and scanning the linked words again, and identical
/// draws replay its facts and the front link beside
/// them. Pixels stand exact against the proven chain
/// either way.
#[test]
fn extraction_and_planning_share_one_linked_judgement_a_draw() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "link_judgements="),
        1,
        "one linked judgement a distinct draw: {summary}"
    );
    assert_eq!(
        count(&summary, "link_shared="),
        1,
        "planning asks extraction's judgement whole: {summary}"
    );
    assert_eq!(
        count(&summary, "link_front_hits="),
        63,
        "identical draws replay the front link: {summary}"
    );

    // A window draw asks in the resource pricing first,
    // one judgement a link shape there however many
    // draws name it; the first draw's facts and plan
    // ask it beside it, and identical draws replay
    // the front link.
    let mut bytes = vec![0u8; 64];
    for (at, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let window: std::sync::Arc<[u8]> = bytes.into();
    let mut window_draw = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    {
        let gxp = window_draw.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.fprog = mem_fragment_program().into();
        gxp.mem_windows = vec![(0x8000, window.clone())];
        gxp.frag_mem_windows = vec![(0x9000, window)];
    }
    let shape = at_addr(
        scene((0..64).map(|_| window_draw.clone()).collect()),
        0x20_0000,
    );
    let proven = proven_pixels(&device, &shape, [0.0; 4]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0; 4], 64)
        .expect("window chain");
    assert_eq!(ours[0].rgba, proven, "window pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "link_judgements="),
        1 + 1,
        "window pricing judges once a link shape beside the textured: {summary}"
    );
    assert_eq!(
        count(&summary, "link_shared="),
        1 + 65,
        "resource, facts and planning share whole: {summary}"
    );
}

/// Draws naming one program pair and state whole
/// under distinct bound textures stand one linked
/// judgement a scene: the link reads the programs,
/// attributes, blend mask and zero-bias units, never
/// which texture a unit binds, so extraction misses
/// a distinct texture judge the link once and share
/// it beside their own bound-texture facts. Pixels
/// stand exact against the proven chain either way.
#[test]
fn distinct_textures_share_one_linked_judgement_a_scene() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let draws = (0..64u32)
        .map(|at| {
            let mut draw = sample.clone();
            let tex = &mut std::sync::Arc::make_mut(
                &mut draw.gxp.as_mut().expect("gxp").textures,
            )[0]
                .tex;
            tex.key = 0x5eed + u64::from(at);
            tex.data_addr = 0x40_0000 + at * 0x1_0000;
            draw
        })
        .collect();
    let shape = scene(draws);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "link_judgements="),
        1,
        "one linked judgement a program shape: {summary}"
    );
}

/// One distinct draw stands one destination answer whole:
/// extraction asks whether its fragment reads the
/// destination and whether the dual-source lowering
/// fires on its own data (a window draw's resource
/// pricing asking first), and planning's reader scan,
/// clip feed and draw plan answer from that standing
/// answer instead of asking a second memo of their
/// own, so answers grow with distinct draws and the
/// shared asks name every site the one answer
/// answered, identical draws replaying its facts and
/// the front link beside them.
/// Pixels stand exact against the proven chain
/// either way.
#[test]
fn extraction_and_planning_share_one_destination_answer_a_draw() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "dest_answers="),
        1,
        "one destination answer a distinct draw: {summary}"
    );
    assert_eq!(
        count(&summary, "dest_shared="),
        192,
        "reader scan, clip feed and every plan key share whole: {summary}"
    );

    // A window draw asks in the resource pricing first,
    // one answer a draw there; the first draw's facts
    // and plan ask it beside it, and identical draws
    // replay the front link.
    let mut bytes = vec![0u8; 64];
    for (at, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let window: std::sync::Arc<[u8]> = bytes.into();
    let mut window_draw = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    {
        let gxp = window_draw.gxp.as_mut().expect("gxp");
        gxp.vprog = mem_vertex_program().into();
        gxp.fprog = mem_fragment_program().into();
        gxp.mem_windows = vec![(0x8000, window.clone())];
        gxp.frag_mem_windows = vec![(0x9000, window)];
    }
    let shape = at_addr(
        scene((0..64).map(|_| window_draw.clone()).collect()),
        0x20_0000,
    );
    let proven = proven_pixels(&device, &shape, [0.0; 4]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0; 4], 64)
        .expect("window chain");
    assert_eq!(ours[0].rgba, proven, "window pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "dest_answers="),
        1 + 64,
        "window pricing answers once a draw beside the textured: {summary}"
    );
    assert_eq!(
        count(&summary, "dest_shared="),
        192 + 193,
        "resource, facts and planning share whole: {summary}"
    );
}

/// The internal-resolution gate shares one
/// window-position answer across draws whole: whether a
/// fragment reads its window position or takes an
/// explicit derivative recompiles the fragment whole, so
/// a scaled pass of many draws over one fragment blob
/// decodes it once and answers every later draw from the
/// memo, in the gate's own order beside the destination
/// read. Pixels stand exact against the proven chain
/// either way.
#[test]
fn scale_gate_shares_one_window_answer_across_draws() {
    let _knob = knob_write_lock();
    let Some(device) = open_device() else { return };
    let _scale = flip_knob("VITARS_INTERNAL_RESOLUTION", "2", "1");
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 0.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 0.0, 1.0], 0)
        .expect("scaled chain");
    assert_eq!(ours[0].rgba, proven, "scaled pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "window_answers="),
        1,
        "one window decode for 64 draws: {summary}"
    );
    assert_eq!(
        count(&summary, "window_shared="),
        63,
        "every later draw answers from the memo: {summary}"
    );

    // The same blob in a later scaled pass answers from
    // the memo whole: no second decode stands beside it.
    let shape = at_addr(shape, 0x20_0000);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 0.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 0.0, 1.0], 0)
        .expect("scaled chain again");
    assert_eq!(ours[0].rgba, proven, "scaled pixels again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "window_answers="),
        1,
        "the memo stands across passes: {summary}"
    );
    assert_eq!(
        count(&summary, "window_shared="),
        63 + 64,
        "the later pass shares whole: {summary}"
    );
}

/// One distinct draw plans its linked attributes in one
/// allocation whole: the layout judgement walks the
/// linked program's attributes as they stand and its
/// packed rows stand into the draw plan as they stand,
/// so no linked list and no plan list copy them beside
/// the layout. Pixels stand exact against the proven
/// chain either way.
#[test]
fn one_draw_plans_one_linked_attribute_allocation() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "linked_attribute_allocs="),
        1,
        "one linked attribute allocation a distinct draw: {summary}"
    );
    // Two linked attributes, position and colour, in
    // the one packed-row allocation whole; identical
    // draws replay the front geometry beside it.
    assert_eq!(
        count(&summary, "linked_attribute_bytes="),
        2 * std::mem::size_of::<PackedAttribute>() as u64,
        "linked attribute bytes in one allocation: {summary}"
    );
}

/// Extraction and planning spell the guest attributes
/// once whole: the spelling is a pure function of the
/// draw's shared attribute list, so one allocation
/// answers every draw over that list at extraction and
/// the standing judgement answers planning beside it,
/// instead of each site collecting the list a draw and
/// the judgement cloning it beside them. Pixels stand
/// exact against the proven chain either way.
#[test]
fn guest_attributes_spell_once_across_extraction_and_planning() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "guest_attr_allocs="),
        1,
        "one guest attribute spelling for 64 draws: {summary}"
    );
    // Two guest attributes, position and colour, in the
    // one spelling allocation whole.
    assert_eq!(
        count(&summary, "guest_attr_bytes="),
        2 * std::mem::size_of::<(u32, u8, u8)>() as u64,
        "guest attribute bytes in one spelling: {summary}"
    );
    assert_eq!(
        count(&summary, "guest_attr_shared="),
        1,
        "planning shares the judgement, identical draws the front: {summary}"
    );

    // The same attribute list in a later scene answers
    // from the standing spelling whole: no second
    // allocation stands beside it.
    let shape = at_addr(shape, 0x20_0000);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain again");
    assert_eq!(ours[0].rgba, proven, "textured pixels again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "guest_attr_allocs="),
        1,
        "the spelling stands across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "guest_attr_shared="),
        2,
        "the later scene shares whole: {summary}"
    );
}

/// Recording spells the pipeline attribute list once
/// whole: the standing pipeline key answers every later
/// draw by comparing its shared spelling in place, so
/// neither the key list a draw nor a second spelling
/// beside it allocates, and the creation descriptions
/// stand only where a pipeline is created. Pixels stand
/// exact against the proven chain either way.
#[test]
fn pipeline_attributes_spell_once_across_recorded_draws() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    // Two attributes a draw: the key spelling and the
    // creation descriptions, one allocation each whole.
    assert_eq!(
        count(&summary, "pipeline_attr_allocs="),
        2,
        "one key spelling and one creation list for 64 draws: {summary}"
    );
    assert_eq!(
        count(&summary, "pipeline_attr_bytes="),
        2 * (std::mem::size_of::<super::super::recorder::GuestAttributePlan>()
            + std::mem::size_of::<ash::vk::VertexInputAttributeDescription>()) as u64,
        "pipeline attribute bytes in the two lists: {summary}"
    );
    assert_eq!(
        count(&summary, "pipeline_attr_shared="),
        63,
        "the standing key answers the later draws: {summary}"
    );
    assert_eq!(
        count(&summary, "pipelines="),
        1,
        "one pipeline identity stands whole: {summary}"
    );

    // The same pipeline in a later scene answers from
    // the standing key whole: no second spelling stands
    // beside it.
    let shape = at_addr(shape, 0x20_0000);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain again");
    assert_eq!(ours[0].rgba, proven, "textured pixels again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "pipeline_attr_allocs="),
        2,
        "the spelling stands across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "pipeline_attr_shared="),
        63 + 64,
        "the later scene shares whole: {summary}"
    );
}

/// The descriptor writes stand in one standing scratch
/// whole: the buffer infos, image infos, write specs
/// and flush list reserve the pass's exact write count
/// once, and a later pass of the same shape answers
/// from that capacity with no allocation beside it,
/// instead of four lists growing from empty and dying
/// a pass. The retained bundle stands its last-written
/// specs beside them, so a steady pass desires the
/// leader's writes whole and spells none of them, the
/// sets already standing as desired; the identical
/// followers bind that leader's sets, so their own
/// writes stand undesired whole. Pixels stand exact
/// against the proven chain either way.
#[test]
fn descriptor_writes_stand_in_one_scratch_across_passes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "desc_write_allocs="),
        5,
        "four write lists and the bundle's last-written specs reserve once for 64 draws: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes_desired="),
        5,
        "the leader's five writes desired whole, the followers' undesired: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes="),
        5,
        "a fresh bundle writes the leader's bindings whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes_skipped="),
        0,
        "no standing spec answers the first pass: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_write_reused="),
        0,
        "no standing capacity answers the first pass: {summary}"
    );
    // Three buffer writes and the sampler pair a draw:
    // 192 buffer infos, 128 image infos, and 320 specs
    // and flush writes reserved exact once beside them,
    // the bundle's last-written specs standing at the
    // leader's five alone. The spec stands 40 bytes
    // whole, the last-written spec 56.
    let bytes = (192 * std::mem::size_of::<ash::vk::DescriptorBufferInfo>()
        + 128 * std::mem::size_of::<ash::vk::DescriptorImageInfo>()
        + 320 * 40
        + 320 * std::mem::size_of::<ash::vk::WriteDescriptorSet>()
        + 5 * 56) as u64;
    assert_eq!(
        count(&summary, "desc_write_bytes="),
        bytes,
        "write bytes reserved exact whole: {summary}"
    );

    // The same shape in a later scene answers from the
    // standing scratch whole: no second allocation
    // stands beside it.
    let shape = at_addr(shape, 0x20_0000);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain again");
    assert_eq!(ours[0].rgba, proven, "textured pixels again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "desc_write_allocs="),
        5,
        "the scratch stands across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_write_bytes="),
        bytes,
        "no second write allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_write_reused="),
        1,
        "the later pass reuses the scratch whole: {summary}"
    );
    // The leader's sampler pair stands already as
    // desired whole - the resident texture and cached
    // sampler name the same living objects - so those
    // writes skip beside the buffer writes the body
    // residency moved; every desired write stands
    // written or skipped, none dropped whole.
    assert_eq!(count(&summary, "desc_writes_desired="), 10, "{summary}");
    assert!(
        count(&summary, "desc_writes_skipped=") >= 2,
        "the standing sampler pair skips whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes=") + count(&summary, "desc_writes_skipped="),
        10,
        "every desired write stands written or skipped: {summary}"
    );

    // Steady passes beside it: once the bodies stand
    // resident and the bundle returns whole, a pass
    // desires its leader's five writes and spells none,
    // no update call standing at all, and the pixels
    // the standing descriptors name stay exact.
    guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain steady");
    let steady = guest.summary();
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain steady again");
    assert_eq!(
        ours[0].rgba, proven,
        "steady pixels through standing descriptors"
    );
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "desc_writes_desired=") - count(&steady, "desc_writes_desired="),
        5,
        "the steady pass desires the leader's writes whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes=") - count(&steady, "desc_writes="),
        0,
        "the steady pass writes no binding whole: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_writes_skipped=") - count(&steady, "desc_writes_skipped="),
        5,
        "every steady write stands already spelled: {summary}"
    );
    assert_eq!(
        count(&summary, "desc_set_updates="),
        count(&steady, "desc_set_updates="),
        "no update call stands for a fully standing pass: {summary}"
    );
}

/// The per-draw object lists stand in pooled shells
/// whole: a draw's host-buffer and texture lists and
/// the pass's object list reserve their exact counts
/// once, return empty at the pass's finish and answer
/// the next pass of the same shape with no allocation
/// beside them, and the pass's layout sequence
/// compares against the held draw-set bundle in place
/// instead of spelling a list a pass to drop on the
/// hit, instead of every list growing from empty and
/// dying a draw or a pass. Pixels stand exact against
/// the proven chain either way.
#[test]
fn object_lists_stand_in_pooled_shells_across_passes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    // A texture list a draw, the object list and the
    // layout list a pass, the buffer lists standing
    // empty beside the pass body arena: 66 allocations
    // whole, each reserved exact once.
    assert_eq!(
        count(&summary, "object_allocs="),
        66,
        "object lists reserve once for 64 draws: {summary}"
    );
    assert_eq!(
        count(&summary, "object_reused="),
        0,
        "no standing shell answers the first pass: {summary}"
    );
    // One texture a draw, 64 objects and 256 layouts
    // a pass, each list reserved exact once.
    let bytes = (64 * std::mem::size_of::<super::super::recorder::GuestTextureObjects>()
        + 64 * std::mem::size_of::<super::super::recorder::GuestObjects>()
        + 256 * std::mem::size_of::<ash::vk::DescriptorSetLayout>()) as u64;
    assert_eq!(
        count(&summary, "object_bytes="),
        bytes,
        "object bytes reserved exact whole: {summary}"
    );

    // The same shape in a later scene answers from the
    // pooled shells and the held bundle whole: no
    // second allocation stands beside them.
    let shape = at_addr(shape, 0x20_0000);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain again");
    assert_eq!(ours[0].rgba, proven, "textured pixels again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "object_allocs="),
        66,
        "the shells stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "object_bytes="),
        bytes,
        "no second object allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "object_reused="),
        66,
        "the later pass reuses the shells whole: {summary}"
    );
}
/// The per-pass lists stand without a fresh heap list
/// a pass whole: the pipeline list takes a pooled
/// shell reserving its exact count once and returning
/// empty, the draw pool sizes spell on the stack, and
/// the auxiliary pool shape compares in place against
/// the held pools, spelling its stored list once only
/// where a fresh pool stands under it, instead of
/// three lists allocating and dying a pass. Pixels
/// stand exact against the proven chain either way.
#[test]
fn pass_lists_stand_without_a_fresh_heap_list_a_pass() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let sample = eligible(textured_draw(2, 0.0, 1.0));
    let shape = scene((0..64).map(|_| sample.clone()).collect());
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain");
    assert_eq!(ours[0].rgba, proven, "textured pixels");
    let summary = guest.summary();
    // The pipeline shell and the held auxiliary pool's
    // stored shape: two allocations whole, the draw
    // pool sizes standing on the stack beside them.
    assert_eq!(
        count(&summary, "pass_list_allocs="),
        2,
        "pass lists allocate twice for 64 draws: {summary}"
    );
    assert_eq!(
        count(&summary, "pass_list_reused="),
        0,
        "no standing shell or pool answers the first pass: {summary}"
    );
    // 64 pipeline places and the auxiliary pool's two
    // stored sizes, each list reserved exact once.
    let bytes = (64 * std::mem::size_of::<usize>() + 2 * std::mem::size_of::<(i32, u32)>()) as u64;
    assert_eq!(
        count(&summary, "pass_list_bytes="),
        bytes,
        "pass list bytes reserved exact whole: {summary}"
    );

    // The same shape in a later scene answers from
    // the pooled shell and the held pool whole: no
    // second allocation stands beside them.
    let shape = at_addr(shape, 0x20_0000);
    let proven = proven_pixels(&device, &shape, [0.0, 0.0, 1.0, 1.0]);
    let ours = guest
        .execute_chain(std::slice::from_ref(&shape), [0.0, 0.0, 1.0, 1.0], 64)
        .expect("textured chain again");
    assert_eq!(ours[0].rgba, proven, "textured pixels again");
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "pass_list_allocs="),
        2,
        "the shell and held pool stand across scenes: {summary}"
    );
    assert_eq!(
        count(&summary, "pass_list_bytes="),
        bytes,
        "no second pass list allocation bytes: {summary}"
    );
    assert_eq!(
        count(&summary, "pass_list_reused="),
        2,
        "the later pass reuses the shell and compares in place: {summary}"
    );
}
