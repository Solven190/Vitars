//! Vertex samplers on a real device, written from zero
//! for the refounded renderer: a vertex program fetching
//! its colour from a bound texture, alone and beside a
//! fragment sampler, the vertex pair standing after the
//! fragment pair in the sampler set. Compared byte for
//! byte against the proven renderer's picture of the
//! same scene on lavapipe. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, knob_read_lock, open_device, sampler_vertex_program, scene, textured_draw,
};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, Texels};

fn proven_pixels(device: &Device, shape: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, shape, clear)
        .expect("sampler proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("sampler pixel shape refused: {}", reason.as_str())
        }
    }
}

fn eligible(mut draw: GxmDraw) -> GxmDraw {
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    draw
}

/// The textured quad with its texture moved to the
/// vertex stage: the vertex program fetches at the
/// colour attribute's xy and forwards the texel, the
/// fragment paints the varying whole.
fn vertex_sampled(addr_mode: u32, uv_left: f32, uv_right: f32) -> GxmDraw {
    let mut shape = eligible(textured_draw(addr_mode, uv_left, uv_right));
    let gxp = shape.gxp.as_mut().expect("gxp");
    gxp.vprog = sampler_vertex_program().into();
    gxp.fprog = colour_fragment().into();
    gxp.vertex_textures = gxp.textures.clone();
    gxp.textures = std::sync::Arc::from([]);
    shape
}

#[test]
fn vertex_sampler_scenes_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // The fetch decides per vertex: the left vertices
    // read the red texel, the right the green, and the
    // varying carries the gradient between them.
    let mut shapes: Vec<(&str, RenderScene)> = vec![(
        "vertex sampler",
        scene(vec![vertex_sampled(2, 0.25, 0.75)]),
    )];
    // Linear filtering with repeat addressing past the
    // edge, judged on the vertex texture as on the
    // fragment one.
    let mut linear = vertex_sampled(0, -0.5, 1.5);
    {
        let tex = &mut std::sync::Arc::make_mut(
            &mut linear.gxp.as_mut().expect("gxp").vertex_textures,
        )[0]
        .tex;
        tex.min_filter_linear = true;
        tex.mag_filter_linear = true;
        tex.addr_mode_v = 0;
    }
    shapes.push(("vertex linear repeat", scene(vec![linear])));
    // Both stages sampling: the vertex texel encodes the
    // coordinate the fragment then samples at, crossed
    // (the left vertex texel names the green fragment
    // texel, the right names the red), so a swapped
    // pair order paints a different picture.
    let mut both = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = both.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        let mut vertex = gxp.textures.clone();
        std::sync::Arc::make_mut(&mut vertex)[0].tex.rgba =
            Texels::ready(vec![191, 128, 0, 255, 64, 128, 0, 255]);
        gxp.vertex_textures = vertex;
    }
    shapes.push(("both stages sample", scene(vec![both])));
    // A vertex-sampled draw beside a plain textured
    // draw: the second draw's fragment pair stands at
    // pair 0 again, its own layout whole.
    shapes.push((
        "vertex then fragment",
        scene(vec![
            vertex_sampled(2, 0.75, 0.75),
            eligible(textured_draw(2, 0.0, 1.0)),
        ]),
    ));

    let shapes: Vec<(&str, RenderScene)> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, mut shape))| {
            shape.target.as_mut().expect("target").data_addr = 0x10000 + at as u32 * 0x1000;
            (name, shape)
        })
        .collect();
    for (name, shape) in &shapes {
        let recorded = guest
            .execute_scene(shape, [0.0, 0.0, 1.0, 1.0])
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        let proven = proven_pixels(&device, shape, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(recorded, proven, "{name} pixels");
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), shapes.len() as u64);
    assert_eq!(guest.scenes_refused(), 0);
    eprintln!("{}", guest.summary());
}

#[test]
fn vertex_samplers_outside_the_shape_refuse_whole() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // Two vertex samplers bound is past the one-pair
    // shape, named.
    let mut two = vertex_sampled(2, 0.25, 0.75);
    {
        let gxp = two.gxp.as_mut().expect("gxp");
        let bound = gxp.vertex_textures[0].clone();
        gxp.vertex_textures = std::sync::Arc::from([bound.clone(), bound]);
    }
    assert!(matches!(
        guest.execute_scene(&scene(vec![two]), [0.0; 4]),
        Err(GuestError::Unsupported(
            "more than one vertex sampler is bound"
        ))
    ));
    // A mipmapped vertex texture is past the
    // single-level shape, as on the fragment stage.
    let mut mipmapped = vertex_sampled(2, 0.25, 0.75);
    std::sync::Arc::make_mut(&mut mipmapped.gxp.as_mut().expect("gxp").vertex_textures)[0]
        .tex
        .levels = 2;
    assert!(matches!(
        guest.execute_scene(&scene(vec![mipmapped]), [0.0; 4]),
        Err(GuestError::Unsupported("texture is not single-level RGBA8"))
    ));
    // A declared vertex sampler with nothing bound
    // refuses rather than fetching a guessed texture.
    let mut unbound = vertex_sampled(2, 0.25, 0.75);
    unbound.gxp.as_mut().expect("gxp").vertex_textures = std::sync::Arc::from([]);
    assert!(matches!(
        guest.execute_scene(&scene(vec![unbound]), [0.0; 4]),
        Err(GuestError::Unsupported(
            "declared samplers do not match bound textures"
        ))
    ));
    assert_eq!(guest.scenes_recorded(), 0);
    assert_eq!(guest.scenes_refused(), 3);
    assert_eq!(guest.frames_held(), 0);
}

/// Speed shape, run explicitly: a vertex-sampled scene
/// and a both-stages scene through the refounded guest
/// path and the proven renderer on this host, reused
/// instances. Prices this slice on lavapipe only; the
/// guest speed gate stays blocked until guest
/// submission wires whole and the phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_vertex_sampler_scene_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut both = eligible(textured_draw(2, 0.25, 0.75));
    {
        let gxp = both.gxp.as_mut().expect("gxp");
        gxp.vprog = sampler_vertex_program().into();
        gxp.vertex_textures = gxp.textures.clone();
    }
    let shape = scene(vec![vertex_sampled(2, 0.25, 0.75), both]);
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest
            .execute_scene(&shape, [0.0; 4])
            .expect("bench guest sampler");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_scene(&device, &shape, [0.0; 4])
            .expect("bench proven sampler");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest vertex sampler scene x{rounds} (lavapipe only): refounded {:?} \
         ({:?}/scene), proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}
