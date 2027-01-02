//! Retained guest surfaces on a real device, written
//! from zero for the refounded renderer: colour
//! composition onto the retained picture, the raw
//! multisample grid seeding and expanding per sample,
//! and depth and stencil hand-off between scenes,
//! compared against the expected renderer's own sequence
//! where it spells the same hand-off. Skips where no
//! Vulkan device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::renderer::fixtures::{
    draw, knob_read_lock, open_device, scene, textured_draw, vertices_at,
};
use crate::renderer::golden::{ExpectedScene, GoldenRenderer};
use vitars_platform::gpu::GxmDraw;


fn strip(colour: [f32; 4], left: bool) -> Vec<GxmDraw> {
    let (x0, x1) = if left { (-1.0, 0.0) } else { (0.0, 1.0) };
    [
        [[x0, -1.0, 0.0, 1.0], [x1, -1.0, 0.0, 1.0], [x0, 1.0, 0.0, 1.0]],
        [[x1, -1.0, 0.0, 1.0], [x1, 1.0, 0.0, 1.0], [x0, 1.0, 0.0, 1.0]],
    ]
    .into_iter()
    .map(|positions| {
        let mut d = eligible(draw(colour));
        d.gxp.as_mut().expect("gxp").vertices = vertices_at(positions, colour).into();
        d
    })
    .collect()
}

fn pixel(pixels: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * width + x) * 4) as usize;
    pixels[at..at + 4].try_into().expect("pixel")
}

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

#[test]
fn retained_colour_composes_and_the_raw_grid_keeps_its_samples() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // Single-sample composition: the second scene paints
    // the right half over a blue clear, and the left half
    // keeps the first scene's red instead of clearing.
    let first = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x1000);
    let pixels = guest
        .execute_scene(&first, [0.0, 0.0, 0.0, 1.0])
        .expect("first retained");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED);
    assert_eq!(pixel(&pixels, 8, 7, 0), BLACK);
    let second = at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], false)), 0x1000);
    let pixels = guest
        .execute_scene(&second, [0.0, 0.0, 1.0, 1.0])
        .expect("composed retained");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED, "left kept, not cleared");
    assert_eq!(pixel(&pixels, 8, 7, 0), GREEN);

    // An empty scene returns its clear and disturbs
    // nothing: the next composition still loads red.
    let empty = at_addr(scene(vec![]), 0x1000);
    let pixels = guest
        .execute_scene(&empty, [1.0, 1.0, 0.0, 1.0])
        .expect("empty clear");
    assert_eq!(pixel(&pixels, 8, 0, 0), [255, 255, 0, 255]);
    let third = at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], false)), 0x1000);
    let pixels = guest
        .execute_scene(&third, [0.0, 0.0, 0.0, 1.0])
        .expect("after empty");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED, "empty disturbed nothing");
    assert_eq!(pixel(&pixels, 8, 7, 0), BLUE);

    // Resolved MSAA composition seeds every sample from
    // the retained resolve.
    let mut first = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x2000);
    {
        let target = first.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    guest
        .execute_scene(&first, [0.0, 0.0, 0.0, 1.0])
        .expect("msaa first");
    let mut second = at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], false)), 0x2000);
    {
        let target = second.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let pixels = guest
        .execute_scene(&second, [0.0, 0.0, 1.0, 1.0])
        .expect("msaa composed");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED, "msaa left seeded");
    assert_eq!(pixel(&pixels, 8, 7, 0), GREEN);

    // The raw 4x grid: stored extent 16x8 at the stored
    // stride, each sample its own texel, composition
    // keeping uncovered samples; the named bytes are
    // the resolved picture at the raster extent.
    let mut first = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x3000);
    {
        let target = first.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    let pixels = guest
        .execute_scene(&first, [0.0, 0.0, 0.0, 1.0])
        .expect("raw first");
    assert_eq!(pixels.len(), 8 * 4 * 4, "raw resolved extent");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED);
    assert_eq!(pixel(&pixels, 8, 3, 0), RED);
    assert_eq!(pixel(&pixels, 8, 4, 0), BLACK);
    assert_eq!(pixel(&pixels, 8, 7, 3), BLACK);
    let mut second = at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], false)), 0x3000);
    {
        let target = second.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    let pixels = guest
        .execute_scene(&second, [0.0, 0.0, 1.0, 1.0])
        .expect("raw composed");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED, "raw samples kept");
    assert_eq!(pixel(&pixels, 8, 7, 0), GREEN);
    assert!(
        !pixels.chunks_exact(4).any(|texel| texel == BLUE),
        "no clear texel in the composed picture"
    );
    // A colour-masked pass owns no colour: a smaller
    // neighbour stands latest over the red, the masked
    // exact pass paints nothing, and the composition
    // after it still loads the picture instead of the
    // clear the masked pass would have committed.
    let first = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000);
    let mut neighbour = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x4000);
    {
        let target = neighbour.target.as_mut().expect("target");
        target.width = 4;
        target.height = 4;
        target.stride_px = 4;
    }
    let mut masked = eligible(draw([1.0, 1.0, 1.0, 1.0]));
    masked.gxp.as_mut().expect("gxp").blend_state[0] = 0;
    let masked = at_addr(scene(vec![masked]), 0x4000);
    let after = at_addr(scene(strip([0.0, 0.0, 1.0, 1.0], false)), 0x4000);
    let targets = guest
        .execute_chain(&[first, neighbour, masked, after], [0.0, 0.0, 0.0, 1.0], 64)
        .expect("masked chain");
    let pixels = &targets.last().expect("chain target").rgba;
    assert_ne!(
        pixel(pixels, 8, 0, 0),
        BLACK,
        "masked pass cleared the retained picture"
    );
    assert_eq!(pixel(pixels, 8, 7, 0), BLUE);
    eprintln!("{}", guest.summary());
}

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

fn golden_sequence(device: &GuestRecorder, shapes: &[RenderScene]) -> Vec<Vec<u8>> {
    let renderer = GoldenRenderer::new(device);
    shapes
        .iter()
        .map(|shape| match renderer
            .draw_scene(device, shape, [0.0, 0.0, 0.0, 1.0])
            
        {
            ExpectedScene::Drawn(pixels) => pixels,
            ExpectedScene::Ineligible(reason) => {
                panic!("expected hand-off refused: {}", reason.as_str())
            }
        })
        .collect()
}

#[test]
fn depth_and_stencil_hand_off_between_scenes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // Depth: near green stores, far red loads at another
    // colour target and is occluded whole.
    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x1000);
    store.depth_addr = 0x4000;
    store.zls_control = 0x4;
    let mut load = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0x2000);
    load.depth_addr = 0x4000;
    load.zls_control = 0x2;
    let expected = golden_sequence(&device, &[store.clone(), load.clone()]);
    for (shape, expected) in [&store, &load].into_iter().zip(&expected) {
        let recorded = guest
            .execute_scene(shape, [0.0, 0.0, 0.0, 1.0])
            .expect("depth hand-off records");
        assert_eq!(&recorded, expected, "depth hand-off pixels");
    }
    let pixels = guest
        .execute_scene(&load, [0.0, 0.0, 0.0, 1.0])
        .expect("depth load again");
    assert_eq!(pixel(&pixels, 8, 0, 0), BLACK, "far draw occluded");

    // Stencil: a colour-masked mark stores, paint loads
    // and lands only where marked.
    let mut mark = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = mark.gxp.as_mut().expect("gxp");
        gxp.blend_state[0] = 0;
        gxp.depth_write = false;
        gxp.stencil = [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    }
    let mut store = at_addr(scene(vec![mark]), 0x3000);
    store.depth_addr = 0x5000;
    store.stencil_addr = 0x6000;
    store.zls_control = 0x4;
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
    let mut load = at_addr(scene(vec![paint]), 0x7000);
    load.depth_addr = 0x5000;
    load.stencil_addr = 0x6000;
    load.zls_control = 0x2;
    let expected = golden_sequence(&device, &[store.clone(), load.clone()]);
    for (shape, expected) in [&store, &load].into_iter().zip(&expected) {
        let recorded = guest
            .execute_scene(shape, [0.0, 0.0, 0.0, 1.0])
            .expect("stencil hand-off records");
        assert_eq!(&recorded, expected, "stencil hand-off pixels");
    }

    // Split load and store: load one address, store
    // another, then load the store.
    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x8000);
    store.depth_addr = 0x9000;
    store.zls_control = 0x4;
    guest
        .execute_scene(&store, [0.0, 0.0, 0.0, 1.0])
        .expect("split store");
    let mut split = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0xa000);
    split.depth_addr = 0xb000;
    split.depth_load_addr = 0x9000;
    split.zls_control = 0x6;
    let pixels = guest
        .execute_scene(&split, [0.0, 0.0, 0.0, 1.0])
        .expect("split load and store");
    assert_eq!(pixel(&pixels, 8, 0, 0), BLACK, "split load occludes");
    let mut load = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0xc000);
    load.depth_addr = 0xb000;
    load.zls_control = 0x2;
    let pixels = guest
        .execute_scene(&load, [0.0, 0.0, 0.0, 1.0])
        .expect("load the split store");
    assert_eq!(pixel(&pixels, 8, 0, 0), BLACK, "split store occludes");

    // A load at another sample count than the store
    // refuses by name instead of inventing the surface.
    let mut mismatch = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0xd000);
    mismatch.depth_addr = 0xb000;
    mismatch.zls_control = 0x2;
    {
        let target = mismatch.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    assert!(matches!(
        guest.execute_scene(&mismatch, [0.0; 4]),
        Err(GuestError::Refused {
            reason: IneligibleReason::TargetMsaa,
            ..
        })
    ));
    eprintln!("{}", guest.summary());
}

#[test]
fn refusal_and_overlap_retire_what_they_overwrite() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");

    // A refused scene naming the retained target is
    // drawn by another writer: the next composition
    // clears instead of loading stale red.
    let first = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x1000);
    guest
        .execute_scene(&first, [0.0, 0.0, 0.0, 1.0])
        .expect("retained before refusal");
    let mut faced = eligible(textured_draw(2, 0.0, 1.0));
    std::sync::Arc::make_mut(&mut faced.gxp.as_mut().expect("gxp").textures)[0]
        .tex
        .faces = 3;
    let refused = at_addr(scene(vec![faced]), 0x1000);
    assert!(guest.execute_scene(&refused, [0.0; 4]).is_err());
    let next = at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], false)), 0x1000);
    let pixels = guest
        .execute_scene(&next, [0.0, 0.0, 1.0, 1.0])
        .expect("after refusal");
    assert_eq!(pixel(&pixels, 8, 0, 0), BLUE, "stale colour retired");
    assert_eq!(pixel(&pixels, 8, 7, 0), GREEN);

    // A depth store over a retained colour retires it.
    let first = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x2000);
    guest
        .execute_scene(&first, [0.0, 0.0, 0.0, 1.0])
        .expect("retained before depth store");
    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x3000);
    store.depth_addr = 0x2000;
    store.zls_control = 0x4;
    guest
        .execute_scene(&store, [0.0, 0.0, 0.0, 1.0])
        .expect("depth store over colour");
    let next = at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], false)), 0x2000);
    let pixels = guest
        .execute_scene(&next, [0.0, 0.0, 1.0, 1.0])
        .expect("after depth store");
    assert_eq!(pixel(&pixels, 8, 0, 0), BLUE, "colour retired by depth");

    // A colour write over a retained depth retires it:
    // the later load starts cleared and the far draw
    // lands.
    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x4000);
    store.depth_addr = 0x5000;
    store.zls_control = 0x4;
    guest
        .execute_scene(&store, [0.0, 0.0, 0.0, 1.0])
        .expect("depth store before colour");
    let paint = at_addr(scene(strip([0.0, 1.0, 0.0, 1.0], true)), 0x5000);
    guest
        .execute_scene(&paint, [0.0, 0.0, 0.0, 1.0])
        .expect("colour over depth");
    let mut load = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0x6000);
    load.depth_addr = 0x5000;
    load.zls_control = 0x2;
    let pixels = guest
        .execute_scene(&load, [0.0, 0.0, 0.0, 1.0])
        .expect("load retired depth");
    assert_eq!(pixel(&pixels, 8, 0, 0), RED, "depth retired by colour");
}

/// Speed shape, run explicitly: retained composition,
/// the raw grid and the depth hand-off through the
/// refounded guest path on this host. Prices this slice
/// on lavapipe only; phone speed stays unproven until
/// guest submission wires whole.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_retained_surfaces() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let rounds = 100;

    let shape = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x1000);
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&shape, [0.0; 4]).expect("bench retained");
    }
    eprintln!(
        "retained compose x{rounds}: {:?} ({:?}/scene); {}",
        start.elapsed(),
        start.elapsed() / rounds,
        guest.summary()
    );

    let mut raw = at_addr(scene(strip([1.0, 0.0, 0.0, 1.0], true)), 0x2000);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.stride_px = 16;
    }
    guest.execute_scene(&raw, [0.0; 4]).expect("warmup raw");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&raw, [0.0; 4]).expect("bench raw");
    }
    eprintln!(
        "raw grid compose x{rounds}: {:?} ({:?}/scene); {}",
        start.elapsed(),
        start.elapsed() / rounds,
        guest.summary()
    );

    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x3000);
    store.depth_addr = 0x4000;
    store.zls_control = 0x6;
    guest.execute_scene(&store, [0.0; 4]).expect("warmup depth");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&store, [0.0; 4]).expect("bench depth");
    }
    eprintln!(
        "depth hand-off x{rounds}: {:?} ({:?}/scene); {}",
        start.elapsed(),
        start.elapsed() / rounds,
        guest.summary()
    );
}
