//! Destination reads on a real device, written from zero
//! for the refounded renderer: a fragment reading the
//! colour the pass is writing, served in place as the
//! attachment's own input attachment, beside the
//! dual-source and recovered-blend lowerings that blend
//! in the unit and read nothing. Compared byte for byte
//! against the proven renderer's picture of the same
//! scene on lavapipe. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use crate::vulkan::oracle_fixtures::{
    dest_fragment, draw, dual_dest_fragment, knob_read_lock, modulate_dest_fragment, open_device,
    scene, textured_draw,
};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::GxmDraw;

fn proven_pixels(device: &Device, shape: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, shape, clear)
        .expect("dest proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("dest pixel shape refused: {}", reason.as_str())
        }
    }
}

fn eligible(mut draw: GxmDraw) -> GxmDraw {
    let gxp = draw.gxp.as_mut().expect("gxp");
    gxp.depth_write = false;
    gxp.depth_func = 7 << 22;
    draw
}

fn at_addr(mut shape: RenderScene, addr: u32) -> RenderScene {
    shape.target.as_mut().expect("target").data_addr = addr;
    shape
}

/// One destination spelling over a red draw: the reader
/// triangle covers the whole target, so its result
/// decides every pixel and equality cannot pass on the
/// clear or the first draw alone.
fn over_red(fprog: Vec<u8>) -> RenderScene {
    let mut over = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    over.gxp.as_mut().expect("gxp").fprog = fprog.into();
    scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0])), over])
}

#[test]
fn destination_spellings_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The three spellings the link names: the read in
    // place (destination squared plus green), the
    // dual-source lowering (destination plus green in
    // the unit) and the recovered modulate blend
    // (destination times green in the unit). Each at
    // its own retained address, so no shape composes
    // onto another's picture.
    let shapes: Vec<(&str, RenderScene)> = vec![
        ("destination read", over_red(dest_fragment())),
        ("destination dual source", over_red(dual_dest_fragment())),
        ("destination modulate", over_red(modulate_dest_fragment())),
    ];
    // Two readers in one scene: the second reads what
    // the first wrote, so the reader barrier orders
    // each read against the writes before it.
    let mut shapes = shapes;
    let reader = || {
        let mut over = eligible(draw([0.0, 1.0, 0.0, 0.0]));
        over.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
        over
    };
    shapes.push((
        "two destination readers",
        scene(vec![
            eligible(draw([1.0, 0.0, 0.0, 1.0])),
            reader(),
            reader(),
        ]),
    ));
    // A reader beside a textured draw and depth state:
    // the sampler pair and the input attachment bind
    // in one scene, and the depth attachment stands.
    let mut textured_reader = draw([0.0, 1.0, 0.0, 0.0]);
    textured_reader.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    shapes.push((
        "destination read with depth",
        scene(vec![draw([1.0, 0.0, 0.0, 1.0]), textured_reader]),
    ));
    shapes.push((
        "textured then destination read",
        scene(vec![eligible(textured_draw(2, 0.0, 1.0)), reader()]),
    ));
    // The lowerings at four samples: the blend unit
    // serves each sample, so no reader stands and the
    // multisample pass spells whole.
    for (name, fprog) in [
        ("dual source msaa 4x", dual_dest_fragment()),
        ("modulate msaa 4x", modulate_dest_fragment()),
    ] {
        let mut shape = over_red(fprog);
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
        shapes.push((name, shape));
    }

    let shapes: Vec<(&str, RenderScene)> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, shape))| (name, at_addr(shape, 0x1000 + at as u32 * 0x1000)))
        .collect();
    for (name, shape) in &shapes {
        let recorded = guest
            .execute_scene(shape, clear)
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        assert_eq!(
            recorded,
            proven_pixels(&device, shape, clear),
            "{name} pixels"
        );
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), shapes.len() as u64);
    assert_eq!(guest.scenes_refused(), 0);

    // The same reader again: its words and pipeline
    // come from their caches, pixels still exact.
    let shape = at_addr(over_red(dest_fragment()), 0x9000);
    let pipelines = guest.guest_pipelines_cached();
    let recorded = guest.execute_scene(&shape, clear).expect("repeat reader");
    assert_eq!(recorded, proven_pixels(&device, &shape, clear));
    assert_eq!(guest.guest_pipelines_cached(), pipelines);
    eprintln!("{}", guest.summary());
}

#[test]
fn a_destination_reader_composes_onto_the_retained_picture() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Red retained, then a reader alone composing onto
    // it: the pass loads the retained picture instead
    // of clearing and the fragment reads it in place,
    // so destination squared plus green over red stands
    // yellow whole. A reader over the clear alone would
    // stand green, as the proven picture above shows.
    let first = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000);
    let recorded = guest.execute_scene(&first, clear).expect("retained red");
    assert_eq!(&recorded[0..4], &[255, 0, 0, 255], "retained pixel");
    let mut over = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    over.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let second = at_addr(scene(vec![over]), 0x4000);
    let recorded = guest
        .execute_scene(&second, clear)
        .expect("reader composes");
    assert!(
        recorded.chunks_exact(4).all(|px| px == [255, 255, 0, 255]),
        "composed picture stands yellow whole"
    );
    // And again over its own result: yellow squared
    // plus green clamps to the same yellow, so the
    // retained picture the reader leaves is the one it
    // read.
    let recorded = guest.execute_scene(&second, clear).expect("reader again");
    assert_eq!(&recorded[0..4], &[255, 255, 0, 255], "composed pixel");
}

#[test]
fn a_multisampled_destination_reader_refuses_whole_by_name() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    // The in-place spelling is single-sample only; a
    // multisampled reader is served by the proven
    // renderer's per-sample copy, which this shape does
    // not record yet, so it refuses whole named and
    // records nothing. Where the device cannot shade
    // per sample, both renderers refuse it under
    // DestinationBlend instead.
    let mut shape = at_addr(over_red(dest_fragment()), 0x8000);
    {
        let target = shape.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    match guest.execute_scene(&shape, [0.0; 4]) {
        Err(GuestError::Unsupported("multisampled destination read copy is not recorded yet")) => {
            let proven = proven_pixels(&device, &shape, [0.0; 4]);
            assert_eq!(proven.len(), 8 * 4 * 4, "proven copy picture stands");
        }
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::DestinationBlend);
            let mut renderer = GxmSceneRenderer::new(&device);
            assert!(matches!(
                renderer.draw_scene(&device, &shape, [0.0; 4]),
                Ok(GxmSceneOutcome::Ineligible(
                    IneligibleReason::DestinationBlend
                ))
            ));
        }
        other => panic!("multisampled reader verdict: {other:?}"),
    }
    assert_eq!(guest.scenes_recorded(), 0);
    assert_eq!(guest.frames_held(), 0);
}

/// Speed shape, run explicitly: the destination-reader
/// scene through the refounded guest path and the proven
/// renderer on this host, reused instances. Prices this
/// slice on lavapipe only; no phone gain is claimed.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_destination_scene_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let shape = over_red(dest_fragment());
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
        "guest destination scene x{rounds}: refounded {:?} ({:?}/scene), \
         proven {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}
