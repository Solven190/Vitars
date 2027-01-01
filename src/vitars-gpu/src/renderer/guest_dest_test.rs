//! Destination reads on a real device, written from zero
//! for the refounded renderer: a fragment reading the
//! colour the pass is writing, served in place as the
//! attachment's own input attachment where the gate
//! allows - one, two or four samples over a resolved
//! picture or a raw stored grid alike - and by the
//! copy split where it denies the in-place spelling
//! whole, beside the dual-source and recovered-blend
//! lowerings that blend in the unit and read nothing.
//! Compared byte for byte against the expected renderer's
//! picture of the same scene on lavapipe. Skips where no
//! Vulkan device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one.

use super::*;
use super::tests::{at_addr, eligible};
use crate::renderer::fixtures::{
    dest_fragment, draw, dual_dest_fragment, knob_read_lock, modulate_dest_fragment, open_device,
    scene, textured_draw, vertices_at,
};
use crate::renderer::golden::{ExpectedScene, GoldenRenderer};
use vitars_platform::gpu::GxmDraw;

fn golden_pixels(device: &GuestRecorder, shape: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let renderer = GoldenRenderer::new(device);
    match renderer
        .draw_scene(device, shape, clear)
    {
        ExpectedScene::Drawn(pixels) => pixels,
        ExpectedScene::Ineligible(reason) => {
            panic!("dest pixel shape refused: {}", reason.as_str())
        }
    }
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
fn destination_spellings_record_pixel_exact_against_the_golden() {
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
            golden_pixels(&device, shape, clear),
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
    assert_eq!(recorded, golden_pixels(&device, &shape, clear));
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
    // stand green, as the expected picture above shows.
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

fn multisampled(mut shape: RenderScene, downscale: bool) -> RenderScene {
    let target = shape.target.as_mut().expect("target");
    target.multisample = 2;
    target.msaa_downscale = downscale;
    if !downscale {
        // The raw grid stores at twice the raster width.
        target.stride_px = target.width * 2;
    }
    shape
}

fn reader_draw() -> GxmDraw {
    let mut over = eligible(draw([0.0, 1.0, 0.0, 0.0]));
    over.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    over
}

#[test]
fn a_multisampled_destination_reader_reads_in_place_pixel_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The in-place spelling reads the samples whole:
    // no segment split, no destination copy, the
    // fragment reading its own sample in place. Two
    // readers read in turn, the second what the first
    // wrote; a reader beside depth and texture keeps
    // both whole; a raw grid reads in place beside
    // them and expands the samples the reader left.
    // Where the device cannot shade per sample, both
    // renderers refuse the reader under
    // DestinationBlend instead.
    let mut depth_reader = draw([0.0, 1.0, 0.0, 0.0]);
    depth_reader.gxp.as_mut().expect("gxp").fprog = dest_fragment().into();
    let shapes: Vec<(&str, RenderScene)> = vec![
        (
            "multisampled destination reader",
            multisampled(over_red(dest_fragment()), true),
        ),
        (
            "two multisampled readers",
            multisampled(
                scene(vec![
                    eligible(draw([1.0, 0.0, 0.0, 1.0])),
                    reader_draw(),
                    reader_draw(),
                ]),
                true,
            ),
        ),
        (
            "multisampled reader with depth",
            multisampled(scene(vec![draw([1.0, 0.0, 0.0, 1.0]), depth_reader]), true),
        ),
        (
            "textured then multisampled reader",
            multisampled(
                scene(vec![eligible(textured_draw(2, 0.0, 1.0)), reader_draw()]),
                true,
            ),
        ),
    ];
    let shapes: Vec<(&str, RenderScene)> = shapes
        .into_iter()
        .enumerate()
        .map(|(at, (name, shape))| (name, at_addr(shape, 0x1000 + at as u32 * 0x1000)))
        .collect();
    for (name, shape) in &shapes {
        match guest.execute_scene(shape, clear) {
            Ok(recorded) => {
                assert_eq!(
                    recorded,
                    golden_pixels(&device, shape, clear),
                    "{name} pixels"
                );
            }
            Err(GuestError::Refused { reason, .. }) => {
                assert_eq!(reason, IneligibleReason::DestinationBlend, "{name}");
                let renderer = GoldenRenderer::new(&device);
                assert!(
                    matches!(
                        renderer.draw_scene(&device, shape, clear),
                        ExpectedScene::Ineligible(
                            IneligibleReason::DestinationBlend
                        )
                    ),
                    "{name} expected refusal"
                );
                return;
            }
            Err(why) => panic!("{name} records: {why:?}"),
        }
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    // Composing onto the retained resolve in place:
    // red retained at four samples, then a reader alone
    // seeds its samples from it and reads them per
    // sample in place, standing yellow.
    let first = at_addr(
        multisampled(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), true),
        0x8000,
    );
    guest.execute_scene(&first, clear).expect("retained msaa red");
    let second = at_addr(multisampled(scene(vec![reader_draw()]), true), 0x8000);
    let recorded = guest
        .execute_scene(&second, clear)
        .expect("msaa reader composes in place");
    assert!(
        recorded.chunks_exact(4).all(|px| px == [255, 255, 0, 255]),
        "composed msaa picture stands yellow whole"
    );

    // The raw grid in place: the named bytes are the
    // resolved picture at the raster extent, every
    // texel the reader's yellow, exact against the
    // expected single-scene entry.
    let raw = at_addr(multisampled(over_red(dest_fragment()), false), 0x9000);
    let recorded = guest.execute_scene(&raw, clear).expect("raw reader records");
    assert_eq!(recorded.len(), 8 * 4 * 4, "raw resolved extent");
    assert!(
        recorded.chunks_exact(4).all(|px| px == [255, 255, 0, 255]),
        "raw resolved picture stands yellow whole"
    );
    assert!(
        golden_pixels(&device, &raw, clear)
            .chunks_exact(4)
            .all(|px| px == [255, 255, 0, 255]),
        "expected raw picture stands yellow whole"
    );
    assert_eq!(guest.scenes_recorded(), shapes.len() as u64 + 3);
    assert_eq!(guest.scenes_refused(), 0);
    // Every multisampled reader above reads the samples
    // in place, the raw grid beside the resolved
    // picture: no segment split stands for any of them.
    let summary = guest.summary();
    let splits: u64 = summary
        .split_whitespace()
        .find_map(|word| word.strip_prefix("aux_split="))
        .expect("summary split count")
        .parse()
        .expect("summary split number");
    assert_eq!(splits, 0, "{summary}");
}

#[test]
fn a_multisampled_reader_shades_each_sample_at_an_edge() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A red triangle whose slanted edge crosses pixels,
    // so the samples inside one pixel disagree, then a
    // full-target destination reader. The reader must
    // shade per sample and read each sample's own
    // destination: shading once a pixel reads one
    // sample for every covered sample and the resolved
    // edge stands wrong against the expected picture,
    // however exact a uniform picture stood. The
    // summary count proves the spelling stands where
    // a software rasteriser shades per sample anyway.
    let mut edge = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    edge.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [0.13, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ],
        [1.0, 0.0, 0.0, 1.0],
    )
    .into();
    let shape = at_addr(
        multisampled(scene(vec![edge, reader_draw()]), true),
        0x1000,
    );
    match guest.execute_scene(&shape, clear) {
        Ok(recorded) => {
            assert_eq!(
                recorded,
                golden_pixels(&device, &shape, clear),
                "edge reader pixels"
            );
            let summary = guest.summary();
            assert!(
                summary.contains("sample_shaded_draws=1"),
                "{summary}"
            );
            // The reader's pass stands under the
            // attachment-stage dependencies whole: one
            // segment recorded, its input read ordered
            // by the by-region barrier alone.
            assert!(
                summary.contains("attachment_passes=1"),
                "{summary}"
            );
        }
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::DestinationBlend);
        }
        Err(why) => panic!("edge reader records: {why:?}"),
    }
}

#[test]
fn a_raw_grid_reader_reads_each_sample_in_place() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // The stored grid is no reason to split: the raw
    // attachment is the same multisample image the
    // resolved spelling reads in place, and only its
    // store differs - the expansion writes each sample
    // to its grid texel instead of the resolve
    // averaging them. A slanted red edge makes the
    // samples inside one pixel disagree, so a reader
    // shading once a pixel or reading one sample for
    // every covered sample stands wrong however exact
    // a uniform raw picture stood.
    let mut edge = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    edge.gxp.as_mut().expect("gxp").vertices = vertices_at(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [0.13, -1.0, 0.0, 1.0],
            [-1.0, 3.0, 0.0, 1.0],
        ],
        [1.0, 0.0, 0.0, 1.0],
    )
    .into();
    let shape = at_addr(
        multisampled(scene(vec![edge, reader_draw()]), false),
        0x1000,
    );
    match guest.execute_scene(&shape, clear) {
        Ok(recorded) => {
            // The reader squares the destination and adds
            // green whole: a covered sample stands yellow,
            // an uncovered one green over the black clear,
            // so every resolved texel carries green 255,
            // blue 0, alpha 255, and red exactly the
            // covered share of its four samples. An
            // intermediate red stands only where each
            // sample read its own destination; shading
            // once a pixel would leave red at 0 or 255
            // everywhere.
            assert_eq!(recorded.len(), 8 * 4 * 4, "raw edge extent");
            let mut intermediate = false;
            for px in recorded.chunks_exact(4) {
                assert_eq!(&px[1..], &[255, 0, 255], "raw edge texel {px:?}");
                assert!(
                    [0, 63, 64, 127, 128, 191, 192, 255].contains(&px[0]),
                    "raw edge red is a covered share: {px:?}"
                );
                intermediate |= px[0] != 0 && px[0] != 255;
            }
            assert!(intermediate, "raw edge crosses a pixel: {recorded:?}");
        }
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::DestinationBlend);
            return;
        }
        Err(why) => panic!("raw edge reader records: {why:?}"),
    }

    // Composing onto the retained raw picture: red
    // retained in its pending attachment, then a reader
    // alone adopts those samples and reads each in
    // place, standing yellow whole. The pending image
    // the first scene created must already carry the
    // input usage the second scene's descriptor names.
    let first = at_addr(
        multisampled(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), false),
        0x8000,
    );
    guest.execute_scene(&first, clear).expect("retained raw red");
    let second = at_addr(multisampled(scene(vec![reader_draw()]), false), 0x8000);
    let recorded = guest
        .execute_scene(&second, clear)
        .expect("raw reader composes in place");
    assert!(
        recorded.chunks_exact(4).all(|px| px == [255, 255, 0, 255]),
        "composed raw picture stands yellow whole"
    );
    // Three scenes, three attachment passes, no split:
    // the reader never paid a segment end, a whole
    // attachment copy and a continuation load.
    let summary = guest.summary();
    assert!(summary.contains("aux_split=0"), "{summary}");
    assert!(summary.contains("attachment_passes=3"), "{summary}");
}

#[test]
fn a_denied_single_sample_reader_copies_and_depth_survives_the_split() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    // The opt-out knob's serving, forced: every reader
    // splits and copies at one sample. The expected
    // picture stands in place for the same scene; the
    // guest semantics are one, so the bytes must match.
    guest.force_dest_copy();
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Depth survival, pinned by an equal test: the red
    // draw writes its depth, the reader tests equal
    // against it, so the reader paints only where the
    // continuation loaded the depth the first segment
    // stored; a cleared continuation would reject it
    // whole and leave red.
    let mut equal_reader = draw([0.0, 1.0, 0.0, 0.0]);
    {
        let gxp = equal_reader.gxp.as_mut().expect("gxp");
        gxp.fprog = dest_fragment().into();
        gxp.depth_write = false;
        gxp.depth_func = 2 << 22;
    }
    // Stencil survival likewise: a colour-masked mark
    // replaces the stencil over the red, the reader
    // tests equal against the mark, so it paints only
    // where the continuation loaded the stencil too.
    let mut mark = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    mark.gxp.as_mut().expect("gxp").blend_state[0] = 0;
    mark.gxp.as_mut().expect("gxp").stencil =
        [0, 2, 0, 0, 0xff, 0xff, 1, 0, 2, 0, 0, 0xff, 0xff, 1];
    let mut stencil_reader = reader_draw();
    stencil_reader.gxp.as_mut().expect("gxp").stencil = [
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
    let shapes: Vec<(&str, RenderScene)> = vec![
        ("single-sample destination copy", over_red(dest_fragment())),
        (
            "stencil survives the split",
            scene(vec![
                eligible(draw([1.0, 0.0, 0.0, 1.0])),
                mark,
                stencil_reader,
            ]),
        ),
        (
            "two single-sample readers",
            scene(vec![
                eligible(draw([1.0, 0.0, 0.0, 1.0])),
                reader_draw(),
                reader_draw(),
            ]),
        ),
        ("reader first over the clear", scene(vec![reader_draw()])),
        (
            "textured then single-sample reader",
            scene(vec![eligible(textured_draw(2, 0.0, 1.0)), reader_draw()]),
        ),
        (
            "depth survives the split",
            scene(vec![draw([1.0, 0.0, 0.0, 1.0]), equal_reader]),
        ),
    ];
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
            golden_pixels(&device, shape, clear),
            "{name} pixels"
        );
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    // The depth shape's picture stands yellow whole, so
    // the equal test passed against the loaded depth.
    let depth_shape = shapes
        .iter()
        .find(|(name, _)| *name == "depth survives the split")
        .expect("depth shape")
        .1
        .clone();
    let recorded = guest
        .execute_scene(&at_addr(depth_shape, 0x9000), clear)
        .expect("depth shape again");
    assert!(
        recorded.chunks_exact(4).all(|px| px == [255, 255, 0, 255]),
        "reader painted through the loaded depth"
    );

    // Composing onto the retained picture through the
    // copy: red retained, then a reader alone loads it,
    // copies it, and reads the copy, standing yellow.
    let first = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0xa000);
    guest.execute_scene(&first, clear).expect("retained red");
    let second = at_addr(scene(vec![reader_draw()]), 0xa000);
    let recorded = guest
        .execute_scene(&second, clear)
        .expect("reader composes through the copy");
    assert!(
        recorded.chunks_exact(4).all(|px| px == [255, 255, 0, 255]),
        "composed copy picture stands yellow whole"
    );
    // Every copy reader above stood judged as one
    // sampled image in the fragment stage beside its
    // sampler pairs, and the summary names the stage
    // limit the opened device spells whole.
    let summary = guest.summary();
    let count = |name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary {name} count: {summary}"))
            .parse()
            .expect("summary count number")
    };
    assert!(count("dest_sampled_checked=") >= 9, "{summary}");
    assert!(count("stage_sampled_max=") >= 16, "{summary}");
    assert!(count("alloc_max=") >= 4096, "{summary}");
    assert!(count("alloc_live=") <= count("alloc_max="), "{summary}");
    assert!(count("alloc_peak=") <= count("alloc_max="), "{summary}");
    // The single-allocation size the opened device
    // spells stands in the summary whole, at the
    // maintenance3 floor or past it, and no allocation
    // these shapes stood refused at that size.
    assert!(count("alloc_size_max=") >= 1024 * 1024 * 1024, "{summary}");
    assert_eq!(count("alloc_size_refused="), 0, "{summary}");
    // The cumulative heap judgement stands in the
    // summary whole: the peak live share of any heap
    // inside it whole, and no allocation these shapes
    // stood refused past every heap cumulatively.
    assert!(count("alloc_heap_peak_permille=") <= 1000, "{summary}");
    assert_eq!(count("alloc_heap_refused="), 0, "{summary}");
    eprintln!("{summary}");
}

/// Speed shape, run explicitly: the destination-reader
/// scene through the refounded guest path and the expected
/// renderer on this host, reused instances. Prices this
/// slice on lavapipe only; no phone gain is claimed.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_destination_scene() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let shape = over_red(dest_fragment());
    guest.execute_scene(&shape, [0.0; 4]).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&shape, [0.0; 4]).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    eprintln!(
        "guest destination scene x{rounds}: refounded {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        guest.summary()
    );

    // The copy split at four samples, same host: the
    // segment end, whole-attachment copy and
    // continuation the in-place spelling avoids.
    let shape = multisampled(over_red(dest_fragment()), true);
    if guest.execute_scene(&shape, [0.0; 4]).is_err() {
        eprintln!("guest destination copy bench: refused on this device");
        return;
    }
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&shape, [0.0; 4]).expect("bench guest copy");
    }
    let guest_elapsed = start.elapsed();
    eprintln!(
        "guest destination copy scene x{rounds}: refounded {:?} ({:?}/scene); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        guest.summary()
    );
}
