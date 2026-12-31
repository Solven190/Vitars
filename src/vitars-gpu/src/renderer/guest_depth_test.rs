//! Guest depth readback and writeback on a real
//! device, written from zero for the refounded
//! renderer: the planes a FORCE_STORE pass owes guest
//! memory queue their copies in that pass's own
//! submission and harvest at the chain finish, so a
//! chain owing one holds across the guest frame
//! instead of refusing the deferral gate. Every shape
//! compares plane for plane against the proven chain.
//! Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one.

use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene};
use crate::vulkan::{Device, GxmChainOutcome, GxmChainTarget, GxmSceneRenderer};
use vitars_platform::gpu::RegionClip;

const CLEAR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// A near strip over the left half marking stencil 255
/// there; the rest keeps the cleared depth and stencil.
fn strip_scene(format: u32) -> RenderScene {
    let mut strip = draw([1.0, 0.0, 0.0, 1.0]);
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
    let mut writer = scene(vec![strip]);
    writer.depth_addr = 0x4000;
    writer.stencil_addr = 0x5000;
    // Linear, stride 32 samples, FORCE_STORE.
    writer.zls_control = format | 0x4;
    writer
}

fn proven_chain(
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    cap: u32,
) -> Vec<GxmChainTarget> {
    match renderer
        .draw_chain(device, chain, CLEAR, cap)
        .expect("proven chain")
    {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("proven chain refused: {}", reason.as_str())
        }
    }
}

/// The refounded depth planes against the proven ones
/// whole: shape, depth bytes and stencil bytes.
fn assert_same_depth(ours: &[GuestChainTarget], proven: &[GxmChainTarget], what: &str) {
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    for (ours, proven) in ours.iter().zip(proven) {
        assert_eq!(
            ours.depth_writeback.len(),
            proven.depth_writeback.len(),
            "{what} depth writeback count"
        );
        for (ours, proven) in ours.depth_writeback.iter().zip(&proven.depth_writeback) {
            assert_eq!(
                (
                    ours.depth_addr,
                    ours.stencil_addr,
                    ours.width,
                    ours.height,
                    ours.stride_samples,
                    ours.depth_sample_bytes,
                ),
                (
                    proven.depth_addr,
                    proven.stencil_addr,
                    proven.width,
                    proven.height,
                    proven.stride_samples,
                    proven.depth_sample_bytes,
                ),
                "{what} depth writeback shape"
            );
            assert_eq!(ours.depth, proven.depth, "{what} depth bytes");
            assert_eq!(ours.stencil, proven.stencil, "{what} stencil bytes");
        }
    }
}

#[test]
fn every_guest_depth_format_harvests_exact() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    // DF32, DF32_S8, packed S8D24, D16 and S8 alone:
    // each plane form the guest names, harvested at
    // the synchronous finish of its own chain and
    // exact against the proven chain.
    for (format, what) in [
        (0x0004_4000, "df32"),
        (0x0006_6000, "df32_s8"),
        (0x0126_6000, "s8d24"),
        (0x0244_4000, "d16"),
        (0x0002_2000, "s8"),
    ] {
        let chain = vec![strip_scene(format)];
        let proven = proven_chain(&mut renderer, &device, &chain, 65536);
        let ours = guest
            .execute_chain(&chain, CLEAR, 65536)
            .expect("depth chain");
        assert_same_depth(&ours, &proven, what);
        assert_eq!(ours[0].depth_writeback.len(), 1, "{what} plane stands");
        let writeback = &ours[0].depth_writeback[0];
        match what {
            "df32" => {
                assert!(writeback.stencil.is_empty(), "df32 names no stencil");
                let at = |x: usize| {
                    f32::from_le_bytes(
                        writeback.depth[x * 4..x * 4 + 4]
                            .try_into()
                            .expect("depth texel"),
                    )
                };
                assert_eq!(at(0), 0.5, "strip depth");
                assert_eq!(at(7), 1.0, "cleared depth beside the strip");
            }
            "df32_s8" => {
                assert_eq!(writeback.stencil[0], 255, "strip stencil");
                assert_eq!(writeback.stencil[7], 0, "cleared stencil");
            }
            "s8d24" => {
                assert!(
                    writeback.stencil.is_empty(),
                    "packed stencil rides the depth word"
                );
                assert_eq!(writeback.depth[3], 255, "packed strip stencil");
                assert_eq!(writeback.depth[7 * 4 + 3], 0, "packed cleared stencil");
            }
            "d16" => {
                assert_eq!(writeback.depth_sample_bytes, 2, "d16 sample width");
                assert_eq!(writeback.depth.len(), 8 * 4 * 2, "d16 plane bytes");
            }
            "s8" => {
                assert!(writeback.depth.is_empty(), "s8 names no depth");
                assert_eq!(writeback.stencil[0], 255, "s8 strip stencil");
                assert_eq!(writeback.stencil[7], 0, "s8 cleared stencil");
            }
            _ => unreachable!(),
        }
    }
    let summary = guest.summary();
    assert!(summary.contains("depth_writeback=5"), "{summary}");
    assert!(summary.contains("depth_held=0"), "{summary}");
    eprintln!("{summary}");
}

#[test]
fn msaa_depth_harvests_at_the_stored_grid() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    // 4x downscale stores the resolve in colour and
    // the sample grid in depth; raw stores the grid in
    // both. Either way the planes harvest per sample.
    for (downscale, what) in [(true, "msaa downscale"), (false, "msaa raw")] {
        let mut writer = strip_scene(0x0006_6000);
        {
            let target = writer.target.as_mut().expect("target");
            target.multisample = 2;
            target.msaa_downscale = downscale;
            if !downscale {
                // Raw storage rows stand at the stored
                // grid width.
                target.stride_px = 16;
            }
        }
        let chain = vec![writer];
        let proven = proven_chain(&mut renderer, &device, &chain, 65536);
        let ours = guest
            .execute_chain(&chain, CLEAR, 65536)
            .expect("msaa depth chain");
        assert_same_depth(&ours, &proven, what);
        let writeback = &ours[0].depth_writeback[0];
        assert_eq!(
            (writeback.width, writeback.height),
            (16, 8),
            "{what} stored grid"
        );
        assert_eq!(writeback.stencil[7], 255, "{what} last strip sample");
        assert_eq!(writeback.stencil[8], 0, "{what} cleared sample");
    }
}

#[test]
fn superseded_and_unplanned_depth_owes_nothing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);

    // A later depth store over the same plane
    // supersedes the earlier plan whole.
    let first = strip_scene(0x0006_6000);
    let mut second = strip_scene(0x0006_6000);
    second.target.as_mut().expect("target").data_addr = 0x8000;
    let chain = vec![first, second];
    let proven = proven_chain(&mut renderer, &device, &chain, 65536);
    let ours = guest
        .execute_chain(&chain, CLEAR, 65536)
        .expect("superseded chain");
    assert_same_depth(&ours, &proven, "later depth store supersedes");
    assert!(
        ours[0].depth_writeback.is_empty(),
        "superseded plan queues no copy"
    );
    assert_eq!(ours[1].depth_writeback.len(), 1, "later plane stands");

    // A later colour pass writing over the depth plane
    // supersedes it the same way.
    let first = strip_scene(0x0004_4000);
    let mut cover = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    cover.target.as_mut().expect("target").data_addr = 0x4000;
    let chain = vec![first, cover];
    let proven = proven_chain(&mut renderer, &device, &chain, 65536);
    let ours = guest
        .execute_chain(&chain, CLEAR, 65536)
        .expect("covered chain");
    assert_same_depth(&ours, &proven, "later colour supersedes");
    assert!(
        ours[0].depth_writeback.is_empty(),
        "covered plan queues no copy"
    );

    // Over the cap, without FORCE_STORE, at an unknown
    // format and tiled: no plan stands at either end.
    for (mut writer, cap, what) in [
        (strip_scene(0x0006_6000), 31, "over cap"),
        (strip_scene(0x0006_6000), 65536, "no store"),
        (strip_scene(0x0006_6000), 65536, "unknown format"),
        (strip_scene(0x0006_6000), 65536, "tiled"),
    ] {
        match what {
            "no store" => writer.zls_control &= !0x4,
            "unknown format" => writer.zls_control = 0x4,
            "tiled" => writer.zls_control |= 0x0001_0000,
            _ => {}
        }
        let chain = vec![writer];
        let proven = proven_chain(&mut renderer, &device, &chain, cap);
        let ours = guest.execute_chain(&chain, CLEAR, cap).expect("unplanned");
        assert_same_depth(&ours, &proven, what);
        assert!(ours[0].depth_writeback.is_empty(), "{what} owes nothing");
    }
}

#[test]
fn a_final_depth_store_harvests_at_its_finish() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    // The final pass itself stores depth at a size a
    // writeback names: the final is not presentable,
    // the gate refuses the hold by that family alone,
    // and the plane harvests at the synchronous finish
    // exact against the proven chain.
    let chain = vec![strip_scene(0x0006_6000)];
    let proven = proven_chain(&mut renderer, &device, &chain, 32);
    let pending = guest.submit_chain(&chain, CLEAR, 32).expect("submit final");
    assert!(!pending.deferrable(), "small final does not hold");
    assert_eq!(
        pending.defer_refusal(),
        Some(super::super::chain_finish::DeferRefusal::NotPresentable)
    );
    let ours = guest.finish_chain(pending, false).expect("finish final");
    assert_same_depth(&ours, &proven, "final depth store");
    assert_eq!(ours[0].depth_writeback.len(), 1, "final plane harvested");
    let summary = guest.summary();
    assert!(summary.contains("defer_refused=1/0"), "{summary}");
    assert!(summary.contains("depth_writeback=1"), "{summary}");
    eprintln!("{summary}");
}

/// One summary counter whole, by its `name=` spelling.
fn summary_count(summary: &str, name: &str) -> u64 {
    summary
        .split_whitespace()
        .find_map(|word| word.strip_prefix(name)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("summary names {name}: {summary}"))
        .parse()
        .expect("counter number")
}

/// The auxiliary tail leaves every destination in the
/// layout its next reader names, so no explicit barrier
/// stands between an auxiliary pass and that reader,
/// and a depth readback standing before the hand-off
/// copy never returns to the attachment layout only
/// for the hand-off to leave it again, the hand-off
/// store transitioning in the readback's own barrier
/// where the plain copy already stands the source in
/// the layout both copies read. Steady barrier
/// counts a chain, pixels and planes exact against the
/// proven chain either way.
#[test]
fn aux_tail_stands_no_barrier_before_its_reader() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut renderer = GxmSceneRenderer::new(&device);

    // Raw multisample intermediate with its depth
    // planes named: the pending picture resolves
    // direct for its named bytes and both plane
    // expansions stand in the tail, no grid expansion
    // or barrier standing between them.
    let mut raw = strip_scene(0x0006_6000);
    {
        let target = raw.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = false;
        target.stride_px = 16;
    }
    let mut after = scene(vec![draw([0.0, 0.0, 1.0, 1.0])]);
    after.target.as_mut().expect("target").data_addr = 0x9000;
    let chain = vec![raw, after];
    let proven = proven_chain(&mut renderer, &device, &chain, 65536);
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest
        .execute_chain(&chain, CLEAR, 65536)
        .expect("raw chain");
    assert_same_depth(&ours, &proven, "raw aux tail");
    assert_eq!(
        ours[0].rgba.as_slice(),
        &*proven[0].rgba,
        "raw aux tail pixels"
    );
    let before = summary_count(&guest.summary(), "barriers");
    let ours = guest
        .execute_chain(&chain, CLEAR, 65536)
        .expect("raw chain steady");
    assert_same_depth(&ours, &proven, "raw aux tail steady");
    assert_eq!(
        ours[0].rgba.as_slice(),
        &*proven[0].rgba,
        "raw aux tail steady pixels"
    );
    let raw_barriers = summary_count(&guest.summary(), "barriers") - before;
    eprintln!("raw aux tail barriers a chain: {raw_barriers}");
    assert_eq!(raw_barriers, 2, "raw aux tail barrier count");

    // Split depth load and store, both planes named:
    // the readback copies stand before the hand-off
    // copy into the separate store.
    let writer = strip_scene(0x0006_6000);
    let mut split = scene(vec![draw([0.0, 1.0, 0.0, 1.0])]);
    split.target.as_mut().expect("target").data_addr = 0x2000;
    split.depth_addr = 0x6000;
    split.stencil_addr = 0x7000;
    split.depth_load_addr = 0x4000;
    split.zls_control = 0x0006_6000 | 0x6;
    let chain = vec![writer, split];
    let proven = proven_chain(&mut renderer, &device, &chain, 65536);
    let mut guest = GuestRecorder::open().expect("guest opens");
    let ours = guest
        .execute_chain(&chain, CLEAR, 65536)
        .expect("split chain");
    assert_same_depth(&ours, &proven, "split aux tail");
    let before = summary_count(&guest.summary(), "barriers");
    let ours = guest
        .execute_chain(&chain, CLEAR, 65536)
        .expect("split chain steady");
    assert_same_depth(&ours, &proven, "split aux tail steady");
    let split_barriers = summary_count(&guest.summary(), "barriers") - before;
    eprintln!("split aux tail barriers a chain: {split_barriers}");
    assert_eq!(split_barriers, 7, "split aux tail barrier count");
}

/// Speed shape, run explicitly: one chain owing a
/// depth writeback in its first pass and presenting a
/// large final, through the refounded guest path held
/// across the frame and finished, the same chain
/// synchronous, and the proven chain, reused instances.
/// Prices this slice on lavapipe only; the guest speed
/// gate stays blocked until the phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_depth_chain_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let store = strip_scene(0x0006_6000);
    let mut final_pass = scene(vec![draw([0.0, 0.0, 1.0, 1.0])]);
    {
        let target = final_pass.target.as_mut().expect("target");
        target.data_addr = 0xc000;
        target.width = 16;
        target.height = 8;
        target.stride_px = 16;
        final_pass.draws[0].viewport = [8.0, 8.0, 4.0, -4.0, 0.5, 0.5];
        final_pass.draws[0].gxp.as_mut().expect("gxp").viewport = [8.0, 8.0, 4.0, -4.0, 0.5, 0.5];
    }
    let chain = vec![store, final_pass];
    let rounds = 200;

    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let pending = guest.submit_chain(&chain, CLEAR, 32).expect("submit");
        assert!(pending.deferrable(), "bench chain holds");
        let ours = guest.finish_chain(pending, true).expect("finish");
        assert_eq!(ours[0].depth_writeback.len(), 1);
    }
    let deferred = start.elapsed();

    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let ours = guest.execute_chain(&chain, CLEAR, 32).expect("sync");
        assert_eq!(ours[0].depth_writeback.len(), 1);
    }
    let sync = start.elapsed();

    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let proven = proven_chain(&mut renderer, &device, &chain, 32);
        assert_eq!(proven[0].depth_writeback.len(), 1);
    }
    let proven = start.elapsed();

    eprintln!(
        "depth chain bench ({rounds} rounds): refounded deferred {:?} ({:?}/chain), \
         refounded sync {:?} ({:?}/chain), proven {:?} ({:?}/chain)",
        deferred,
        deferred / rounds,
        sync,
        sync / rounds,
        proven,
        proven / rounds,
    );
    eprintln!("{}", guest.summary());
}
