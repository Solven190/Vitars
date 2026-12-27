//! Guest scene chains on a real device, written from
//! zero for the refounded renderer: passes in submission
//! order composing onto retained targets, sampling an
//! earlier target exact, handing depth off, skipping
//! exact empty passes and refusing whole where the
//! proven chain refuses, compared target for target
//! against the proven chain. Skips where no Vulkan
//! device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one.

use super::*;
use crate::vulkan::oracle_fixtures::{
    draw, knob_read_lock, open_device, scene, textured_draw, vertices_at,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmChainTarget, GxmSceneRenderer};
use vitars_platform::gpu::{GxmDraw, Texels};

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

fn blended(colour: [f32; 4]) -> GxmDraw {
    let mut draw = eligible(draw(colour));
    // Src-over: colour src alpha over one-minus-src-alpha.
    draw.gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 4, 5, 1, 5];
    draw
}

fn proven_chain(
    renderer: &mut GxmSceneRenderer,
    device: &Device,
    chain: &[RenderScene],
    clear: [f32; 4],
    cap: u32,
) -> GxmChainOutcome {
    renderer
        .draw_chain(device, chain, clear, cap)
        .expect("proven chain")
}

/// The refounded targets against the proven ones whole:
/// every named field and byte, the final GPU image and
/// depth writeback planes aside, which are later slices.
fn assert_same_targets(ours: &[GuestChainTarget], proven: &[GxmChainTarget], what: &str) {
    assert_eq!(ours.len(), proven.len(), "{what} target count");
    for (ours, proven) in ours.iter().zip(proven) {
        assert_eq!(ours.data_addr, proven.data_addr, "{what} addr");
        assert_eq!(
            (ours.width, ours.height, ours.stride_px),
            (proven.width, proven.height, proven.stride_px),
            "{what} extent"
        );
        assert_eq!(
            (ours.format, ours.gamma, ours.raw_msaa),
            (proven.format, proven.gamma, proven.raw_msaa),
            "{what} kind"
        );
        if proven.rgba.is_empty()
            && let Some(image) = proven.final_image
        {
            // The proven chain presents its final GPU
            // image and drops the readback; ours names
            // the bytes until present lands. The picture
            // itself compares where a later pass samples
            // it or a writeback names it.
            assert_eq!(
                (image.width, image.height),
                (ours.width, ours.height),
                "{what} final image extent"
            );
            assert!(!ours.rgba.is_empty(), "{what} final bytes named");
        } else {
            assert_eq!(ours.rgba.as_slice(), &*proven.rgba, "{what} bytes");
        }
    }
}

fn drawn(outcome: GxmChainOutcome) -> Vec<GxmChainTarget> {
    match outcome {
        GxmChainOutcome::Drawn(targets) => targets,
        GxmChainOutcome::Ineligible(reason) => {
            panic!("proven chain refused: {}", reason.as_str())
        }
    }
}

#[test]
fn chains_compose_sample_and_name_their_targets() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];

    // Compose: red stands, half blue blends over the
    // retained picture in the second pass. The first
    // entry names no bytes at this cap; the final does.
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        at_addr(scene(vec![blended([0.0, 0.0, 1.0, 0.5])]), 0x1000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("compose");
    assert_same_targets(&ours, &proven, "compose");
    assert!(ours[0].rgba.is_empty(), "intermediate bytes unnamed");
    assert!(!ours[1].rgba.is_empty(), "final bytes named");

    // Sample an earlier target exact: the texture names
    // the red surface at its address and extent, and its
    // captured bytes are stale green that must not paint.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
    }
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("sample");
    assert_same_targets(&ours, &proven, "sample earlier");
    assert!(
        ours[1].rgba.chunks_exact(4).all(|texel| texel == [255, 0, 0, 255]),
        "retained red paints, not stale green"
    );

    // An intermediate image clears transparent black,
    // not to the chain clear: half red over nothing,
    // sampled by the final pass, keeps its half alpha.
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0xc000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready([0, 255, 0, 255].repeat(32));
    }
    let chain = vec![
        at_addr(scene(vec![blended([1.0, 0.0, 0.0, 0.5])]), 0xc000),
        at_addr(scene(vec![sample]), 0x10000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("intermediate");
    assert_same_targets(&ours, &proven, "intermediate clear");

    // A small latest target names its bytes for the
    // writeback beside the final pass.
    let mut small = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x14000);
    {
        let target = small.target.as_mut().expect("target");
        target.width = 4;
        target.height = 2;
        target.stride_px = 4;
    }
    let chain = vec![
        small,
        at_addr(scene(vec![eligible(draw([0.0, 0.0, 1.0, 1.0]))]), 0x18000),
    ];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 16));
    let ours = guest.execute_chain(&chain, clear, 16).expect("small");
    assert_same_targets(&ours, &proven, "small writeback");
    assert_eq!(ours[0].rgba.len(), 4 * 2 * 4, "small bytes named");
    assert_eq!(guest.chains_recorded(), 4);
    assert_eq!(guest.chains_refused(), 0);
    eprintln!("{}", guest.summary());
}

#[test]
fn chains_skip_exact_empty_passes_and_refuse_inexact_ones() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
    let red = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000);
    let empty_same = at_addr(scene(vec![]), 0x1000);
    let empty_unnamed = at_addr(scene(vec![]), 0);
    let mut no_effective = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x1000);
    no_effective.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .index_count = 0;
    for (what, chain) in [
        ("empty before", vec![empty_same.clone(), red.clone()]),
        ("empty after", vec![red.clone(), empty_same.clone()]),
        (
            "empty unnamed after",
            vec![red.clone(), empty_same.clone(), empty_unnamed.clone()],
        ),
        ("no effective draw", vec![red.clone(), no_effective.clone()]),
    ] {
        let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
        let ours = guest.execute_chain(&chain, clear, 64).expect(what);
        assert_same_targets(&ours, &proven, what);
        assert_eq!(ours.len(), 1, "{what} returns the drawn pass alone");
    }

    // Inexact skips refuse whole under the chain family
    // on both renderers: an empty pass naming another
    // surface, one carrying a depth store, a drawn pass
    // naming no address, and a chain drawing nothing.
    let empty_other = at_addr(scene(vec![]), 0x3000);
    let mut storing_skip = no_effective.clone();
    storing_skip.depth_addr = 0x9000;
    storing_skip.zls_control = 0x4;
    let unnamed_drawn = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0);
    for (what, chain) in [
        ("empty other", vec![red.clone(), empty_other]),
        ("storing skip", vec![red.clone(), storing_skip]),
        ("unnamed drawn", vec![red.clone(), unnamed_drawn]),
        ("all empty", vec![empty_same.clone()]),
        ("no passes", Vec::new()),
    ] {
        assert_eq!(
            proven_chain(&mut renderer, &device, &chain, clear, 64),
            GxmChainOutcome::Ineligible(IneligibleReason::ChainShape),
            "{what} proven"
        );
        assert!(
            matches!(
                guest.execute_chain(&chain, clear, 64),
                Err(GuestError::Refused {
                    reason: IneligibleReason::ChainShape,
                    ..
                })
            ),
            "{what} refounded"
        );
    }
    assert_eq!(guest.chains_refused(), 5);
}

#[test]
fn a_refused_chain_leaves_nothing_standing() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 1.0, 1.0];

    // Red records, then a pass both renderers refuse by
    // name: the chain hands nothing back on either.
    let mut unknown = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x4000);
    unknown.target.as_mut().expect("target").multisample = 3;
    unknown.target.as_mut().expect("target").msaa_downscale = true;
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x1000),
        unknown,
    ];
    assert_eq!(
        proven_chain(&mut renderer, &device, &chain, clear, 64),
        GxmChainOutcome::Ineligible(IneligibleReason::TargetMsaa),
        "proven refused chain"
    );
    assert!(
        matches!(
            guest.execute_chain(&chain, clear, 64),
            Err(GuestError::Refused {
                reason: IneligibleReason::TargetMsaa,
                ..
            })
        ),
        "refounded refused chain"
    );

    // Half green over the same target next: the red the
    // refused chain recorded stands on neither renderer,
    // so the blend lands on the clear alone.
    let chain = vec![at_addr(scene(vec![blended([0.0, 1.0, 0.0, 0.5])]), 0x1000)];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("after refusal");
    assert_same_targets(&ours, &proven, "after refusal");
}

#[test]
fn depth_hands_off_inside_a_chain() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut renderer = GxmSceneRenderer::new(&device);
    let clear = [0.0, 0.0, 0.0, 1.0];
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
    // Near green stores its depth; far red loads it in
    // the next pass and is occluded whole.
    let mut store = at_addr(scene(vec![at_depth([0.0, 1.0, 0.0, 1.0], -1.0)]), 0x1000);
    store.depth_addr = 0x4000;
    store.zls_control = 0x4;
    let mut load = at_addr(scene(vec![at_depth([1.0, 0.0, 0.0, 1.0], 1.0)]), 0x8000);
    load.depth_addr = 0x4000;
    load.zls_control = 0x2;
    let chain = vec![store, load];
    let proven = drawn(proven_chain(&mut renderer, &device, &chain, clear, 64));
    let ours = guest.execute_chain(&chain, clear, 64).expect("depth chain");
    assert_same_targets(&ours, &proven, "depth hand-off");
    assert!(
        ours[1].rgba.chunks_exact(4).all(|texel| texel == [0, 0, 0, 255]),
        "far draw occluded by the stored depth"
    );
}

#[test]
fn inexact_and_own_target_samples_refuse_named() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];
    let writer = at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000);
    guest
        .execute_chain(std::slice::from_ref(&writer), clear, 64)
        .expect("writer");

    // A texture meeting the retained surface at another
    // extent, and one naming the scene's own target:
    // both read pixels no upload spells, and refuse
    // whole named where the overlay and self-window
    // servings still stand owed.
    let sample_at = |addr: u32, width: u32, height: u32| {
        let mut sample = eligible(textured_draw(2, 0.25, 0.75));
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = addr;
        tex.width = width;
        tex.height = height;
        tex.row_bytes = width * 4;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; (width * height * 4) as usize]);
        sample
    };
    let inexact = vec![at_addr(scene(vec![sample_at(0x4000, 4, 4)]), 0x8000)];
    assert!(matches!(
        guest.execute_chain(&inexact, clear, 64),
        Err(GuestError::Unsupported(
            "texture meets a retained surface inexactly"
        ))
    ));
    let own = vec![at_addr(scene(vec![sample_at(0x4000, 8, 4)]), 0x4000)];
    assert!(matches!(
        guest.execute_chain(&own, clear, 64),
        Err(GuestError::Unsupported(
            "texture samples the scene's own target"
        ))
    ));
    let _ = device;
}

/// Speed shape, run explicitly: one two-pass chain -
/// write a target, sample it exact into the final pass -
/// through the refounded guest path and the proven
/// chain on this host, reused instances. Prices this
/// slice on lavapipe only; the guest speed gate stays
/// blocked until the phone measures it.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_chain_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let mut sample = eligible(textured_draw(2, 0.25, 0.75));
    {
        let tex =
            &mut std::sync::Arc::make_mut(&mut sample.gxp.as_mut().expect("gxp").textures)[0].tex;
        tex.data_addr = 0x4000;
        tex.width = 8;
        tex.height = 4;
        tex.row_bytes = 32;
        tex.base_format = 0x0c;
        tex.guest_bytes_unwritten = true;
        tex.rgba = Texels::ready(vec![0u8; 8 * 4 * 4]);
    }
    let chain = vec![
        at_addr(scene(vec![eligible(draw([1.0, 0.0, 0.0, 1.0]))]), 0x4000),
        at_addr(scene(vec![sample]), 0x8000),
    ];
    guest.execute_chain(&chain, [0.0; 4], 16).expect("warmup");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_chain(&chain, [0.0; 4], 16).expect("bench guest");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    renderer
        .draw_chain(&device, &chain, [0.0; 4], 16)
        .expect("warmup proven");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_chain(&device, &chain, [0.0; 4], 16)
            .expect("bench proven");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest chain x{rounds} (lavapipe only): refounded {:?} ({:?}/chain), \
         proven {:?} ({:?}/chain); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}
