//! Guest memory and store windows on a real device,
//! written from zero for the refounded renderer: a
//! program loading guest memory in either stage binds
//! its window block beside the SA bank, a storing
//! fragment refuses whole by name, and a window over an
//! earlier retained colour surface fills from that
//! surface's image instead of the stale captured bytes,
//! each compared against the proven renderer on
//! lavapipe, pixel for pixel where it draws (the fill
//! against the proven chain, where its fill stands) and
//! family for family where it refuses. Skips where no
//! Vulkan device opens, unless `VITARS_REQUIRE_VULKAN`
//! requires one.

use std::sync::Arc;

use super::tests::{at_addr, eligible};
use super::*;
use crate::vulkan::oracle_fixtures::{
    draw, knob_read_lock, mem_fragment_program, mem_vertex_program, open_device, scene,
};
use crate::vulkan::{Device, GxmChainOutcome, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::GxmDraw;

fn proven_outcome(device: &Device, shape: &RenderScene, clear: [f32; 4]) -> GxmSceneOutcome {
    let mut renderer = GxmSceneRenderer::new(device);
    renderer
        .draw_scene(device, shape, clear)
        .expect("window proven outcome")
}

/// The window bytes both oracle programs load: one green
/// vec4 at the window base, zeroes past it, so the drawn
/// colour proves the load landed and a zero block (the
/// clear, or black) cannot pass for it.
fn window_bytes() -> Arc<[u8]> {
    let mut bytes = vec![0u8; 64];
    for (at, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        bytes[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes.into()
}

fn vertex_window(addr: u32) -> GxmDraw {
    let mut shape = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    let gxp = shape.gxp.as_mut().expect("gxp");
    gxp.vprog = mem_vertex_program().into();
    gxp.mem_windows = vec![(addr, window_bytes())];
    shape
}

fn fragment_window(addr: u32) -> GxmDraw {
    let mut shape = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    let gxp = shape.gxp.as_mut().expect("gxp");
    gxp.fprog = mem_fragment_program().into();
    gxp.frag_mem_windows = vec![(addr, window_bytes())];
    shape
}

/// A window reader whose captured bytes are zeroes: only
/// a fill from the retained surface can paint it, so a
/// stale capture binding black cannot pass.
fn zero_vertex_window(addr: u32) -> GxmDraw {
    let mut shape = vertex_window(addr);
    shape.gxp.as_mut().expect("gxp").mem_windows = vec![(addr, vec![0u8; 64].into())];
    shape
}

fn zero_fragment_window(addr: u32) -> GxmDraw {
    let mut shape = fragment_window(addr);
    shape.gxp.as_mut().expect("gxp").frag_mem_windows = vec![(addr, vec![0u8; 64].into())];
    shape
}

/// The fixture draw's own depth state restored: the
/// proven chain materialises its targets for that shape,
/// and the guest recorder spells it whole too.
fn plain(mut shape: GxmDraw) -> GxmDraw {
    let gxp = shape.gxp.as_mut().expect("gxp");
    gxp.depth_write = true;
    gxp.depth_func = 3 << 22;
    shape
}

/// The proven chain's targets, in submission order: the
/// spelling whose window fill stands. The writeback
/// threshold stands past every target here, so the final
/// picture crosses by readback instead of presenting
/// from its retained image with no bytes to compare.
fn proven_chain(device: &Device, shapes: &[RenderScene], clear: [f32; 4]) -> Vec<Vec<u8>> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_chain(device, shapes, clear, 4096)
        .expect("window fill chain")
    {
        GxmChainOutcome::Drawn(targets) => targets
            .into_iter()
            .map(|target| target.rgba.to_vec())
            .collect(),
        GxmChainOutcome::Ineligible(reason) => {
            panic!("window fill chain proven refused: {}", reason.as_str())
        }
    }
}

#[test]
fn memory_windows_record_pixel_exact_against_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // Each stage alone, both stages in one draw, and two
    // window draws in one scene: the block binds beside
    // each SA bank and the load decides the colour.
    let mut both = vertex_window(0x8000);
    {
        let gxp = both.gxp.as_mut().expect("gxp");
        gxp.fprog = mem_fragment_program().into();
        gxp.frag_mem_windows = vec![(0x9000, window_bytes())];
    }
    let shapes: Vec<(&str, RenderScene)> = vec![
        ("vertex window", scene(vec![vertex_window(0x8000)])),
        ("fragment window", scene(vec![fragment_window(0x9000)])),
        ("both stages", scene(vec![both])),
        (
            "two window draws",
            scene(vec![vertex_window(0x8000), fragment_window(0x9000)]),
        ),
    ];
    for (at, (name, shape)) in shapes.into_iter().enumerate() {
        let shape = at_addr(shape, 0x1000 + at as u32 * 0x1000);
        let proven = match proven_outcome(&device, &shape, clear) {
            GxmSceneOutcome::Drawn(pixels) => pixels,
            GxmSceneOutcome::Ineligible(reason) => {
                panic!("{name} proven refused: {}", reason.as_str())
            }
        };
        let recorded = guest
            .execute_scene(&shape, clear)
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        assert_eq!(recorded, proven, "{name} pixels");
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), 4);
    assert_eq!(guest.scenes_refused(), 0);
    eprintln!("{}", guest.summary());
}

#[test]
fn window_refusals_name_the_same_family_as_the_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // A window over the scene's own target: the GPU holds
    // those pixels, no fill supplies a pass in flight,
    // and both renderers refuse the memory-window family.
    let own = at_addr(scene(vec![vertex_window(0x1000)]), 0x1000);
    // A declared window the capture did not carry.
    let mut missing = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    missing.gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
    let missing = at_addr(scene(vec![missing]), 0x2000);
    // A captured store window: no mirror on either path.
    let mut store = eligible(draw([1.0, 0.0, 0.0, 1.0]));
    store.gxp.as_mut().expect("gxp").frag_store_windows = vec![(0xA000, window_bytes())];
    let store = at_addr(scene(vec![store]), 0x3000);

    for (name, shape, family) in [
        ("own target", own, IneligibleReason::MemoryWindow),
        ("missing capture", missing, IneligibleReason::MemoryWindow),
        ("store window", store, IneligibleReason::StoreWindow),
    ] {
        match proven_outcome(&device, &shape, clear) {
            GxmSceneOutcome::Ineligible(reason) => {
                assert_eq!(reason, family, "{name} proven family")
            }
            GxmSceneOutcome::Drawn(_) => panic!("{name} proven drew"),
        }
        match guest.execute_scene(&shape, clear) {
            Err(GuestError::Refused { reason, .. }) => {
                assert_eq!(reason, family, "{name} refounded family")
            }
            other => panic!("{name} refounded verdict: {other:?}"),
        }
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }
    assert_eq!(guest.scenes_recorded(), 0);
    assert_eq!(guest.scenes_refused(), 3);
}

#[test]
fn a_window_over_a_retained_surface_fills_from_its_image() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Texel bytes [0, 0, 128, 63] are f32 1.0
    // little-endian, so a filled window paints white
    // where the captured zeroes paint black.
    let one = [0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0];

    // Each stage's window over the retained surface,
    // against the proven chain's fill pixel for pixel.
    for (name, reader) in [
        ("fragment fill", plain(zero_fragment_window(0x1000))),
        ("vertex fill", plain(zero_vertex_window(0x1000))),
    ] {
        let writer = scene(vec![draw(one)]);
        let reader = at_addr(scene(vec![reader]), 0x3000);
        let proven = proven_chain(&device, &[writer.clone(), reader.clone()], clear);
        let mut guest = GuestRecorder::open().expect("guest opens");
        guest
            .execute_scene(&writer, clear)
            .expect("retained writer");
        let recorded = guest
            .execute_scene(&reader, clear)
            .unwrap_or_else(|why| panic!("{name} records: {why:?}"));
        assert_eq!(recorded, proven[1], "{name} pixels");
        assert!(
            recorded.chunks_exact(4).all(|t| t == [255, 255, 255, 255]),
            "{name} fills white"
        );
        assert_eq!(guest.frames_held(), 0, "{name} slot released");
    }

    // Composite: a 1x1 black writer over the first texel
    // wins that lane alone, record order deciding.
    let writer = at_addr(scene(vec![draw(one)]), 0x1000);
    let mut black = at_addr(scene(vec![draw([0.0, 0.0, 0.0, 0.0])]), 0x1000);
    {
        let target = black.target.as_mut().expect("target");
        target.width = 1;
        target.height = 1;
        target.stride_px = 1;
    }
    let reader = at_addr(scene(vec![plain(zero_fragment_window(0x1000))]), 0x3000);
    let proven = proven_chain(
        &device,
        &[writer.clone(), black.clone(), reader.clone()],
        clear,
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_scene(&writer, clear).expect("writer");
    guest.execute_scene(&black, clear).expect("black writer");
    let recorded = guest
        .execute_scene(&reader, clear)
        .expect("composite reader");
    assert_eq!(recorded, proven[2], "composite pixels");
    assert!(
        recorded.chunks_exact(4).all(|t| t == [0, 255, 255, 255]),
        "composite latest writer wins"
    );

    // A multisampled writer whose resolve the window
    // reads, and a second reader scene filling again
    // from the same standing surface.
    let mut msaa = at_addr(scene(vec![draw(one)]), 0x1000);
    {
        let target = msaa.target.as_mut().expect("target");
        target.multisample = 2;
        target.msaa_downscale = true;
    }
    let proven = proven_chain(&device, &[msaa.clone(), reader.clone()], clear);
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_scene(&msaa, clear).expect("msaa writer");
    for round in 0..2 {
        let recorded = guest
            .execute_scene(&reader, clear)
            .unwrap_or_else(|why| panic!("msaa reader {round}: {why:?}"));
        assert_eq!(recorded, proven[1], "msaa fill pixels round {round}");
    }
    eprintln!("{}", guest.summary());
}

#[test]
fn a_window_over_retained_depth_or_splitting_a_texel_refuses_by_name() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let one = [0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0];

    // A texel-splitting window over the retained surface:
    // no copy spells it whole, both renderers refuse the
    // memory-window family (the proven as a chain).
    let writer = at_addr(scene(vec![eligible(draw(one))]), 0x1000);
    let reader = at_addr(scene(vec![zero_fragment_window(0x1002)]), 0x4000);
    let mut renderer = GxmSceneRenderer::new(&device);
    assert_eq!(
        renderer
            .draw_chain(&device, &[writer.clone(), reader.clone()], clear, 16)
            .expect("splitting chain"),
        GxmChainOutcome::Ineligible(IneligibleReason::MemoryWindow),
        "splitting window proven family"
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_scene(&writer, clear).expect("writer");
    match guest.execute_scene(&reader, clear) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::MemoryWindow, "splitting family")
        }
        other => panic!("splitting verdict: {other:?}"),
    }

    // A window over an earlier retained depth plane: no
    // colour copy spells those bytes, so it refuses by
    // name rather than binding stale captured bytes.
    let mut store = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x2000);
    store.depth_addr = 0x6000;
    store.zls_control = 0x4;
    let reader = at_addr(scene(vec![zero_vertex_window(0x6000)]), 0x4000);
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_scene(&store, clear).expect("depth store");
    match guest.execute_scene(&reader, clear) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(
                reason,
                IneligibleReason::MemoryWindow,
                "depth window family"
            )
        }
        other => panic!("depth window verdict: {other:?}"),
    }
    assert_eq!(guest.frames_held(), 0, "slot released");
}

/// The window-fill bench: a writer retained, then a
/// fragment window over it filling from its image, old
/// (the proven chain) against new (the guest sequence)
/// on lavapipe only, labelled as such.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_guest_window_fill_against_proven() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    let one = [0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0];
    let writer = at_addr(scene(vec![draw(one)]), 0x1000);
    let reader = at_addr(scene(vec![plain(zero_fragment_window(0x1000))]), 0x3000);
    let mut guest = GuestRecorder::open().expect("guest opens");
    guest.execute_scene(&writer, clear).expect("warmup writer");
    guest.execute_scene(&reader, clear).expect("warmup reader");
    let rounds = 100;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        guest.execute_scene(&writer, clear).expect("bench writer");
        guest.execute_scene(&reader, clear).expect("bench reader");
    }
    let guest_elapsed = start.elapsed();
    let mut renderer = GxmSceneRenderer::new(&device);
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        renderer
            .draw_chain(&device, &[writer.clone(), reader.clone()], clear, 4096)
            .expect("bench proven fill chain");
    }
    let proven_elapsed = start.elapsed();
    eprintln!(
        "guest window fill x{rounds} (lavapipe only): refounded {:?} ({:?}/pair), \
         proven chain {:?} ({:?}/pair); {}",
        guest_elapsed,
        guest_elapsed / rounds,
        proven_elapsed,
        proven_elapsed / rounds,
        guest.summary()
    );
}

/// Window blocks and lists stand in pooled shells
/// whole: a draw declaring memory windows in both
/// stages over a retained surface plans its packed
/// blocks, their placements, its retained-surface
/// fills and the captured fills planning gathers in
/// shells a finished pass returned, so the same shape
/// again reserves nothing beside the shells it
/// reuses, as the reference shape copies its uniforms
/// through standing ring buffers instead of gathering
/// a heap block a draw afresh. A changed writer over
/// the reused shells spells no stale fill whole,
/// pixels stand exact against the proven chain either
/// way, and a texel-splitting window refuses by the
/// same name beside them with no new allocation.
#[test]
fn window_blocks_and_lists_stand_in_pooled_shells_across_passes() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let clear = [0.0, 0.0, 0.0, 1.0];
    // Texel bytes [0, 0, 128, 63] are f32 1.0 and
    // [0, 0, 0, 63] are f32 0.5 little-endian, so the
    // filled window paints white, then grey.
    let rounds = [
        [0.0, 0.0, 128.0 / 255.0, 63.0 / 255.0],
        [0.0, 0.0, 0.0, 63.0 / 255.0],
    ];
    let mut both = zero_vertex_window(0x1000);
    {
        let gxp = both.gxp.as_mut().expect("gxp");
        gxp.fprog = mem_fragment_program().into();
        gxp.frag_mem_windows = vec![(0x1000, vec![0u8; 64].into())];
    }
    let reader = at_addr(
        scene((0..16).map(|_| plain(both.clone())).collect()),
        0x3000,
    );
    let mut guest = GuestRecorder::open().expect("guest opens");
    for (round, colour) in rounds.into_iter().enumerate() {
        let writer = scene(vec![draw(colour)]);
        let proven = proven_chain(&device, &[writer.clone(), reader.clone()], clear);
        guest
            .execute_scene(&writer, clear)
            .unwrap_or_else(|why| panic!("window shell writer {round}: {why:?}"));
        let recorded = guest
            .execute_scene(&reader, clear)
            .unwrap_or_else(|why| panic!("window shell reader {round}: {why:?}"));
        assert_eq!(recorded, proven[1], "window shell pixels round {round}");
        assert_eq!(guest.frames_held(), 0, "window shell slot round {round}");
    }
    let count = |summary: &str, name: &str| -> u64 {
        summary
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name))
            .unwrap_or_else(|| panic!("summary count {name}: {summary}"))
            .parse()
            .expect("summary count number")
    };
    let summary = guest.summary();
    // One round's shells whole, the second reusing
    // every one: a fill list a draw, a packed block
    // and its placements a stage a draw, and the one
    // captured outer and inner list and the surface,
    // key and copy scratches planning returns beside
    // each stage whole.
    assert_eq!(
        count(&summary, "window_list_allocs="),
        16 + 32 + 32 + 5,
        "window lists reserve once a pass shape: {summary}"
    );
    assert_eq!(
        count(&summary, "window_list_bytes="),
        (16 * 4 * std::mem::size_of::<GuestWindowFill>()
            + 32 * 80
            + 32 * std::mem::size_of::<(u64, u64)>()
            + std::mem::size_of::<Vec<(ColourKey, super::super::guest_window::FillCopy)>>()
            + std::mem::size_of::<(ColourKey, super::super::guest_window::FillCopy)>()
            + 4 * std::mem::size_of::<super::super::guest_window::FillSurface>()
            + 4 * std::mem::size_of::<ColourKey>()
            + 4 * std::mem::size_of::<super::super::guest_window::FillCopy>()) as u64,
        "window list capacity bytes exact: {summary}"
    );
    assert_eq!(
        count(&summary, "window_list_reused="),
        458,
        "the second pass reuses every window shell: {summary}"
    );

    // A texel-splitting window over the retained
    // surface refuses by the same name over the
    // standing shells, reserving nothing beside them.
    let splitting = at_addr(scene(vec![zero_fragment_window(0x1002)]), 0x4000);
    match guest.execute_scene(&splitting, clear) {
        Err(GuestError::Refused { reason, .. }) => {
            assert_eq!(reason, IneligibleReason::MemoryWindow, "splitting family")
        }
        other => panic!("splitting verdict: {other:?}"),
    }
    let summary = guest.summary();
    assert_eq!(
        count(&summary, "window_list_allocs="),
        16 + 32 + 32 + 5,
        "the refusal reserves no window list beside the shells: {summary}"
    );
}
