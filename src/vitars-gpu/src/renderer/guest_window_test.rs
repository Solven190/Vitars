//! Guest memory and store windows on a real device,
//! written from zero for the refounded renderer: a
//! program loading guest memory in either stage binds
//! its window block beside the SA bank, and a storing
//! fragment refuses whole by name, each compared against
//! the proven renderer on lavapipe, pixel for pixel where
//! it draws and family for family where it refuses. A
//! window over an earlier retained surface is this
//! slice's named boundary: the proven fill draws, the
//! refounded path refuses the shape rather than binding
//! stale captured bytes, and the test pins exactly that
//! until the fill lands. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one.

use std::sync::Arc;

use super::*;
use crate::vulkan::oracle_fixtures::{
    draw, knob_read_lock, mem_fragment_program, mem_vertex_program, open_device, scene,
};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::GxmDraw;

fn proven_outcome(device: &Device, shape: &RenderScene, clear: [f32; 4]) -> GxmSceneOutcome {
    let mut renderer = GxmSceneRenderer::new(device);
    renderer
        .draw_scene(device, shape, clear)
        .expect("window proven outcome")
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
fn a_window_over_a_retained_surface_is_the_named_boundary() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut guest = GuestRecorder::open().expect("guest opens");
    let clear = [0.0, 0.0, 0.0, 1.0];

    // One scene retained at 0x1000, then a window naming
    // that range from a scene targeting elsewhere: the
    // proven renderer fills the window from the retained
    // image and draws; the fill is a later slice here, so
    // the refounded path refuses the shape by its
    // boundary name rather than reading captured bytes
    // the guest surface has overwritten.
    let first = at_addr(scene(vec![eligible(draw([0.0, 1.0, 0.0, 1.0]))]), 0x1000);
    guest.execute_scene(&first, clear).expect("retained scene");
    let reader = at_addr(scene(vec![vertex_window(0x1000)]), 0x4000);
    match proven_outcome(&device, &reader, clear) {
        GxmSceneOutcome::Drawn(_) => {}
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("retained window proven refused: {}", reason.as_str())
        }
    }
    match guest.execute_scene(&reader, clear) {
        Err(GuestError::Unsupported(what)) => {
            assert_eq!(what, "memory window over a retained surface fill")
        }
        other => panic!("retained window verdict: {other:?}"),
    }
}
