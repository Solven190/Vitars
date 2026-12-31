//! The recorder on a real device, written from zero for
//! the refounded renderer: governed plans recorded through
//! the device-owning recorder and compared byte for byte
//! against the proven renderer's picture of the equivalent
//! guest scene. Skips where no Vulkan device opens, unless
//! `VITARS_REQUIRE_VULKAN` requires one (through the oracle
//! fixtures' shared open), so a gate run never reads green
//! on a host that drew nothing.

use super::*;
use crate::vulkan::oracle_fixtures::{draw, knob_read_lock, open_device, scene, textured_draw};
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};
use vitars_platform::gpu::RenderScene;

fn proven_pixels(device: &Device, scene: &RenderScene, clear: [f32; 4]) -> Vec<u8> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, scene, clear)
        .expect("recorder proven pixels")
    {
        GxmSceneOutcome::Drawn(pixels) => pixels,
        GxmSceneOutcome::Ineligible(reason) => {
            panic!("recorder pixel shape refused: {}", reason.as_str())
        }
    }
}

fn plan(clear: [f32; 4], draws: Vec<PlanDraw>) -> RecordPlan {
    RecordPlan {
        width: 8,
        height: 4,
        clear,
        draws,
    }
}

#[test]
fn the_default_or_knob_opens_the_recorder() {
    // The proven opt-out and every typo keep the old
    // renderer and open no refounded device at all.
    for value in [Some(""), Some("proven"), Some("Refounded")] {
        assert!(matches!(
            Recorder::open_selected(value),
            Err(RecorderError::NotSelected)
        ));
    }
}

#[test]
fn opening_sets_the_f16_arm_from_the_decision() {
    let _lock = knob_read_lock();
    let Ok(recorder) = Recorder::open() else {
        return;
    };
    // The emission arm the linker spells from is the
    // opened device's own float16 answer, set at open
    // before any program links: on a device offering
    // the feature the native narrowing stands, never
    // the portable arithmetic the 1.0 floor forced.
    assert_eq!(
        vitars_shader::wgsl::native_f16(),
        recorder.decision().features.shader_float16,
        "f16 arm follows the device decision"
    );
    eprintln!(
        "shader_float16={}",
        recorder.decision().features.shader_float16
    );
}

#[test]
fn refused_plans_name_their_condition() {
    let limit = 8192;
    assert_eq!(judge_plan(&plan([0.0; 4], vec![]), limit), Ok(()));
    let mut zero = plan([0.0; 4], vec![]);
    zero.width = 0;
    assert_eq!(judge_plan(&zero, limit), Err(PlanRefusal::Extent));
    let mut past = plan([0.0; 4], vec![]);
    past.height = limit + 1;
    assert_eq!(judge_plan(&past, limit), Err(PlanRefusal::Extent));
    assert_eq!(
        judge_plan(&plan([f32::NAN, 0.0, 0.0, 1.0], vec![]), limit),
        Err(PlanRefusal::NonFinite)
    );
    let short_texels = PlanDraw::TexturedQuad {
        corners: [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
        uvs: [[0.0, 0.5], [1.0, 0.5], [1.0, 0.5], [0.0, 0.5]],
        texel_width: 2,
        texel_height: 1,
        texels: vec![255, 0, 0, 255],
    };
    assert_eq!(
        judge_plan(&plan([0.0; 4], vec![short_texels]), limit),
        Err(PlanRefusal::TexelCount)
    );
    let nan_triangle = PlanDraw::SolidTriangle {
        positions: [[f32::INFINITY, 0.0], [1.0, -1.0], [-1.0, 1.0]],
        colour: [1.0, 0.0, 0.0, 1.0],
    };
    assert_eq!(
        judge_plan(&plan([0.0; 4], vec![nan_triangle]), limit),
        Err(PlanRefusal::NonFinite)
    );
}

#[test]
fn a_framebuffer_extent_stands_inside_the_device_limits() {
    // The floor a device spells: an extent at each
    // limit stands whole, and one past any of them
    // stands no framebuffer however its image and
    // viewport judged beside it.
    let floor = [4096, 4096, 256];
    assert!(framebuffer_stands(4096, 4096, 1, floor));
    assert!(framebuffer_stands(1, 1, 256, floor));
    assert!(!framebuffer_stands(4097, 4096, 1, floor));
    assert!(!framebuffer_stands(4096, 4097, 1, floor));
    assert!(!framebuffer_stands(4096, 4096, 257, floor));
    // An unnamed extent stands nothing, and a limit
    // spelling zero carries no extent whole.
    assert!(!framebuffer_stands(0, 4, 1, floor));
    assert!(!framebuffer_stands(8, 0, 1, floor));
    assert!(!framebuffer_stands(8, 4, 0, floor));
    assert!(!framebuffer_stands(8, 4, 1, [0, 4096, 256]));
}

#[test]
fn clear_triangle_and_textured_quad_pixels_agree_exactly() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut recorder = Recorder::open_selected(Some("refounded")).expect("recorder opens");
    let colour = [0.25, 0.5, 0.75, 1.0];

    // Clear only: the empty guest scene against a plan
    // with no draws.
    let proven = proven_pixels(&device, &scene(vec![]), [1.0, 0.0, 0.0, 1.0]);
    let recorded = recorder
        .execute(&plan([1.0, 0.0, 0.0, 1.0], vec![]))
        .expect("clear records");
    assert_eq!(recorded, proven, "clear-only pixels");

    // Fullscreen solid triangle, same recorder reused:
    // pools, fence and target all recycle.
    let proven = proven_pixels(&device, &scene(vec![draw(colour)]), [0.0, 0.0, 0.0, 1.0]);
    let recorded = recorder
        .execute(&plan(
            [0.0, 0.0, 0.0, 1.0],
            vec![PlanDraw::SolidTriangle {
                positions: [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]],
                colour,
            }],
        ))
        .expect("triangle records");
    assert_eq!(recorded, proven, "fullscreen triangle pixels");

    // Textured quad: the proven fullscreen textured draw
    // (2x1 red/green, uv across) against the same quad
    // through the recorder's upload, descriptor and
    // sampler. Corners stand in framebuffer clip space,
    // top-left first, matching the guest picture's rows.
    let proven = proven_pixels(
        &device,
        &scene(vec![textured_draw(2, 0.0, 1.0)]),
        [0.0, 0.0, 1.0, 1.0],
    );
    let recorded = recorder
        .execute(&plan(
            [0.0, 0.0, 1.0, 1.0],
            vec![PlanDraw::TexturedQuad {
                corners: [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                uvs: [[0.0, 0.5], [1.0, 0.5], [1.0, 0.5], [0.0, 0.5]],
                texel_width: 2,
                texel_height: 1,
                texels: vec![255, 0, 0, 255, 0, 255, 0, 255],
            }],
        ))
        .expect("textured quad records");
    assert_eq!(recorded, proven, "textured quad pixels");

    // A refused plan after real work records nothing and
    // the recorder still executes the next plan whole.
    let mut refused = plan([0.0; 4], vec![]);
    refused.width = 0;
    assert!(matches!(
        recorder.execute(&refused),
        Err(RecorderError::Refused(PlanRefusal::Extent))
    ));
    let recorded = recorder
        .execute(&plan([0.0, 1.0, 0.0, 1.0], vec![]))
        .expect("recorder survives refusal");
    assert_eq!(
        recorded,
        proven_pixels(&device, &scene(vec![]), [0.0, 1.0, 0.0, 1.0])
    );

    assert_eq!(recorder.scenes_executed(), 4);
    assert_eq!(recorder.draws_executed(), 2);
}

/// Speed shape, run explicitly: record, submit, fence and
/// readback of one clear-plus-triangle plan on this host,
/// reused recorder. Prices this slice only; the guest
/// speed gate stays blocked until guest submission wires.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_record_submit_readback() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut recorder = Recorder::open().expect("recorder opens");
    let shape = plan(
        [0.0, 0.0, 0.0, 1.0],
        vec![PlanDraw::SolidTriangle {
            positions: [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]],
            colour: [0.25, 0.5, 0.75, 1.0],
        }],
    );
    recorder.execute(&shape).expect("warmup");
    let rounds = 200;
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        recorder.execute(&shape).expect("bench scene");
    }
    eprintln!(
        "recorder clear+triangle x{rounds}: {:?} ({:?}/scene)",
        start.elapsed(),
        start.elapsed() / rounds
    );
}

/// Host size classes cover every request, never shrink
/// as the request grows, and waste at most the small
/// request whole or an eighth of a large one: the
/// classes a drifted staging or arena size lands in
/// instead of creating at its exact size each chain.
#[test]
fn host_size_classes_cover_without_waste() {
    for (size, class) in [
        (1, 256),
        (256, 256),
        (257, 512),
        (1000, 1024),
        (65_536, 65_536),
        (65_537, 73_728),
        (1_000_000, 1_048_576),
        (8_294_400, 8_388_608),
        (4 * 1024 * 1024, 4 * 1024 * 1024),
    ] {
        assert_eq!(host_size_class(size), class, "class of {size}");
    }
    let mut previous = 0;
    for size in (1..=8 * 1024 * 1024u64).step_by(997) {
        let class = host_size_class(size);
        assert!(class >= size, "class {class} covers {size}");
        assert!(class >= previous, "classes never shrink at {size}");
        if size > HOST_POOL_SMALL_MAX_BYTES {
            assert!(
                class - size <= size / 8,
                "large waste {} at {size}",
                class - size
            );
        }
        previous = class;
    }
}

/// A drifted host size reuses the retired neighbour
/// whole - same buffer, same standing map, no creation
/// and no new map across writes and reads - where the
/// exact-size pool created anew and every write mapped
/// and unmapped. A different usage never takes it, and
/// a request past the reuse bound creates at its class.
#[test]
fn a_drifted_host_size_reuses_its_standing_map() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut recorder = Recorder::open().expect("recorder opens");
    let usage = vk::BufferUsageFlags::TRANSFER_SRC;
    let held = recorder.take_host_buffer(1000, usage).expect("first take");
    assert_eq!(held.size, 1024, "created at its size class");
    assert_ne!(held.mapped, 0, "standing map taken at creation");
    let (buffer, mapped) = (held.buffer, held.mapped);
    recorder
        .write_host(held.mapped, held.memory, &[7u8; 1000])
        .expect("write through standing map");
    recorder.release_host_buffer(held);
    let (_, created, _, pool_bytes, maps, writes, _) = recorder.guest_host_pool_summary();
    assert_eq!(pool_bytes, 1024, "pool holds the capacity whole");

    // The size drifted down and up inside the bound:
    // both takes stand on the one retired buffer.
    for size in [900, 1024] {
        let held = recorder.take_host_buffer(size, usage).expect("drifted take");
        assert_eq!(held.buffer, buffer, "drifted {size} reuses the buffer");
        assert_eq!(held.mapped, mapped, "drifted {size} keeps the map");
        recorder
            .write_host(held.mapped, held.memory, &vec![9u8; size as usize])
            .expect("rewrite through standing map");
        let read = recorder
            .read_host(held.mapped, held.memory, size as usize)
            .expect("read through standing map");
        assert!(read.iter().all(|&byte| byte == 9), "standing bytes stand");
        recorder.release_host_buffer(held);
    }
    let (_, created_after, reused, _, maps_after, writes_after, reads) =
        recorder.guest_host_pool_summary();
    assert_eq!(created_after, created, "drift created nothing");
    assert_eq!(reused, 2, "both drifted takes reused");
    assert_eq!(maps_after, maps, "writes and reads took no new map");
    assert_eq!(writes_after, writes + 2, "writes counted");
    assert_eq!(reads, 2, "reads counted");

    // Usage stands whole: another usage creates its own
    // even where the capacity would serve.
    let other = recorder
        .take_host_buffer(900, vk::BufferUsageFlags::TRANSFER_DST)
        .expect("other usage take");
    assert_ne!(other.buffer, buffer, "usage never widened");
    recorder.release_host_buffer(other);

    // Past the bound no neighbour serves: a large
    // request creates at its eighth-step class, and a
    // drift inside that class then reuses it.
    let large = recorder
        .take_host_buffer(1_000_000, usage)
        .expect("large take");
    assert_eq!(large.size, 1_048_576, "large class stands");
    let large_buffer = large.buffer;
    recorder.release_host_buffer(large);
    let drifted = recorder
        .take_host_buffer(1_040_000, usage)
        .expect("large drifted take");
    assert_eq!(drifted.buffer, large_buffer, "large drift reuses");
    recorder.release_host_buffer(drifted);
}
