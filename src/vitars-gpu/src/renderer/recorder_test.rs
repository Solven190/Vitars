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
