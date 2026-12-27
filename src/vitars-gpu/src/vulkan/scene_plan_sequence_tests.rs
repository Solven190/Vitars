//! Oracle tests for the plan_scene sequencing slice:
//! the order sequencing drives its host in, the
//! refusals that fire before any host step runs, and
//! the shape and draw-state judgements that moved
//! with it. The dual-run harness still compares the
//! drawn and refused scenes whole; these pin the
//! sequencing the harness cannot see, because both
//! its spellings run the same sequence.

use ash::vk;
use vitars_platform::gpu::{RegionClip, RenderScene, RttTarget};

use super::Device;
use super::VulkanError;
use super::oracle_fixtures::{draw, knob_read_lock, open_device, scene};
use super::refusal::IneligibleReason;
use super::scene_gates::{PlanError, PlanResult, refuse};
use super::scene_plan::{ColourStart, PassIntent};
use super::scene_plan_host::{DepthPlanResolution, SceneDrawPlanFacts, ScenePlanHost};
use super::scene_plan_scene::{PlannedScene, SceneAssembly};
use super::scene_plan_sequence::plan_scene_sequence;
use super::scene_plan_shape::{
    TargetSurface, colour_surface_overlaps, depth_only_target, draw_rasterises_in,
    scene_draws_anything, surface_bytes,
};
use super::scene_plan_spares::PlanSpares;
use super::scene_plan_state::{DrawStateScene, DrawStateSceneFacts};
use super::scene_plan_surface::DepthKey;
use super::scene_plan_texture::TextureDedup;
use super::translate::ColourKind;

/// A host that records the order sequencing calls it
/// in and answers each step with the plainest whole
/// success: no self window, no depth hand-off, a null
/// render pass pipelines never plan against here, and
/// draws that plan nothing. A refusal a test arms
/// fires at the step named, so what sequencing does
/// after it - restore, patch, return - is pinned.
#[derive(Default)]
struct RecordingHost {
    calls: Vec<&'static str>,
    spares: PlanSpares,
    mismatch: Option<DepthKey>,
    refuse_draws: bool,
}

impl ScenePlanHost for RecordingHost {
    type DrawStates = Vec<&'static str>;

    fn self_window_reader(
        &self,
        _scene: &RenderScene,
        _target: &RttTarget,
        _samples: u32,
        _colour: ColourKind,
    ) -> bool {
        // The judgement takes &self, as the gate's
        // closure did; recording it needs interior
        // state the real host does not carry, so the
        // order pin starts at the first &mut step and
        // this answer stands as the plain no.
        false
    }

    fn expand_pipeline(
        &mut self,
        _device: &Device,
        _samples: u32,
        _colour: ColourKind,
    ) -> PlanResult<usize> {
        self.calls.push("expand");
        Ok(0)
    }

    fn resolve_depth(
        &self,
        _scene: &RenderScene,
        _width: u32,
        _height: u32,
        _format: vk::Format,
        _samples: u32,
    ) -> DepthPlanResolution {
        DepthPlanResolution {
            load_asked: None,
            load: None,
            store: None,
            mismatch: self.mismatch,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_pass_preserving(
        &mut self,
        _device: &Device,
        _depth_format: vk::Format,
        _colour: ColourKind,
        _samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        preserve: bool,
        _dest_input: bool,
        depth_only: bool,
        _depthless: bool,
        store_colour: bool,
    ) -> Result<vk::RenderPass, VulkanError> {
        self.calls.push("render_pass");
        // Pipelines plan against the clear, colour-
        // storing variant: no load, no preserve.
        assert!(!load_colour && !load_depth && !store_depth && !preserve);
        assert!(!depth_only && store_colour);
        Ok(vk::RenderPass::null())
    }

    fn assemble_planned(&mut self, assembly: SceneAssembly) -> PlannedScene {
        self.calls.push("assemble");
        PlannedScene::assemble(assembly, &mut self.spares)
    }

    fn take_dedup(&mut self) -> TextureDedup {
        self.calls.push("take_dedup");
        self.spares.take_dedup()
    }

    fn return_dedup(&mut self, dedup: TextureDedup) {
        self.calls.push("return_dedup");
        self.spares.return_dedup(dedup);
    }

    fn take_draw_states(&mut self, _device_raw: u64, _epoch: u64) -> Vec<&'static str> {
        self.calls.push("take_draw_states");
        vec!["held"]
    }

    fn restore_draw_states(&mut self, states: Vec<&'static str>) {
        assert_eq!(states, ["held"]);
        self.calls.push("restore_draw_states");
    }

    fn plan_draws(
        &mut self,
        facts: SceneDrawPlanFacts<'_>,
        _planned: &mut PlannedScene,
        _dedup: &mut TextureDedup,
        _draw_states: &mut Vec<&'static str>,
    ) -> PlanResult<()> {
        self.calls.push("plan_draws");
        // The hash sequencing carries is the scene
        // half's own, spelled once where it assembled.
        assert_eq!(facts.state_scene_hash, facts.state_scene.index_hash());
        if self.refuse_draws {
            return refuse(IneligibleReason::Texture);
        }
        Ok(())
    }

    fn patch_clip(&mut self, _scene: &RenderScene, _planned: &mut PlannedScene) {
        self.calls.push("patch_clip");
    }
}

fn intent() -> PassIntent {
    PassIntent {
        retain_depth_sample: false,
        readback: false,
        retain_colour: false,
        adopt_colour: false,
        scale: 1,
    }
}

fn plan(
    host: &mut RecordingHost,
    device: &Device,
    scene: &RenderScene,
) -> PlanResult<PlannedScene> {
    plan_scene_sequence(
        host,
        device,
        scene,
        ColourStart::Clear([0.0; 4]),
        intent(),
        &Vec::new(),
        &Vec::new(),
    )
}

#[test]
fn sequencing_drives_the_host_in_plan_order() {
    let _knobs = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut host = RecordingHost::default();
    let planned = plan(&mut host, &device, &scene(vec![])).expect("empty scene plans");
    assert_eq!(
        host.calls,
        [
            "render_pass",
            "assemble",
            "take_dedup",
            "take_draw_states",
            "plan_draws",
            "restore_draw_states",
            "patch_clip",
            "return_dedup",
        ]
    );
    assert_eq!((planned.width, planned.height, planned.samples), (8, 4, 1));
    assert_eq!(planned.scale, 1);
    assert!(planned.draws.is_empty());
}

#[test]
fn a_draw_refusal_restores_the_cache_and_plans_nothing_after() {
    let _knobs = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut host = RecordingHost {
        refuse_draws: true,
        ..RecordingHost::default()
    };
    let refused = plan(&mut host, &device, &scene(vec![]));
    assert!(matches!(
        refused,
        Err(PlanError::Ineligible(IneligibleReason::Texture))
    ));
    // The cache spelled before the refusal stands for
    // the next scene; the clip patch and the dedup
    // return belong to a whole planned scene and do
    // not run.
    assert_eq!(
        host.calls,
        [
            "render_pass",
            "assemble",
            "take_dedup",
            "take_draw_states",
            "plan_draws",
            "restore_draw_states",
        ]
    );
}

#[test]
fn early_refusals_fire_before_any_host_step() {
    let _knobs = knob_read_lock();
    let Some(device) = open_device() else { return };
    // No target and no depth extent: NoTarget whole.
    let mut host = RecordingHost::default();
    let mut no_target = scene(vec![]);
    no_target.target = None;
    assert!(matches!(
        plan(&mut host, &device, &no_target),
        Err(PlanError::Ineligible(IneligibleReason::NoTarget))
    ));
    assert!(host.calls.is_empty());
    // Past the surface cap: ResourceLimit, still
    // before the device queries and host steps behind
    // the static limits.
    let mut host = RecordingHost::default();
    let mut wide = scene(vec![]);
    wide.target.as_mut().expect("target").width = vitars_platform::gpu::MAX_SURFACE_EXTENT + 1;
    assert!(matches!(
        plan(&mut host, &device, &wide),
        Err(PlanError::Ineligible(IneligibleReason::ResourceLimit))
    ));
    assert!(host.calls.is_empty());
}

#[test]
fn a_depth_mismatch_refuses_before_the_render_pass() {
    let _knobs = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut host = RecordingHost {
        mismatch: Some(DepthKey {
            addr: 0x2000,
            width: 8,
            height: 4,
            format: vk::Format::D32_SFLOAT.as_raw(),
            samples: 1,
        }),
        ..RecordingHost::default()
    };
    assert!(matches!(
        plan(&mut host, &device, &scene(vec![])),
        Err(PlanError::Ineligible(IneligibleReason::TargetMsaa))
    ));
    assert!(host.calls.is_empty());
}

#[test]
fn a_partial_primitive_or_clip_all_draw_rasterises_nothing() {
    let mut whole = draw([1.0; 4]);
    whole.gxp.as_mut().expect("gxp").index_count = 3;
    assert!(draw_rasterises_in(&whole, 8, 4));
    // Two indices of a triangle family assemble no
    // whole primitive, whatever the draw's state.
    let mut partial = whole.clone();
    partial.gxp.as_mut().expect("gxp").index_count = 2;
    assert!(!draw_rasterises_in(&partial, 8, 4));
    // A clip-all region clip contributes nothing.
    let mut clipped = whole.clone();
    clipped.region_clip = RegionClip {
        mode: RegionClip::ALL,
        rect: [0; 4],
    };
    assert!(!draw_rasterises_in(&clipped, 8, 4));
    // A scene of only skipping draws is exactly its
    // clear; one whole draw makes it draw.
    assert!(!scene_draws_anything(&scene(vec![partial]), 8, 4));
    assert!(scene_draws_anything(&scene(vec![whole]), 8, 4));
}

#[test]
fn a_depth_only_target_spells_the_dummy_planning_target() {
    let mut depth_only = scene(vec![]);
    depth_only.target = None;
    depth_only.depth_addr = 0x2000;
    depth_only.depth_extent = Some((64, 32));
    let synth = depth_only_target(&depth_only).expect("depth-only shape");
    assert_eq!((synth.data_addr, synth.width, synth.height), (0, 64, 32));
    assert_eq!(
        (synth.format, synth.multisample, synth.stride_px),
        (0, 0, 64)
    );
    assert!(!synth.gamma && !synth.msaa_downscale);
    // A colour target, an unnamed depth surface, or
    // no stated extent spells no synth target.
    assert!(depth_only_target(&scene(vec![])).is_none());
    depth_only.depth_addr = 0;
    assert!(depth_only_target(&depth_only).is_none());
    depth_only.depth_addr = 0x2000;
    depth_only.depth_extent = None;
    assert!(depth_only_target(&depth_only).is_none());
    depth_only.depth_extent = Some((0, 32));
    assert!(depth_only_target(&depth_only).is_none());
}

#[test]
fn a_surface_range_overlaps_exactly_to_its_last_byte() {
    let surface = TargetSurface {
        addr: 0x1000,
        width: 8,
        height: 4,
        stride_px: 16,
        format: 0x2100_0000,
        gamma: false,
    };
    let bytes = surface_bytes(&surface);
    assert!(bytes > 0);
    assert!(colour_surface_overlaps(0x1000, 1, &surface));
    assert!(colour_surface_overlaps(
        0x1000 + u32::try_from(bytes).expect("bytes") - 1,
        1,
        &surface
    ));
    assert!(!colour_surface_overlaps(
        0x1000 + u32::try_from(bytes).expect("bytes"),
        1,
        &surface
    ));
    assert!(!colour_surface_overlaps(0x0fff, 1, &surface));
}

fn state_facts(colour: ColourKind) -> DrawStateSceneFacts {
    DrawStateSceneFacts {
        colour,
        samples: 1,
        depth_only: false,
        dest_input: false,
        depth_format: vk::Format::D32_SFLOAT,
        render_pass: vk::RenderPass::null(),
        width: 8,
        height: 4,
        scale: 1,
        depth_min: 0.0,
        depth_scale: 1.0,
        colour_features: vk::FormatFeatureFlags::COLOR_ATTACHMENT,
        dual_src_blend: false,
        depth_clamp: false,
        shader_float16: false,
        sample_rate_shading: false,
        limits: vk::PhysicalDeviceLimits::default(),
    }
}

#[test]
fn the_draw_state_scene_half_hashes_its_spelling() {
    let byte = DrawStateScene::assemble(state_facts(ColourKind::Unorm8), || true);
    let same = DrawStateScene::assemble(state_facts(ColourKind::Unorm8), || true);
    assert!(byte == same);
    assert_eq!(byte.index_hash(), same.index_hash());
    // The alpha-single answer is part of the spelling:
    // a scene that answered it the other way is
    // another bucket and another key.
    let not_alpha = DrawStateScene::assemble(state_facts(ColourKind::Unorm8), || false);
    assert!(byte != not_alpha);
    // A wider extent is another scene half whole.
    let mut wide = state_facts(ColourKind::Unorm8);
    wide.width = 16;
    let wide = DrawStateScene::assemble(wide, || true);
    assert_ne!(byte.index_hash(), wide.index_hash());
    // Only the byte kind can spell alpha-single, so
    // only it asks: another kind never reaches the
    // closure, exactly as the planner ordered it.
    let float = DrawStateScene::assemble(state_facts(ColourKind::Float16), || {
        panic!("alpha-single asked for a float kind")
    });
    assert!(byte != float);
}
