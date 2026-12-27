//! Scene planning host: the renderer state sequencing
//! drives, named as one seam. Recorded split of
//! `scene.rs` (the restructure's plan_scene sequencing
//! slice, `docs/vulkan-restructure.md`, gate 3).
//!
//! `plan_scene_sequence` in `scene_plan_sequence` owns
//! the order a scene is judged and planned in: every
//! gate, refusal and log spelling in that order. What
//! it cannot own yet is the state behind a handful of
//! steps, because that state still lives in the old
//! tree: the retained depth stores a hand-off resolves
//! against, the auxiliary expansion and render-pass
//! caches, the plan spares and draw-state cache, the
//! per-draw sub-plans, the self-window conversion
//! spelling and the clip verdict. Each is one method
//! here, called at exactly the point sequencing always
//! called it, so refusal precedence, cache contents
//! and bind order are unchanged. As those owners move
//! into the target tree, methods leave this trait one
//! by one; at the swap the trait itself goes, and
//! sequencing drives the renderer state directly.

use ash::vk;
use vitars_platform::gpu::{RenderScene, RttTarget};

use super::Device;
use super::VulkanError;
use super::scene_gates::PlanResult;
use super::scene_plan::WindowFills;
use super::scene_plan_scene::{PlannedScene, SceneAssembly};
use super::scene_plan_state::DrawStateScene;
use super::scene_plan_surface::{DepthKey, SampleBind};
use super::scene_plan_texture::TextureDedup;
use super::translate::ColourKind;

/// One scene's depth hand-off as sequencing holds it:
/// the load the scene asked for, the retained surface
/// serving it exact where one stands, the store it
/// leaves, and the load key refused where the surface
/// stands retained at another spelling alone. A load
/// with nothing retained names no surface and starts
/// cleared; it is never a mismatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DepthPlanResolution {
    pub(crate) load_asked: Option<DepthKey>,
    pub(crate) load: Option<(DepthKey, vk::Image, vk::ImageView)>,
    pub(crate) store: Option<DepthKey>,
    pub(crate) mismatch: Option<DepthKey>,
}

/// The scene-constant facts the draw sub-plan plans
/// under: everything it reads that sequencing judged
/// once, before the first draw. The mutable planning
/// state - the planned scene, the texture dedup and
/// the draw-state cache - crosses beside it, so a
/// refusal leaves each exactly as the draws before it
/// spelled them.
pub(crate) struct SceneDrawPlanFacts<'a> {
    pub(crate) device: &'a Device,
    pub(crate) scene: &'a RenderScene,
    pub(crate) target: &'a RttTarget,
    pub(crate) direct: &'a vitars_platform::fasthash::FxHashMap<
        super::scene_plan_texture::DirectBindKey,
        &'a SampleBind,
    >,
    pub(crate) anisotropy: u32,
    pub(crate) depth_format: vk::Format,
    pub(crate) render_pass: vk::RenderPass,
    pub(crate) uniform_align: usize,
    pub(crate) limits: &'a vk::PhysicalDeviceLimits,
    pub(crate) state_scene: DrawStateScene,
    /// The scene half's bucket hash, spelled once
    /// where sequencing assembled it and carried to
    /// every draw probe.
    pub(crate) state_scene_hash: u64,
    pub(crate) window_fills: &'a WindowFills,
}

/// The renderer state `plan_scene_sequence` drives.
/// Every method is called at the one point sequencing
/// always reached it; a judgement method runs only
/// where the gate before it still allows, exactly as
/// the planner's chain short-circuited before it.
pub(crate) trait ScenePlanHost {
    /// The draw-state cache taken out for one scene
    /// and restored after it, refusal included: the
    /// entries spelled before a refusal are whole
    /// successes and stand for the next scene either
    /// way.
    type DrawStates;

    /// Whether any rasterising draw binds the target's
    /// own surface in a spelling the self window takes.
    /// The conversion spelling behind it is sampled-
    /// surface planning and stays with its owner.
    fn self_window_reader(
        &self,
        scene: &RenderScene,
        target: &RttTarget,
        samples: u32,
        colour: ColourKind,
    ) -> bool;

    /// The cached per-sample expansion pipeline for a
    /// raw pass retaining its surface, by index.
    fn expand_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        colour: ColourKind,
    ) -> PlanResult<usize>;

    /// The scene's depth hand-off resolved whole
    /// against the retained depth stores.
    fn resolve_depth(
        &self,
        scene: &RenderScene,
        width: u32,
        height: u32,
        format: vk::Format,
        samples: u32,
    ) -> DepthPlanResolution;

    /// The render pass pipelines plan against: the
    /// clear, colour-storing variant of its set, the
    /// other variants compatible with it and created
    /// at execution.
    #[allow(clippy::too_many_arguments)]
    fn render_pass_preserving(
        &mut self,
        device: &Device,
        depth_format: vk::Format,
        colour: ColourKind,
        samples: u32,
        load_colour: bool,
        load_depth: bool,
        store_depth: bool,
        preserve: bool,
        dest_input: bool,
        depth_only: bool,
        depthless: bool,
        store_colour: bool,
    ) -> Result<vk::RenderPass, VulkanError>;

    /// Assemble the planned scene's tail from its
    /// judged facts, recycling the plan spares.
    fn assemble_planned(&mut self, assembly: SceneAssembly) -> PlannedScene;

    /// Take the texture dedup indexes for one scene.
    fn take_dedup(&mut self) -> TextureDedup;

    /// Return a planned scene's dedup indexes cleared,
    /// keeping the map allocations for the next scene.
    fn return_dedup(&mut self, dedup: TextureDedup);

    /// Take the draw-state cache for one scene,
    /// dropping its entries first where the device or
    /// the emission epoch moved.
    fn take_draw_states(&mut self, device_raw: u64, emission_epoch: u64) -> Self::DrawStates;

    /// Restore the draw-state cache after a scene,
    /// planned or refused whole.
    fn restore_draw_states(&mut self, states: Self::DrawStates);

    /// Plan every draw of the scene in guest order, or
    /// refuse the scene whole at the first draw that
    /// refuses. The sub-plans behind it - draw, state,
    /// depth, seed, convert, sample - stay with the
    /// renderer state they drive until they move.
    fn plan_draws(
        &mut self,
        facts: SceneDrawPlanFacts<'_>,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        draw_states: &mut Self::DrawStates,
    ) -> PlanResult<()>;

    /// Patch the clip verdict into a whole planned
    /// scene, measured only once the scene planned, so
    /// a refused scene neither measures nor settles a
    /// verdict.
    fn patch_clip(&mut self, scene: &RenderScene, planned: &mut PlannedScene);
}
