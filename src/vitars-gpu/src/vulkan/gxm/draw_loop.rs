//! Planning a scene's draws in order: the loop over
//! the guest draws, the rects the planned ones wrote,
//! and the first refusal ending the plan whole.

use super::*;

/// One direct bind's place: the draw, stage and unit
/// it answers.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DirectBindKey {
    pub(super) draw: usize,
    pub(super) vertex: bool,
    pub(super) unit: u32,
}

/// The scene-constant facts the draw loop plans
/// under: everything `plan_draw` reads that the
/// scene judged once, before its first draw. The
/// mutable planning state - the planned scene, the
/// texture dedup and the draw-state cache - crosses
/// beside it, so a refusal leaves each exactly as
/// the draws before it spelled them.
pub(super) struct DrawLoopFacts<'a> {
    pub(super) device: &'a Device,
    pub(super) scene: &'a RenderScene,
    pub(super) target: &'a RttTarget,
    pub(super) direct: &'a vitars_platform::fasthash::FxHashMap<DirectBindKey, &'a SampleBind>,
    pub(super) anisotropy: u32,
    pub(super) depth_format: vk::Format,
    pub(super) render_pass: vk::RenderPass,
    pub(super) uniform_align: usize,
    pub(super) limits: &'a vk::PhysicalDeviceLimits,
    pub(super) state_scene: DrawStateScene,
    /// The scene half's bucket hash, spelled once
    /// where the scene assembled it and carried to
    /// every draw probe.
    pub(super) state_scene_hash: u64,
    pub(super) window_fills: &'a WindowFills,
}

impl GxmSceneRenderer {
    /// Plan every draw of the scene in guest order,
    /// or refuse the scene whole at the first draw
    /// that refuses. A draw clipped away whole, or
    /// assembling no whole primitive, contributes
    /// nothing whatever its state and marks no drawn
    /// rect; a planned draw marks its rect before
    /// the next draw plans, so a self-window reader
    /// judges the writes before it exactly. The
    /// draws planned before a refusal stand in the
    /// planned scene and the cache either way; only
    /// the scene's plan is refused, and the caller
    /// restores the cache before it propagates.
    pub(super) fn plan_scene_draws(
        &mut self,
        facts: DrawLoopFacts<'_>,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        draw_state: &mut DrawStateCache,
    ) -> PlanResult<()> {
        let mut drawn = DrawnRects::default();
        for (draw_index, draw) in facts.scene.draws.iter().enumerate() {
            if !draw_rasterises_in(draw, facts.target.width, facts.target.height) {
                continue;
            }
            // No whole primitive plans as `None`: the
            // draw paints nothing and marks no drawn
            // rect.
            if let Some(planned_draw) = self.plan_draw(
                facts.device,
                facts.scene,
                facts.target,
                draw,
                draw_index,
                facts.direct,
                facts.anisotropy,
                facts.depth_format,
                facts.render_pass,
                facts.uniform_align,
                facts.limits,
                planned,
                dedup,
                &drawn,
                facts.state_scene,
                facts.state_scene_hash,
                draw_state,
                facts.window_fills,
            )? {
                planned.draws.push(planned_draw);
                drawn.push_draw(draw, facts.target.width, facts.target.height);
            }
        }
        Ok(())
    }
}
