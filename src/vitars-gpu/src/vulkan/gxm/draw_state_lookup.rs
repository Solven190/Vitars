//! The draw-state cache lookup one draw plans
//! through: a state this scene already planned
//! answers whole, and a miss plans the state and
//! leaves it for the next draw of the same shape.

use super::*;

impl GxmSceneRenderer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_state_for(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        draw: &GxmDraw,
        gxp: &GxpRecompile,
        depth_format: vk::Format,
        render_pass: vk::RenderPass,
        limits: &vk::PhysicalDeviceLimits,
        planned: &PlannedScene,
        state_scene: DrawStateScene,
        state_scene_hash: u64,
        draw_state: &mut DrawStateCache,
    ) -> PlanResult<PlannedDrawState> {
        // The draw-state cache: a state this scene has
        // already planned answers whole - pipeline,
        // linked module, attribute lists, viewport,
        // scissor and depth head - and only the per-draw
        // geometry, uniforms, windows and textures plan
        // again. The key is every field the miss below
        // reads through pipeline selection; see
        // `DrawStateKey`. The dual-source verdict rides
        // the entry, proved false by a fragment with no
        // plan and read from the gate bytes otherwise.
        let mut dual_source = None;
        let mut hit = None;
        for &candidate in draw_state.candidates(DrawStateKey::hash_of(draw, gxp, state_scene_hash)) {
            let entry = &draw_state.entries[candidate];
            if !entry.key.matches(draw, gxp, state_scene) {
                continue;
            }
            let dual = if entry.dual_possible {
                *dual_source.get_or_insert_with(|| draw_dual_source(gxp))
            } else {
                false
            };
            if dual == entry.dual_source {
                dual_source = Some(dual);
                hit = Some(candidate);
                break;
            }
        }
        Ok(if let Some(candidate) = hit {
            self.state.draw_state_hits += 1;
            let entry = &draw_state.entries[candidate];
            // The pipeline hit the selection would have
            // counted, and its eviction tick, exactly as
            // `pipeline` counts a hit.
            self.state.cache_tick += 1;
            self.state.pipeline.pipelines[entry.state.pipeline].last_used = self.state.cache_tick;
            self.state.pipeline.stats.hits += 1;
            let mut guest_attrs = std::mem::take(&mut self.state.spares.guest_attrs);
            guest_attrs.extend_from_slice(&entry.state.guest_attrs);
            let mut packed = std::mem::take(&mut self.state.spares.packed);
            packed.extend_from_slice(&entry.state.packed);
            let mut layout_key = std::mem::take(&mut self.state.spares.layout_key);
            layout_key.extend_from_slice(&entry.state.layout_key);
            PlannedDrawState {
                state_id: entry.state.state_id,
                linked: entry.state.linked.clone(),
                guest_attrs,
                packed,
                layout_key,
                layout_hash: entry.state.layout_hash,
                pipeline: entry.state.pipeline,
                pair_key: entry.state.pair_key,
                viewport: entry.state.viewport,
                stencil_refs: entry.state.stencil_refs,
                viewport_enabled: entry.state.viewport_enabled,
                needs_dest: entry.state.needs_dest,
                depth_head: entry.state.depth_head,
                packed_stride: entry.state.packed_stride,
            }
        } else {
            self.state.draw_state_misses += 1;
            self.plan_draw_state(
                device,
                scene,
                draw,
                gxp,
                depth_format,
                render_pass,
                limits,
                planned,
                state_scene,
                DrawStateKey::of(draw, gxp, state_scene),
                dual_source,
                draw_state,
            )?
        })
    }
}
