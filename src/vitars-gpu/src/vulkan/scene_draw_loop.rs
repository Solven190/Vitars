//! Planning a scene's draws in order: the loop
//! over the guest draws, the rects the planned
//! ones wrote, the first refusal ending the plan
//! whole, and the draw-state cache lookup one draw
//! plans through. Recorded split of `scene.rs`
//! (the restructure's sub-plan slice,
//! `docs/vulkan-restructure.md`, gate 3).

use ash::vk;
use vitars_platform::gpu::{GxmDraw, GxpRecompile, RenderScene, RttTarget};

use crate::gxm::draw_dual_source;

use super::Device;
use super::scene_draw_host::DrawPlanHost;
use super::scene_draw_plan::plan_draw;
use super::scene_draw_state::{DrawStateCache, DrawStateKey, PlannedDrawState};
use super::scene_draw_state_plan::plan_draw_state;
use super::scene_gates::PlanResult;
use super::scene_plan::WindowFills;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_shape::draw_rasterises_in;
use super::scene_plan_state::DrawStateScene;
use super::scene_plan_surface::SampleBind;
use super::scene_plan_texture::{DirectBindKey, TextureDedup};

/// The scene-constant facts the draw loop plans
/// under: everything `plan_draw` reads that the
/// scene judged once, before its first draw. The
/// mutable planning state - the planned scene, the
/// texture dedup and the draw-state cache - crosses
/// beside it, so a refusal leaves each exactly as
/// the draws before it spelled them.
pub(crate) struct DrawLoopFacts<'a> {
    pub(crate) device: &'a Device,
    pub(crate) scene: &'a RenderScene,
    pub(crate) target: &'a RttTarget,
    pub(crate) direct: &'a vitars_platform::fasthash::FxHashMap<DirectBindKey, &'a SampleBind>,
    pub(crate) anisotropy: u32,
    pub(crate) depth_format: vk::Format,
    pub(crate) render_pass: vk::RenderPass,
    pub(crate) uniform_align: usize,
    pub(crate) limits: &'a vk::PhysicalDeviceLimits,
    pub(crate) state_scene: DrawStateScene,
    /// The scene half's bucket hash, spelled once
    /// where the scene assembled it and carried to
    /// every draw probe.
    pub(crate) state_scene_hash: u64,
    pub(crate) window_fills: &'a WindowFills,
}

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
pub(crate) fn plan_scene_draws<H: DrawPlanHost>(
    host: &mut H,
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
        if let Some(planned_draw) = plan_draw(
            host,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_state_for<H: DrawPlanHost>(
    host: &mut H,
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
        let entry = &draw_state.entries[candidate];
        host.note_draw_state_hit(entry.state.pipeline);
        let mut guest_attrs = std::mem::take(&mut host.spares().guest_attrs);
        guest_attrs.extend_from_slice(&entry.state.guest_attrs);
        let mut packed = std::mem::take(&mut host.spares().packed);
        packed.extend_from_slice(&entry.state.packed);
        let mut layout_key = std::mem::take(&mut host.spares().layout_key);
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
        host.note_draw_state_miss();
        plan_draw_state(
            host,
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

pub(crate) type PixelRect = (f32, f32, f32, f32);

/// A draw's viewport rectangle in a `width` x `height`
/// target, the whole target where no viewport narrows it.
pub(crate) fn viewport_pixel_rect(draw: &GxmDraw, width: u32, height: u32) -> PixelRect {
    // The recompiled payload's viewport is the one
    // planning rasterises with; the draw's own is the
    // fixed-function capture of the same state.
    let (enable, viewport) = match &draw.gxp {
        Some(gxp) => (gxp.viewport_enable, &gxp.viewport),
        None => (draw.viewport_enable, &draw.viewport),
    };
    vitars_platform::gpu::viewport_rect(enable, viewport, width, height).unwrap_or((
        0.0,
        0.0,
        width as f32,
        height as f32,
    ))
}

/// Whether `rect` covers any of the window at
/// (`x`, `y`) of `width` x `height` texels. Touching
/// edges do not overlap.
pub(crate) fn rect_covers_window(rect: PixelRect, x: u32, y: u32, width: u32, height: u32) -> bool {
    rect.2 > 0.0
        && rect.3 > 0.0
        && rect.0 < (x + width) as f32
        && (x as f32) < rect.0 + rect.2
        && rect.1 < (y + height) as f32
        && (y as f32) < rect.1 + rect.3
}

/// What the earlier draws of one scene wrote, for the
/// self-window judgement of each reader in turn: the
/// viewport rectangles of the non-skipped draws planned
/// or scanned so far.
#[derive(Default)]
pub(crate) struct DrawnRects {
    rects: Vec<PixelRect>,
    /// The union of the rects with area, as
    /// `(left, top, right, bottom)`: a window it does
    /// not cover no single rect covers, so the scan
    /// below is skipped whole. A window it covers is
    /// judged by the scan exactly as before.
    union: Option<(f32, f32, f32, f32)>,
}

impl DrawnRects {
    /// Rects held, for the duplicate-count tests.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.rects.len()
    }

    pub(crate) fn push_draw(&mut self, draw: &GxmDraw, width: u32, height: u32) {
        if draw_rasterises_in(draw, width, height) {
            let rect = viewport_pixel_rect(draw, width, height);
            // A rect with no area covers no window, and
            // a pass's draws share one viewport for long
            // runs, so a repeat of the rect just held
            // answers nothing the held one does not:
            // neither earns an entry the `wrote` scan
            // below then walks a reader. A viewport the
            // pass returns to after another is held
            // again, as the scan's order always had it.
            if rect.2 <= 0.0 || rect.3 <= 0.0 || self.rects.last() == Some(&rect) {
                return;
            }
            let (right, bottom) = (rect.0 + rect.2, rect.1 + rect.3);
            self.union = Some(match self.union {
                Some((left, top, held_right, held_bottom)) => (
                    left.min(rect.0),
                    top.min(rect.1),
                    held_right.max(right),
                    held_bottom.max(bottom),
                ),
                None => (rect.0, rect.1, right, bottom),
            });
            self.rects.push(rect);
        }
    }

    /// Whether any earlier draw's viewport covers part
    /// of the window.
    pub(crate) fn wrote(&self, x: u32, y: u32, width: u32, height: u32) -> bool {
        let Some((left, top, right, bottom)) = self.union else {
            return false;
        };
        if !rect_covers_window((left, top, right - left, bottom - top), x, y, width, height) {
            return false;
        }
        self.rects
            .iter()
            .any(|rect| rect_covers_window(*rect, x, y, width, height))
    }
}
