//! Draw planning host: the renderer state the draw
//! and state sub-plans drive, named as one seam.
//! Recorded split of `scene.rs` (the restructure's
//! sub-plan slice, `docs/vulkan-restructure.md`,
//! gate 3).
//!
//! The draw loop, one draw's plan, its vertices, the
//! draw gate, the draw-state cache with its lookup
//! and one state's plan stand in the target tree
//! (`scene_draw_loop`, `scene_draw_plan`,
//! `scene_draw_vertices`, `scene_draw_gate`,
//! `scene_draw_state`, `scene_draw_state_plan`).
//! What they cannot own yet is the state behind a
//! handful of steps, because that state still lives
//! in the old tree: the vertex cache a geometry
//! probe answers from, the texture sub-plan with
//! the depth, seed, convert and sample sub-plans
//! behind it, the sampler and pipeline caches, the
//! plan spares and timing split, and the clip
//! verdict's pair key. Each is one method here,
//! called at exactly the point planning always
//! called it, so refusal precedence, cache contents
//! and bind order are unchanged. As those owners
//! move into the target tree, methods leave this
//! trait one by one; at the swap the trait itself
//! goes, and planning drives the renderer state
//! directly.

use std::sync::Arc;

use ash::vk;
use vitars_platform::gpu::{GxmDraw, GxmTexture, GxpRecompile, RenderScene, RttTarget};

use super::Device;
use super::pipeline_key::PipelineKey;
use super::scene_draw_loop::DrawnRects;
use super::scene_gates::PlanResult;
use super::scene_plan::PlanSplit;
use super::scene_plan_scene::PlannedScene;
use super::scene_plan_spares::{LayoutKey, PlanSpares};
use super::scene_plan_surface::SampleBind;
use super::scene_plan_texture::{SamplerKey, TextureDedup};

/// Cap on retained repacked and clamped bytes
/// together, priced where the planner judges a
/// blob past it arena-bound.
pub(crate) const VERTEX_CACHE_CAP: usize = 64 << 20;

/// A probe of the repack cache: a hit carries the
/// held blob and its resident buffer where one
/// stands, a miss hands the layout list back for
/// the planner's own sighting, insert or direct
/// arena write.
pub(crate) enum PackedProbe {
    Hit {
        packed: Arc<[u8]>,
        buffer: Option<vk::Buffer>,
        layout: LayoutKey,
    },
    Miss {
        layout: LayoutKey,
    },
}

/// A probe of the clamp cache, as [`PackedProbe`].
pub(crate) enum ClampedProbe {
    Hit {
        clamped: Arc<[u8]>,
        any_clamped: bool,
        buffer: Option<vk::Buffer>,
    },
    Miss,
}

/// The renderer state the draw and state sub-plans
/// drive. Every method is called at the one point
/// planning always reached it.
pub(crate) trait DrawPlanHost {
    /// The plan spares the sub-plans recycle their
    /// lists through.
    fn spares(&mut self) -> &mut PlanSpares;

    /// The plan timing split the sub-plans charge
    /// their families to.
    fn plan_split(&mut self) -> &mut PlanSplit;

    /// A draw-state cache hit's bookkeeping: the
    /// hit counted, and the pipeline hit the
    /// selection would have counted, with its
    /// eviction tick, exactly as the pipeline cache
    /// counts a hit.
    fn note_draw_state_hit(&mut self, pipeline: usize);

    /// A draw-state cache miss, counted.
    fn note_draw_state_miss(&mut self);

    /// The clip verdict's pair key for one program
    /// pair, measured where the verdict stands.
    fn clip_pair_key(&mut self, gxp: &GxpRecompile, dual_source: bool) -> u64;

    /// The pipeline for one canonical key, by index
    /// in the pipeline cache, or the refusal naming
    /// why none stands.
    fn pipeline(
        &mut self,
        device: &Device,
        key: PipelineKey,
        linked: &Arc<vitars_shader::LinkedProgram>,
        render_pass: vk::RenderPass,
    ) -> PlanResult<usize>;

    /// The sampler for one key, memoised per scene
    /// in the list the planned scene carries.
    fn sampler(
        &mut self,
        device: &Device,
        key: SamplerKey,
        memo: &mut Vec<(SamplerKey, usize)>,
    ) -> PlanResult<vk::Sampler>;

    /// Plan one texture binding: the texture
    /// sub-plan, with the depth, seed, convert and
    /// sample sub-plans behind it, still in the old
    /// tree.
    #[allow(clippy::too_many_arguments)]
    fn plan_texture(
        &mut self,
        device: &Device,
        scene: &RenderScene,
        target: &RttTarget,
        texture: &GxmTexture,
        cube_sampler: bool,
        limits: &vk::PhysicalDeviceLimits,
        planned: &mut PlannedScene,
        dedup: &mut TextureDedup,
        direct: Option<&SampleBind>,
        drawn: &DrawnRects,
        reader: &GxmDraw,
    ) -> PlanResult<usize>;

    /// Probe the repack cache by identity, promoting
    /// a hit resident where it may.
    fn probe_packed(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        stride: u32,
        tail_zero: usize,
        layout: LayoutKey,
        layout_hash: u64,
    ) -> PackedProbe;

    /// Note one repack sighting the cache missed,
    /// and whether it is the second.
    fn note_packed_sighting(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: &LayoutKey,
        layout_hash: u64,
    ) -> bool;

    /// Insert a built repack on its second sighting,
    /// returning the held blob and the layout list
    /// cleared for reuse.
    fn insert_packed(
        &mut self,
        source: &Arc<[u8]>,
        stride: u32,
        layout: LayoutKey,
        layout_hash: u64,
        packed: Vec<u8>,
    ) -> (Arc<[u8]>, LayoutKey);

    /// Probe the clamp cache by identity, promoting
    /// a hit resident where it may.
    fn probe_clamped(
        &mut self,
        device: &Device,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> ClampedProbe;

    /// Note one clamp sighting the cache missed,
    /// and whether it is the second.
    fn note_clamped_sighting(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
    ) -> bool;

    /// Insert a built clamp on its second sighting,
    /// returning the held blob.
    fn insert_clamped(
        &mut self,
        source: &Arc<[u8]>,
        index_u32: bool,
        vertex_count: usize,
        clamped: Vec<u8>,
        any_clamped: bool,
    ) -> Arc<[u8]>;
}
