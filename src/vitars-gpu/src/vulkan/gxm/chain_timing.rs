//! The chain timing ledger's two ends: the counters
//! captured where recording begins, and the pending
//! timing assembled from their deltas where recording
//! ends, so the timing line counts the chain whole.

use super::*;

/// Every cumulative counter the timing line differences,
/// captured at the record loop's start. The retained
/// scan count is the caller's, captured at the chain's
/// start before preparation could scan.
pub(super) struct ChainTimingBaseline {
    retained_scans: u64,
    vertex: (u64, u64),
    texture: (u64, u64, u64, u64, u64, u64, TextureMissReasons),
    created: (u64, u64, u64, u64, u64),
    plan: std::time::Duration,
    plan_split: PlanSplit,
    pipe: PipeStats,
    submit: std::time::Duration,
    submit_split: SubmitSplit,
}

/// What the record loop counted itself, beside the
/// baseline's deltas: substitution's time and claimed
/// ledger, the materialisation wait its closures timed,
/// and the per-chain conversion and scene ledgers.
pub(super) struct ChainTimingCounts {
    pub(super) recorded: std::time::Duration,
    pub(super) substitute: std::time::Duration,
    pub(super) mat_wait: std::time::Duration,
    pub(super) claimed: ClaimedStats,
    pub(super) mat_seed: u64,
    pub(super) draws: u64,
    pub(super) passes: u64,
    pub(super) materialisations: u64,
    pub(super) conversions: u64,
    pub(super) shader_conversions: u64,
    pub(super) byte_conversions: u64,
    pub(super) f11_seeds: u64,
    pub(super) overlay_seeds: u64,
    pub(super) encode_parts: u64,
    pub(super) stats: SceneStats,
}

impl ChainTimingBaseline {
    pub(super) fn capture(renderer: &GxmSceneRenderer, retained_scans: u64) -> Self {
        Self {
            retained_scans,
            vertex: renderer.state.vertices.stats(),
            texture: (
                vitars_platform::gpu::forced_decodes_total(),
                renderer.state.texture_hits,
                renderer.state.texture_misses,
                renderer.state.texture_upload_bytes,
                renderer.state.textures.promotions(),
                renderer.state.textures.evictions(),
                renderer.state.textures.miss_reasons(),
            ),
            created: (
                renderer.state.pipelines_created,
                renderer.state.samplers_created,
                renderer.state.passes_created,
                renderer.state.resources_created,
                renderer.state.depth_images_created,
            ),
            plan: renderer.plan_time,
            plan_split: renderer.state.plan_split,
            pipe: renderer.state.pipe_stats,
            submit: renderer.submit_time,
            submit_split: renderer.state.submit_split,
        }
    }

    /// The pending timing whole: preparation and
    /// bookkeeping outside the record loop, the loop's
    /// own counts, and every baseline counter
    /// differenced against the renderer's standing
    /// totals where recording ended.
    pub(super) fn finish(
        self,
        renderer: &GxmSceneRenderer,
        submit_started: std::time::Instant,
        record_started: std::time::Instant,
        counts: ChainTimingCounts,
    ) -> PendingTiming {
        let vertex_after = renderer.state.vertices.stats();
        PendingTiming {
            pre: record_started.duration_since(submit_started),
            claimed_bindings: counts.claimed.claimed_bindings,
            distinct_claimed: counts.claimed.distinct_claimed,
            post: submit_started
                .elapsed()
                .saturating_sub(record_started.duration_since(submit_started) + counts.recorded),
            record: counts.recorded,
            substitute: counts.substitute,
            substitute_mat_wait: counts.mat_wait,
            substitute_recon: counts.claimed.split.recon,
            substitute_clone: counts.claimed.split.clone,
            cpu_distinct: counts.claimed.split.cpu_distinct,
            clone_draws: counts.claimed.split.clone_draws,
            mat_live: counts.claimed.split.mat_live,
            mat_retained: counts.claimed.split.mat_retained,
            mat_window: counts.claimed.split.mat_window,
            window_fills: counts.claimed.split.window_fills,
            mat_plane: counts.claimed.split.mat_plane,
            mat_seed: counts.mat_seed,
            plan: renderer.plan_time - self.plan,
            plan_pipeline: renderer.state.plan_split.pipeline - self.plan_split.pipeline,
            plan_geometry: renderer.state.plan_split.geometry - self.plan_split.geometry,
            plan_texture: renderer.state.plan_split.texture - self.plan_split.texture,
            retained_scans: renderer.state.retained.scans - self.retained_scans,
            retained_held: renderer.state.retained.images.len() as u64,
            submit: renderer.submit_time - self.submit,
            submit_set_plan: renderer.state.submit_split.set_plan - self.submit_split.set_plan,
            submit_alloc_update: renderer.state.submit_split.alloc_update
                - self.submit_split.alloc_update,
            submit_arena_write: renderer.state.submit_split.arena_write
                - self.submit_split.arena_write,
            submit_record: renderer.state.submit_split.record - self.submit_split.record,
            pipelines_created: renderer.state.pipelines_created - self.created.0,
            pipe_hits: renderer.state.pipe_stats.hits - self.pipe.hits,
            pipe_misses: renderer.state.pipe_stats.misses - self.pipe.misses,
            spirv_hits: renderer.state.pipe_stats.spirv_hits - self.pipe.spirv_hits,
            spirv_new: renderer.state.pipe_stats.spirv_new - self.pipe.spirv_new,
            pipe_naga: renderer.state.pipe_stats.naga - self.pipe.naga,
            pipe_driver_create: renderer.state.pipe_stats.driver_create
                - self.pipe.driver_create,
            samplers_created: renderer.state.samplers_created - self.created.1,
            passes_created: renderer.state.passes_created - self.created.2,
            resources_created: renderer.state.resources_created - self.created.3,
            depth_images_created: renderer.state.depth_images_created - self.created.4,
            draws: counts.draws,
            passes: counts.passes,
            materialisations: counts.materialisations,
            conversions: counts.conversions,
            shader_conversions: counts.shader_conversions,
            byte_conversions: counts.byte_conversions,
            f11_seeds: counts.f11_seeds,
            overlay_seeds: counts.overlay_seeds,
            encode_parts: counts.encode_parts,
            sets: counts.stats.sets,
            sets_reused: counts.stats.sets_reused,
            writes: counts.stats.writes,
            fallback_groups: counts.stats.fallback_groups,
            fallback_draws: counts.stats.fallback_draws,
            arena_bytes: counts.stats.arena_bytes,
            sa_dedup_hits: counts.stats.sa_dedup_hits,
            sa_dedup_bytes: counts.stats.sa_dedup_bytes,
            window_dedup_hits: counts.stats.window_dedup_hits,
            window_dedup_bytes: counts.stats.window_dedup_bytes,
            depth_dedup_hits: counts.stats.depth_dedup_hits,
            depth_dedup_bytes: counts.stats.depth_dedup_bytes,
            depth_unused_pixels: counts.stats.depth_unused_pixels,
            depth_unused_passes: counts.stats.depth_unused_passes,
            colour_store_unread_pixels: counts.stats.colour_store_unread_pixels,
            colour_store_unread_passes: counts.stats.colour_store_unread_passes,
            binds: counts.stats.binds,
            vertex_hits: vertex_after.0 - self.vertex.0,
            vertex_misses: vertex_after.1 - self.vertex.1,
            forced_decodes: vitars_platform::gpu::forced_decodes_total()
                .saturating_sub(self.texture.0),
            texture_hits: renderer.state.texture_hits - self.texture.1,
            texture_misses: renderer.state.texture_misses - self.texture.2,
            texture_upload_bytes: renderer.state.texture_upload_bytes - self.texture.3,
            promotions_before: self.texture.4,
            evictions_before: self.texture.5,
            texture_miss_reasons: renderer.state.textures.miss_reasons().since(self.texture.6),
        }
    }
}
