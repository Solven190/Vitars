//! The chain timing ledger whole: the counters
//! captured where recording begins, the pending
//! timing assembled from their deltas where recording
//! ends, and the finished chain counted into the
//! timing line, so the line counts the chain whole.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::pipeline_cache::PipeStats;
use super::refusal::refusal_counts;
use super::scene_chain_pending::PendingChain;
use super::scene_chain_pending::PendingTiming;
use super::scene_chain_shape::ClaimedStats;
use super::scene_plan::PlanSplit;
use super::scene_plan::SubmitSplit;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_renderer::plan_rest;
use super::scene_resources::SceneStats;
use super::texture_cache::TextureMissReasons;

/// Every cumulative counter the timing line differences,
/// captured at the record loop's start. The retained
/// scan count is the caller's, captured at the chain's
/// start before preparation could scan.
pub(crate) struct ChainTimingBaseline {
    retained_scans: u64,
    vertex: (u64, u64),
    texture: (u64, u64, u64, u64, u64, u64, TextureMissReasons),
    created: (u64, u64, u64, u64, u64),
    feature_counts: (u64, u64, u64, u64),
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
pub(crate) struct ChainTimingCounts {
    pub(crate) recorded: std::time::Duration,
    pub(crate) substitute: std::time::Duration,
    pub(crate) mat_wait: std::time::Duration,
    pub(crate) claimed: ClaimedStats,
    pub(crate) mat_seed: u64,
    pub(crate) draws: u64,
    pub(crate) passes: u64,
    pub(crate) materialisations: u64,
    pub(crate) conversions: u64,
    pub(crate) shader_conversions: u64,
    pub(crate) byte_conversions: u64,
    pub(crate) f11_seeds: u64,
    pub(crate) overlay_seeds: u64,
    pub(crate) encode_parts: u64,
    pub(crate) stats: SceneStats,
}

impl ChainTimingBaseline {
    pub(crate) fn capture(renderer: &GxmSceneRenderer, retained_scans: u64) -> Self {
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
            feature_counts: (
                renderer.state.indexed_index_checked,
                renderer.state.indexed_index_refused,
                renderer.state.mirror_clamp_exact,
                renderer.state.mirror_clamp_fallback,
            ),
            plan: renderer.plan_time,
            plan_split: renderer.state.plan_split,
            pipe: renderer.state.pipeline.stats,
            submit: renderer.submit_time,
            submit_split: renderer.state.submit_split,
        }
    }

    /// The pending timing whole: preparation and
    /// bookkeeping outside the record loop, the loop's
    /// own counts, and every baseline counter
    /// differenced against the renderer's standing
    /// totals where recording ended.
    pub(crate) fn finish(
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
            clone_lists: counts.claimed.split.clone_lists,
            clone_windows: counts.claimed.split.clone_windows,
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
            retained_held: renderer.state.retained.entries.len() as u64,
            submit: renderer.submit_time - self.submit,
            submit_set_plan: renderer.state.submit_split.set_plan - self.submit_split.set_plan,
            submit_alloc_update: renderer.state.submit_split.alloc_update
                - self.submit_split.alloc_update,
            submit_arena_write: renderer.state.submit_split.arena_write
                - self.submit_split.arena_write,
            submit_record: renderer.state.submit_split.record - self.submit_split.record,
            pipelines_created: renderer.state.pipelines_created - self.created.0,
            pipe_hits: renderer.state.pipeline.stats.hits - self.pipe.hits,
            pipe_misses: renderer.state.pipeline.stats.misses - self.pipe.misses,
            spirv_hits: renderer.state.pipeline.stats.spirv_hits - self.pipe.spirv_hits,
            spirv_new: renderer.state.pipeline.stats.spirv_new - self.pipe.spirv_new,
            pipe_naga: renderer.state.pipeline.stats.naga - self.pipe.naga,
            pipe_driver_create: renderer.state.pipeline.stats.driver_create
                - self.pipe.driver_create,
            samplers_created: renderer.state.samplers_created - self.created.1,
            indexed_index_checked: renderer.state.indexed_index_checked
                - self.feature_counts.0,
            indexed_index_refused: renderer.state.indexed_index_refused
                - self.feature_counts.1,
            mirror_clamp_exact: renderer.state.mirror_clamp_exact - self.feature_counts.2,
            mirror_clamp_fallback: renderer.state.mirror_clamp_fallback
                - self.feature_counts.3,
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

impl GxmSceneRenderer {
    /// Count one finished chain into the timing line,
    /// logged every 30 chains: whether the drain was fence
    /// wait or finish CPU, and whether the chain was held
    /// across a guest frame or finished synchronously, and
    /// why deferral refused where it did. A deferred chain
    /// whose fence wait has collapsed is the pipelining
    /// proof; a sync chain names its refusal family.
    pub(crate) fn record_chain_timing(
        &mut self,
        pending: &PendingChain,
        deferred: bool,
        fence_wait: std::time::Duration,
        finish_cpu: std::time::Duration,
        commit: std::time::Duration,
    ) {
        let timing = &mut self.chain_timing;
        timing.count += 1;
        timing.record += pending.timing.record;
        timing.drain += fence_wait + finish_cpu;
        timing.fence_wait += fence_wait;
        timing.finish_cpu += finish_cpu;
        timing.substitute += pending.timing.substitute;
        timing.substitute_mat_wait += pending.timing.substitute_mat_wait;
        timing.substitute_recon += pending.timing.substitute_recon;
        timing.substitute_clone += pending.timing.substitute_clone;
        timing.cpu_distinct += pending.timing.cpu_distinct;
        timing.clone_draws += pending.timing.clone_draws;
        timing.clone_lists += pending.timing.clone_lists;
        timing.clone_windows += pending.timing.clone_windows;
        timing.mat_live += pending.timing.mat_live;
        timing.mat_retained += pending.timing.mat_retained;
        timing.mat_window += pending.timing.mat_window;
        timing.window_fills += pending.timing.window_fills;
        timing.encode_parts += pending.timing.encode_parts;
        timing.mat_plane += pending.timing.mat_plane;
        timing.mat_seed += pending.timing.mat_seed;
        timing.plan += pending.timing.plan;
        timing.plan_pipeline += pending.timing.plan_pipeline;
        timing.plan_geometry += pending.timing.plan_geometry;
        timing.plan_texture += pending.timing.plan_texture;
        timing.retained_scans += pending.timing.retained_scans;
        timing.retained_held += pending.timing.retained_held;
        timing.submit += pending.timing.submit;
        timing.submit_set_plan += pending.timing.submit_set_plan;
        timing.submit_alloc_update += pending.timing.submit_alloc_update;
        timing.submit_arena_write += pending.timing.submit_arena_write;
        timing.submit_record += pending.timing.submit_record;
        timing.pipelines_created += pending.timing.pipelines_created;
        timing.pipe_hits += pending.timing.pipe_hits;
        timing.pipe_misses += pending.timing.pipe_misses;
        timing.spirv_hits += pending.timing.spirv_hits;
        timing.spirv_new += pending.timing.spirv_new;
        timing.pipe_naga += pending.timing.pipe_naga;
        timing.pipe_driver_create += pending.timing.pipe_driver_create;
        timing.samplers_created += pending.timing.samplers_created;
        timing.indexed_index_checked += pending.timing.indexed_index_checked;
        timing.indexed_index_refused += pending.timing.indexed_index_refused;
        timing.mirror_clamp_exact += pending.timing.mirror_clamp_exact;
        timing.mirror_clamp_fallback += pending.timing.mirror_clamp_fallback;
        timing.passes_created += pending.timing.passes_created;
        timing.resources_created += pending.timing.resources_created;
        timing.depth_images_created += pending.timing.depth_images_created;
        timing.pre += pending.timing.pre;
        timing.claimed_bindings += pending.timing.claimed_bindings;
        timing.distinct_claimed += pending.timing.distinct_claimed;
        timing.post += pending.timing.post;
        timing.commit += commit;
        timing.draws += pending.timing.draws;
        timing.passes += pending.timing.passes;
        timing.depth_unused_passes += pending.timing.depth_unused_passes;
        timing.depth_unused_pixels += pending.timing.depth_unused_pixels;
        timing.colour_store_unread_passes += pending.timing.colour_store_unread_passes;
        timing.colour_store_unread_pixels += pending.timing.colour_store_unread_pixels;
        timing.materialisations += pending.timing.materialisations;
        timing.conversions += pending.timing.conversions;
        timing.shader_conversions += pending.timing.shader_conversions;
        timing.byte_conversions += pending.timing.byte_conversions;
        timing.f11_seeds += pending.timing.f11_seeds;
        timing.overlay_seeds += pending.timing.overlay_seeds;
        timing.sets += pending.timing.sets;
        timing.sets_reused += pending.timing.sets_reused;
        timing.writes += pending.timing.writes;
        timing.fallback_groups += pending.timing.fallback_groups;
        timing.fallback_draws += pending.timing.fallback_draws;
        timing.arena_bytes += pending.timing.arena_bytes;
        timing.sa_dedup_hits += pending.timing.sa_dedup_hits;
        timing.sa_dedup_bytes += pending.timing.sa_dedup_bytes;
        timing.window_dedup_hits += pending.timing.window_dedup_hits;
        timing.window_dedup_bytes += pending.timing.window_dedup_bytes;
        timing.depth_dedup_hits += pending.timing.depth_dedup_hits;
        timing.depth_dedup_bytes += pending.timing.depth_dedup_bytes;
        timing.binds.add(pending.timing.binds);
        timing.vertex_hits += pending.timing.vertex_hits;
        timing.vertex_misses += pending.timing.vertex_misses;
        timing.forced_decodes += pending.timing.forced_decodes;
        timing.texture_hits += pending.timing.texture_hits;
        timing.texture_misses += pending.timing.texture_misses;
        timing.texture_upload_bytes += pending.timing.texture_upload_bytes;
        timing.texture_promotions +=
            self.state.textures.promotions() - pending.timing.promotions_before;
        timing.texture_evictions +=
            self.state.textures.evictions() - pending.timing.evictions_before;
        timing.texture_miss_reasons.evicted += pending.timing.texture_miss_reasons.evicted;
        timing.texture_miss_reasons.content_changed +=
            pending.timing.texture_miss_reasons.content_changed;
        timing.texture_miss_reasons.key_changed += pending.timing.texture_miss_reasons.key_changed;
        timing.texture_miss_reasons.never_seen += pending.timing.texture_miss_reasons.never_seen;
        let identity = vitars_platform::gpu::texture_identity_counts();
        timing
            .texture_identity
            .add(identity.since(self.identity_seen));
        self.identity_seen = identity;
        if deferred {
            timing.deferred += 1;
            if pending.readback_owed {
                timing.deferred_readback += 1;
            }
        } else {
            timing.sync += 1;
            if let Some(reason) = pending.refusal {
                timing.defer_refused[reason.index()] += 1;
            }
        }
        if timing.count >= 30 {
            let timing = std::mem::take(&mut self.chain_timing);
            let count = f64::from(timing.count);
            tracing::info!(
                target: "vitars::gxm",
                "gxm vulkan: chain timing over {} chains: record {:.1}ms drain {:.1}ms (fence-wait {:.1}ms finish {:.1}ms) avg, {:.0} draws/chain, {:.1} materialisations/chain, {:.1} conversions/chain (shader {:.1} byte {:.1}), {:.1} f11-seeds/chain, {:.1} overlay-seeds/chain, {:.1} window-fills/chain, {:.1} encode-parts/chain, {:.0} sets/chain ({:.0} reused), {:.0} writes/chain, set-fallback-groups {:.1} set-fallback-draws {:.1}/chain, binds desc-full {:.0} desc-tex {:.0} vertex {:.0} index {:.0} pipeline {:.0} viewport {:.0} scissor {:.0} stencil {:.0}/chain, {:.0} arena KB/chain (geom {:.0} sa {:.0} win {:.0} depth {:.0} pad {:.0}), {:.0} sa-dedup {:.0}KB win-dedup {:.0} {:.0}KB depth-dedup {:.0} {:.0}KB/chain, {:.0} vertex-cache hits/chain, {:.0} misses/chain, {:.0} forced-decodes {:.0} tex-hits {:.0} tex-misses {:.0} tex-uploadKB {:.0} tex-promotions/chain, {} pipelines {} samplers held, {} resident geometry KB, substitute {:.1}ms (mat-wait {:.1}ms/{:.1} sites live {:.1} retained {:.1} window {:.1} plane {:.1} seed {:.1}, recon {:.1}ms cpu-distinct {:.1}, clone {:.1}ms clone-draws {:.0} clone-lists {:.1} clone-windows {:.1}, scan {:.1}ms) ({:.0} claimed bindings {:.0} distinct) plan {:.1}ms (pipe {:.1} geom {:.1} tex {:.1} rest {:.1}) retained {:.0} held {:.0} scans/chain submit {:.1}ms (partial set-plan {:.1} alloc-update {:.1} arena-write {:.1} record {:.1}), pipe-new {:.1} pipe-hit {:.1} pipe-miss {:.1} spirv-hit {:.1} spirv-new {:.1} naga {:.2}ms driver-create {:.2}ms sampler-new {:.1} pass-new {:.1} res-new {:.1} depth-new {:.1}/chain mid-drain {:.1}ms {:.1} mid-drains/chain, deferred {} sync {} defer-refused presentable {} depth-writeback {} commit-cap {} deferred-readback {}, outside record pre {:.1}ms post {:.1}ms commit {:.1}ms, {:.0} tex-evictions/chain tex-cacheKB {} tex-miss-reasons evicted {:.0} content {:.0} key {:.0} new {:.0}, identity/chain restored snapshot {:.1} palette {:.1} minted no-history {:.1} history-miss {:.1} replaced {:.1} palette {:.1} hashedKB {:.0}, {:.1} passes/chain depth-unused {:.1} passes {:.2}Mpx/chain colour-store-unread {:.1} passes {:.2}Mpx/chain, indexed-index-checked {:.1} indexed-index-refused {:.1} mirror-clamp-exact {:.1} mirror-clamp-fallback {:.1}/chain, refused {}",
                timing.count,
                timing.record.as_secs_f64() * 1000.0 / count,
                timing.drain.as_secs_f64() * 1000.0 / count,
                timing.fence_wait.as_secs_f64() * 1000.0 / count,
                timing.finish_cpu.as_secs_f64() * 1000.0 / count,
                timing.draws as f64 / count,
                timing.materialisations as f64 / count,
                timing.conversions as f64 / count,
                timing.shader_conversions as f64 / count,
                timing.byte_conversions as f64 / count,
                timing.f11_seeds as f64 / count,
                timing.overlay_seeds as f64 / count,
                timing.window_fills as f64 / count,
                timing.encode_parts as f64 / count,
                timing.sets as f64 / count,
                timing.sets_reused as f64 / count,
                timing.writes as f64 / count,
                timing.fallback_groups as f64 / count,
                timing.fallback_draws as f64 / count,
                timing.binds.descriptor_full as f64 / count,
                timing.binds.descriptor_texture as f64 / count,
                timing.binds.vertex as f64 / count,
                timing.binds.index as f64 / count,
                timing.binds.pipeline as f64 / count,
                timing.binds.viewport as f64 / count,
                timing.binds.scissor as f64 / count,
                timing.binds.stencil as f64 / count,
                timing.arena_bytes.total() as f64 / count / 1024.0,
                timing.arena_bytes.geometry as f64 / count / 1024.0,
                timing.arena_bytes.sa as f64 / count / 1024.0,
                timing.arena_bytes.window as f64 / count / 1024.0,
                timing.arena_bytes.depth as f64 / count / 1024.0,
                timing.arena_bytes.pad as f64 / count / 1024.0,
                timing.sa_dedup_hits as f64 / count,
                timing.sa_dedup_bytes as f64 / count / 1024.0,
                timing.window_dedup_hits as f64 / count,
                timing.window_dedup_bytes as f64 / count / 1024.0,
                timing.depth_dedup_hits as f64 / count,
                timing.depth_dedup_bytes as f64 / count / 1024.0,
                timing.vertex_hits as f64 / count,
                timing.vertex_misses as f64 / count,
                timing.forced_decodes as f64 / count,
                timing.texture_hits as f64 / count,
                timing.texture_misses as f64 / count,
                timing.texture_upload_bytes as f64 / count / 1024.0,
                timing.texture_promotions as f64 / count,
                self.state.pipeline.len(),
                self.state.samplers.len(),
                self.state.vertices.gpu_bytes() / 1024,
                timing.substitute.as_secs_f64() * 1000.0 / count,
                timing.substitute_mat_wait.as_secs_f64() * 1000.0 / count,
                (timing.mat_live + timing.mat_retained + timing.mat_window + timing.mat_plane)
                    as f64
                    / count,
                timing.mat_live as f64 / count,
                timing.mat_retained as f64 / count,
                timing.mat_window as f64 / count,
                timing.mat_plane as f64 / count,
                timing.mat_seed as f64 / count,
                timing.substitute_recon.as_secs_f64() * 1000.0 / count,
                timing.cpu_distinct as f64 / count,
                timing.substitute_clone.as_secs_f64() * 1000.0 / count,
                timing.clone_draws as f64 / count,
                timing.clone_lists as f64 / count,
                timing.clone_windows as f64 / count,
                timing
                    .substitute
                    .saturating_sub(
                        timing.substitute_mat_wait
                            + timing.substitute_recon
                            + timing.substitute_clone,
                    )
                    .as_secs_f64()
                    * 1000.0
                    / count,
                timing.claimed_bindings as f64 / count,
                timing.distinct_claimed as f64 / count,
                timing.plan.as_secs_f64() * 1000.0 / count,
                timing.plan_pipeline.as_secs_f64() * 1000.0 / count,
                timing.plan_geometry.as_secs_f64() * 1000.0 / count,
                timing.plan_texture.as_secs_f64() * 1000.0 / count,
                plan_rest(
                    timing.plan,
                    timing.plan_pipeline,
                    timing.plan_geometry,
                    timing.plan_texture,
                )
                .as_secs_f64()
                    * 1000.0
                    / count,
                timing.retained_held as f64 / count,
                timing.retained_scans as f64 / count,
                timing.submit.as_secs_f64() * 1000.0 / count,
                timing.submit_set_plan.as_secs_f64() * 1000.0 / count,
                timing.submit_alloc_update.as_secs_f64() * 1000.0 / count,
                timing.submit_arena_write.as_secs_f64() * 1000.0 / count,
                timing.submit_record.as_secs_f64() * 1000.0 / count,
                timing.pipelines_created as f64 / count,
                timing.pipe_hits as f64 / count,
                timing.pipe_misses as f64 / count,
                timing.spirv_hits as f64 / count,
                timing.spirv_new as f64 / count,
                timing.pipe_naga.as_secs_f64() * 1000.0 / count,
                timing.pipe_driver_create.as_secs_f64() * 1000.0 / count,
                timing.samplers_created as f64 / count,
                timing.passes_created as f64 / count,
                timing.resources_created as f64 / count,
                timing.depth_images_created as f64 / count,
                timing.mid_drain.as_secs_f64() * 1000.0 / count,
                timing.mid_drains as f64 / count,
                timing.deferred,
                timing.sync,
                timing.defer_refused[0],
                timing.defer_refused[1],
                timing.defer_refused[2],
                timing.deferred_readback,
                timing.pre.as_secs_f64() * 1000.0 / count,
                timing.post.as_secs_f64() * 1000.0 / count,
                timing.commit.as_secs_f64() * 1000.0 / count,
                timing.texture_evictions as f64 / count,
                self.state.textures.bytes() / 1024,
                timing.texture_miss_reasons.evicted as f64 / count,
                timing.texture_miss_reasons.content_changed as f64 / count,
                timing.texture_miss_reasons.key_changed as f64 / count,
                timing.texture_miss_reasons.never_seen as f64 / count,
                timing.texture_identity.snapshot_restored as f64 / count,
                timing.texture_identity.palette_restored as f64 / count,
                timing.texture_identity.minted_no_history as f64 / count,
                timing.texture_identity.minted_history_miss as f64 / count,
                timing.texture_identity.minted_replaced as f64 / count,
                timing.texture_identity.palette_minted as f64 / count,
                timing.texture_identity.hashed_bytes as f64 / count / 1024.0,
                timing.passes as f64 / count,
                timing.depth_unused_passes as f64 / count,
                timing.depth_unused_pixels as f64 / count / 1_000_000.0,
                timing.colour_store_unread_passes as f64 / count,
                timing.colour_store_unread_pixels as f64 / count / 1_000_000.0,
                timing.indexed_index_checked as f64 / count,
                timing.indexed_index_refused as f64 / count,
                timing.mirror_clamp_exact as f64 / count,
                timing.mirror_clamp_fallback as f64 / count,
                refusal_counts(&timing.refusals),
            );
        }
    }
}
