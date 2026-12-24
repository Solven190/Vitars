//! A submitted chain held across the guest's next frame.
//!
//! Submission registers every surface logically, so what
//! remains at the chain's end is only proof and ownership:
//! the fence wait, the readbacks, the depth writebacks and
//! the commit that records the standing images. Holding
//! that tail until the next present lets the GPU run this
//! chain while the guest builds the next frame, instead of
//! the CPU waiting the drain serially after recording.
//! Pipelined, the caller finishes it at the next present
//! job's start, overlapped with the guest frame after that,
//! so the drain leaves the serial present head too. The
//! present quad samples the predicted final image queued
//! behind the chain on the same queue, so the picture is
//! exact before the fence is ever waited.
//!
//! A chain may be held when its final image presents
//! directly, no depth writeback is owed, and the commit
//! cannot evict the final image the quad is sampling. A
//! colour readback does not refuse the hold: its copy is
//! already queued in the pass that painted it, so the
//! bytes harvest at the deferred finish with no extra
//! fence, and the caller writes them back to guest memory
//! then - synchronously at that finish, or pipelined at
//! the present head after it, two heads after submission,
//! so a guest reading the target during the intervening
//! frames sees an earlier frame's bytes, as it would from
//! a GPU write it never synchronised with. The writeback's own ownership
//! guards drop the write if the guest recycled the
//! memory meanwhile. A depth writeback still refuses:
//! its copy is not queued at submission, so deferring it
//! would serialise a fresh submission and fence wait at
//! the finish instead of overlapping anything. Anything
//! refused finishes synchronously, exactly as before.

use super::*;

/// Why a submitted chain may not be held across the next
/// frame: the gate's verdict, counted in the timing line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DeferRefusal {
    /// The final image does not present directly, so the
    /// picture crosses by readback at the fence.
    NotPresentable,
    /// A depth writeback plan is owed to guest memory.
    DepthWriteback,
    /// The commit could clear the retained store past its
    /// cap and evict the final image being presented.
    CommitCap,
}

impl DeferRefusal {
    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::NotPresentable => "final not presentable",
            Self::DepthWriteback => "depth writeback owed",
            Self::CommitCap => "commit could evict past the retained cap",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::NotPresentable => 0,
            Self::DepthWriteback => 1,
            Self::CommitCap => 2,
        }
    }
}

/// The deferral gate, judged whole at submission. The cap
/// check is conservative: retained bytes plus every record
/// the commit will make must stay under the cap, so no
/// record can clear the store wholesale under the final
/// image, whatever the replaced entries would have freed.
pub(super) fn defer_refusal(
    presentable: bool,
    predicted: bool,
    depth_writeback: bool,
    retained_bytes: usize,
    record_bytes: usize,
) -> Option<DeferRefusal> {
    if !presentable || !predicted {
        Some(DeferRefusal::NotPresentable)
    } else if depth_writeback {
        Some(DeferRefusal::DepthWriteback)
    } else if retained_bytes.saturating_add(record_bytes) > RETAINED_CAP {
        Some(DeferRefusal::CommitCap)
    } else {
        None
    }
}

/// The slim scene identity a submitted chain carries to
/// its finish: invalidation on a failed drain names these
/// surfaces, and nothing at the finish needs a draw. The
/// scenes themselves are not cloned; their geometry bytes
/// would copy whole every frame.
pub(super) struct ChainSceneMeta {
    pub(super) target: Option<RttTarget>,
    pub(super) depth_addr: u32,
    pub(super) depth_load_addr: u32,
    pub(super) stencil_addr: u32,
    pub(super) depth_extent: Option<(u32, u32)>,
}

impl ChainSceneMeta {
    pub(super) fn of(scene: &RenderScene) -> Self {
        Self {
            target: scene.target,
            depth_addr: scene.depth_addr,
            depth_load_addr: scene.depth_load_addr,
            stencil_addr: scene.stencil_addr,
            depth_extent: scene.depth_extent,
        }
    }
}

/// What recording one chain spent, carried to the finish
/// so the timing line counts the chain whole whenever its
/// fence is waited.
pub(super) struct PendingTiming {
    /// Chain preparation before the record loop and
    /// bookkeeping after it, outside `record`.
    pub(super) pre: std::time::Duration,
    /// Claimed bindings substitution served from an
    /// earlier surface, and their distinct binding sets.
    pub(super) claimed_bindings: u64,
    pub(super) distinct_claimed: u64,
    pub(super) post: std::time::Duration,
    pub(super) record: std::time::Duration,
    pub(super) substitute: std::time::Duration,
    /// Substitution's split: materialisation wait
    /// against reconstruction against the scene clone,
    /// the distinct CPU actions and clone draws behind
    /// them, and materialisations by site. The scan is
    /// what substitute leaves after the three.
    pub(super) substitute_mat_wait: std::time::Duration,
    pub(super) substitute_recon: std::time::Duration,
    pub(super) substitute_clone: std::time::Duration,
    pub(super) cpu_distinct: u64,
    pub(super) clone_draws: u64,
    pub(super) mat_live: u64,
    pub(super) mat_retained: u64,
    pub(super) mat_window: u64,
    pub(super) window_fills: u64,
    pub(super) encode_parts: u64,
    pub(super) mat_plane: u64,
    pub(super) mat_seed: u64,
    pub(super) plan: std::time::Duration,
    pub(super) plan_pipeline: std::time::Duration,
    pub(super) plan_geometry: std::time::Duration,
    pub(super) plan_texture: std::time::Duration,
    pub(super) retained_scans: u64,
    pub(super) retained_held: u64,
    pub(super) submit: std::time::Duration,
    pub(super) submit_set_plan: std::time::Duration,
    pub(super) submit_alloc_update: std::time::Duration,
    pub(super) submit_arena_write: std::time::Duration,
    pub(super) submit_record: std::time::Duration,
    pub(super) pipelines_created: u64,
    pub(super) pipe_hits: u64,
    pub(super) pipe_misses: u64,
    pub(super) spirv_hits: u64,
    pub(super) spirv_new: u64,
    pub(super) pipe_naga: std::time::Duration,
    pub(super) pipe_driver_create: std::time::Duration,
    pub(super) samplers_created: u64,
    pub(super) passes_created: u64,
    pub(super) resources_created: u64,
    pub(super) depth_images_created: u64,
    pub(super) draws: u64,
    /// Submitted passes, captured before the finish
    /// drains the flights that carried them.
    pub(super) passes: u64,
    pub(super) materialisations: u64,
    pub(super) conversions: u64,
    pub(super) shader_conversions: u64,
    pub(super) byte_conversions: u64,
    pub(super) f11_seeds: u64,
    pub(super) overlay_seeds: u64,
    pub(super) sets: u64,
    pub(super) sets_reused: u64,
    pub(super) writes: u64,
    pub(super) fallback_groups: u64,
    pub(super) fallback_draws: u64,
    pub(super) arena_bytes: ArenaBytes,
    pub(super) sa_dedup_hits: u64,
    pub(super) sa_dedup_bytes: u64,
    pub(super) window_dedup_hits: u64,
    pub(super) window_dedup_bytes: u64,
    pub(super) depth_dedup_hits: u64,
    pub(super) depth_dedup_bytes: u64,
    pub(super) depth_unused_pixels: u64,
    pub(super) depth_unused_passes: u64,
    pub(super) colour_store_unread_pixels: u64,
    pub(super) colour_store_unread_passes: u64,
    pub(super) binds: BindCounts,
    pub(super) vertex_hits: u64,
    pub(super) vertex_misses: u64,
    pub(super) forced_decodes: u64,
    pub(super) texture_hits: u64,
    pub(super) texture_misses: u64,
    pub(super) texture_upload_bytes: u64,
    /// Promotion and eviction totals when recording
    /// began. Uploads enter the retained cache at the
    /// drain, after recording, so a delta taken at record
    /// time reads zero however many misses the chain
    /// paid; the finish differences these baselines.
    pub(super) promotions_before: u64,
    pub(super) evictions_before: u64,
    /// Why this chain's counted misses missed, split at
    /// planning time; see `TextureMissReasons`.
    pub(super) texture_miss_reasons: TextureMissReasons,
}

/// One chain submitted whole and not yet finished: its
/// flights, targets and live surfaces, the writebacks it
/// owes planned, and the gate's verdict. The caller holds
/// it across the guest's next frame where the gate allows
/// and finishes it at the next present; dropping it
/// unfinished idles the device through its flights and
/// leaves the renderer refusing further chains, so the
/// finish is owed on every path.
pub struct PendingChain {
    pub(super) flights: Vec<(Option<usize>, InFlight)>,
    pub(super) targets: Vec<GxmChainTarget>,
    pub(super) live: Vec<LiveColour>,
    pub(super) metas: Vec<ChainSceneMeta>,
    /// Depth writebacks owed, by the target entry each
    /// rides: a colour pass's own entry, a depth-only
    /// pass's the presented entry.
    pub(super) depth_plans: Vec<(usize, DepthWritebackPlan)>,
    pub(super) presentable: bool,
    /// A small target's colour readback crosses at the
    /// finish: counted where the chain was held, so the
    /// timing line proves the hold carried it.
    pub(super) readback_owed: bool,
    pub(super) predicted: Option<GxmFinalImage>,
    pub(super) refusal: Option<DeferRefusal>,
    /// The sampled surface diagnostic, on every thirtieth
    /// chain: logged and cleared at the finish, before commit.
    pub(super) surface_diag: Option<ChainSurfaceDiag>,
    pub(super) timing: PendingTiming,
}

impl PendingChain {
    /// Whether the gate allows holding this chain across
    /// the guest's next frame.
    pub fn deferrable(&self) -> bool {
        self.refusal.is_none()
    }

    /// Why the gate refused deferral, where it did.
    pub fn defer_refusal_reason(&self) -> Option<&'static str> {
        self.refusal.map(DeferRefusal::as_str)
    }

    /// The final picture still on the GPU, as submission
    /// already knows it: the present quad samples it
    /// queued behind the chain. `Some` exactly where the
    /// finished chain's last target carries a final image
    /// the gate could prove at submission; the finish
    /// confirms the same handle.
    pub fn predicted_final_image(&self) -> Option<GxmFinalImage> {
        self.predicted
    }
}

/// What submitting a whole chain concluded. One a frame,
/// moved whole into the caller's held slot: boxing it
/// would allocate per frame to shrink a value that never
/// sits in a collection.
#[allow(clippy::large_enum_variant)]
pub enum ChainSubmission {
    /// Every scene submitted, in submission order; the
    /// finish is owed before another chain submits.
    Drawn(PendingChain),
    /// One scene or the chain shape was refused whole;
    /// nothing is held, so the caller falls back whole-frame.
    Ineligible(IneligibleReason),
}

impl GxmSceneRenderer {
    /// Finish a submitted chain: wait its fences, read back
    /// what the CPU is owed, and commit its standing images
    /// and depth stores. `deferred` states whether the
    /// caller held the chain across a guest frame, for the
    /// timing line. A drain or readback error invalidates
    /// the chain's surfaces whole, as a synchronous failure
    /// always has: another writer draws that frame instead,
    /// and no target is handed back.
    pub fn finish_chain(
        &mut self,
        device: &Device,
        mut pending: PendingChain,
        deferred: bool,
    ) -> Result<Vec<GxmChainTarget>, VulkanError> {
        self.chain_pending = false;
        let (fence_wait, finish_cpu) = match self.drain_flights(
            device,
            &mut pending.flights,
            &mut pending.targets,
            &mut pending.live,
        ) {
            Ok(split) => split,
            Err(error) => {
                self.recycle_live(&mut pending.live);
                self.invalidate_metas(&pending.metas);
                return Err(error);
            }
        };
        if let Some(diag) = &pending.surface_diag {
            log_chain_surface_stats(&mut pending.targets, diag);
        }
        let commit_started = std::time::Instant::now();
        // Stored depth-stencil small enough for a CPU reader
        // is read back for guest memory before anything
        // commits, so the retained cap can never evict the
        // surface under the readback.
        for (index, plan) in pending.depth_plans.iter() {
            match self.read_depth_writeback(device, *plan) {
                Ok(writeback) => pending.targets[*index]
                    .depth_writeback
                    .extend(writeback),
                Err(error) => {
                    self.record_chain_timing(
                        &pending,
                        deferred,
                        fence_wait,
                        finish_cpu,
                        commit_started.elapsed(),
                    );
                    self.recycle_live(&mut pending.live);
                    self.invalidate_metas(&pending.metas);
                    return Err(error);
                }
            }
        }
        // The whole chain drew: only now do its standing
        // images become the retained surfaces, in pass order
        // so a composed target's latest image is the one kept
        // and cap eviction can never fire under a live frame.
        // An in-place composition rendered into its source
        // slot's image: ownership moves to the composing
        // slot and the source records nothing, so the image
        // is recorded once, as the latest surface.
        for index in 0..pending.live.len() {
            if let Some(source) = pending.live[index].adopted_from.take() {
                pending.live[index].owned = pending.live[source].owned.take();
                pending.live[source].standing = false;
            }
        }
        let destroy_device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, destroy_device.clone());
        let mut destroy_colour =
            colour_recycler(&mut self.colour_pool, destroy_device.clone());
        for (drawn, slot) in pending.targets.iter().zip(&mut pending.live) {
            if !slot.standing {
                if let Some(image) = slot.owned.take() {
                    destroy_colour(image);
                }
                continue;
            }
            let surface = slot.surface;
            let target = RttTarget {
                data_addr: surface.addr,
                width: surface.width,
                height: surface.height,
                format: surface.format,
                gamma: surface.gamma,
                msaa_downscale: false,
                multisample: 0,
                stride_px: surface.stride_px,
            };
            let bytes = ColourKind::of(&target).readback_size(target.width, target.height)
                as usize;
            // The slot's surface is the stored identity:
            // a raw pass records its sample grid, whose
            // CPU bytes the resolved readback never spells.
            // Only CPU bytes of the stored extent stand.
            let cpu = slot
                .cpu
                .clone()
                .filter(|cpu| cpu.len() == bytes)
                .or_else(|| {
                    (!drawn.raw_msaa && !drawn.rgba.is_empty()).then(|| drawn.rgba.clone())
                });
            debug_assert!(slot.owned.is_some() || cpu.is_some());
            record_colour(
                &mut self.state.retained,
                &mut self.state.depth,
                retained_key(&target),
                slot.owned.take(),
                cpu,
                bytes,
                &mut destroy,
                &mut destroy_colour,
            );
        }
        drop(destroy);
        drop(destroy_colour);
        // The final composite survives its own depth
        // store at commit, as it kept standing in the
        // chain: retiring it here would leave the frame
        // no final image to present.
        let keep = pending
            .presentable
            .then(|| pending.targets.last().map(|last| last.data_addr))
            .flatten();
        self.commit_pending_depth_keeping(keep);
        // The final picture, still on the GPU, when its
        // retained image survived commit standing and
        // sampleable. Commit may have retired it (a depth
        // store over it, the cap): then the caller falls
        // back to the readback bytes, so the retained store
        // is checked rather than assumed. A deferred chain's
        // gate already proved the cap cannot fire, and its
        // predicted image is the one confirmed here.
        if pending.presentable
            && let Some(last) = pending.targets.last_mut()
            && last.rgba.is_empty()
        {
            let key = (
                last.data_addr,
                last.width,
                last.height,
                last.stride_px,
                last.format,
                last.gamma,
            );
            if let Some(gpu) = self
                .state
                .retained
                .images
                .get(&key)
                .and_then(|entry| entry.gpu.as_ref())
                .filter(|gpu| gpu.present_view != vk::ImageView::null() && gpu.initialized)
            {
                last.final_image = Some(GxmFinalImage {
                    image: gpu.image,
                    view: gpu.present_view,
                    width: gpu.width,
                    height: gpu.height,
                });
            }
        }
        self.record_chain_timing(
            &pending,
            deferred,
            fence_wait,
            finish_cpu,
            commit_started.elapsed(),
        );
        Ok(pending.targets)
    }

    /// Count one finished chain into the timing line,
    /// logged every 30 chains: whether the drain was fence
    /// wait or finish CPU, and whether the chain was held
    /// across a guest frame or finished synchronously, and
    /// why deferral refused where it did. A deferred chain
    /// whose fence wait has collapsed is the pipelining
    /// proof; a sync chain names its refusal family.
    fn record_chain_timing(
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
        timing.texture_miss_reasons.key_changed +=
            pending.timing.texture_miss_reasons.key_changed;
        timing.texture_miss_reasons.never_seen +=
            pending.timing.texture_miss_reasons.never_seen;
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
                "gxm vulkan: chain timing over {} chains: record {:.1}ms drain {:.1}ms (fence-wait {:.1}ms finish {:.1}ms) avg, {:.0} draws/chain, {:.1} materialisations/chain, {:.1} conversions/chain (shader {:.1} byte {:.1}), {:.1} f11-seeds/chain, {:.1} overlay-seeds/chain, {:.1} window-fills/chain, {:.1} encode-parts/chain, {:.0} sets/chain ({:.0} reused), {:.0} writes/chain, set-fallback-groups {:.1} set-fallback-draws {:.1}/chain, binds desc-full {:.0} desc-tex {:.0} vertex {:.0} index {:.0} pipeline {:.0} viewport {:.0} scissor {:.0} stencil {:.0}/chain, {:.0} arena KB/chain (geom {:.0} sa {:.0} win {:.0} depth {:.0} pad {:.0}), {:.0} sa-dedup {:.0}KB win-dedup {:.0} {:.0}KB depth-dedup {:.0} {:.0}KB/chain, {:.0} vertex-cache hits/chain, {:.0} misses/chain, {:.0} forced-decodes {:.0} tex-hits {:.0} tex-misses {:.0} tex-uploadKB {:.0} tex-promotions/chain, {} pipelines {} samplers held, {} resident geometry KB, substitute {:.1}ms (mat-wait {:.1}ms/{:.1} sites live {:.1} retained {:.1} window {:.1} plane {:.1} seed {:.1}, recon {:.1}ms cpu-distinct {:.1}, clone {:.1}ms clone-draws {:.0}, scan {:.1}ms) ({:.0} claimed bindings {:.0} distinct) plan {:.1}ms (pipe {:.1} geom {:.1} tex {:.1} rest {:.1}) retained {:.0} held {:.0} scans/chain submit {:.1}ms (partial set-plan {:.1} alloc-update {:.1} arena-write {:.1} record {:.1}), pipe-new {:.1} pipe-hit {:.1} pipe-miss {:.1} spirv-hit {:.1} spirv-new {:.1} naga {:.2}ms driver-create {:.2}ms sampler-new {:.1} pass-new {:.1} res-new {:.1} depth-new {:.1}/chain mid-drain {:.1}ms {:.1} mid-drains/chain, deferred {} sync {} defer-refused presentable {} depth-writeback {} commit-cap {} deferred-readback {}, outside record pre {:.1}ms post {:.1}ms commit {:.1}ms, {:.0} tex-evictions/chain tex-cacheKB {} tex-miss-reasons evicted {:.0} content {:.0} key {:.0} new {:.0}, identity/chain restored snapshot {:.1} palette {:.1} minted no-history {:.1} history-miss {:.1} replaced {:.1} palette {:.1} hashedKB {:.0}, {:.1} passes/chain depth-unused {:.1} passes {:.2}Mpx/chain colour-store-unread {:.1} passes {:.2}Mpx/chain, refused {}",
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
                self.state.pipelines.len(),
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
                refusal_counts(&timing.refusals),
            );
        }
    }
}
