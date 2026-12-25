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

    pub(super) fn index(self) -> usize {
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
}
