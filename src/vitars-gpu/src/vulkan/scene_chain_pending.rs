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
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::draw::BindCounts;
use super::refusal::IneligibleReason;
use super::scene_plan_spares::ArenaBytes;
use super::scene_renderer::GxmChainTarget;
use super::scene_renderer::GxmFinalImage;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::InFlight;
use super::scene_retained_colour::LiveColour;
use super::scene_retained_targets::DepthWritebackPlan;
use super::scene_retained_targets::RETAINED_CAP;
use super::scene_surface_stats::ChainSurfaceDiag;
use super::scene_surface_stats::log_chain_surface_stats;
use super::texture_cache::TextureMissReasons;
use vitars_platform::gpu::RenderScene;
use vitars_platform::gpu::RttTarget;

/// Why a submitted chain may not be held across the next
/// frame: the gate's verdict, counted in the timing line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeferRefusal {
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
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::NotPresentable => "final not presentable",
            Self::DepthWriteback => "depth writeback owed",
            Self::CommitCap => "commit could evict past the retained cap",
        }
    }

    pub(crate) fn index(self) -> usize {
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
pub(crate) fn defer_refusal(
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
pub(crate) struct ChainSceneMeta {
    pub(crate) target: Option<RttTarget>,
    pub(crate) depth_addr: u32,
    pub(crate) depth_load_addr: u32,
    pub(crate) stencil_addr: u32,
    pub(crate) depth_extent: Option<(u32, u32)>,
}

impl ChainSceneMeta {
    pub(crate) fn of(scene: &RenderScene) -> Self {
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
pub(crate) struct PendingTiming {
    /// Chain preparation before the record loop and
    /// bookkeeping after it, outside `record`.
    pub(crate) pre: std::time::Duration,
    /// Claimed bindings substitution served from an
    /// earlier surface, and their distinct binding sets.
    pub(crate) claimed_bindings: u64,
    pub(crate) distinct_claimed: u64,
    pub(crate) post: std::time::Duration,
    pub(crate) record: std::time::Duration,
    pub(crate) substitute: std::time::Duration,
    /// Substitution's split: materialisation wait
    /// against reconstruction against the scene clone,
    /// the distinct CPU actions and clone draws behind
    /// them, and materialisations by site. The scan is
    /// what substitute leaves after the three.
    pub(crate) substitute_mat_wait: std::time::Duration,
    pub(crate) substitute_recon: std::time::Duration,
    pub(crate) substitute_clone: std::time::Duration,
    pub(crate) cpu_distinct: u64,
    pub(crate) clone_draws: u64,
    pub(crate) clone_lists: u64,
    pub(crate) clone_windows: u64,
    pub(crate) mat_live: u64,
    pub(crate) mat_retained: u64,
    pub(crate) mat_window: u64,
    pub(crate) window_fills: u64,
    pub(crate) encode_parts: u64,
    pub(crate) mat_plane: u64,
    pub(crate) mat_seed: u64,
    pub(crate) plan: std::time::Duration,
    pub(crate) plan_pipeline: std::time::Duration,
    pub(crate) plan_geometry: std::time::Duration,
    pub(crate) plan_texture: std::time::Duration,
    pub(crate) retained_scans: u64,
    pub(crate) retained_held: u64,
    pub(crate) submit: std::time::Duration,
    pub(crate) submit_set_plan: std::time::Duration,
    pub(crate) submit_alloc_update: std::time::Duration,
    pub(crate) submit_arena_write: std::time::Duration,
    pub(crate) submit_record: std::time::Duration,
    pub(crate) pipelines_created: u64,
    pub(crate) pipe_hits: u64,
    pub(crate) pipe_misses: u64,
    pub(crate) spirv_hits: u64,
    pub(crate) spirv_new: u64,
    pub(crate) pipe_naga: std::time::Duration,
    pub(crate) pipe_driver_create: std::time::Duration,
    pub(crate) samplers_created: u64,
    pub(crate) indexed_index_checked: u64,
    pub(crate) indexed_index_refused: u64,
    pub(crate) mirror_clamp_exact: u64,
    pub(crate) mirror_clamp_fallback: u64,
    pub(crate) passes_created: u64,
    pub(crate) resources_created: u64,
    pub(crate) depth_images_created: u64,
    pub(crate) draws: u64,
    /// Submitted passes, captured before the finish
    /// drains the flights that carried them.
    pub(crate) passes: u64,
    pub(crate) materialisations: u64,
    pub(crate) conversions: u64,
    pub(crate) shader_conversions: u64,
    pub(crate) byte_conversions: u64,
    pub(crate) f11_seeds: u64,
    pub(crate) overlay_seeds: u64,
    pub(crate) sets: u64,
    pub(crate) sets_reused: u64,
    pub(crate) writes: u64,
    pub(crate) fallback_groups: u64,
    pub(crate) fallback_draws: u64,
    pub(crate) arena_bytes: ArenaBytes,
    pub(crate) sa_dedup_hits: u64,
    pub(crate) sa_dedup_bytes: u64,
    pub(crate) window_dedup_hits: u64,
    pub(crate) window_dedup_bytes: u64,
    pub(crate) depth_dedup_hits: u64,
    pub(crate) depth_dedup_bytes: u64,
    pub(crate) depth_unused_pixels: u64,
    pub(crate) depth_unused_passes: u64,
    pub(crate) colour_store_unread_pixels: u64,
    pub(crate) colour_store_unread_passes: u64,
    pub(crate) binds: BindCounts,
    pub(crate) vertex_hits: u64,
    pub(crate) vertex_misses: u64,
    pub(crate) forced_decodes: u64,
    pub(crate) texture_hits: u64,
    pub(crate) texture_misses: u64,
    pub(crate) texture_upload_bytes: u64,
    /// Promotion and eviction totals when recording
    /// began. Uploads enter the retained cache at the
    /// drain, after recording, so a delta taken at record
    /// time reads zero however many misses the chain
    /// paid; the finish differences these baselines.
    pub(crate) promotions_before: u64,
    pub(crate) evictions_before: u64,
    /// Why this chain's counted misses missed, split at
    /// planning time; see `TextureMissReasons`.
    pub(crate) texture_miss_reasons: TextureMissReasons,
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
    pub(crate) flights: Vec<(Option<usize>, InFlight)>,
    pub(crate) targets: Vec<GxmChainTarget>,
    pub(crate) live: Vec<LiveColour>,
    pub(crate) metas: Vec<ChainSceneMeta>,
    /// Depth writebacks owed, by the target entry each
    /// rides: a colour pass's own entry, a depth-only
    /// pass's the presented entry.
    pub(crate) depth_plans: Vec<(usize, DepthWritebackPlan)>,
    pub(crate) presentable: bool,
    /// A small target's colour readback crosses at the
    /// finish: counted where the chain was held, so the
    /// timing line proves the hold carried it.
    pub(crate) readback_owed: bool,
    pub(crate) predicted: Option<GxmFinalImage>,
    pub(crate) refusal: Option<DeferRefusal>,
    /// The sampled surface diagnostic, on every thirtieth
    /// chain: logged and cleared at the finish, before commit.
    pub(crate) surface_diag: Option<ChainSurfaceDiag>,
    pub(crate) timing: PendingTiming,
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
                Ok(writeback) => pending.targets[*index].depth_writeback.extend(writeback),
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
        self.commit_finished_chain(&mut pending);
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
