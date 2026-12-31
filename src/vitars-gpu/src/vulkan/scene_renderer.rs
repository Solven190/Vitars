//! The scene renderer and its chain timing: the state
//! one renderer owns across scenes and chains, and the
//! outcomes a caller draws through.
//!
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use std::sync::Arc;

use vitars_platform::gpu::TextureIdentityCounts;

use super::draw::BindCounts;
use super::refusal::{IneligibleReason, RefusalCounts};
use super::scene_convert_support::ConvertSupport;
use super::scene_depth_image::DepthImage;
use super::scene_depth_store::{depth_guest_bytes, stencil_guest_bytes};
use super::scene_live_state::Graveyard;
use super::scene_plan_spares::ArenaBytes;
use super::scene_resources::{ConvertedImage, SceneResources};
use super::scene_retained_colour::ColourImage;
use super::scene_state::GxmState;
use super::texture_cache::TextureMissReasons;
use crate::renderer::facts::{
    EarlierColourSurface, EarlierDepthPlane, PreChainStore, RetainedDepthSurface,
};

/// One chain target: its guest colour address and extent, with
/// attachment bytes in tight rows only where the CPU needs
/// them. The caller presents the last one and writes the
/// small ones back to guest memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmChainTarget {
    pub data_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_px: u32,
    pub format: u32,
    pub gamma: bool,
    /// The surface stores raw multisamples in guest
    /// memory at the stored extent, not the resolved
    /// picture `width` x `height` names: `rgba` is that
    /// resolved picture for presentation, never bytes a
    /// writeback may land in the raw sample grid.
    pub raw_msaa: bool,
    /// Attachment bytes, tight rows: RGBA8, RGBA16F halves or
    /// raw64 register words by the surface's kind. Filled for
    /// the final target and for a latest target a small
    /// writeback could name; empty for every other pass,
    /// whose colour stayed in its retained GPU image.
    pub rgba: Arc<[u8]>,
    /// Stored depth-stencil surfaces read back for guest
    /// memory: this pass's own, and any depth-only pass's
    /// in the chain, which returns no entry of its own and
    /// rides the presented entry here. Each names a small
    /// FORCE_STOREd surface in an established linear
    /// format no later pass in the chain overwrote; empty
    /// otherwise, the surfaces retained on the GPU alone.
    pub depth_writeback: Vec<GxmDepthWriteback>,
    /// The final pass's retained GPU image, when it can be
    /// presented directly with no CPU roundtrip: set only
    /// on the chain's last target. The image rests in
    /// transfer-source layout and stays owned by the
    /// renderer; the caller must wait the present fence
    /// before the next chain may evict or overwrite it.
    pub final_image: Option<GxmFinalImage>,
}

/// A drawn chain's final picture still on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GxmFinalImage {
    pub image: ash::vk::Image,
    /// View to sample: byte-exact for the surface kind
    /// (UNORM reinterpretation for an sRGB surface).
    pub view: ash::vk::ImageView,
    pub width: u32,
    pub height: u32,
}

/// One stored depth-stencil surface read back in guest plane
/// form: the depth plane as tight rows in the surface's own
/// sample form - little-endian f32 window depth for
/// `DF32`/`DF32M`, a packed stencil-over-depth24 word for
/// `S8D24`, a little-endian u16 for `D16`, empty for a
/// stencil-only surface - and the separate stencil plane as
/// tight rows of bytes (empty when the surface names none or
/// packs it into the depth word). Rows land in guest memory
/// at `stride_samples` pitch: `depth_sample_bytes` a sample
/// for depth, one byte a sample for stencil.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GxmDepthWriteback {
    pub depth_addr: u32,
    pub stencil_addr: u32,
    pub width: u32,
    pub height: u32,
    pub stride_samples: u32,
    pub depth_sample_bytes: u32,
    pub depth: Vec<u8>,
    pub stencil: Vec<u8>,
}

/// What drawing a whole chain concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmChainOutcome {
    /// Every scene drew, in submission order.
    Drawn(Vec<GxmChainTarget>),
    /// One scene or the chain shape was refused whole; no target is
    /// handed back, so the caller falls back whole-frame.
    Ineligible(IneligibleReason),
}

/// What drawing one scene concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GxmSceneOutcome {
    /// The scene drew on Vulkan; the bytes are the target's
    /// attachment read back in tight rows, at its kind's texel
    /// width: RGBA8, RGBA16F halves or raw64 register words.
    Drawn(Vec<u8>),
    /// The scene was refused whole; nothing was drawn.
    Ineligible(IneligibleReason),
}

/// Plan time outside the three timed per-draw families:
/// scene setup, uniforms, arena appends and the draw
/// bookkeeping between them. Saturating, because the
/// families are timed inside plan and clock granularity
/// must never make the rest negative.
pub(crate) fn plan_rest(
    plan: std::time::Duration,
    pipeline: std::time::Duration,
    geometry: std::time::Duration,
    texture: std::time::Duration,
) -> std::time::Duration {
    plan.saturating_sub(pipeline + geometry + texture)
}

/// Accumulated chain counters for the timing line.
#[derive(Default)]
pub(crate) struct ChainTiming {
    pub(crate) count: u32,
    pub(crate) record: std::time::Duration,
    pub(crate) drain: std::time::Duration,
    // The drain split: waiting the chain's fence against
    // the finish CPU behind it, and whether the chain was
    // held across a guest frame or finished synchronously,
    // by deferral refusal family where the gate refused.
    pub(crate) fence_wait: std::time::Duration,
    pub(crate) finish_cpu: std::time::Duration,
    pub(crate) deferred: u64,
    pub(crate) sync: u64,
    pub(crate) defer_refused: [u64; 3],
    // Held chains that carried a colour readback to
    // their deferred finish.
    pub(crate) deferred_readback: u64,
    // The record split: substitution and plan and submit
    // recording. The mid-drain counters stay in the line
    // at zero: bookkeeping lands at submission now, so a
    // steady chain never drains mid-frame, and the log
    // proves it instead of assuming it.
    pub(crate) substitute: std::time::Duration,
    // Substitution's split, as `PendingTiming` spells
    // it: wait, reconstruction, clone, and the counts
    // and materialisation sites behind them.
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
    // The submit split inside `submit`: set planning,
    // descriptor allocation and update, the mapped upload
    // copies (arena, staging and seed) and recording.
    pub(crate) submit_set_plan: std::time::Duration,
    pub(crate) submit_alloc_update: std::time::Duration,
    pub(crate) submit_arena_write: std::time::Duration,
    pub(crate) submit_record: std::time::Duration,
    // Objects created inside the record loop, by family:
    // a steady chain creates none, so any of these
    // standing up names the cache that is churning.
    pub(crate) pipelines_created: u64,
    // Guest pipeline lookups and miss costs, differenced
    // per chain from `PipeStats`.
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
    // Outside the record loop: chain preparation before
    // it, bookkeeping after it, and the finish commit
    // behind the drain. The frame's draw figure held
    // all three uncounted.
    pub(crate) pre: std::time::Duration,
    // Claimed bindings substitution served from an
    // earlier surface, against their distinct binding
    // sets: the memo's compression.
    pub(crate) claimed_bindings: u64,
    pub(crate) distinct_claimed: u64,
    pub(crate) post: std::time::Duration,
    pub(crate) commit: std::time::Duration,
    pub(crate) mid_drain: std::time::Duration,
    pub(crate) mid_drains: u64,
    pub(crate) draws: u64,
    // Drawn passes a chain, and the passes and raster
    // pixels whose depth attachment no reader touched:
    // the pass count prices per-pass submits and tile
    // flushes, the depth-unused pair prices a depthless
    // pass spelling, and the colour-store-unread pair
    // beside it prices a discard-store colour spelling.
    pub(crate) passes: u64,
    pub(crate) depth_unused_passes: u64,
    pub(crate) depth_unused_pixels: u64,
    pub(crate) colour_store_unread_passes: u64,
    pub(crate) colour_store_unread_pixels: u64,
    // Chains refused whole since the last line, by
    // reason: a refusal family named once in the log
    // carries no frequency, and frequency is what
    // ranks implementing it against the drawn chain's
    // costs.
    pub(crate) refusals: RefusalCounts,
    pub(crate) materialisations: u64,
    pub(crate) conversions: u64,
    pub(crate) shader_conversions: u64,
    pub(crate) byte_conversions: u64,
    pub(crate) f11_seeds: u64,
    pub(crate) overlay_seeds: u64,
    pub(crate) sets: u64,
    pub(crate) sets_reused: u64,
    pub(crate) writes: u64,
    // Candidate descriptor groups that split a set a
    // draw, and their draws, summed over the line's
    // chains: zero where every group shared.
    pub(crate) fallback_groups: u64,
    pub(crate) fallback_draws: u64,
    pub(crate) arena_bytes: ArenaBytes,
    pub(crate) sa_dedup_hits: u64,
    pub(crate) sa_dedup_bytes: u64,
    pub(crate) window_dedup_hits: u64,
    pub(crate) window_dedup_bytes: u64,
    pub(crate) depth_dedup_hits: u64,
    pub(crate) depth_dedup_bytes: u64,
    pub(crate) binds: BindCounts,
    pub(crate) vertex_hits: u64,
    pub(crate) vertex_misses: u64,
    pub(crate) forced_decodes: u64,
    pub(crate) texture_hits: u64,
    pub(crate) texture_misses: u64,
    pub(crate) texture_upload_bytes: u64,
    pub(crate) texture_promotions: u64,
    pub(crate) texture_evictions: u64,
    pub(crate) texture_miss_reasons: TextureMissReasons,
    // Identity settlements differenced per chain from
    // the platform counts: restored against minted by
    // reason, beside the miss reasons they explain.
    pub(crate) texture_identity: TextureIdentityCounts,
}

/// Draws eligible GXM scenes on direct Vulkan pipelines, keeping the
/// pipeline cache, sampler cache and clip verdict across scenes. The
/// device is handed to each draw rather than borrowed for the
/// renderer's life, so the renderer can be retained beside the
/// presentation that owns the device; in exchange the caller keeps
/// two rules the borrow used to enforce: every draw names the device
/// the renderer was created for (a different one is refused by name,
/// because the caches hold its handles), and the renderer is dropped
/// before that device.
pub struct GxmSceneRenderer {
    pub(crate) state: GxmState,
    /// Fixed scene resources kept for reuse by an identical
    /// later scene, fence waited and pools reset. Creating and
    /// destroying them per pass was the frame's steady cost:
    /// five allocations and a dozen objects a pass, every pass.
    pub(crate) pooled: Vec<SceneResources>,
    /// Replaced retained colour images kept for reuse by
    /// shape, so a steady chain allocates none a frame.
    pub(crate) colour_pool: Vec<ColourImage>,
    /// Replaced retained depth images kept for reuse by
    /// shape, so a steady chain allocates none a frame.
    pub(crate) depth_pool: Vec<DepthImage>,
    /// Converted images kept for reuse by exact shape, so
    /// a steady chain creates none a frame.
    pub(crate) convert_pool: Vec<ConvertedImage>,
    /// Images retired at submission while a flight may
    /// still name them, destroyed or recycled at the
    /// chain's drain.
    pub(crate) graveyard: Graveyard,
    /// Which GPU conversions the device carries, judged
    /// once at creation: the format answers cannot change
    /// for a device, so a chain never re-asks.
    pub(crate) convert_support: ConvertSupport,
    /// Chain timing split over the last chains, logged
    /// every 30 so a phone log proves whether draw time
    /// is CPU recording or GPU execution, and what the
    /// recording spent on sets, writes and arena bytes.
    pub(crate) chain_timing: ChainTiming,
    /// Identity counts at the last finished chain. The
    /// snapshot layer settles identities while the guest
    /// frame is captured, before its chain records, so
    /// the per-chain delta is taken chain to chain here
    /// rather than around recording.
    pub(crate) identity_seen: TextureIdentityCounts,
    /// Cumulative plan and submit-recording time across
    /// every scene, differenced per chain for the timing
    /// line's split.
    pub(crate) plan_time: std::time::Duration,
    pub(crate) submit_time: std::time::Duration,
    /// A submitted chain is held unfinished: no second
    /// chain or scene may submit until its finish, as the
    /// surface stores and graveyard are its state.
    pub(crate) chain_pending: bool,
    /// Submitted chains so far: with `VITARS_SURFACE_STATS=1`
    /// every thirtieth carries the per-scene surface-statistics
    /// diagnostic (see `surface_stats`), so a black frame's
    /// first zero pass is named in a diagnostic run.
    pub(crate) chains_submitted: u64,
}

impl Drop for GxmSceneRenderer {
    fn drop(&mut self) {
        let device = self.state.device.clone();
        // SAFETY: dropped before the device, as the caches
        // contract states; the idle proves nothing submitted
        // still names a pooled image.
        let _ = unsafe { device.device_wait_idle() };
        for image in self.colour_pool.drain(..) {
            image.destroy(&device);
        }
        for image in self.depth_pool.drain(..) {
            image.destroy(&device);
        }
        for image in self.convert_pool.drain(..) {
            image.destroy(&device);
        }
        self.graveyard.destroy_all(&device);
    }
}

impl GxmSceneRenderer {
    /// The retained store standing before the next
    /// chain, declared whole for the refounded shadow
    /// judge: colour surfaces standing in record
    /// order, committed depth planes with their
    /// writers, and the retained depth store a load
    /// resolves against. Snapshot before submission;
    /// after it the chain's own surfaces stand here
    /// and the declaration would name them pre-chain.
    /// Pending and sampled depth are chain-local and
    /// stand empty between chains, so neither is
    /// declared.
    pub fn pre_chain_store(&self) -> PreChainStore {
        let earlier_colour = self
            .state
            .retained
            .keys_in_order(|_, _| true)
            .into_iter()
            .map(|key| EarlierColourSurface {
                addr: key.addr,
                width: key.width,
                height: key.height,
                stride_px: key.stride_px,
                format: key.format,
                gamma: key.gamma,
                standing: true,
                chain_written: false,
                claims: true,
            })
            .collect();
        let mut earlier_depth_planes = Vec::new();
        let mut retained_depth = Vec::new();
        for key in self.state.depth.keys_in_order(|_, _| true) {
            let entry = &self.state.depth.entries[&key];
            let stencil_addr = entry.value.stencil_addr;
            let (scale_x, scale_y) = match key.samples {
                2 => (2, 1),
                4 => (2, 2),
                _ => (1, 1),
            };
            earlier_depth_planes.push(EarlierDepthPlane {
                ranges: [
                    (key.addr, depth_guest_bytes(key)),
                    (
                        stencil_addr,
                        if stencil_addr == 0 {
                            0
                        } else {
                            stencil_guest_bytes(key)
                        },
                    ),
                ],
                depth_addr: key.addr,
                stencil_addr,
                colour_addr: 0,
                width: key.width,
                height: key.height,
                scale_x,
                scale_y,
            });
            retained_depth.push(RetainedDepthSurface {
                addr: key.addr,
                width: key.width,
                height: key.height,
                format_word: key.format as u32,
                samples: key.samples,
                stencil_addr,
                pending: false,
            });
        }
        PreChainStore {
            earlier_colour,
            earlier_depth_planes,
            retained_depth,
        }
    }
}
