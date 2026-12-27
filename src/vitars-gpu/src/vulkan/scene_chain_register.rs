//! Registering one submitted pass in the chain: its
//! target entry, live colour slot and scene stats, the
//! depth store's superseding of overlapped surfaces,
//! and the flush that queues it behind the earlier
//! passes so the GPU runs it while the CPU records
//! the next.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::scene_depth_store::mark_depth_store_superseded;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::raw_msaa;
use super::scene_plan_shape::target_bytes;
use super::scene_renderer::GxmChainTarget;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_resources::InFlight;
use super::scene_resources::SceneStats;
use super::scene_resources::flush_flights;
use super::scene_retained_colour::LiveColour;
use std::sync::Arc;
use vitars_platform::gpu::RenderScene;

impl GxmSceneRenderer {
    /// Register and flush one pass `submit_scene_from`
    /// submitted. A failed flush drops the flights,
    /// recycles the live surfaces and invalidates the
    /// chain whole before the error returns: a submit
    /// that may never signal its fence must not be
    /// drained.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn register_submitted_pass(
        &mut self,
        device: &Device,
        scenes: &[RenderScene],
        scene: &RenderScene,
        index: usize,
        final_index: usize,
        live_source: Option<usize>,
        flight: InFlight,
        targets: &mut Vec<GxmChainTarget>,
        live: &mut Vec<LiveColour>,
        ranges: &mut Vec<(u32, u64)>,
        flights: &std::cell::RefCell<Vec<(Option<usize>, InFlight)>>,
        scene_stats: &std::cell::Cell<SceneStats>,
    ) -> Result<(), VulkanError> {
        // A depth-only pass returns no entry and
        // stands no live colour slot; its flight
        // names neither.
        let mut flight_index = None;
        if let Some(target) = scene.target.as_ref() {
            flight_index = Some(targets.len());
            targets.push(GxmChainTarget {
                data_addr: target.data_addr,
                width: target.width,
                height: target.height,
                stride_px: target.stride_px,
                format: target.format,
                gamma: target.gamma,
                raw_msaa: raw_msaa(target),
                // Filled by `drain_flights` where this
                // pass reads back; empty where its
                // colour stayed on the GPU.
                rgba: Arc::from(&[][..]),
                depth_writeback: Vec::new(),
                final_image: None,
            });
        }
        let mut stats = scene_stats.get();
        stats.sets += flight.stats.sets;
        stats.sets_reused += flight.stats.sets_reused;
        stats.writes += flight.stats.writes;
        stats.fallback_groups += flight.stats.fallback_groups;
        stats.fallback_draws += flight.stats.fallback_draws;
        stats.arena_bytes += flight.stats.arena_bytes;
        stats.sa_dedup_hits += flight.stats.sa_dedup_hits;
        stats.sa_dedup_bytes += flight.stats.sa_dedup_bytes;
        stats.window_dedup_hits += flight.stats.window_dedup_hits;
        stats.window_dedup_bytes += flight.stats.window_dedup_bytes;
        stats.depth_dedup_hits += flight.stats.depth_dedup_hits;
        stats.depth_dedup_bytes += flight.stats.depth_dedup_bytes;
        stats.depth_unused_pixels += flight.stats.depth_unused_pixels;
        stats.depth_unused_passes += flight.stats.depth_unused_passes;
        stats.colour_store_unread_pixels += flight.stats.colour_store_unread_pixels;
        stats.colour_store_unread_passes += flight.stats.colour_store_unread_passes;
        stats.binds.add(flight.stats.binds);
        scene_stats.set(stats);
        if let Some(target) = scene.target.as_ref() {
            let mut slot = LiveColour::new(TargetSurface::from(target));
            slot.gpu = flight.colour_ref;
            if flight.planned.adopt_colour {
                slot.adopted_from = live_source;
            }
            live.push(slot);
            ranges.push((target.data_addr, target_bytes(target)));
        }
        flights.borrow_mut().push((flight_index, flight));
        // This pass's depth store is the later
        // write over any colour image it overlaps,
        // its own included: none of them is the
        // surface a later pass composes onto or
        // samples.
        {
            let mut standing: Vec<bool> = live.iter().map(|slot| slot.standing).collect();
            let keep = (index >= final_index).then(|| live.len() - 1);
            mark_depth_store_superseded(
                ranges,
                &mut standing,
                scene,
                crate::gpu_state::zls_on(),
                keep,
            );
            for (slot, standing) in live.iter_mut().zip(standing) {
                slot.standing = standing;
            }
        }
        // Submit now, not at the chain's end: the
        // GPU runs this pass while the CPU plans
        // and records the next. Queue order keeps
        // every cross-pass barrier edge, and the
        // fence still waits at drain.
        if let Err(error) = flush_flights(device, &mut flights.borrow_mut()) {
            // A failed submit may never signal its
            // fence, so draining could wait forever:
            // dropping the flights idles the device
            // through their resources instead, before
            // anything they name is recycled.
            flights.borrow_mut().clear();
            self.recycle_live(live.as_mut_slice());
            self.invalidate_chain(scenes);
            return Err(error);
        }
        Ok(())
    }
}
