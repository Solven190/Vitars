//! Committing a finished chain: its standing images
//! become the retained surfaces, its depth stores land,
//! and the final picture still on the GPU is confirmed
//! against the retained store commit left standing.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::scene_chain_pending::PendingChain;
use super::scene_depth_image::depth_recycler;
use super::scene_depth_store::record_colour;
use super::scene_plan_shape::TargetSurface;
use super::scene_plan_shape::surface_target;
use super::scene_renderer::GxmFinalImage;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_retained_colour::colour_recycler;
use super::translate::ColourKind;
use ash::vk;

impl GxmSceneRenderer {
    /// Commit one drained chain's surfaces. The depth
    /// writebacks are already harvested: nothing here
    /// waits a fence or reads back, so the commit cannot
    /// fail and the timing record behind it always runs.
    pub(crate) fn commit_finished_chain(&mut self, pending: &mut PendingChain) {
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
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, destroy_device.clone());
        for (drawn, slot) in pending.targets.iter().zip(&mut pending.live) {
            if !slot.standing {
                if let Some(image) = slot.owned.take() {
                    destroy_colour(image);
                }
                continue;
            }
            let surface = slot.surface;
            let target = surface_target(&surface);
            let bytes = ColourKind::of(&target).readback_size(target.width, target.height) as usize;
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
                surface,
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
            // The final image is keyed at the raster
            // extent the chain named, not the stored
            // extent a raw surface records under.
            let key = TargetSurface {
                addr: last.data_addr,
                width: last.width,
                height: last.height,
                stride_px: last.stride_px,
                format: last.format,
                gamma: last.gamma,
            };
            if let Some(gpu) = self
                .state
                .retained
                .entries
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
    }
}
