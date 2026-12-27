//! Retained depth hand-off between frames: ageing the
//! store into a new frame, committing a drawn chain's
//! pending stores, and reading a writeback out.
//! Recorded split of `scene.rs` (the restructure's
//! ownership and chain slice, `docs/vulkan-restructure.md`,
//! gate 3).

use super::Device;
use super::VulkanError;
use super::scene_depth_image::depth_recycler;
use super::scene_depth_readback::read_depth_image_guest;
use super::scene_depth_store::commit_depth;
use super::scene_plan_shape::sample_scale_for_count;
use super::scene_renderer::GxmDepthWriteback;
use super::scene_renderer::GxmSceneRenderer;
use super::scene_retained_colour::colour_recycler;
use super::scene_retained_targets::DepthWritebackPlan;
use super::translate::has_stencil;
use ash::vk;

impl GxmSceneRenderer {
    /// Age the retained depth surfaces into a new frame and drop
    /// any pending store a previous chain left behind: pending
    /// state belongs to one chain, and a survivor would be a
    /// store no drawn frame committed.
    pub(crate) fn begin_depth_frame(&mut self) {
        let device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, device.clone());
        self.state.depth.begin_frame(&mut destroy);
        debug_assert!(self.state.pending_depth.entries.is_empty());
        self.state.pending_depth.discard(&mut destroy);
        debug_assert!(self.state.sampled_depth.entries.is_empty());
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Commit the pending depth stores of a chain that drew
    /// whole, in pass order and under the cap, retiring the
    /// retained colour each store overwrites. Surfaces kept
    /// only for a sample in the chain end with it: the guest
    /// never stored them, so no later frame may load or sample
    /// them as its own.
    pub(crate) fn commit_pending_depth(&mut self) {
        self.commit_pending_depth_keeping(None);
    }

    /// As `commit_pending_depth`, sparing the retained
    /// final composite at `keep_colour_addr` from the
    /// depth store that aliases it.
    pub(crate) fn commit_pending_depth_keeping(&mut self, keep_colour_addr: Option<u32>) {
        let device = self.state.device.clone();
        let mut destroy = depth_recycler(&mut self.depth_pool, device.clone());
        let mut destroy_colour = colour_recycler(&mut self.colour_pool, device.clone());
        commit_depth(
            &mut self.state.pending_depth,
            &mut self.state.depth,
            &mut self.state.retained,
            keep_colour_addr,
            &mut destroy,
            &mut destroy_colour,
        );
        self.state.sampled_depth.discard(&mut destroy);
    }

    /// Read one staged or committed depth-stencil surface back
    /// in guest plane form, before commit so the retained cap
    /// can never evict it under the readback. `None` when no
    /// store holds it - a later write in the chain retired
    /// it - or
    /// the device format cannot carry a plane the guest named:
    /// writing half a surface would leave the other plane
    /// stale beside fresh bytes, so the whole writeback is
    /// held back instead.
    pub(crate) fn read_depth_writeback(
        &mut self,
        device: &Device,
        plan: DepthWritebackPlan,
    ) -> Result<Option<GxmDepthWriteback>, VulkanError> {
        // The retained key names the raster extent and
        // count; the plan names the stored grid they hold.
        let (scale_x, scale_y) = sample_scale_for_count(plan.samples);
        let Some((key, image)) = self
            .state
            .pending_depth
            .entries
            .iter()
            .chain(self.state.depth.entries.iter())
            .find(|(key, entry)| {
                key.addr == plan.depth_addr
                    && key.width == plan.width / scale_x
                    && key.height == plan.height / scale_y
                    && key.samples == plan.samples
                    && (!plan.write_stencil
                        || plan.guest_format == 0x0126_6000
                        || entry.stencil_addr == plan.stencil_addr)
            })
            .map(|(key, entry)| (*key, entry.payload.image))
        else {
            return Ok(None);
        };
        let format = vk::Format::from_raw(key.format);
        if plan.write_stencil && !has_stencil(format) {
            return Ok(None);
        }
        if plan.samples > 1 {
            return self.read_msaa_depth_writeback(device, plan, image, format);
        }
        let Some((depth, stencil)) = read_depth_image_guest(
            &mut self.state.readback.borrow_mut(),
            device,
            image,
            format,
            plan.width,
            plan.height,
            plan.guest_format,
            plan.write_depth,
            plan.write_stencil,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(GxmDepthWriteback {
            depth_addr: plan.depth_addr,
            stencil_addr: plan.stencil_addr,
            width: plan.width,
            height: plan.height,
            stride_samples: plan.stride_samples,
            depth_sample_bytes: if plan.guest_format == 0x0244_4000 {
                2
            } else {
                4
            },
            depth,
            stencil,
        }))
    }
}
