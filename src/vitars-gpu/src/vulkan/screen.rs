//! Present: the swapchain and the textured quad scaled
//! and filtered onto it. Eleventh file of the renderer
//! restructure (`docs/vulkan-restructure.md`, gate 3),
//! beside the old renderer, which still defaults: the
//! window surface and swapchain, the present cycle and
//! the orientation transform the caller inverts exactly
//! once when it spells the quad vertices. Recorded
//! splits by responsibility: opening a presentation in
//! `screen_open`, presenting a scene or final image in
//! `screen_present`, swapchain creation and its terms
//! in `screen_swapchain`, the quad, its filter shaders
//! and pipeline in `screen_quad`, the retained present
//! scene in `screen_scene`, and recording it, with the
//! push spelling, in `screen_record`. Wiring never
//! runs two swapchains on one window at once: the
//! direct path takes the window over before any wgpu
//! surface exists, and a failure gives it back.

use ash::vk;

use super::VulkanError;
use super::device::Device;
use super::frame::{FrameSlot, begin_command, reset_command, reset_fence, submit_locked};
use super::screen_quad::ScenePipeline;
use super::screen_scene::SceneDraw;
use super::screen_swapchain::{
    acquire_failed, create_swapchain, present_clear_values, present_outcome, recover_acquired,
};

/// What one acquire and present cycle concluded. `Suboptimal` presented
/// but the swapchain no longer matches the surface, and `OutOfDate`
/// presented nothing; both ask the caller to `resize` before the next
/// frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentOutcome {
    Presented,
    Suboptimal,
    OutOfDate,
}

/// The geometric transform the presentation engine applies to a
/// swapchain image's contents on its way to the display: the
/// eight `VkSurfaceTransformFlagBitsKHR` values that name a
/// rotation or mirror. `INHERIT` names no geometry, so it has
/// no variant here and a surface offering only it cannot open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentTransform {
    Identity,
    Rotate90,
    Rotate180,
    Rotate270,
    Mirror,
    MirrorRotate90,
    MirrorRotate180,
    MirrorRotate270,
}

impl PresentTransform {
    /// Every geometric transform, in flag order.
    pub(crate) const ALL: [Self; 8] = [
        Self::Identity,
        Self::Rotate90,
        Self::Rotate180,
        Self::Rotate270,
        Self::Mirror,
        Self::MirrorRotate90,
        Self::MirrorRotate180,
        Self::MirrorRotate270,
    ];

    pub(crate) fn flag(self) -> vk::SurfaceTransformFlagsKHR {
        match self {
            Self::Identity => vk::SurfaceTransformFlagsKHR::IDENTITY,
            Self::Rotate90 => vk::SurfaceTransformFlagsKHR::ROTATE_90,
            Self::Rotate180 => vk::SurfaceTransformFlagsKHR::ROTATE_180,
            Self::Rotate270 => vk::SurfaceTransformFlagsKHR::ROTATE_270,
            Self::Mirror => vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR,
            Self::MirrorRotate90 =>
                vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_90,
            Self::MirrorRotate180 =>
                vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_180,
            Self::MirrorRotate270 =>
                vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_270,
        }
    }

    pub(crate) fn from_flag(flag: vk::SurfaceTransformFlagsKHR) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|transform| transform.flag() == flag)
    }

    /// Whether the transform exchanges the image's axes, so the
    /// image extent is the display extent swapped.
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Rotate90 | Self::Rotate270 | Self::MirrorRotate90 | Self::MirrorRotate270
        )
    }

    /// Where the presentation engine places an image clip point
    /// on the display, in clip space with x right and y down.
    /// `preTransform` names the transform the image content has
    /// already undergone relative to the display's natural
    /// orientation, so the engine undoes it: content declared
    /// rotated 90 degrees clockwise is turned back counter-
    /// clockwise on its way to the display. Mirrors are
    /// horizontal first and then rotated, as the flag names
    /// state, and each mirror combination is its own inverse.
    pub(crate) fn apply_clip(self, [x, y]: [f32; 2]) -> [f32; 2] {
        match self {
            Self::Identity => [x, y],
            Self::Rotate90 => [y, -x],
            Self::Rotate180 => [-x, -y],
            Self::Rotate270 => [-y, x],
            Self::Mirror => [-x, y],
            Self::MirrorRotate90 => [-y, -x],
            Self::MirrorRotate180 => [x, -y],
            Self::MirrorRotate270 => [y, x],
        }
    }

    /// The image clip point that presents at display clip point
    /// `point`: drawing a picture's vertices here keeps it
    /// upright and unmirrored under this transform.
    pub fn inverse_clip(self, point: [f32; 2]) -> [f32; 2] {
        // Quarter turns invert to the opposite quarter turn;
        // every mirror combination is its own inverse.
        match self {
            Self::Rotate90 => Self::Rotate270.apply_clip(point),
            Self::Rotate270 => Self::Rotate90.apply_clip(point),
            _ => self.apply_clip(point),
        }
    }
}

/// The swapchain images and the terms they were created on, with the
/// per-image views, framebuffers and render-finished semaphores a frame
/// presented through it needs. The finished semaphore is per image, not
/// per frame: an image is only re-acquired after its present released
/// it, so its semaphore wait is known complete before it signals again.
pub struct Swapchain {
    pub(crate) loader: ash::khr::swapchain::Device,
    pub(crate) handle: vk::SwapchainKHR,
    pub(crate) format: vk::Format,
    pub(crate) color_space: vk::ColorSpaceKHR,
    /// The image extent, in the image's own orientation.
    pub(crate) extent: vk::Extent2D,
    /// The extent as the display shows it: `extent` turned by
    /// `transform`, swapped for the quarter turns. Scaling a
    /// picture to the surface is judged against this extent.
    pub(crate) display_extent: vk::Extent2D,
    pub(crate) transform: PresentTransform,
    pub(crate) images: Vec<vk::Image>,
    pub(crate) views: Vec<vk::ImageView>,
    pub(crate) framebuffers: Vec<vk::Framebuffer>,
    pub(crate) finished: Vec<vk::Semaphore>,
    pub(crate) render_pass: vk::RenderPass,
}

impl Swapchain {
    pub fn handle(&self) -> vk::SwapchainKHR {
        self.handle
    }

    pub fn format(&self) -> vk::Format {
        self.format
    }

    pub fn color_space(&self) -> vk::ColorSpaceKHR {
        self.color_space
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// The surface extent in display orientation.
    pub fn display_extent(&self) -> vk::Extent2D {
        self.display_extent
    }

    /// The transform presented images are drawn against.
    pub fn transform(&self) -> PresentTransform {
        self.transform
    }

    /// The swapchain images, in index order.
    pub fn images(&self) -> &[vk::Image] {
        &self.images
    }

    /// Destroy everything created for this swapchain. The caller has
    /// waited the device idle, so nothing presented or submitted still
    /// uses any of it.
    pub(crate) fn destroy(self, device: &ash::Device) {
        // SAFETY: the device is idle and every handle here came from it;
        // framebuffers go before the views and pass they name, and the
        // swapchain last, after its images' views.
        unsafe {
            for framebuffer in self.framebuffers {
                device.destroy_framebuffer(framebuffer, None);
            }
            for view in self.views {
                device.destroy_image_view(view, None);
            }
            for semaphore in self.finished {
                device.destroy_semaphore(semaphore, None);
            }
            device.destroy_render_pass(self.render_pass, None);
            self.loader.destroy_swapchain(self.handle, None);
        }
    }
}

/// A device opened for presentation: surface and swapchain owned here, in
/// front of the device, so teardown destroys the swapchain and surface
/// before the logical device and instance.
pub struct Presentation {
    pub(crate) swapchain: Option<Swapchain>,
    pub(crate) frame: Option<FrameSlot>,
    /// The present scene's resources, retained across presents
    /// with the picture identity its texture already holds:
    /// recreating its image, buffers and descriptor set every
    /// frame, and re-uploading an unchanged picture, was pure
    /// per-frame cost. Dropped on resize (which idles first),
    /// on a pipeline-cache miss, or when its shape stops
    /// matching the picture.
    pub(crate) present_slot: Option<(SceneDraw, Option<u64>)>,
    /// The textured scene's static pipeline, cached across presents
    /// for the live swapchain's extent and render pass; dropped on
    /// resize, which idles the device first.
    pub(crate) scene_pipeline: Option<ScenePipeline>,
    pub(crate) surface_loader: ash::khr::surface::Instance,
    pub(crate) surface: vk::SurfaceKHR,
    pub(crate) device: Device,
}

impl Presentation {
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The live swapchain, or `None` after a recreation retired the old
    /// one and then failed; `resize` creates a fresh one from there.
    pub fn swapchain(&self) -> Option<&Swapchain> {
        self.swapchain.as_ref()
    }

    /// Recreate the swapchain for a new surface size, retiring the old one
    /// through the new creation as Vulkan requires. A zero size (the
    /// surface is gone or not yet sized) keeps the old swapchain and
    /// reports `false`; the caller retries when a real size arrives.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<bool, VulkanError> {
        if width == 0 || height == 0 {
            return Ok(false);
        }
        self.device.wait_idle()?;
        self.retire_scene_after_idle();
        // The recreated swapchain brings a new render pass, so the
        // cached pipeline no longer matches its target.
        self.scene_pipeline = None;
        let old = self.swapchain.take();
        let old_handle = old.as_ref().map_or(vk::SwapchainKHR::null(), |o| o.handle);
        match create_swapchain(
            &self.device,
            &self.surface_loader,
            self.surface,
            width,
            height,
            old_handle,
        ) {
            Ok(new) => {
                if let Some(old) = old {
                    // The device is idle and the old swapchain was
                    // retired by the creation above.
                    old.destroy(self.device.handle());
                }
                self.swapchain = Some(new);
                Ok(true)
            }
            Err((retired_old, VulkanError::SurfaceUnsized)) if !retired_old => {
                self.swapchain = old;
                Ok(false)
            }
            Err((retired_old, error)) => {
                if retired_old {
                    // The old swapchain is retired and gone; a later
                    // resize creates fresh instead of restoring it.
                    if let Some(old) = old {
                        // The device is idle and the swapchain was
                        // retired by the creation that then failed.
                        old.destroy(self.device.handle());
                    }
                } else {
                    // The failure came before creation was called, so
                    // the old swapchain was never retired.
                    self.swapchain = old;
                }
                Err(error)
            }
        }
    }

    /// Drop the last scene's resources once the caller has idled the
    /// device, so their drop does not idle again.
    pub(crate) fn retire_scene_after_idle(&mut self) {
        if let Some((mut scene, _)) = self.present_slot.take() {
            scene.submitted = false;
        }
    }

    /// Present one frame cleared to `colour`, through the same
    /// cycle a drawn scene uses.
    pub fn present_clear(&mut self, colour: [f32; 4]) -> Result<PresentOutcome, VulkanError> {
        if !colour.iter().all(|channel| channel.is_finite()) {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
        self.present_frame(|device, command, render_pass, framebuffer, extent| {
            let clears = present_clear_values(colour);
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffer)
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clears);
            // SAFETY: recording on the live command buffer; the pass
            // and framebuffer belong to the swapchain, which outlives
            // the submission because resize and drop wait the device
            // idle.
            unsafe {
                device.handle().cmd_begin_render_pass(
                    command,
                    &pass_begin,
                    vk::SubpassContents::INLINE,
                );
                device.handle().cmd_end_render_pass(command);
            }
            Ok(())
        })
    }

    /// Wait the last present's fence: after this, nothing
    /// submitted names the final image it sampled, so the
    /// renderer may evict, recycle or overwrite it. Guest
    /// and builder work before this call overlaps the
    /// present quad on the GPU.
    pub fn wait_presented(&self) -> Result<(), VulkanError> {
        self.wait_frame_fence()
    }

    /// Wait the one frame's fence: the previous submit is done, so
    /// its command buffer, semaphore, scene resources and cached
    /// pipeline may be reused or replaced.
    pub(crate) fn wait_frame_fence(&self) -> Result<(), VulkanError> {
        self.frame
            .as_ref()
            .expect("frame lives with the presentation")
            .wait(&self.device)
    }

    /// One acquire, record, submit and present cycle. `record` fills
    /// the begun command buffer for the acquired image's framebuffer;
    /// an error after a successful acquire still presents the image,
    /// undrawn, to release the acquisition and consume its semaphore,
    /// and if even that fails the frame is broken and must be reopened.
    pub(crate) fn present_frame(
        &mut self,
        record: impl FnOnce(
            &Device,
            vk::CommandBuffer,
            vk::RenderPass,
            vk::Framebuffer,
            vk::Extent2D,
        ) -> Result<(), VulkanError>,
    ) -> Result<PresentOutcome, VulkanError> {
        let Some(swapchain) = self.swapchain.as_ref() else {
            return Ok(PresentOutcome::OutOfDate);
        };
        let loader = swapchain.loader.clone();
        let handle = swapchain.handle;
        let extent = swapchain.extent;
        let render_pass = swapchain.render_pass;
        let images = swapchain.images.clone();
        let framebuffers = swapchain.framebuffers.clone();
        let finished = swapchain.finished.clone();
        if self
            .frame
            .as_ref()
            .expect("frame lives with the presentation")
            .broken()
        {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        // The previous submit must be done before its command buffer,
        // semaphore and fence are reused.
        self.wait_frame_fence()?;
        let d = self.device.handle().clone();
        let frame = self
            .frame
            .as_mut()
            .expect("frame lives with the presentation");
        // SAFETY: the swapchain and semaphore are live; the fence is
        // null because the submit's fence below is the one waited.
        let (index, acquire_suboptimal) = match unsafe {
            loader.acquire_next_image(handle, u64::MAX, frame.available(), vk::Fence::null())
        } {
            Ok(acquired) => acquired,
            Err(code) => {
                return match acquire_failed(code) {
                    Some(outcome) => Ok(outcome),
                    None => Err(code.into()),
                };
            }
        };
        let index = index as usize;
        let recorded = (|| -> Result<(), VulkanError> {
            // The fence wait above proves the previous submit
            // using this command buffer finished.
            reset_command(&d, frame.command())?;
            begin_command(&d, frame.command(), false)?;
            record(
                &self.device,
                frame.command(),
                render_pass,
                framebuffers[index],
                extent,
            )?;
            // SAFETY: recording ends on the live command buffer; what it
            // names outlives the submission through the swapchain and
            // the caller's scene resources.
            unsafe { d.end_command_buffer(frame.command()) }?;
            Ok(())
        })();
        if let Err(error) = recorded {
            recover_acquired(
                &self.device,
                frame,
                &loader,
                handle,
                images[index],
                index,
                finished[index],
            );
            return Err(error);
        }
        // Reset only now: a recording failure above leaves the fence
        // signaled for the recovery submit to reset itself.
        if let Err(code) = reset_fence(&d, frame.fence()) {
            recover_acquired(
                &self.device,
                frame,
                &loader,
                handle,
                images[index],
                index,
                finished[index],
            );
            return Err(code.into());
        }
        let wait_semaphores = [frame.available()];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [frame.command()];
        let signal_semaphores = [finished[index]];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&commands)
            .signal_semaphores(&signal_semaphores);
        let swapchains = [handle];
        let indices = [index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        // One queue draws and presents, under its lock across both, so
        // no other thread submits or presents into the cycle meanwhile.
        let queue = self.device.lock_queue();
        if let Err(code) = submit_locked(&self.device, &queue, &[submit], frame.fence()) {
            drop(queue);
            recover_acquired(
                &self.device,
                frame,
                &loader,
                handle,
                images[index],
                index,
                finished[index],
            );
            return Err(code.into());
        }
        // SAFETY: present_info outlives the call and names the acquired
        // image of the live swapchain on the present queue.
        let presented =
            unsafe { loader.queue_present(self.device.graphics_queue(), &present_info) };
        present_outcome(acquire_suboptimal, presented)
    }
}

impl Drop for Presentation {
    fn drop(&mut self) {
        let idled = self.device.wait_idle().is_ok();
        if idled {
            self.retire_scene_after_idle();
        } else {
            // The scene's own drop idles before destroying its
            // resources; nothing else here may go first.
            drop(self.present_slot.take());
        }
        // The device is idle (or the scene drop above idled it), so
        // nothing submitted through the cached pipeline still runs.
        drop(self.scene_pipeline.take());
        if let Some(frame) = self.frame.take() {
            // The device is idle, so the frame's submit and present are
            // done; the device and instance drop after this.
            frame.destroy(self.device.handle());
        }
        if let Some(swapchain) = self.swapchain.take() {
            swapchain.destroy(self.device.handle());
        }
        // SAFETY: the swapchain built on the surface is gone above.
        unsafe { self.surface_loader.destroy_surface(self.surface, None) };
    }
}
