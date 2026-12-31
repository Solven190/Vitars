//! The swapchain and present cycle, written from
//! zero for the refounded renderer: surface and
//! swapchain ownership on the recorder's own device
//! and queue, recreation on resize, suboptimal and
//! out-of-date, the acquire/record/submit/present
//! cycle with its recovery, and the present fence
//! the next chain waits before evicting the sampled
//! image. Terms are judged in `present`; this file
//! spells them into Vulkan objects and re-derives
//! none of them.
//!
//! One queue draws and presents, chosen at opening,
//! so present never synchronises across queues. The
//! finished semaphore is per swapchain image, not per
//! frame: an image is only re-acquired after its
//! present released it, so its semaphore wait is
//! known complete before it signals again. A failure
//! after a successful acquire still presents the
//! image, undrawn, to release the acquisition and
//! consume its semaphore; if even that fails the
//! frame is broken and presenting refuses by name
//! until the presentation is reopened. Destroying
//! the semaphore or swapchain instead would abandon
//! a signal operation the presentation engine may
//! not have executed yet.

use ash::vk;
use vitars_platform::knobs::PresentFilter;

use super::super::present::{
    CompositeAlpha, OfferedFormat, PresentAnswer, PresentMode, PresentOutcome, PresentRefusal,
    Scaling, SurfaceCaps, SurfaceFormat, SwapchainTerms, fold_outcome, judge_clear,
    judge_final_image, judge_picture, judge_terms,
};
use super::super::retained::ColourKey;
use super::super::transform::Orientation;
use super::{Recorder, RecorderError, colour_range};

/// The live swapchain and the terms it stands on,
/// with the per-image views, framebuffers and
/// render-finished semaphores a presented frame
/// needs.
pub(super) struct PresentSwapchain {
    loader: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    format: vk::Format,
    terms: SwapchainTerms,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    finished: Vec<vk::Semaphore>,
    pass: vk::RenderPass,
}

/// Present ownership on the recorder: surface,
/// swapchain, and the one present frame (command
/// pool and buffer, acquire semaphore, fence). The
/// fence starts signaled, so waiting before the
/// first present answers at once.
pub(super) struct PresentState {
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchain: Option<PresentSwapchain>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    available: vk::Semaphore,
    fence: vk::Fence,
    broken: bool,
    presented: u64,
    suboptimal: u64,
    out_of_date: u64,
}

fn surface_format(format: vk::Format) -> SurfaceFormat {
    match format {
        vk::Format::R8G8B8A8_UNORM => SurfaceFormat::Rgba8Unorm,
        vk::Format::B8G8R8A8_UNORM => SurfaceFormat::Bgra8Unorm,
        vk::Format::R8G8B8A8_SRGB => SurfaceFormat::Rgba8Srgb,
        vk::Format::B8G8R8A8_SRGB => SurfaceFormat::Bgra8Srgb,
        vk::Format::UNDEFINED => SurfaceFormat::Undefined,
        other => SurfaceFormat::Other(other.as_raw()),
    }
}

fn vk_format(format: SurfaceFormat) -> vk::Format {
    match format {
        SurfaceFormat::Rgba8Unorm | SurfaceFormat::Undefined => vk::Format::R8G8B8A8_UNORM,
        SurfaceFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        SurfaceFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        SurfaceFormat::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
        SurfaceFormat::Other(raw) => vk::Format::from_raw(raw),
    }
}

fn present_mode(mode: vk::PresentModeKHR) -> PresentMode {
    match mode {
        vk::PresentModeKHR::FIFO => PresentMode::Fifo,
        vk::PresentModeKHR::MAILBOX => PresentMode::Mailbox,
        vk::PresentModeKHR::IMMEDIATE => PresentMode::Immediate,
        other => PresentMode::Other(other.as_raw()),
    }
}

fn vk_present_mode(mode: PresentMode) -> vk::PresentModeKHR {
    match mode {
        PresentMode::Fifo => vk::PresentModeKHR::FIFO,
        PresentMode::Mailbox => vk::PresentModeKHR::MAILBOX,
        PresentMode::Immediate => vk::PresentModeKHR::IMMEDIATE,
        PresentMode::Other(raw) => vk::PresentModeKHR::from_raw(raw),
    }
}

fn vk_alpha(alpha: CompositeAlpha) -> vk::CompositeAlphaFlagsKHR {
    match alpha {
        CompositeAlpha::Opaque => vk::CompositeAlphaFlagsKHR::OPAQUE,
        CompositeAlpha::PreMultiplied => vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        CompositeAlpha::PostMultiplied => vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        CompositeAlpha::Inherit => vk::CompositeAlphaFlagsKHR::INHERIT,
    }
}

impl Recorder {
    /// Attach present to this recorder on `surface`,
    /// creating the swapchain at the wanted display
    /// size. The surface is destroyed here on failure,
    /// while the instance it belongs to still lives.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    pub(super) fn attach_present(
        &mut self,
        surface_loader: ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
    ) -> Result<(), RecorderError> {
        let family = self.decision.queues.graphics_family as u32;
        let pool = unsafe {
            self.device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                    .queue_family_index(family),
                None,
            )
        };
        let pool = match pool {
            Ok(pool) => pool,
            Err(why) => {
                unsafe { surface_loader.destroy_surface(surface, None) };
                return Err(why.into());
            }
        };
        let command = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        };
        let command = match command {
            Ok(commands) => commands[0],
            Err(why) => {
                unsafe {
                    self.device.destroy_command_pool(pool, None);
                    surface_loader.destroy_surface(surface, None);
                }
                return Err(why.into());
            }
        };
        let available =
            unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) };
        let fence = unsafe {
            self.device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None,
            )
        };
        let (available, fence) = match (available, fence) {
            (Ok(available), Ok(fence)) => (available, fence),
            (available, fence) => {
                unsafe {
                    if let Ok(available) = available {
                        self.device.destroy_semaphore(available, None);
                    }
                    if let Ok(fence) = fence {
                        self.device.destroy_fence(fence, None);
                    }
                    self.device.destroy_command_pool(pool, None);
                    surface_loader.destroy_surface(surface, None);
                }
                return Err(RecorderError::Present("present frame could not open"));
            }
        };
        self.present = Some(PresentState {
            surface_loader,
            surface,
            swapchain: None,
            pool,
            command,
            available,
            fence,
            broken: false,
            presented: 0,
            suboptimal: 0,
            out_of_date: 0,
        });
        match self.create_present_swapchain(width, height, vk::SwapchainKHR::null()) {
            Ok(swapchain) => {
                self.present.as_mut().expect("present").swapchain = Some(swapchain);
                Ok(())
            }
            Err((_, why)) => {
                self.destroy_present();
                Err(why)
            }
        }
    }

    /// The display extent and orientation the live
    /// swapchain presents under, or `None` headless
    /// or after a recreation retired the swapchain
    /// and then failed.
    pub fn present_display(&self) -> Option<((u32, u32), Orientation)> {
        self.present
            .as_ref()
            .and_then(|state| state.swapchain.as_ref())
            .map(|swapchain| {
                (
                    swapchain.terms.display_extent,
                    swapchain.terms.orientation,
                )
            })
    }

    /// Present outcomes so far: presented, suboptimal
    /// and out-of-date cycles.
    pub fn present_outcomes(&self) -> (u64, u64, u64) {
        match &self.present {
            Some(state) => (state.presented, state.suboptimal, state.out_of_date),
            None => (0, 0, 0),
        }
    }

    /// Recreate the swapchain for a new surface size,
    /// retiring the old one through the new creation
    /// as Vulkan requires. A zero size keeps the old
    /// swapchain and reports `false`; the caller
    /// retries when a real size arrives.
    pub fn resize_present(&mut self, width: u32, height: u32) -> Result<bool, RecorderError> {
        self.refuse_while_guest_flight()?;
        if width == 0 || height == 0 {
            return Ok(false);
        }
        if self.present.is_none() {
            return Err(RecorderError::Present("no presentation is open"));
        }
        unsafe { self.device.device_wait_idle() }?;
        let old = self
            .present
            .as_mut()
            .expect("present")
            .swapchain
            .take();
        let old_handle = old
            .as_ref()
            .map_or(vk::SwapchainKHR::null(), |swapchain| swapchain.handle);
        match self.create_present_swapchain(width, height, old_handle) {
            Ok(new) => {
                if let Some(old) = old {
                    self.destroy_present_swapchain(old);
                }
                self.present.as_mut().expect("present").swapchain = Some(new);
                Ok(true)
            }
            Err((retired_old, RecorderError::PresentRefused(PresentRefusal::SurfaceUnsized)))
                if !retired_old =>
            {
                self.present.as_mut().expect("present").swapchain = old;
                Ok(false)
            }
            Err((retired_old, why)) => {
                if retired_old {
                    if let Some(old) = old {
                        self.destroy_present_swapchain(old);
                    }
                } else {
                    self.present.as_mut().expect("present").swapchain = old;
                }
                Err(why)
            }
        }
    }

    /// Present one CPU picture through the quad: clear,
    /// draw the picture scaled and filtered under the
    /// setting, present. A picture the retained
    /// texture already holds uploads nothing. The
    /// filter Settings names is read once, so the
    /// pipeline variant and the pushed mode cannot
    /// disagree.
    #[allow(clippy::too_many_arguments)]
    pub fn present_picture(
        &mut self,
        clear: [f32; 4],
        source: (u32, u32),
        picture_rgba: &[u8],
        picture: Option<u64>,
        scaling: Scaling,
    ) -> Result<PresentOutcome, RecorderError> {
        let filter = vitars_platform::knobs::present_filter();
        self.present_picture_filter(clear, source, picture_rgba, picture, scaling, filter)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_picture_filter(
        &mut self,
        clear: [f32; 4],
        source: (u32, u32),
        picture_rgba: &[u8],
        picture: Option<u64>,
        scaling: Scaling,
        filter: PresentFilter,
    ) -> Result<PresentOutcome, RecorderError> {
        self.refuse_while_guest_flight()?;
        let Some((display_extent, orientation)) = self.present_display() else {
            // Inputs refuse before the missing swapchain
            // answers out of date, as on the proven path.
            judge_picture(
                clear,
                source,
                picture_rgba.len(),
                (1, 1),
                Orientation::Identity,
                scaling,
                filter,
                self.max_image_dimension_2d,
                self.viewport_limits(),
            )
            .map_err(RecorderError::PresentRefused)?;
            if self.present.is_none() {
                return Err(RecorderError::Present("no presentation is open"));
            }
            self.note_present_outcome(PresentOutcome::OutOfDate);
            return Ok(PresentOutcome::OutOfDate);
        };
        let plan = judge_picture(
            clear,
            source,
            picture_rgba.len(),
            display_extent,
            orientation,
            scaling,
            filter,
            self.max_image_dimension_2d,
            self.viewport_limits(),
        )
        .map_err(RecorderError::PresentRefused)?;
        self.check_present_frame()?;
        self.wait_presented()?;
        let upload = self.prepare_present_quad(&plan, picture_rgba, picture)?;
        let outcome = self.present_cycle(|recorder, command, pass, framebuffer, extent, format| {
            recorder.record_present_quad(command, pass, framebuffer, extent, format, &plan, upload)
        });
        self.finish_present_picture(picture, upload, outcome.as_ref().ok().copied());
        outcome
    }

    /// Present one guest final image in place through
    /// the quad: the retained GPU image the chain left
    /// standing, sampled where it stands with no CPU
    /// roundtrip and no upload. A final image a later
    /// scene wrote or sampled, or retention retired,
    /// refuses whole by name before anything is
    /// acquired. The filter Settings names is read
    /// once, as a CPU picture present reads it.
    pub fn present_final(
        &mut self,
        clear: [f32; 4],
        key: ColourKey,
        picture: (u32, u32),
        generation: u64,
        scaling: Scaling,
    ) -> Result<PresentOutcome, RecorderError> {
        let filter = vitars_platform::knobs::present_filter();
        self.present_final_filter(clear, key, picture, generation, scaling, filter)
    }

    pub(crate) fn present_final_filter(
        &mut self,
        clear: [f32; 4],
        key: ColourKey,
        picture: (u32, u32),
        generation: u64,
        scaling: Scaling,
        filter: PresentFilter,
    ) -> Result<PresentOutcome, RecorderError> {
        let Some((display_extent, orientation)) = self.present_display() else {
            judge_final_image(
                clear,
                picture,
                (1, 1),
                Orientation::Identity,
                scaling,
                filter,
                self.max_image_dimension_2d,
                self.viewport_limits(),
            )
            .map_err(RecorderError::PresentRefused)?;
            if self.guest_final_source(key, generation).is_none() {
                return Err(RecorderError::PresentRefused(
                    PresentRefusal::FinalImageGone,
                ));
            }
            if self.present.is_none() {
                return Err(RecorderError::Present("no presentation is open"));
            }
            self.note_present_outcome(PresentOutcome::OutOfDate);
            return Ok(PresentOutcome::OutOfDate);
        };
        let plan = judge_final_image(
            clear,
            picture,
            display_extent,
            orientation,
            scaling,
            filter,
            self.max_image_dimension_2d,
            self.viewport_limits(),
        )
        .map_err(RecorderError::PresentRefused)?;
        let Some(views) = self.guest_final_source(key, generation) else {
            return Err(RecorderError::PresentRefused(
                PresentRefusal::FinalImageGone,
            ));
        };
        self.check_present_frame()?;
        self.wait_presented()?;
        let (view, resolve) = self.stage_present_final(key, picture, views)?;
        self.prepare_present_final(&plan, view)?;
        let outcome = self.present_cycle(|recorder, command, pass, framebuffer, extent, format| {
            recorder.record_present_final(
                command, pass, framebuffer, extent, format, &plan, resolve,
            )
        });
        self.finish_present_final(outcome.as_ref().ok().copied());
        outcome
    }

    /// Present one frame cleared to `colour`, through
    /// the same cycle a drawn picture uses.
    pub fn present_clear(&mut self, clear: [f32; 4]) -> Result<PresentOutcome, RecorderError> {
        self.refuse_while_guest_flight()?;
        let clear = judge_clear(clear).map_err(RecorderError::PresentRefused)?;
        if self.present.is_none() {
            return Err(RecorderError::Present("no presentation is open"));
        }
        if self.present_display().is_none() {
            self.note_present_outcome(PresentOutcome::OutOfDate);
            return Ok(PresentOutcome::OutOfDate);
        }
        self.present_cycle(|recorder, command, pass, framebuffer, extent, _format| {
            recorder.record_present_clear(command, pass, framebuffer, extent, clear);
            Ok(())
        })
    }

    /// Wait the last present's fence: after this,
    /// nothing submitted names the picture it sampled,
    /// so the renderer may evict, recycle or overwrite
    /// it. Headless, there is nothing to wait.
    pub fn wait_presented(&self) -> Result<(), RecorderError> {
        if let Some(state) = &self.present {
            unsafe { self.device.wait_for_fences(&[state.fence], true, u64::MAX) }?;
        }
        Ok(())
    }

    fn check_present_frame(&self) -> Result<(), RecorderError> {
        match &self.present {
            None => Err(RecorderError::Present("no presentation is open")),
            Some(state) if state.broken => Err(RecorderError::Present(
                "presentation frame could not recover; reopen it",
            )),
            Some(_) => Ok(()),
        }
    }

    fn note_present_outcome(&mut self, outcome: PresentOutcome) {
        if let Some(state) = &mut self.present {
            match outcome {
                PresentOutcome::Presented => state.presented += 1,
                PresentOutcome::Suboptimal => state.suboptimal += 1,
                PresentOutcome::OutOfDate => state.out_of_date += 1,
            }
        }
    }

    /// One acquire, record, submit and present cycle.
    /// `record` fills the begun command buffer for the
    /// acquired image; an error after a successful
    /// acquire still presents the image undrawn.
    fn present_cycle(
        &mut self,
        record: impl FnOnce(
            &mut Self,
            vk::CommandBuffer,
            vk::RenderPass,
            vk::Framebuffer,
            (u32, u32),
            vk::Format,
        ) -> Result<(), RecorderError>,
    ) -> Result<PresentOutcome, RecorderError> {
        self.check_present_frame()?;
        let state = self.present.as_ref().expect("present checked");
        let Some(swapchain) = &state.swapchain else {
            self.note_present_outcome(PresentOutcome::OutOfDate);
            return Ok(PresentOutcome::OutOfDate);
        };
        let loader = swapchain.loader.clone();
        let handle = swapchain.handle;
        let format = swapchain.format;
        let extent = swapchain.terms.image_extent;
        let pass = swapchain.pass;
        let (command, available, fence) = (state.command, state.available, state.fence);
        // The previous submit must be done before its
        // command buffer, semaphore and fence reuse.
        self.wait_presented()?;
        let (index, acquire_suboptimal) = match unsafe {
            loader.acquire_next_image(handle, u64::MAX, available, vk::Fence::null())
        } {
            Ok(acquired) => acquired,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.note_present_outcome(PresentOutcome::OutOfDate);
                return Ok(PresentOutcome::OutOfDate);
            }
            Err(why) => return Err(why.into()),
        };
        let index = index as usize;
        // Only the acquired image's handles are copied
        // out; no list is cloned per present.
        let (image, framebuffer, finished) = {
            let swapchain = self
                .present
                .as_ref()
                .and_then(|state| state.swapchain.as_ref())
                .expect("swapchain stands through the acquire");
            (
                swapchain.images[index],
                swapchain.framebuffers[index],
                swapchain.finished[index],
            )
        };
        let recorded = (|| -> Result<(), RecorderError> {
            unsafe {
                self.device
                    .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
                self.device
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
            }
            record(self, command, pass, framebuffer, extent, format)?;
            unsafe { self.device.end_command_buffer(command) }?;
            Ok(())
        })();
        if let Err(why) = recorded {
            self.recover_acquired(&loader, handle, image, index, finished);
            return Err(why);
        }
        // Reset only now: a recording failure above
        // leaves the fence signaled for the recovery
        // submit to reset itself.
        if let Err(why) = unsafe { self.device.reset_fences(&[fence]) } {
            self.recover_acquired(&loader, handle, image, index, finished);
            return Err(why.into());
        }
        let wait_semaphores = [available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [command];
        let signal_semaphores = [finished];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&commands)
            .signal_semaphores(&signal_semaphores);
        if let Err(why) = unsafe { self.device.queue_submit(self.queue, &[submit], fence) } {
            self.recover_acquired(&loader, handle, image, index, finished);
            return Err(why.into());
        }
        let swapchains = [handle];
        let indices = [index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&signal_semaphores)
            .swapchains(&swapchains)
            .image_indices(&indices);
        let answer = match unsafe { loader.queue_present(self.queue, &present_info) } {
            Ok(suboptimal) => PresentAnswer::Presented { suboptimal },
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => PresentAnswer::OutOfDate,
            Err(why) => {
                // The finished semaphore may stand
                // signaled with no wait enqueued; the
                // frame cannot safely reuse it.
                if let Some(state) = &mut self.present {
                    state.broken = true;
                }
                return Err(why.into());
            }
        };
        let outcome = fold_outcome(acquire_suboptimal, answer);
        self.note_present_outcome(outcome);
        Ok(outcome)
    }

    /// Release an acquired image after a failure past
    /// the acquire: transition it to presentable and
    /// present it uncleared, consuming both semaphores
    /// exactly as a drawn frame does. If recovery
    /// itself fails, the frame is marked broken.
    fn recover_acquired(
        &mut self,
        loader: &ash::khr::swapchain::Device,
        handle: vk::SwapchainKHR,
        image: vk::Image,
        index: usize,
        finished: vk::Semaphore,
    ) {
        let state = self.present.as_ref().expect("present");
        let (command, available, fence) = (state.command, state.available, state.fence);
        let recovered = (|| -> Result<(), vk::Result> {
            unsafe {
                self.device
                    .reset_command_buffer(command, vk::CommandBufferResetFlags::empty())?;
                self.device
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())?;
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[vk::ImageMemoryBarrier::default()
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(colour_range())
                        .dst_access_mask(vk::AccessFlags::empty())],
                );
                self.device.end_command_buffer(command)?;
                self.device.reset_fences(&[fence])?;
            }
            let wait_semaphores = [available];
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let commands = [command];
            let signal_semaphores = [finished];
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
            unsafe {
                self.device.queue_submit(self.queue, &[submit], fence)?;
                match loader.queue_present(self.queue, &present_info) {
                    // Out of date still enqueued the wait
                    // and released the acquisition.
                    Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(()),
                    Err(why) => Err(why),
                }
            }
        })();
        if recovered.is_err()
            && let Some(state) = &mut self.present
        {
            state.broken = true;
        }
    }

    /// Create a swapchain on the present surface at
    /// the wanted display size, retiring `old`. The
    /// error says whether `old` was retired before
    /// the failure: once creation is called it retires
    /// `old` even if it fails.
    fn create_present_swapchain(
        &self,
        width: u32,
        height: u32,
        old: vk::SwapchainKHR,
    ) -> Result<PresentSwapchain, (bool, RecorderError)> {
        let state = self.present.as_ref().expect("present");
        let loader = &state.surface_loader;
        let surface = state.surface;
        let caps = unsafe {
            loader.get_physical_device_surface_capabilities(self.physical, surface)
        }
        .map_err(|why| (false, why.into()))?;
        let formats =
            unsafe { loader.get_physical_device_surface_formats(self.physical, surface) }
                .map_err(|why| (false, why.into()))?;
        let modes =
            unsafe { loader.get_physical_device_surface_present_modes(self.physical, surface) }
                .map_err(|why| (false, why.into()))?;
        let plain_caps = SurfaceCaps {
            current_extent: (caps.current_extent.width != u32::MAX)
                .then_some((caps.current_extent.width, caps.current_extent.height)),
            min_extent: (caps.min_image_extent.width, caps.min_image_extent.height),
            max_extent: (caps.max_image_extent.width, caps.max_image_extent.height),
            min_images: caps.min_image_count,
            max_images: caps.max_image_count,
            current_transform: Orientation::from_flag_bits(caps.current_transform.as_raw()),
            supported_transforms: caps.supported_transforms.as_raw(),
            colour_attachment: caps
                .supported_usage_flags
                .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT),
        };
        let offered: Vec<OfferedFormat> = formats
            .iter()
            .map(|format| OfferedFormat {
                format: surface_format(format.format),
                srgb_colour_space: format.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR,
                colour_space: format.color_space.as_raw(),
            })
            .collect();
        let plain_modes: Vec<PresentMode> = modes.iter().map(|mode| present_mode(*mode)).collect();
        let alphas: Vec<CompositeAlpha> = [
            (
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                CompositeAlpha::Opaque,
            ),
            (
                vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
                CompositeAlpha::PreMultiplied,
            ),
            (
                vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
                CompositeAlpha::PostMultiplied,
            ),
            (
                vk::CompositeAlphaFlagsKHR::INHERIT,
                CompositeAlpha::Inherit,
            ),
        ]
        .into_iter()
        .filter(|(flag, _)| caps.supported_composite_alpha.contains(*flag))
        .map(|(_, alpha)| alpha)
        .collect();
        let vsync = vitars_platform::knobs::flag_or("VITARS_VSYNC", true);
        let terms = judge_terms(
            &plain_caps,
            &offered,
            &plain_modes,
            &alphas,
            (width, height),
            vsync,
        )
        .map_err(|refusal| (false, RecorderError::PresentRefused(refusal)))?;
        self.judge_framebuffer(
            "present.swapchain",
            terms.image_extent.0,
            terms.image_extent.1,
            1,
        )
        .map_err(|why| (false, why))?;
        eprintln!(
            "refounded present: swapchain current_transform {:?} supported {:?} \
             current_extent {}x{} image {}x{} display {}x{} chosen {:?} present {:?} vsync {}",
            caps.current_transform,
            caps.supported_transforms,
            caps.current_extent.width,
            caps.current_extent.height,
            terms.image_extent.0,
            terms.image_extent.1,
            terms.display_extent.0,
            terms.display_extent.1,
            terms.orientation,
            terms.mode,
            vsync
        );
        let format = vk_format(terms.format.format);
        // The judged pair spells back exactly, raw
        // colour space included.
        let color_space = vk::ColorSpaceKHR::from_raw(terms.format.colour_space);
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(terms.image_count)
            .image_format(format)
            .image_color_space(color_space)
            .image_extent(vk::Extent2D {
                width: terms.image_extent.0,
                height: terms.image_extent.1,
            })
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(vk::SurfaceTransformFlagsKHR::from_raw(
                terms.orientation.flag_bits(),
            ))
            .composite_alpha(vk_alpha(terms.alpha))
            .present_mode(vk_present_mode(terms.mode))
            .clipped(true)
            .old_swapchain(old);
        let swapchain_loader =
            ash::khr::swapchain::Device::new(&self.instance, &self.device);
        let handle = unsafe { swapchain_loader.create_swapchain(&create_info, None) }
            .map_err(|why| (old != vk::SwapchainKHR::null(), why.into()))?;
        let images = match unsafe { swapchain_loader.get_swapchain_images(handle) } {
            Ok(images) => images,
            Err(why) => {
                unsafe { swapchain_loader.destroy_swapchain(handle, None) };
                return Err((true, why.into()));
            }
        };
        let pass = match self.present_pass(format, vk::ImageLayout::PRESENT_SRC_KHR) {
            Ok(pass) => pass,
            Err(why) => {
                unsafe { swapchain_loader.destroy_swapchain(handle, None) };
                return Err((true, why));
            }
        };
        let mut views = Vec::with_capacity(images.len());
        let mut framebuffers = Vec::with_capacity(images.len());
        let mut finished = Vec::with_capacity(images.len());
        let built = (|| -> Result<(), RecorderError> {
            for image in &images {
                views.push(unsafe {
                    self.device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(*image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(colour_range()),
                        None,
                    )
                }?);
                framebuffers.push(unsafe {
                    self.device.create_framebuffer(
                        &vk::FramebufferCreateInfo::default()
                            .render_pass(pass)
                            .attachments(&[views[views.len() - 1]])
                            .width(terms.image_extent.0)
                            .height(terms.image_extent.1)
                            .layers(1),
                        None,
                    )
                }?);
                finished.push(unsafe {
                    self.device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                }?);
            }
            Ok(())
        })();
        if let Err(why) = built {
            unsafe {
                for framebuffer in framebuffers {
                    self.device.destroy_framebuffer(framebuffer, None);
                }
                for view in views {
                    self.device.destroy_image_view(view, None);
                }
                for semaphore in finished {
                    self.device.destroy_semaphore(semaphore, None);
                }
                self.device.destroy_render_pass(pass, None);
                swapchain_loader.destroy_swapchain(handle, None);
            }
            return Err((true, why));
        }
        Ok(PresentSwapchain {
            loader: swapchain_loader,
            handle,
            format,
            terms,
            images,
            views,
            framebuffers,
            finished,
            pass,
        })
    }

    fn destroy_present_swapchain(&self, swapchain: PresentSwapchain) {
        // The caller idled the device, so nothing
        // presented or submitted still uses any of it.
        unsafe {
            for framebuffer in swapchain.framebuffers {
                self.device.destroy_framebuffer(framebuffer, None);
            }
            for view in swapchain.views {
                self.device.destroy_image_view(view, None);
            }
            for semaphore in swapchain.finished {
                self.device.destroy_semaphore(semaphore, None);
            }
            self.device.destroy_render_pass(swapchain.pass, None);
            swapchain.loader.destroy_swapchain(swapchain.handle, None);
        }
    }

    /// Destroy present whole. The caller idled the
    /// device first; the swapchain and surface go
    /// before the device and instance.
    pub(super) fn destroy_present(&mut self) {
        if let Some(mut state) = self.present.take() {
            if let Some(swapchain) = state.swapchain.take() {
                self.destroy_present_swapchain(swapchain);
            }
            unsafe {
                self.device.destroy_semaphore(state.available, None);
                self.device.destroy_fence(state.fence, None);
                self.device.destroy_command_pool(state.pool, None);
                state.surface_loader.destroy_surface(state.surface, None);
            }
        }
    }
}
