//! Android surface and swapchain for the direct Vulkan renderer.
//!
//! Built beside the wgpu renderer, which still presents every frame: this
//! opens the chosen device with the swapchain extension, creates the
//! `ANativeWindow` surface and a swapchain on it, can recreate the
//! swapchain at a new size, and presents a cleared frame through the
//! acquire, submit and present cycle a rendered frame will use. Nothing
//! wires it in yet, and wiring must not run two swapchains on one window
//! at once: the direct path takes the window over, it does not share it.

use ash::vk;

use super::{Device, VulkanError, choose_index, enumerate};
#[cfg(target_os = "android")]
use super::open_instance;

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

/// The swapchain images and the terms they were created on, with the
/// per-image views, framebuffers and render-finished semaphores a frame
/// presented through it needs. The finished semaphore is per image, not
/// per frame: an image is only re-acquired after its present released
/// it, so its semaphore wait is known complete before it signals again.
pub struct Swapchain {
    loader: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    framebuffers: Vec<vk::Framebuffer>,
    finished: Vec<vk::Semaphore>,
    render_pass: vk::RenderPass,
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

    /// The images a later slice renders into and presents, in index order.
    pub fn images(&self) -> &[vk::Image] {
        &self.images
    }

    /// Destroy everything created for this swapchain. The caller has
    /// waited the device idle, so nothing presented or submitted still
    /// uses any of it.
    fn destroy(self, device: &ash::Device) {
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

/// The one frame in flight: its command buffer, the semaphore acquire
/// signals and the submit waits, and the fence that says the previous
/// submit finished before either is reused. One slot is enough while
/// nothing shipped presents through here; the frame loop that replaces
/// wgpu decides how many it wants.
struct Frame {
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    available: vk::Semaphore,
    fence: vk::Fence,
    /// Recovery could not release an acquired image; the sync state is
    /// unknown, so presenting again refuses by name instead.
    broken: bool,
}

impl Frame {
    fn new(device: &Device) -> Result<Self, VulkanError> {
        let d = device.handle();
        let family = device
            .candidate()
            .graphics_family
            .expect("selection only picks a graphics family");
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: pool_info outlives the call.
        let pool = unsafe { d.create_command_pool(&pool_info, None) }?;
        let built = (|| {
            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: command_info outlives the call and names the pool
            // just created.
            let command = unsafe { d.allocate_command_buffers(&command_info) }?[0];
            let semaphore_info = vk::SemaphoreCreateInfo::default();
            // SAFETY: semaphore_info outlives the call.
            let available = unsafe { d.create_semaphore(&semaphore_info, None) }?;
            // Signaled, so the first frame's wait passes at once.
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            // SAFETY: fence_info outlives the call; on failure the
            // semaphore is destroyed by the cleanup below.
            let fence = match unsafe { d.create_fence(&fence_info, None) } {
                Ok(fence) => fence,
                Err(error) => {
                    // SAFETY: the semaphore was never submitted or waited.
                    unsafe { d.destroy_semaphore(available, None) };
                    return Err(error.into());
                }
            };
            Ok(Self {
                pool,
                command,
                available,
                fence,
                broken: false,
            })
        })();
        if built.is_err() {
            // SAFETY: nothing from the pool was submitted.
            unsafe { d.destroy_command_pool(pool, None) };
        }
        built
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: the device is idle; the pool frees its command buffer.
        unsafe {
            device.destroy_semaphore(self.available, None);
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

/// A device opened for presentation: surface and swapchain owned here, in
/// front of the device, so teardown destroys the swapchain and surface
/// before the logical device and instance.
pub struct Presentation {
    swapchain: Option<Swapchain>,
    frame: Option<Frame>,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    device: Device,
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

    /// Present one frame cleared to `colour`: acquire an image, clear it
    /// in a render pass that leaves it ready to present, submit waiting
    /// the acquire and signaling the image's finished semaphore, then
    /// present waiting that. This is the cycle a rendered frame replaces
    /// the clear in, proven before anything shipped presents through it.
    ///
    /// An error after a successful acquire still presents the image,
    /// uncleared, to release the acquisition and consume its semaphore;
    /// if even that fails the frame is broken and must be reopened.
    pub fn present_clear(&mut self, colour: [f32; 4]) -> Result<PresentOutcome, VulkanError> {
        if !colour.iter().all(|channel| channel.is_finite()) {
            return Err(VulkanError::InvalidDraw("clear colour is not finite"));
        }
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
        let frame = self
            .frame
            .as_mut()
            .expect("frame lives with the presentation");
        if frame.broken {
            return Err(VulkanError::InvalidDraw(
                "presentation frame could not recover; reopen it",
            ));
        }
        let d = self.device.handle();
        // The previous submit must be done before its command buffer,
        // semaphore and fence are reused.
        // SAFETY: the fence came from this device and stays live here.
        unsafe { d.wait_for_fences(&[frame.fence], true, u64::MAX) }?;
        // SAFETY: the swapchain and semaphore are live; the fence is
        // null because the submit's fence below is the one waited.
        let (index, acquire_suboptimal) = match unsafe {
            loader.acquire_next_image(handle, u64::MAX, frame.available, vk::Fence::null())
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
            // SAFETY: the fence wait above proves the previous submit
            // using this command buffer finished.
            unsafe { d.reset_command_buffer(frame.command, vk::CommandBufferResetFlags::empty()) }?;
            let begin_info = vk::CommandBufferBeginInfo::default();
            // SAFETY: begin_info outlives the call; the buffer was just
            // reset and is not recording.
            unsafe { d.begin_command_buffer(frame.command, &begin_info) }?;
            let clear = vk::ClearValue {
                color: vk::ClearColorValue { float32: colour },
            };
            let clears = [clear];
            let pass_begin = vk::RenderPassBeginInfo::default()
                .render_pass(render_pass)
                .framebuffer(framebuffers[index])
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .clear_values(&clears);
            // SAFETY: recording on the live command buffer; the pass and
            // framebuffer belong to the swapchain, which outlives the
            // submission because resize and drop wait the device idle.
            unsafe {
                d.cmd_begin_render_pass(frame.command, &pass_begin, vk::SubpassContents::INLINE);
                d.cmd_end_render_pass(frame.command);
                d.end_command_buffer(frame.command)?;
            }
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
        // SAFETY: the fence is live and its previous submit finished.
        if let Err(code) = unsafe { d.reset_fences(&[frame.fence]) } {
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
        let wait_semaphores = [frame.available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [frame.command];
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
        let _queue = self.device.lock_queue();
        // SAFETY: submit and everything it borrows outlive the call; the
        // queue is the device's one graphics and present queue.
        if let Err(code) =
            unsafe { d.queue_submit(self.device.graphics_queue(), &[submit], frame.fence) }
        {
            drop(_queue);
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

    /// Open the presenting device for an Android native window.
    ///
    /// The window reference stays the caller's: Vulkan keeps its own
    /// reference to the window while the surface lives, and the caller
    /// releases its reference after this drops, exactly as with the wgpu
    /// surface. `width`/`height` are the surface size the shell reports;
    /// the surface's own current extent wins when it states one.
    #[cfg(target_os = "android")]
    pub fn open_android(
        window: *mut std::ffi::c_void,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        if window.is_null() {
            return Err(VulkanError::NullWindow);
        }
        let instance = open_instance(&[vk::KHR_SURFACE_NAME, vk::KHR_ANDROID_SURFACE_NAME])?;
        let surface_loader = ash::khr::surface::Instance::new(&instance._entry, &instance.instance);
        let android_loader =
            ash::khr::android_surface::Instance::new(&instance._entry, &instance.instance);
        let create_info = vk::AndroidSurfaceCreateInfoKHR::default()
            .window(window.cast::<vk::ANativeWindow>());
        // SAFETY: window is the caller's live ANativeWindow reference, and
        // create_info outlives the call.
        let surface = unsafe { android_loader.create_android_surface(&create_info, None) }?;
        // The surface is destroyed inside on every error path, before the
        // instance it belongs to can drop.
        Self::open_on_surface(instance, &surface_loader, surface, width, height)
    }

    /// Choose a device that can draw and present to `surface` from one
    /// queue, open it with the swapchain extension and create the
    /// swapchain. On failure the surface is destroyed here, while the
    /// instance it belongs to is still alive.
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    fn open_on_surface(
        instance: super::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        let mut candidates = match enumerate(&instance.instance) {
            Ok(candidates) => candidates,
            Err(error) => {
                // SAFETY: the surface came from this instance, still alive.
                unsafe { surface_loader.destroy_surface(surface, None) };
                return Err(error);
            }
        };
        // One queue draws and presents, so a candidate only counts when a
        // single family does both; that family replaces the plain graphics
        // family the headless selection recorded.
        for candidate in &mut candidates {
            let mut present_family = None;
            for (index, family) in candidate.families.iter().enumerate() {
                if family.queue_count == 0
                    || !family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                {
                    continue;
                }
                // SAFETY: physical and surface both came from this instance.
                let presents = match unsafe {
                    surface_loader.get_physical_device_surface_support(
                        candidate.physical,
                        index as u32,
                        surface,
                    )
                } {
                    Ok(presents) => presents,
                    Err(error) => {
                        // SAFETY: the surface came from this instance.
                        unsafe { surface_loader.destroy_surface(surface, None) };
                        return Err(error.into());
                    }
                };
                if presents {
                    present_family = Some(index as u32);
                    break;
                }
            }
            // The swapchain extension is part of selection too, so a
            // present-capable device without it cannot shadow one with it.
            if present_family.is_some() {
                // SAFETY: physical came from this instance's enumeration.
                let offered = match unsafe {
                    instance
                        .instance
                        .enumerate_device_extension_properties(candidate.physical)
                } {
                    Ok(offered) => offered,
                    Err(error) => {
                        // SAFETY: the surface came from this instance.
                        unsafe { surface_loader.destroy_surface(surface, None) };
                        return Err(error.into());
                    }
                };
                if !offered.iter().any(|p| {
                    p.extension_name_as_c_str().unwrap_or(c"") == vk::KHR_SWAPCHAIN_NAME
                }) {
                    present_family = None;
                }
            }
            candidate.candidate.graphics_family = present_family;
        }
        let Some(chosen) = choose_index(candidates.iter().map(|c| &c.candidate)) else {
            // SAFETY: the surface came from this instance, still alive.
            unsafe { surface_loader.destroy_surface(surface, None) };
            return Err(VulkanError::NoPresentDevice);
        };
        let device_count = candidates.len();
        let chosen = candidates.swap_remove(chosen);
        let device = match Device::create(
            instance,
            chosen.physical,
            chosen.candidate,
            device_count,
            &[vk::KHR_SWAPCHAIN_NAME],
        ) {
            Ok(device) => device,
            Err((instance, error)) => {
                // SAFETY: the instance came back with the error, so the
                // surface is destroyed before it drops.
                unsafe { surface_loader.destroy_surface(surface, None) };
                drop(instance);
                return Err(error);
            }
        };
        let swapchain = match create_swapchain(
            &device,
            surface_loader,
            surface,
            width,
            height,
            vk::SwapchainKHR::null(),
        ) {
            Ok(swapchain) => swapchain,
            Err((_, error)) => {
                // SAFETY: no swapchain survives on the surface, and the
                // device drops after this, destroying the instance last.
                unsafe { surface_loader.destroy_surface(surface, None) };
                drop(device);
                return Err(error);
            }
        };
        let frame = match Frame::new(&device) {
            Ok(frame) => frame,
            Err(error) => {
                // Nothing was acquired or submitted; the swapchain and
                // surface go before the device and instance drop.
                swapchain.destroy(device.handle());
                // SAFETY: the swapchain built on the surface is gone.
                unsafe { surface_loader.destroy_surface(surface, None) };
                drop(device);
                return Err(error);
            }
        };
        Ok(Self {
            swapchain: Some(swapchain),
            frame: Some(frame),
            surface_loader: surface_loader.clone(),
            surface,
            device,
        })
    }
}

impl Drop for Presentation {
    fn drop(&mut self) {
        let _ = self.device.wait_idle();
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

/// Create a swapchain on `surface` at the requested size, retiring `old`
/// (null for the first creation). The error says whether `old` was retired
/// before the failure: once creation is called it retires `old` even if
/// it fails, so only a failure in the checks before the call can restore
/// the old swapchain.
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
fn create_swapchain(
    device: &Device,
    surface_loader: &ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    width: u32,
    height: u32,
    old: vk::SwapchainKHR,
) -> Result<Swapchain, (bool, VulkanError)> {
    let physical = device.physical_device();
    // SAFETY: physical and surface both came from the device's instance.
    let caps = unsafe {
        surface_loader.get_physical_device_surface_capabilities(physical, surface)
    }
    .map_err(|e| (false, e.into()))?;
    // SAFETY: same live physical device and surface as above.
    let formats =
        unsafe { surface_loader.get_physical_device_surface_formats(physical, surface) }
            .map_err(|e| (false, e.into()))?;
    // SAFETY: same live physical device and surface as above.
    let modes =
        unsafe { surface_loader.get_physical_device_surface_present_modes(physical, surface) }
            .map_err(|e| (false, e.into()))?;
    if !caps.supported_usage_flags.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        return Err((false, VulkanError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT)));
    }
    let extent = choose_extent(&caps, width, height);
    if extent.width == 0 || extent.height == 0 {
        return Err((false, VulkanError::SurfaceUnsized));
    }
    let format = choose_format(&formats);
    let create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(choose_image_count(&caps))
        .image_format(format.format)
        .image_color_space(format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .pre_transform(caps.current_transform)
        .composite_alpha(choose_alpha(&caps))
        .present_mode(choose_present_mode(&modes))
        .clipped(true)
        .old_swapchain(old);
    let loader = ash::khr::swapchain::Device::new(&device.instance.instance, device.handle());
    // SAFETY: create_info outlives the call, the surface is live, and the
    // device was opened with the swapchain extension.
    // Calling create with an old swapchain retires it even when the
    // creation itself fails, so that failure reports it retired; only
    // the checks above, before the call, leave it restorable.
    let handle = unsafe { loader.create_swapchain(&create_info, None) }
        .map_err(|e| (old != vk::SwapchainKHR::null(), e.into()))?;
    // SAFETY: the swapchain was just created on this device.
    let images = match unsafe { loader.get_swapchain_images(handle) } {
        Ok(images) => images,
        Err(error) => {
            // SAFETY: nothing was acquired from the new swapchain.
            unsafe { loader.destroy_swapchain(handle, None) };
            return Err((true, error.into()));
        }
    };
    // The pass a presented frame clears or draws through: contents are
    // discarded on entry, stored, and left ready to present. The entry
    // dependency orders the clear after the acquire semaphore's wait
    // stage, so a tile-based GPU cannot clear an image still displayed.
    let d = device.handle();
    let attachment = vk::AttachmentDescription::default()
        .format(format.format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);
    let attachments = [attachment];
    let colour_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
    let colour_refs = [colour_ref];
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs);
    let subpasses = [subpass];
    let dependency = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
    let dependencies = [dependency];
    let pass_info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses)
        .dependencies(&dependencies);
    // SAFETY: pass_info and everything it borrows outlive the call.
    let render_pass = match unsafe { d.create_render_pass(&pass_info, None) } {
        Ok(render_pass) => render_pass,
        Err(error) => {
            // SAFETY: nothing was acquired from the new swapchain.
            unsafe { loader.destroy_swapchain(handle, None) };
            return Err((true, error.into()));
        }
    };
    let mut views = Vec::with_capacity(images.len());
    let mut framebuffers = Vec::with_capacity(images.len());
    let mut finished = Vec::with_capacity(images.len());
    let built = (|| -> Result<(), VulkanError> {
        for image in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(*image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: view_info outlives the call and names a swapchain
            // image of this device.
            views.push(unsafe { d.create_image_view(&view_info, None) }?);
            let view = [views[views.len() - 1]];
            let framebuffer_info = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&view)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            // SAFETY: framebuffer_info outlives the call and names the
            // view just created with the pass above.
            framebuffers.push(unsafe { d.create_framebuffer(&framebuffer_info, None) }?);
            let semaphore_info = vk::SemaphoreCreateInfo::default();
            // SAFETY: semaphore_info outlives the call.
            finished.push(unsafe { d.create_semaphore(&semaphore_info, None) }?);
        }
        Ok(())
    })();
    if let Err(error) = built {
        // SAFETY: nothing was acquired or submitted, so every partial
        // handle is unused; framebuffers go before their views.
        unsafe {
            for framebuffer in framebuffers {
                d.destroy_framebuffer(framebuffer, None);
            }
            for view in views {
                d.destroy_image_view(view, None);
            }
            for semaphore in finished {
                d.destroy_semaphore(semaphore, None);
            }
            d.destroy_render_pass(render_pass, None);
            loader.destroy_swapchain(handle, None);
        }
        return Err((true, error));
    }
    Ok(Swapchain {
        loader,
        handle,
        format: format.format,
        color_space: format.color_space,
        extent: create_info.image_extent,
        images,
        views,
        framebuffers,
        finished,
        render_pass,
    })
}

/// Release an acquired image after a failure past the acquire: transition
/// it to presentable and present it uncleared, consuming the acquire
/// semaphore through the submit and the image's finished semaphore
/// through the present, exactly as a cleared frame does. Destroying the
/// semaphore or swapchain instead would abandon a signal operation the
/// presentation engine may not have executed yet. If recovery itself
/// fails, the frame is marked broken and presenting refuses by name.
fn recover_acquired(
    device: &Device,
    frame: &mut Frame,
    loader: &ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    image: vk::Image,
    index: usize,
    finished: vk::Semaphore,
) {
    let d = device.handle();
    let recovered = (|| -> Result<(), vk::Result> {
        // SAFETY: the failed submit, if any, was never enqueued, so the
        // command buffer is not pending and can be reset and re-recorded.
        unsafe { d.reset_command_buffer(frame.command, vk::CommandBufferResetFlags::empty()) }?;
        let begin_info = vk::CommandBufferBeginInfo::default();
        // SAFETY: begin_info outlives the call.
        unsafe { d.begin_command_buffer(frame.command, &begin_info) }?;
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::MEMORY_READ);
        // SAFETY: recording on the live command buffer; the image belongs
        // to the swapchain the caller still owns.
        unsafe {
            d.cmd_pipeline_barrier(
                frame.command,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            d.end_command_buffer(frame.command)?;
            d.reset_fences(&[frame.fence])?;
        }
        let wait_semaphores = [frame.available];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [frame.command];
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
        let _queue = device.lock_queue();
        // SAFETY: submit and present_info outlive their calls on the one
        // graphics and present queue, under its lock.
        unsafe {
            d.queue_submit(device.graphics_queue(), &[submit], frame.fence)?;
            match loader.queue_present(device.graphics_queue(), &present_info) {
                // Out of date still enqueued the semaphore wait and
                // released the acquisition; the caller's resize is the
                // recovery from there.
                Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(()),
                Err(code) => Err(code),
            }
        }
    })();
    if recovered.is_err() {
        frame.broken = true;
    }
}

/// An acquire failure that is an outcome, not an error: out of date
/// acquired nothing and signaled nothing, so the frame's semaphore and
/// fence are untouched and a resize is the whole recovery.
fn acquire_failed(code: vk::Result) -> Option<PresentOutcome> {
    match code {
        vk::Result::ERROR_OUT_OF_DATE_KHR => Some(PresentOutcome::OutOfDate),
        _ => None,
    }
}

/// Fold the acquire and present verdicts into one outcome: either side
/// reporting suboptimal asks for a resize after this frame, and a
/// present out of date presented nothing.
fn present_outcome(
    acquire_suboptimal: bool,
    presented: Result<bool, vk::Result>,
) -> Result<PresentOutcome, VulkanError> {
    match presented {
        Ok(present_suboptimal) => {
            if acquire_suboptimal || present_suboptimal {
                Ok(PresentOutcome::Suboptimal)
            } else {
                Ok(PresentOutcome::Presented)
            }
        }
        Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(PresentOutcome::OutOfDate),
        Err(code) => Err(code.into()),
    }
}

/// The guest frame is already sRGB-encoded bytes, so an UNORM surface in
/// the sRGB colour space shows it unchanged; an sRGB surface format would
/// encode it a second time. Prefer UNORM, then sRGB, then whatever the
/// surface offers first. One UNDEFINED entry means any format is allowed.
fn choose_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    if formats.len() == 1 && formats[0].format == vk::Format::UNDEFINED {
        return vk::SurfaceFormatKHR {
            format: vk::Format::R8G8B8A8_UNORM,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
    }
    let wanted = [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_SRGB,
        vk::Format::B8G8R8A8_SRGB,
    ];
    for want in wanted {
        if let Some(found) = formats
            .iter()
            .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        {
            return *found;
        }
    }
    formats.first().copied().unwrap_or(vk::SurfaceFormatKHR {
        format: vk::Format::R8G8B8A8_UNORM,
        color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    })
}

/// FIFO is the one mode every surface must offer and matches the wgpu
/// surface's vsync; nothing here wants tearing or unbounded queuing yet.
fn choose_present_mode(modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    if modes.contains(&vk::PresentModeKHR::FIFO) {
        vk::PresentModeKHR::FIFO
    } else {
        modes.first().copied().unwrap_or(vk::PresentModeKHR::FIFO)
    }
}

/// The surface's current extent is authoritative when it states one; the
/// `u32::MAX` sentinel means the swapchain extent decides, clamped to the
/// surface's allowed range.
fn choose_extent(caps: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    if caps.current_extent.width != u32::MAX {
        return caps.current_extent;
    }
    vk::Extent2D {
        width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    }
}

/// One image past the minimum, so presenting never waits on the image being
/// drawn; a zero maximum means no upper bound.
fn choose_image_count(caps: &vk::SurfaceCapabilitiesKHR) -> u32 {
    let wanted = caps.min_image_count.saturating_add(1);
    if caps.max_image_count == 0 {
        wanted
    } else {
        wanted.min(caps.max_image_count)
    }
}

/// The guest picture is opaque; prefer no compositing, then the first mode
/// the surface supports in a fixed order.
fn choose_alpha(caps: &vk::SurfaceCapabilitiesKHR) -> vk::CompositeAlphaFlagsKHR {
    let wanted = [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
    ];
    wanted
        .into_iter()
        .find(|mode| caps.supported_composite_alpha.contains(*mode))
        .unwrap_or(vk::CompositeAlphaFlagsKHR::OPAQUE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surface_format(format: vk::Format) -> vk::SurfaceFormatKHR {
        vk::SurfaceFormatKHR { format, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR }
    }

    #[test]
    fn unorm_beats_srgb_and_undefined_means_any() {
        let formats = [
            surface_format(vk::Format::B8G8R8A8_SRGB),
            surface_format(vk::Format::B8G8R8A8_UNORM),
        ];
        assert_eq!(choose_format(&formats).format, vk::Format::B8G8R8A8_UNORM);
        let any = [surface_format(vk::Format::UNDEFINED)];
        assert_eq!(choose_format(&any).format, vk::Format::R8G8B8A8_UNORM);
        let other = [surface_format(vk::Format::A2B10G10R10_UNORM_PACK32)];
        assert_eq!(choose_format(&other).format, vk::Format::A2B10G10R10_UNORM_PACK32);
    }

    #[test]
    fn fifo_is_chosen_when_offered() {
        let modes = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::FIFO];
        assert_eq!(choose_present_mode(&modes), vk::PresentModeKHR::FIFO);
        assert_eq!(choose_present_mode(&[]), vk::PresentModeKHR::FIFO);
    }

    #[test]
    fn current_extent_wins_and_the_sentinel_clamps() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D { width: 1920, height: 1080 },
            min_image_extent: vk::Extent2D { width: 64, height: 64 },
            max_image_extent: vk::Extent2D { width: 4096, height: 4096 },
            ..Default::default()
        };
        assert_eq!(choose_extent(&caps, 800, 600).width, 1920);
        caps.current_extent = vk::Extent2D { width: u32::MAX, height: u32::MAX };
        let clamped = choose_extent(&caps, 10, 9999);
        assert_eq!((clamped.width, clamped.height), (64, 4096));
        let inside = choose_extent(&caps, 960, 544);
        assert_eq!((inside.width, inside.height), (960, 544));
    }

    #[test]
    fn image_count_is_minimum_plus_one_within_the_maximum() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2,
            max_image_count: 0,
            ..Default::default()
        };
        assert_eq!(choose_image_count(&caps), 3);
        caps.max_image_count = 2;
        assert_eq!(choose_image_count(&caps), 2);
    }

    #[test]
    fn out_of_date_is_an_outcome_and_other_failures_are_errors() {
        assert_eq!(
            acquire_failed(vk::Result::ERROR_OUT_OF_DATE_KHR),
            Some(PresentOutcome::OutOfDate)
        );
        assert_eq!(acquire_failed(vk::Result::ERROR_SURFACE_LOST_KHR), None);
        assert_eq!(
            present_outcome(false, Err(vk::Result::ERROR_OUT_OF_DATE_KHR)).unwrap(),
            PresentOutcome::OutOfDate
        );
        assert!(present_outcome(false, Err(vk::Result::ERROR_SURFACE_LOST_KHR)).is_err());
    }

    #[test]
    fn suboptimal_on_either_side_asks_for_a_resize() {
        assert_eq!(
            present_outcome(false, Ok(false)).unwrap(),
            PresentOutcome::Presented
        );
        assert_eq!(
            present_outcome(true, Ok(false)).unwrap(),
            PresentOutcome::Suboptimal
        );
        assert_eq!(
            present_outcome(false, Ok(true)).unwrap(),
            PresentOutcome::Suboptimal
        );
    }

    #[test]
    fn opaque_alpha_is_preferred() {
        let caps = vk::SurfaceCapabilitiesKHR {
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::INHERIT
                | vk::CompositeAlphaFlagsKHR::OPAQUE,
            ..Default::default()
        };
        assert_eq!(choose_alpha(&caps), vk::CompositeAlphaFlagsKHR::OPAQUE);
        let caps = vk::SurfaceCapabilitiesKHR {
            supported_composite_alpha: vk::CompositeAlphaFlagsKHR::INHERIT,
            ..Default::default()
        };
        assert_eq!(choose_alpha(&caps), vk::CompositeAlphaFlagsKHR::INHERIT);
    }
}
