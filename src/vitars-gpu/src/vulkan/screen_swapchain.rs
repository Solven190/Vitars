//! Swapchain creation and its terms: format, present
//! mode, transform, extents, image count and alpha,
//! the presented pass, and the acquire recovery,
//! split from `screen` by responsibility. The chosen
//! terms are logged exactly as before.

use ash::vk;

use super::VulkanError;
use super::device::Device;
use super::frame::{FrameSlot, begin_command, create_semaphore, reset_command, reset_fence, submit_locked};
use super::screen::{PresentOutcome, PresentTransform, Swapchain};

/// Create a swapchain on `surface` at the requested size, retiring `old`
/// (null for the first creation). The error says whether `old` was retired
/// before the failure: once creation is called it retires `old` even if
/// it fails, so only a failure in the checks before the call can restore
/// the old swapchain.
pub(crate) fn create_swapchain(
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
    if !caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        return Err((
            false, VulkanError::Vulkan(vk::Result::ERROR_FEATURE_NOT_PRESENT),
        ));
    }
    let Some(transform) = choose_transform(&caps) else {
        return Err((false, VulkanError::UnsupportedTransform));
    };
    let (extent, display_extent) = choose_extents(&caps, width, height, transform);
    eprintln!(
        "gxm vulkan: swapchain current_transform {:?} supported {:?} current_extent {}x{} image {}x{} display {}x{} chosen {:?} present {:?} vsync {}",
        caps.current_transform,
        caps.supported_transforms,
        caps.current_extent.width,
        caps.current_extent.height,
        extent.width,
        extent.height,
        display_extent.width,
        display_extent.height,
        transform,
        choose_present_mode(&modes, vitars_platform::knobs::flag_or("VITARS_VSYNC", true)),
        vitars_platform::knobs::flag_or("VITARS_VSYNC", true)
    );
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
        .pre_transform(transform.flag())
        .composite_alpha(choose_alpha(&caps))
        .present_mode(choose_present_mode(&modes, vitars_platform::knobs::flag_or("VITARS_VSYNC", true)))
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
    // The pass a presented frame clears or draws through: colour
    // contents are discarded on entry, stored, and left ready to
    // present. No depth attachment stands beside them: the quad
    // is one triangle pair at one depth, and a panel-sized depth
    // clear and test every present bought nothing a tile-based
    // GPU could skip. The entry dependency orders the clear
    // after the acquire semaphore's wait stage, so the GPU
    // cannot clear an image still displayed.
    let d = device.handle();
    let attachments = present_attachments(format.format);
    let colour_refs = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
    let subpasses = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colour_refs)];
    let dependencies = [vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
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
            finished.push(create_semaphore(d)?);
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
        display_extent,
        transform,
        images,
        views,
        framebuffers,
        finished,
        render_pass,
    })
}

/// The presented pass's one attachment: the swapchain colour
/// image. The quad tests no depth, so no depth attachment is
/// cleared, tested or stored beside it.
pub(crate) fn present_attachments(colour_format: vk::Format) -> [vk::AttachmentDescription; 1] {
    [vk::AttachmentDescription::default()
        .format(colour_format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)]
}

/// Clear values for the presented pass, in attachment order.
pub(crate) fn present_clear_values(colour: [f32; 4]) -> [vk::ClearValue; 1] {
    [vk::ClearValue {
        color: vk::ClearColorValue { float32: colour },
    }]
}

/// Release an acquired image after a failure past the acquire: transition
/// it to presentable and present it uncleared, consuming the acquire
/// semaphore through the submit and the image's finished semaphore
/// through the present, exactly as a cleared frame does. Destroying the
/// semaphore or swapchain instead would abandon a signal operation the
/// presentation engine may not have executed yet. If recovery itself
/// fails, the frame is marked broken and presenting refuses by name.
pub(crate) fn recover_acquired(
    device: &Device,
    frame: &mut FrameSlot,
    loader: &ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    image: vk::Image,
    index: usize,
    finished: vk::Semaphore,
) {
    let d = device.handle();
    let recovered = (|| -> Result<(), vk::Result> {
        // The failed submit, if any, was never enqueued, so the
        // command buffer is not pending and can be reset and re-recorded.
        reset_command(d, frame.command())?;
        begin_command(d, frame.command(), false)?;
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
                frame.command(),
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            d.end_command_buffer(frame.command())?;
            reset_fence(d, frame.fence())?;
        }
        let wait_semaphores = [frame.available()];
        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        let commands = [frame.command()];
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
        let queue = device.lock_queue();
        // SAFETY: present_info outlives its call on the one
        // graphics and present queue, under its lock.
        unsafe {
            submit_locked(device, &queue, &[submit], frame.fence())?;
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
        frame.mark_broken();
    }
}

/// An acquire failure that is an outcome, not an error: out of date
/// acquired nothing and signaled nothing, so the frame's semaphore and
/// fence are untouched and a resize is the whole recovery.
pub(crate) fn acquire_failed(code: vk::Result) -> Option<PresentOutcome> {
    match code {
        vk::Result::ERROR_OUT_OF_DATE_KHR => Some(PresentOutcome::OutOfDate),
        _ => None,
    }
}

/// Fold the acquire and present verdicts into one outcome: either side
/// reporting suboptimal asks for a resize after this frame, and a
/// present out of date presented nothing.
pub(crate) fn present_outcome(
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
pub(crate) fn choose_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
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
/// surface's vsync, so it is the default. With vsync off, mailbox then
/// immediate win where offered; a surface offering only FIFO keeps it,
/// which the swapchain log names.
pub(crate) fn choose_present_mode(modes: &[vk::PresentModeKHR], vsync: bool) -> vk::PresentModeKHR {
    if !vsync {
        for mode in [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE] {
            if modes.contains(&mode) {
                return mode;
            }
        }
    }
    if modes.contains(&vk::PresentModeKHR::FIFO) {
        vk::PresentModeKHR::FIFO
    } else {
        modes.first().copied().unwrap_or(vk::PresentModeKHR::FIFO)
    }
}

/// The transform presented images are drawn against. The
/// surface's current transform is preferred: declaring it as
/// `preTransform` is pre-rotation, so the swapchain terms
/// match the surface as it stands and the compositor pays no
/// rotation pass. Any other declaration, identity included,
/// leaves the terms mismatched on a rotated surface, which
/// acquire and present report suboptimal on every frame;
/// recreating on that verdict rebuilds the same mismatched
/// swapchain, idling the device and dropping the cached
/// present pipeline each time. Failing the current transform,
/// identity where supported, then the first supported
/// geometric transform in flag order. `None` when only
/// `INHERIT` is offered, which names no geometry a picture
/// could be drawn against.
pub(crate) fn choose_transform(caps: &vk::SurfaceCapabilitiesKHR) -> Option<PresentTransform> {
    let supported = caps.supported_transforms;
    if let Some(current) = PresentTransform::from_flag(caps.current_transform)
        && supported.contains(current.flag())
    {
        return Some(current);
    }
    if supported.contains(vk::SurfaceTransformFlagsKHR::IDENTITY) {
        return Some(PresentTransform::Identity);
    }
    PresentTransform::ALL
        .into_iter()
        .find(|transform| supported.contains(transform.flag()))
}

/// The image extent to create and the display extent it
/// presents as, for `width`/`height` in display orientation.
/// The surface's current extent is authoritative when it
/// states one; the `u32::MAX` sentinel means the swapchain
/// extent decides, clamped to the surface's allowed range in
/// image orientation. A quarter turn stores the image swapped
/// against the display, so the engine's rotation lands it on
/// the surface's own extent instead of turning a landscape
/// image sideways inside it.
pub(crate) fn choose_extents(
    caps: &vk::SurfaceCapabilitiesKHR,
    width: u32,
    height: u32,
    transform: PresentTransform,
) -> (vk::Extent2D, vk::Extent2D) {
    let turned = |extent: vk::Extent2D| {
        if transform.swaps_axes() {
            vk::Extent2D { width: extent.height, height: extent.width,
            }
        } else {
            extent
        }
    };
    if caps.current_extent.width != u32::MAX {
        let display = caps.current_extent;
        return (turned(display), display);
    }
    let wanted = turned(vk::Extent2D { width, height });
    let image = vk::Extent2D {
        width: wanted
            .width
            .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
        height: wanted
            .height
            .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
    };
    (image, turned(image))
}

/// One image past the minimum, so presenting never waits on the image being
/// drawn; a zero maximum means no upper bound.
pub(crate) fn choose_image_count(caps: &vk::SurfaceCapabilitiesKHR) -> u32 {
    let wanted = caps.min_image_count.saturating_add(1);
    if caps.max_image_count == 0 {
        wanted
    } else {
        wanted.min(caps.max_image_count)
    }
}

/// The guest picture is opaque; prefer no compositing, then the first mode
/// the surface supports in a fixed order.
pub(crate) fn choose_alpha(caps: &vk::SurfaceCapabilitiesKHR) -> vk::CompositeAlphaFlagsKHR {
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
