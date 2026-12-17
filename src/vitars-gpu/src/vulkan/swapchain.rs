//! Android surface and swapchain for the direct Vulkan renderer.
//!
//! Built beside the wgpu renderer, which still presents every frame: this
//! opens the chosen device with the swapchain extension, creates the
//! `ANativeWindow` surface and a swapchain on it, and can recreate the
//! swapchain at a new size. Nothing wires it in yet, and wiring must not
//! run two swapchains on one window at once: the direct path takes the
//! window over, it does not share it.

use ash::vk;

use super::{Device, VulkanError, choose_index, enumerate};
#[cfg(target_os = "android")]
use super::open_instance;

/// The swapchain images and the terms they were created on.
pub struct Swapchain {
    loader: ash::khr::swapchain::Device,
    handle: vk::SwapchainKHR,
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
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
}

/// A device opened for presentation: surface and swapchain owned here, in
/// front of the device, so teardown destroys the swapchain and surface
/// before the logical device and instance.
pub struct Presentation {
    swapchain: Option<Swapchain>,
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
                    // SAFETY: the device is idle and the old swapchain was
                    // retired by the creation above.
                    unsafe { old.loader.destroy_swapchain(old.handle, None) };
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
                        // SAFETY: the device is idle and the swapchain was
                        // retired by the creation that then failed.
                        unsafe { old.loader.destroy_swapchain(old.handle, None) };
                    }
                } else {
                    // A failed creation does not retire the old swapchain.
                    self.swapchain = old;
                }
                Err(error)
            }
        }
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
        Ok(Self {
            swapchain: Some(swapchain),
            surface_loader: surface_loader.clone(),
            surface,
            device,
        })
    }
}

impl Drop for Presentation {
    fn drop(&mut self) {
        let _ = self.device.wait_idle();
        if let Some(swapchain) = self.swapchain.take() {
            // SAFETY: the device is idle and nothing presents from the
            // swapchain yet; the device and instance drop after this.
            unsafe { swapchain.loader.destroy_swapchain(swapchain.handle, None) };
        }
        // SAFETY: the swapchain built on the surface is gone above.
        unsafe { self.surface_loader.destroy_surface(self.surface, None) };
    }
}

/// Create a swapchain on `surface` at the requested size, retiring `old`
/// (null for the first creation). The error says whether `old` was retired
/// before the failure: creation retiring it and a later step failing is
/// the one case where the old swapchain cannot be restored.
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
    let handle = unsafe { loader.create_swapchain(&create_info, None) }
        .map_err(|e| (false, e.into()))?;
    // SAFETY: the swapchain was just created on this device.
    let images = match unsafe { loader.get_swapchain_images(handle) } {
        Ok(images) => images,
        Err(error) => {
            // SAFETY: nothing was acquired from the new swapchain.
            unsafe { loader.destroy_swapchain(handle, None) };
            return Err((true, error.into()));
        }
    };
    Ok(Swapchain {
        loader,
        handle,
        format: format.format,
        color_space: format.color_space,
        extent: create_info.image_extent,
        images,
    })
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
