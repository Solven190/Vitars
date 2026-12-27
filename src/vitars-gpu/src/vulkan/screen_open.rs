//! Opening a presentation: the desktop and Android
//! surface openers and the one device choice that can
//! draw and present from a single queue, split from
//! `screen` by responsibility.

use ash::vk;

use super::VulkanError;
use super::device::{Device, choose_index};
use super::device_instance::{Instance, enumerate, open_instance};
use super::frame::FrameSlot;
use super::screen::Presentation;
use super::screen_swapchain::create_swapchain;

/// The desktop window systems whose Vulkan surface extension and handle
/// shape this opener implements. AppKit and UIKit are deliberately absent:
/// their raw handles name a view, while Vulkan needs a `CAMetalLayer` whose
/// creation and ownership are a separate slice, not a pointer cast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DesktopSurface {
    Win32,
    Xlib,
    Xcb,
    Wayland,
}

impl DesktopSurface {
    pub(crate) fn extension(self) -> &'static std::ffi::CStr {
        match self {
            Self::Win32 => vk::KHR_WIN32_SURFACE_NAME,
            Self::Xlib => vk::KHR_XLIB_SURFACE_NAME,
            Self::Xcb => vk::KHR_XCB_SURFACE_NAME,
            Self::Wayland => vk::KHR_WAYLAND_SURFACE_NAME,
        }
    }
}

/// Match a display/window handle pair to its surface opener, refusing a
/// mismatched pair or a handle missing a pointer Vulkan requires instead
/// of guessing from whichever half happens to look usable.
pub(crate) fn desktop_surface(
    display: raw_window_handle::RawDisplayHandle,
    window: raw_window_handle::RawWindowHandle,
) -> Result<DesktopSurface, VulkanError> {
    use raw_window_handle::{RawDisplayHandle as D, RawWindowHandle as W};
    match (display, window) {
        (D::Windows(_), W::Win32(handle)) if handle.hinstance.is_some() => {
            Ok(DesktopSurface::Win32)
        }
        (D::Xlib(display), W::Xlib(window))
            if display.display.is_some() && window.window != 0 =>
        {
            Ok(DesktopSurface::Xlib)
        }
        (D::Xcb(display), W::Xcb(_)) if display.connection.is_some() =>
            Ok(DesktopSurface::Xcb),
        (D::Wayland(_), W::Wayland(_)) => Ok(DesktopSurface::Wayland),
        (D::AppKit(_), _) | (_, W::AppKit(_)) =>
            Err(VulkanError::UnsupportedWindow("AppKit")),
        (D::UiKit(_), _) | (_, W::UiKit(_)) => Err(VulkanError::UnsupportedWindow("UIKit")),
        (D::Android(_), _) | (_, W::AndroidNdk(_)) =>
            Err(VulkanError::UnsupportedWindow(
            "Android through the desktop opener",
        )),
        _ => Err(VulkanError::UnsupportedWindow(
            "this display/window handle pair",
        )),
    }
}

impl Presentation {
    /// Open the presenting device for a desktop window.
    ///
    /// This is the desktop migration's surface seam only: it creates the
    /// same swapchain and present cycle Android uses, but no desktop frame
    /// loop calls it yet. The shell's egui overlay, the general GXM
    /// renderer, its scaler and its capture readback still belong to wgpu,
    /// so wiring this in before those move would put two swapchains on
    /// one window.
    ///
    /// # Safety
    /// `display` and `window` must name a live window of one supported
    /// system, the display connection and window must outlive the
    /// returned presentation, and no other surface or swapchain may
    /// exist on that window meanwhile.
    pub unsafe fn open_window(
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, VulkanError> {
        use raw_window_handle::{RawDisplayHandle as D, RawWindowHandle as W};
        let kind = desktop_surface(display, window)?;
        let instance = open_instance(&[vk::KHR_SURFACE_NAME, kind.extension()])?;
        let surface_loader =
            ash::khr::surface::Instance::new(&instance._entry, &instance.instance);
        // SAFETY: the caller guarantees both handles name one live window
        // of the matched system, and each create info outlives its call.
        let surface = unsafe {
            match (kind, display, window) {
                (DesktopSurface::Win32, _, W::Win32(handle)) => {
                    let loader = ash::khr::win32_surface::Instance::new(
                        &instance._entry,
                        &instance.instance,
                    );
                    let create_info = vk::Win32SurfaceCreateInfoKHR::default()
                        .hinstance(
                            handle.hinstance.expect("checked by desktop_surface").get()
                                as vk::HINSTANCE
                        )
                        .hwnd(handle.hwnd.get() as vk::HWND);
                    loader.create_win32_surface(&create_info, None)
                }
                (DesktopSurface::Xlib, D::Xlib(display), W::Xlib(window)) => {
                    let loader = ash::khr::xlib_surface::Instance::new(
                        &instance._entry,
                        &instance.instance
                    );
                    let create_info = vk::XlibSurfaceCreateInfoKHR::default()
                        .dpy(
                            display
                            .display
                            .expect("checked by desktop_surface")
                            .as_ptr()
                            .cast::<vk::Display>(),
                        )
                        .window(window.window);
                    loader.create_xlib_surface(&create_info, None)
                }
                (DesktopSurface::Xcb, D::Xcb(display), W::Xcb(window)) => {
                    let loader = ash::khr::xcb_surface::Instance::new(
                        &instance._entry,
                        &instance.instance
                    );
                    let create_info = vk::XcbSurfaceCreateInfoKHR::default()
                        .connection(
                            display
                                .connection
                                .expect("checked by desktop_surface")
                                .as_ptr()
                                .cast::<vk::xcb_connection_t>(),
                        )
                        .window(window.window.get());
                    loader.create_xcb_surface(&create_info, None)
                }
                (DesktopSurface::Wayland, D::Wayland(display), W::Wayland(window)) => {
                    let loader = ash::khr::wayland_surface::Instance::new(
                        &instance._entry,
                        &instance.instance,
                    );
                    let create_info = vk::WaylandSurfaceCreateInfoKHR::default()
                        .display(display.display.as_ptr().cast::<vk::wl_display>())
                        .surface(window.surface.as_ptr().cast::<vk::wl_surface>());
                    loader.create_wayland_surface(&create_info, None)
                }
                _ => unreachable!("desktop_surface matched this pair"),
            }
        }?;
        Self::open_on_surface(instance, &surface_loader, surface, width, height)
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
    fn open_on_surface(
        instance: Instance,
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
                if !offered
                    .iter()
                    .any(|p|
                    p.extension_name_as_c_str().unwrap_or(c"") == vk::KHR_SWAPCHAIN_NAME)
                 {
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
        let frame = match FrameSlot::new(&device) {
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
            present_slot: None,
            scene_pipeline: None,
            surface_loader: surface_loader.clone(),
            surface,
            device,
        })
    }
}
