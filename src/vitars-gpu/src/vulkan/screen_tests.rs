//! Oracle tests for `screen`: the swapchain terms,
//! orientation transform and present outcomes moved
//! whole from the old swapchain, pinning the
//! spellings the move must not change.

use ash::vk;

use super::VulkanError;
use super::screen::{PresentOutcome, PresentTransform};
use super::screen_open::desktop_surface;
use super::screen_swapchain::{
    acquire_failed, choose_alpha, choose_extents, choose_format, choose_image_count,
    choose_present_mode, choose_transform, present_attachments, present_clear_values,
    present_outcome,
};

fn surface_format(format: vk::Format) -> vk::SurfaceFormatKHR {
    vk::SurfaceFormatKHR { format, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
    }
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
    assert_eq!(
        choose_format(&other).format, vk::Format::A2B10G10R10_UNORM_PACK32
    );
}

#[test]
fn fifo_is_chosen_when_offered() {
    let modes = [vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::FIFO];
    assert_eq!(choose_present_mode(&modes, true), vk::PresentModeKHR::FIFO);
    assert_eq!(choose_present_mode(&[], true), vk::PresentModeKHR::FIFO);
    // Vsync off prefers mailbox, then immediate, then FIFO.
    let all = [
        vk::PresentModeKHR::FIFO,
        vk::PresentModeKHR::IMMEDIATE,
        vk::PresentModeKHR::MAILBOX,
    ];
    assert_eq!(choose_present_mode(&all, false), vk::PresentModeKHR::MAILBOX);
    assert_eq!(choose_present_mode(&modes, false), vk::PresentModeKHR::IMMEDIATE);
    assert_eq!(
        choose_present_mode(&[vk::PresentModeKHR::FIFO], false),
        vk::PresentModeKHR::FIFO
    );
    assert_eq!(choose_present_mode(&[], false), vk::PresentModeKHR::FIFO);
}

#[test]
fn current_extent_wins_and_the_sentinel_clamps() {
    let mut caps = vk::SurfaceCapabilitiesKHR {
        current_extent: vk::Extent2D { width: 1920, height: 1080,
        },
        min_image_extent: vk::Extent2D { width: 64, height: 64,
        },
        max_image_extent: vk::Extent2D { width: 4096, height: 4096,
        },
        ..Default::default()
    };
    let (image, _) = choose_extents(&caps, 800, 600, PresentTransform::Identity);
    assert_eq!(image.width, 1920);
    caps.current_extent = vk::Extent2D { width: u32::MAX, height: u32::MAX,
    };
    let (clamped, _) = choose_extents(&caps, 10, 9999, PresentTransform::Identity);
    assert_eq!((clamped.width, clamped.height), (64, 4096));
    let (inside, _) = choose_extents(&caps, 960, 544, PresentTransform::Identity);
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
fn presented_pass_clears_colour_only_and_leaves_presentable() {
    // The present quad is one triangle pair at one depth: a
    // depth attachment would clear and test a full panel of
    // depth nothing reads, every present.
    let attachments = present_attachments(vk::Format::B8G8R8A8_UNORM);
    assert_eq!(attachments.len(), 1);
    assert_eq!(attachments[0].format, vk::Format::B8G8R8A8_UNORM);
    assert_eq!(attachments[0].load_op, vk::AttachmentLoadOp::CLEAR);
    assert_eq!(attachments[0].store_op, vk::AttachmentStoreOp::STORE);
    assert_eq!(
        attachments[0].final_layout,
        vk::ImageLayout::PRESENT_SRC_KHR
    );
    let clears = present_clear_values([0.25, 0.5, 0.75, 1.0]);
    // SAFETY: each clear value was written through the union field
    // read back here.
    unsafe {
        assert_eq!(clears.len(), 1);
        assert_eq!(clears[0].color.float32, [0.25, 0.5, 0.75, 1.0]);
    }
}

#[test]
fn desktop_surface_pairs_name_their_extension() {
    use raw_window_handle::{
        AppKitDisplayHandle, AppKitWindowHandle, RawDisplayHandle, RawWindowHandle,
        WaylandDisplayHandle, WaylandWindowHandle, WindowsDisplayHandle, Win32WindowHandle,
        XcbDisplayHandle, XcbWindowHandle, XlibDisplayHandle, XlibWindowHandle,
    };
    use std::num::{NonZeroIsize, NonZeroU32};
    use std::ptr::NonNull;

    let ptr = NonNull::dangling();
    let cases = [
        (
            RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
            RawWindowHandle::Win32(Win32WindowHandle::new(
                NonZeroIsize::new(1).unwrap()
            )),
            None,
        ),
        (
            RawDisplayHandle::Xlib(XlibDisplayHandle::new(Some(ptr), 0)),
            RawWindowHandle::Xlib(XlibWindowHandle::new(1)),
            Some(vk::KHR_XLIB_SURFACE_NAME),
        ),
        (
            RawDisplayHandle::Xcb(XcbDisplayHandle::new(Some(ptr), 0)),
            RawWindowHandle::Xcb(XcbWindowHandle::new(NonZeroU32::new(1).unwrap())),
            Some(vk::KHR_XCB_SURFACE_NAME),
        ),
        (
            RawDisplayHandle::Wayland(WaylandDisplayHandle::new(ptr)),
            RawWindowHandle::Wayland(WaylandWindowHandle::new(ptr)),
            Some(vk::KHR_WAYLAND_SURFACE_NAME),
        ),
    ];
    for (display, window, extension) in cases {
        match extension {
            // Win32 without an HINSTANCE cannot create a surface.
            None => assert!(matches!(
                desktop_surface(display, window),
                Err(VulkanError::UnsupportedWindow(_))
            )),
            Some(extension) => {
                assert_eq!(
                    desktop_surface(display, window).unwrap().extension(), extension
                )
            }
        }
    }

    let mut win32 = Win32WindowHandle::new(NonZeroIsize::new(1).unwrap());
    win32.hinstance = NonZeroIsize::new(2);
    assert_eq!(
        desktop_surface(
            RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
            RawWindowHandle::Win32(win32),
        )
        .unwrap()
        .extension(),
        vk::KHR_WIN32_SURFACE_NAME
    );
    // A mismatched pair is refused, never opened from one half.
    assert!(
        desktop_surface(
        RawDisplayHandle::Wayland(WaylandDisplayHandle::new(ptr)),
        RawWindowHandle::Xcb(XcbWindowHandle::new(NonZeroU32::new(1).unwrap())),
    )
    .is_err()
    );
    // AppKit needs a CAMetalLayer slice, not a view-pointer cast.
    assert!(matches!(
        desktop_surface(
            RawDisplayHandle::AppKit(AppKitDisplayHandle::new()),
            RawWindowHandle::AppKit(AppKitWindowHandle::new(ptr)),
        ),
        Err(VulkanError::UnsupportedWindow("AppKit"))
    ));
}

#[test]
fn current_transform_is_preferred_for_pre_rotation() {
    let mut caps = vk::SurfaceCapabilitiesKHR {
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY
            | vk::SurfaceTransformFlagsKHR::ROTATE_90,
        current_transform: vk::SurfaceTransformFlagsKHR::ROTATE_90,
        ..Default::default()
    };
    // Identity against a rotated surface reports suboptimal
    // on every present, and the caller recreates the
    // swapchain every frame; the current transform is the
    // one term that matches the surface as it stands.
    assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate90));
    caps.supported_transforms = vk::SurfaceTransformFlagsKHR::ROTATE_90
        | vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR;
    assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate90));
    // A current transform the surface does not support is not
    // chosen; a supported geometric transform is.
    caps.current_transform = vk::SurfaceTransformFlagsKHR::ROTATE_270;
    assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate90));
    // Inherit alone names no geometry to invert.
    caps.supported_transforms = vk::SurfaceTransformFlagsKHR::INHERIT;
    caps.current_transform = vk::SurfaceTransformFlagsKHR::INHERIT;
    assert_eq!(choose_transform(&caps), None);
}

#[test]
fn every_transform_inverts_to_an_upright_picture() {
    use PresentTransform::{
        Identity, Mirror, MirrorRotate180, MirrorRotate270, MirrorRotate90, Rotate180, Rotate270,
        Rotate90,
    };
    // The image's top-left corner as the presentation engine
    // places it, in display clip space (x right, y down).
    // The engine undoes the declared preTransform, so a
    // quarter turn places it the opposite way round from
    // the flag's name; the mirror combinations are worked
    // through mirror-then-rotate and are their own inverse.
    let corners = [
        (Identity, [-1.0, -1.0]),
        (Rotate90, [-1.0, 1.0]),
        (Rotate180, [1.0, 1.0]),
        (Rotate270, [1.0, -1.0]),
        (Mirror, [1.0, -1.0]),
        (MirrorRotate90, [1.0, 1.0]),
        (MirrorRotate180, [-1.0, 1.0]),
        (MirrorRotate270, [-1.0, -1.0]),
    ];
    for (transform, placed) in corners {
        assert_eq!(transform.apply_clip([-1.0, -1.0]), placed, "{transform:?}");
        // Drawing the display's top-left at the inverse point
        // lands it back at the display's top-left.
        let drawn = transform.inverse_clip([-1.0, -1.0]);
        assert_eq!(transform.apply_clip(drawn), [-1.0, -1.0], "{transform:?}");
        for point in [[0.25, -0.5], [1.0, 0.75], [-0.125, 1.0]] {
            assert_eq!(
                transform.apply_clip(transform.inverse_clip(point)),
                point,
                "{transform:?}"
            );
        }
    }
    assert!(Rotate90.swaps_axes() && Rotate270.swaps_axes());
    assert!(MirrorRotate90.swaps_axes() && MirrorRotate270.swaps_axes());
    assert!(!Identity.swaps_axes() && !Rotate180.swaps_axes());
    assert!(!Mirror.swaps_axes() && !MirrorRotate180.swaps_axes());
}

#[test]
fn rotated_extents_swap_between_image_and_display() {
    let mut caps = vk::SurfaceCapabilitiesKHR {
        current_extent: vk::Extent2D { width: 2400, height: 1080,
        },
        min_image_extent: vk::Extent2D { width: 64, height: 64,
        },
        max_image_extent: vk::Extent2D { width: 4096, height: 4096,
        },
        ..Default::default()
    };
    // Identity and half turns keep the logical extent; quarter
    // turns store the portrait image the engine rotates back.
    let (image, display) = choose_extents(&caps, 800, 600, PresentTransform::Identity);
    assert_eq!((image.width, image.height), (2400, 1080));
    assert_eq!((display.width, display.height), (2400, 1080));
    let (image, display) = choose_extents(&caps, 800, 600, PresentTransform::Rotate90);
    assert_eq!((image.width, image.height), (1080, 2400));
    assert_eq!((display.width, display.height), (2400, 1080));
    // The sentinel clamps in image space, and the display
    // extent is the clamped image turned back.
    caps.current_extent = vk::Extent2D { width: u32::MAX, height: u32::MAX,
    };
    let (image, display) = choose_extents(&caps, 9999, 10, PresentTransform::MirrorRotate270);
    assert_eq!((image.width, image.height), (64, 4096));
    assert_eq!((display.width, display.height), (4096, 64));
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

#[test]
fn every_transform_flag_round_trips_and_inherit_refuses() {
    // The flag a swapchain declares as preTransform and
    // the transform read back from the surface are one
    // spelling: each geometric value round-trips, and
    // inherit, which names no geometry, has no variant.
    for transform in PresentTransform::ALL {
        assert_eq!(
            PresentTransform::from_flag(transform.flag()),
            Some(transform),
            "{transform:?}"
        );
    }
    assert_eq!(
        PresentTransform::from_flag(vk::SurfaceTransformFlagsKHR::INHERIT),
        None
    );
    assert_eq!(
        PresentTransform::Rotate90.flag(),
        vk::SurfaceTransformFlagsKHR::ROTATE_90
    );
    assert_eq!(
        PresentTransform::MirrorRotate270.flag(),
        vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_270
    );
}

#[test]
fn an_unsupported_current_transform_falls_back_in_order() {
    // Current first where supported (pinned above);
    // otherwise identity, then the first supported
    // geometric transform in flag order, never inherit.
    let mut caps = vk::SurfaceCapabilitiesKHR {
        supported_transforms: vk::SurfaceTransformFlagsKHR::ROTATE_270
            | vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::ROTATE_90,
        ..Default::default()
    };
    assert_eq!(choose_transform(&caps), Some(PresentTransform::Identity));
    caps.supported_transforms = vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR
        | vk::SurfaceTransformFlagsKHR::ROTATE_270
        | vk::SurfaceTransformFlagsKHR::INHERIT;
    assert_eq!(choose_transform(&caps), Some(PresentTransform::Rotate270));
    caps.supported_transforms = vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR_ROTATE_180
        | vk::SurfaceTransformFlagsKHR::HORIZONTAL_MIRROR;
    assert_eq!(choose_transform(&caps), Some(PresentTransform::Mirror));
}

#[test]
fn a_mirror_keeps_the_extents_and_the_sentinel_clamps() {
    // Mirrors exchange no axes: image and display
    // extents agree, current extent first and the
    // sentinel clamped to the surface range.
    let mut caps = vk::SurfaceCapabilitiesKHR {
        current_extent: vk::Extent2D {
            width: 2400,
            height: 1080,
        },
        min_image_extent: vk::Extent2D {
            width: 64,
            height: 64,
        },
        max_image_extent: vk::Extent2D {
            width: 4096,
            height: 4096,
        },
        ..Default::default()
    };
    for transform in [PresentTransform::Mirror, PresentTransform::MirrorRotate180] {
        let (image, display) = choose_extents(&caps, 800, 600, transform);
        assert_eq!((image.width, image.height), (2400, 1080), "{transform:?}");
        assert_eq!(display, image, "{transform:?}");
    }
    caps.current_extent = vk::Extent2D {
        width: u32::MAX,
        height: u32::MAX,
    };
    let (image, display) = choose_extents(&caps, 10, 9999, PresentTransform::Mirror);
    assert_eq!((image.width, image.height), (64, 4096));
    assert_eq!(display, image);
}
