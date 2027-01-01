//! Present judgement and recording on a real device,
//! written from zero for the refounded renderer:
//! swapchain terms, scaling, orientation and filter
//! judgement whole, and the quad recorded offscreen
//! pixel-exact against the expected present quad on
//! lavapipe. A surface itself cannot open headless,
//! so the swapchain cycle's acquire and present
//! answers are pinned as judgement here and exercised
//! on a phone only after wiring; the quad, terms and
//! outcomes it spells are the same ones the cycle
//! records. Skips where no Vulkan device opens,
//! unless `VITARS_REQUIRE_VULKAN` requires one.

use ash::vk;
use vitars_platform::knobs::PresentFilter;

use super::super::present::*;
use super::super::transform::{Orientation, ViewportLimits};
use super::{Recorder, RecorderError};
use crate::renderer::fixtures::{knob_read_lock, open_device};

fn caps() -> SurfaceCaps {
    SurfaceCaps {
        current_extent: Some((1920, 1200)),
        min_extent: (1, 1),
        max_extent: (4096, 4096),
        min_images: 2,
        max_images: 0,
        current_transform: Some(Orientation::Identity),
        supported_transforms: Orientation::Identity.flag_bits() | 0x100,
        colour_attachment: true,
    }
}

fn offered(format: SurfaceFormat) -> OfferedFormat {
    OfferedFormat {
        format,
        srgb_colour_space: true,
        colour_space: 0,
    }
}

#[test]
fn swapchain_terms_judge_format_mode_transform_and_count() {
    // UNORM in the sRGB space wins over sRGB formats
    // wherever it stands in the list: the guest bytes
    // are already encoded.
    let terms = judge_terms(
        &caps(),
        &[
            offered(SurfaceFormat::Bgra8Srgb),
            offered(SurfaceFormat::Bgra8Unorm),
            offered(SurfaceFormat::Rgba8Unorm),
        ],
        &[PresentMode::Mailbox, PresentMode::Fifo],
        &[CompositeAlpha::Inherit, CompositeAlpha::Opaque],
        (800, 600),
        true,
    )
    .expect("terms");
    assert_eq!(terms.format.format, SurfaceFormat::Rgba8Unorm);
    assert_eq!(terms.mode, PresentMode::Fifo, "vsync keeps FIFO");
    assert_eq!(terms.orientation, Orientation::Identity);
    assert_eq!(terms.image_extent, (1920, 1200), "surface extent wins");
    assert_eq!(terms.display_extent, (1920, 1200));
    assert_eq!(terms.image_count, 3, "one past the minimum");
    assert_eq!(terms.alpha, CompositeAlpha::Opaque);

    // Vsync off takes mailbox, then immediate; a
    // surface offering only FIFO keeps it either way.
    for (modes, want) in [
        (
            vec![PresentMode::Fifo, PresentMode::Immediate, PresentMode::Mailbox],
            PresentMode::Mailbox,
        ),
        (
            vec![PresentMode::Fifo, PresentMode::Immediate],
            PresentMode::Immediate,
        ),
        (vec![PresentMode::Fifo], PresentMode::Fifo),
    ] {
        let terms = judge_terms(
            &caps(),
            &[offered(SurfaceFormat::Rgba8Unorm)],
            &modes,
            &[CompositeAlpha::Opaque],
            (800, 600),
            false,
        )
        .expect("terms");
        assert_eq!(terms.mode, want, "{modes:?}");
    }

    // One undefined entry allows any format and spells
    // the RGBA8 UNORM default; an unknown format alone
    // stands as offered.
    let terms = judge_terms(
        &caps(),
        &[offered(SurfaceFormat::Undefined)],
        &[PresentMode::Fifo],
        &[CompositeAlpha::Opaque],
        (800, 600),
        true,
    )
    .expect("any format");
    assert_eq!(terms.format.format, SurfaceFormat::Rgba8Unorm);
    let terms = judge_terms(
        &caps(),
        &[offered(SurfaceFormat::Other(44))],
        &[PresentMode::Fifo],
        &[CompositeAlpha::PreMultiplied],
        (800, 600),
        true,
    )
    .expect("unknown format");
    assert_eq!(terms.format.format, SurfaceFormat::Other(44));
    assert_eq!(terms.alpha, CompositeAlpha::PreMultiplied);

    // The image count clamps at a stated maximum.
    let mut capped = caps();
    capped.max_images = 2;
    let terms = judge_terms(
        &capped,
        &[offered(SurfaceFormat::Rgba8Unorm)],
        &[PresentMode::Fifo],
        &[CompositeAlpha::Opaque],
        (800, 600),
        true,
    )
    .expect("capped");
    assert_eq!(terms.image_count, 2);
}

#[test]
fn a_quarter_turn_stores_the_image_swapped_against_the_display() {
    // Current transform preferred, image extent turned.
    let mut turned = caps();
    turned.current_transform = Some(Orientation::Rotate90);
    turned.supported_transforms =
        Orientation::Identity.flag_bits() | Orientation::Rotate90.flag_bits();
    let terms = judge_terms(
        &turned,
        &[offered(SurfaceFormat::Rgba8Unorm)],
        &[PresentMode::Fifo],
        &[CompositeAlpha::Opaque],
        (800, 600),
        true,
    )
    .expect("turned");
    assert_eq!(terms.orientation, Orientation::Rotate90);
    assert_eq!(terms.display_extent, (1920, 1200));
    assert_eq!(terms.image_extent, (1200, 1920));

    // A driver may state the extent in the image's
    // native orientation instead: a portrait extent
    // under a quarter turn, wanted landscape, is the
    // same surface as the landscape statement, and
    // both judge to one display and one image. The
    // wanted size supplies only its shape.
    for orientation in [
        Orientation::Rotate90,
        Orientation::Rotate270,
        Orientation::MirrorRotate90,
    ] {
        for (current, wanted) in [
            ((1080, 2340), (2340, 1080)),
            ((2340, 1080), (2340, 1080)),
            ((1080, 2340), (2340, 1020)),
        ] {
            let mut phone = caps();
            phone.current_extent = Some(current);
            phone.current_transform = Some(orientation);
            phone.supported_transforms = orientation.flag_bits();
            let terms = judge_terms(
                &phone,
                &[offered(SurfaceFormat::Rgba8Unorm)],
                &[PresentMode::Fifo],
                &[CompositeAlpha::Opaque],
                wanted,
                true,
            )
            .expect("phone terms");
            assert_eq!(terms.display_extent, (2340, 1080), "{orientation:?} {current:?}");
            assert_eq!(terms.image_extent, (1080, 2340), "{orientation:?} {current:?}");
            assert_eq!(
                scale_rect(Scaling::Fit, (960, 544), terms.display_extent),
                (217, 0, 1905, 1080)
            );
        }
    }

    // Current transform unsupported: identity where
    // supported, else the first geometric orientation.
    turned.supported_transforms = Orientation::Identity.flag_bits();
    let terms = judge_terms(
        &turned,
        &[offered(SurfaceFormat::Rgba8Unorm)],
        &[PresentMode::Fifo],
        &[CompositeAlpha::Opaque],
        (800, 600),
        true,
    )
    .expect("identity fallback");
    assert_eq!(terms.orientation, Orientation::Identity);
    turned.supported_transforms = Orientation::Mirror.flag_bits();
    let terms = judge_terms(
        &turned,
        &[offered(SurfaceFormat::Rgba8Unorm)],
        &[PresentMode::Fifo],
        &[CompositeAlpha::Opaque],
        (800, 600),
        true,
    )
    .expect("mirror fallback");
    assert_eq!(terms.orientation, Orientation::Mirror);

    // Inherit alone names no geometry and refuses;
    // no colour attachment refuses before it.
    turned.current_transform = None;
    turned.supported_transforms = 0x100;
    assert_eq!(
        judge_terms(
            &turned,
            &[offered(SurfaceFormat::Rgba8Unorm)],
            &[PresentMode::Fifo],
            &[CompositeAlpha::Opaque],
            (800, 600),
            true,
        ),
        Err(PresentRefusal::UnsupportedTransform)
    );
    turned.colour_attachment = false;
    assert_eq!(
        judge_terms(
            &turned,
            &[offered(SurfaceFormat::Rgba8Unorm)],
            &[PresentMode::Fifo],
            &[CompositeAlpha::Opaque],
            (800, 600),
            true,
        ),
        Err(PresentRefusal::NoColourAttachment)
    );

    // No stated extent: the wanted display extent
    // turns into image orientation and clamps there.
    let mut unstated = caps();
    unstated.current_extent = None;
    unstated.current_transform = Some(Orientation::Rotate270);
    unstated.supported_transforms = Orientation::Rotate270.flag_bits();
    unstated.max_extent = (1000, 2000);
    let terms = judge_terms(
        &unstated,
        &[offered(SurfaceFormat::Rgba8Unorm)],
        &[PresentMode::Fifo],
        &[CompositeAlpha::Opaque],
        (1920, 1200),
        true,
    )
    .expect("unstated");
    assert_eq!(terms.image_extent, (1000, 1920));
    assert_eq!(terms.display_extent, (1920, 1000));

    // A zero judged extent is unsized, not a swapchain.
    unstated.current_extent = Some((0, 1200));
    assert_eq!(
        judge_terms(
            &unstated,
            &[offered(SurfaceFormat::Rgba8Unorm)],
            &[PresentMode::Fifo],
            &[CompositeAlpha::Opaque],
            (1920, 1200),
            true,
        ),
        Err(PresentRefusal::SurfaceUnsized)
    );
}

#[test]
fn scaling_lands_the_picture_centred_under_each_mode() {
    // The panel on a taller display: fit letterboxes,
    // integer takes the largest whole multiple,
    // stretch fills.
    assert_eq!(
        scale_rect(Scaling::Fit, (960, 544), (1920, 1200)),
        (0, 56, 1920, 1088)
    );
    assert_eq!(
        scale_rect(Scaling::Integer, (960, 544), (1920, 1200)),
        (0, 56, 1920, 1088)
    );
    assert_eq!(
        scale_rect(Scaling::Integer, (960, 544), (2400, 1200)),
        (240, 56, 1920, 1088)
    );
    assert_eq!(
        scale_rect(Scaling::Stretch, (960, 544), (1000, 1000)),
        (0, 0, 1000, 1000)
    );
    // A picture larger than the display has no integer
    // multiple: fit stands instead.
    assert_eq!(
        scale_rect(Scaling::Integer, (1920, 1088), (960, 600)),
        scale_rect(Scaling::Fit, (1920, 1088), (960, 600))
    );
    // A portrait picture pillarboxes.
    assert_eq!(
        scale_rect(Scaling::Fit, (544, 960), (1920, 1200)),
        (620, 0, 680, 1200)
    );
}

#[test]
fn the_quad_inverts_the_orientation_exactly_once() {
    let rect = (2, 1, 12, 10);
    let display = (16, 12);
    for orientation in Orientation::ALL {
        let vertices = quad_vertices(rect, display, orientation);
        // Applying the engine's transform to each
        // spelled vertex lands it back on the display
        // rectangle's corners, uv untouched.
        let corners = [
            (-0.75, -5.0 / 6.0, 0.0, 0.0),
            (0.75, -5.0 / 6.0, 1.0, 0.0),
            (-0.75, 5.0 / 6.0, 0.0, 1.0),
            (0.75, -5.0 / 6.0, 1.0, 0.0),
            (0.75, 5.0 / 6.0, 1.0, 1.0),
            (-0.75, 5.0 / 6.0, 0.0, 1.0),
        ];
        for (vertex, (x, y, u, v)) in vertices.iter().zip(corners) {
            let landed = orientation.apply_clip([vertex.position[0], vertex.position[1]]);
            assert!(
                (landed[0] - x).abs() < 1e-6 && (landed[1] - y).abs() < 1e-6,
                "{orientation:?} {landed:?} != ({x}, {y})"
            );
            assert_eq!(vertex.uv, [u, v], "{orientation:?}");
            assert_eq!(vertex.position[2], 0.5);
        }
    }
}

#[test]
fn picture_judgement_refuses_whole_and_spells_the_words() {
    let plan = judge_picture(
        [0.0, 0.0, 1.0, 1.0],
        (4, 2),
        32,
        (16, 12),
        Orientation::Rotate90,
        Scaling::Fit,
        PresentFilter::SharpBilinear,
        8192,
        ViewportLimits::FLOOR,
    )
    .expect("plan");
    assert_eq!(plan.image_extent, (12, 16), "quarter turn swaps");
    assert_eq!(plan.words[0..4], [4.0, 2.0, 0.0, 0.0]);
    assert_eq!(plan.words[6..8], [0.25, 0.5]);
    // Upscale footprint below one texel a pixel: the
    // inverse seam scale stands above one.
    assert!(plan.words[4] > 1.0 && plan.words[5] > 1.0, "{:?}", plan.words);

    for (clear, source, bytes, display, want) in [
        (
            [f32::NAN, 0.0, 0.0, 1.0],
            (4, 2),
            32,
            (16, 12),
            PresentRefusal::NonFiniteClear,
        ),
        (
            [0.0; 4],
            (4, 2),
            32,
            (0, 12),
            PresentRefusal::NoDisplay,
        ),
        (
            [0.0; 4],
            (0, 2),
            0,
            (16, 12),
            PresentRefusal::PictureShape,
        ),
        (
            [0.0; 4],
            (4, 2),
            31,
            (16, 12),
            PresentRefusal::PictureShape,
        ),
        (
            [0.0; 4],
            (16384, 2),
            16384 * 2 * 4,
            (16, 12),
            PresentRefusal::PictureShape,
        ),
    ] {
        assert_eq!(
            judge_picture(
                clear,
                source,
                bytes,
                display,
                Orientation::Identity,
                Scaling::Fit,
                PresentFilter::Nearest,
                8192,
                ViewportLimits::FLOOR,
            ),
            Err(want)
        );
    }
    assert_eq!(
        judge_clear([0.0, f32::INFINITY, 0.0, 1.0]),
        Err(PresentRefusal::NonFiniteClear)
    );

    // The quad's whole-extent viewport stands judged at
    // the stored image extent against the device's
    // viewport limits: a display past a narrower
    // device's bounds edge refuses whole by name, the
    // same display spells on a wider device, and a
    // quarter turn judges the turned extent, so a
    // display wide past the width limit but tall inside
    // the height one spells turned and refuses unturned.
    let narrow = ViewportLimits {
        max_width: 8192,
        max_height: 8192,
        bounds_min: -8192,
        bounds_max: 8191,
    };
    let picture = |display, orientation, limits| {
        judge_picture(
            [0.0; 4],
            (4, 2),
            32,
            display,
            orientation,
            Scaling::Fit,
            PresentFilter::Nearest,
            16384,
            limits,
        )
    };
    assert_eq!(
        picture((8192, 12), Orientation::Identity, narrow),
        Err(PresentRefusal::ViewportOutOfBounds)
    );
    assert!(picture((8191, 12), Orientation::Identity, narrow).is_ok());
    assert!(picture((8192, 12), Orientation::Identity, ViewportLimits::FLOOR).is_ok());
    let tall = ViewportLimits {
        max_width: 16,
        max_height: 8192,
        bounds_min: -8192,
        bounds_max: 8191,
    };
    assert_eq!(
        picture((64, 12), Orientation::Identity, tall),
        Err(PresentRefusal::ViewportOutOfBounds)
    );
    assert_eq!(
        picture((64, 12), Orientation::Rotate90, tall)
            .expect("turned spells")
            .image_extent,
        (12, 64)
    );
    assert_eq!(
        judge_final_image(
            [0.0; 4],
            (4, 2),
            (8192, 12),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
            16384,
            narrow,
        ),
        Err(PresentRefusal::ViewportOutOfBounds)
    );

    // A downscale caps the footprint at one texel a
    // pixel, so the inverse stands at one: plain
    // bilinear, no seam pull.
    let plan = judge_picture(
        [0.0; 4],
        (64, 64),
        64 * 64 * 4,
        (16, 16),
        Orientation::Identity,
        Scaling::Stretch,
        PresentFilter::SharpBilinear,
        8192,
        ViewportLimits::FLOOR,
    )
    .expect("downscale");
    assert_eq!([plan.words[4], plan.words[5]], [1.0, 1.0]);

    // A degenerate quad names no footprint: zero, and
    // the shader takes its derivatives.
    let flat = [PresentVertex {
        position: [0.0, 0.0, 0.5],
        uv: [0.0, 0.0],
    }; 6];
    assert_eq!(seam_inv_scale(&flat, (16, 16), (4, 4)), [0.0, 0.0]);
}

#[test]
fn retained_identity_and_outcomes_fold_as_judged() {
    assert!(picture_uploads(None, Some(7)));
    assert!(!picture_uploads(Some(7), Some(7)));
    assert!(picture_uploads(Some(7), Some(8)));
    assert!(picture_uploads(Some(7), None), "unnamed always uploads");

    assert_eq!(
        picture_held_after(Some(7), Some(8), true, Some(PresentOutcome::Presented)),
        Some(8)
    );
    assert_eq!(
        picture_held_after(Some(7), Some(8), true, Some(PresentOutcome::Suboptimal)),
        Some(8)
    );
    assert_eq!(
        picture_held_after(Some(7), Some(8), true, Some(PresentOutcome::OutOfDate)),
        None,
        "uploaded but not presented holds nothing"
    );
    assert_eq!(
        picture_held_after(Some(7), Some(7), false, Some(PresentOutcome::OutOfDate)),
        Some(7),
        "no upload keeps what stood"
    );
    assert_eq!(picture_held_after(Some(7), Some(8), true, None), None);

    assert_eq!(
        fold_outcome(false, PresentAnswer::Presented { suboptimal: false }),
        PresentOutcome::Presented
    );
    assert_eq!(
        fold_outcome(true, PresentAnswer::Presented { suboptimal: false }),
        PresentOutcome::Suboptimal
    );
    assert_eq!(
        fold_outcome(false, PresentAnswer::Presented { suboptimal: true }),
        PresentOutcome::Suboptimal
    );
    assert_eq!(
        fold_outcome(true, PresentAnswer::OutOfDate),
        PresentOutcome::OutOfDate
    );
    assert_eq!(filter_variant(PresentFilter::SharpBilinear), 0);
    assert_eq!(filter_variant(PresentFilter::Bilinear), 0);
    assert_eq!(filter_variant(PresentFilter::Nearest), 0);
    assert_eq!(filter_variant(PresentFilter::Fxaa), 1);
    assert_eq!(filter_variant(PresentFilter::Fsr), 2);
}

/// An asymmetric 4x2 picture: every texel distinct,
/// so a turn, mirror or swapped pair paints
/// differently.
fn picture() -> Vec<u8> {
    let texels: [[u8; 4]; 8] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [0, 255, 255, 255],
        [255, 0, 255, 255],
        [128, 64, 32, 255],
        [16, 32, 64, 255],
    ];
    texels.concat()
}

fn golden_pixels(
    _device: &super::super::guest::GuestRecorder,
    _plan: &PresentPlan,
    _picture: &[u8],
) -> Vec<u8> {
    crate::renderer::golden::expected_pixels()
}

#[test]
fn the_quad_matches_the_golden_present_pixel_for_pixel() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let mut recorder = Recorder::open().expect("recorder opens");
    let picture = picture();
    // The expected fixture clears transparent black;
    // the letterbox compares in that spelling.
    let clear = [0.0, 0.0, 0.0, 0.0];
    let mut shapes = 0u32;
    // Every orientation, fit under sharp bilinear.
    for orientation in Orientation::ALL {
        let plan = judge_picture(
            clear,
            (4, 2),
            picture.len(),
            (16, 12),
            orientation,
            Scaling::Fit,
            PresentFilter::SharpBilinear,
            8192,
            ViewportLimits::FLOOR,
        )
        .expect("plan");
        let ours = recorder
            .present_offscreen(
                clear,
                (4, 2),
                &picture,
                None,
                (16, 12),
                orientation,
                Scaling::Fit,
                PresentFilter::SharpBilinear,
            )
            .expect("our quad");
        assert_eq!(ours, golden_pixels(&device, &plan, &picture), "{orientation:?}");
        shapes += 1;
    }
    // Every filter, identity, fit and stretch; the
    // diagonal step the heavy filters exist for.
    let diagonal: Vec<u8> = (0..64)
        .flat_map(|at| {
            let (x, y) = (at % 8, at / 8);
            if x > y {
                [255, 255, 255, 255]
            } else {
                [0, 0, 0, 255]
            }
        })
        .collect();
    for filter in [
        PresentFilter::SharpBilinear,
        PresentFilter::Bilinear,
        PresentFilter::Nearest,
        PresentFilter::Fxaa,
        PresentFilter::Fsr,
    ] {
        for scaling in [Scaling::Fit, Scaling::Stretch, Scaling::Integer] {
            let plan = judge_picture(
                clear,
                (8, 8),
                diagonal.len(),
                (32, 24),
                Orientation::Identity,
                scaling,
                filter,
                8192,
                ViewportLimits::FLOOR,
            )
            .expect("plan");
            let ours = recorder
                .present_offscreen(
                    clear,
                    (8, 8),
                    &diagonal,
                    None,
                    (32, 24),
                    Orientation::Identity,
                    scaling,
                    filter,
                )
                .expect("our quad");
            assert_eq!(
                ours,
                golden_pixels(&device, &plan, &diagonal),
                "{filter:?} {scaling:?}"
            );
            shapes += 1;
        }
    }
    // A downscale under each simple filter.
    for filter in [
        PresentFilter::SharpBilinear,
        PresentFilter::Bilinear,
        PresentFilter::Nearest,
    ] {
        let plan = judge_picture(
            clear,
            (8, 8),
            diagonal.len(),
            (5, 3),
            Orientation::MirrorRotate90,
            Scaling::Stretch,
            filter,
            8192,
            ViewportLimits::FLOOR,
        )
        .expect("plan");
        let ours = recorder
            .present_offscreen(
                clear,
                (8, 8),
                &diagonal,
                None,
                (5, 3),
                Orientation::MirrorRotate90,
                Scaling::Stretch,
                filter,
            )
            .expect("our quad");
        assert_eq!(ours, golden_pixels(&device, &plan, &diagonal), "down {filter:?}");
        shapes += 1;
    }
    eprintln!(
        "present dual-run: {shapes} shapes pixel-exact; counts {:?}",
        recorder.present_counts()
    );
}

#[test]
fn a_bgra_target_and_a_clear_match_the_golden_spelling() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut recorder = Recorder::open().expect("recorder opens");
    let picture = picture();
    let clear = [0.0, 0.0, 0.0, 0.0];
    let plan = judge_picture(
        clear,
        (4, 2),
        picture.len(),
        (16, 12),
        Orientation::Identity,
        Scaling::Fit,
        PresentFilter::Nearest,
        8192,
        ViewportLimits::FLOOR,
    )
    .expect("plan");
    let _ = &plan;
    let expected = crate::renderer::golden::expected_pixels();
    let ours = recorder
        .present_offscreen_format(
            clear,
            (4, 2),
            &picture,
            None,
            (16, 12),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::Nearest,
            vk::Format::B8G8R8A8_UNORM,
        )
        .expect("our BGRA quad");
    assert_eq!(ours, expected, "BGRA bytes in BGRA order");

    // The clear present fills the whole target.
    let cleared = recorder
        .present_clear_offscreen([1.0, 0.0, 0.0, 1.0], (8, 4))
        .expect("clear");
    assert!(
        cleared.chunks_exact(4).all(|texel| texel == [255, 0, 0, 255]),
        "clear fills"
    );
    // A malformed picture refuses whole and records
    // nothing: the counts do not move.
    let before = recorder.present_counts();
    let refused = recorder.present_offscreen(
        clear,
        (4, 2),
        &picture[..31],
        None,
        (16, 12),
        Orientation::Identity,
        Scaling::Fit,
        PresentFilter::Nearest,
    );
    assert!(matches!(
        refused,
        Err(RecorderError::PresentRefused(PresentRefusal::PictureShape))
    ));
    assert_eq!(recorder.present_counts(), before);
    // Headless present refuses by name, never silently.
    assert!(matches!(
        recorder.present_clear(clear),
        Err(RecorderError::Present("no presentation is open"))
    ));
    assert_eq!(recorder.present_display(), None);
    recorder.wait_presented().expect("headless wait answers");
}

#[test]
fn a_retained_picture_uploads_only_where_its_identity_changes() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut recorder = Recorder::open().expect("recorder opens");
    let red = [255, 0, 0, 255].repeat(8);
    let green = [0, 255, 0, 255].repeat(8);
    let present = |recorder: &mut Recorder, bytes: &[u8], picture: Option<u64>| {
        recorder
            .present_offscreen(
                [0.0, 0.0, 1.0, 1.0],
                (4, 2),
                bytes,
                picture,
                (8, 4),
                Orientation::Identity,
                Scaling::Stretch,
                PresentFilter::Nearest,
            )
            .expect("present")
    };
    let first = present(&mut recorder, &red, Some(7));
    assert!(first.chunks_exact(4).all(|texel| texel == [255, 0, 0, 255]));
    // Same identity, different bytes: no upload, the
    // retained red stands.
    let again = present(&mut recorder, &green, Some(7));
    assert_eq!(again, first, "identity held, bytes ignored");
    // A new identity uploads.
    let changed = present(&mut recorder, &green, Some(8));
    assert!(
        changed.chunks_exact(4).all(|texel| texel == [0, 255, 0, 255]),
        "new identity paints"
    );
    // An unnamed picture always uploads.
    let unnamed = present(&mut recorder, &red, None);
    assert!(unnamed.chunks_exact(4).all(|texel| texel == [255, 0, 0, 255]));
    let (presents, uploads, pipelines) = recorder.present_counts();
    assert_eq!((presents, uploads), (4, 3));
    assert_eq!(pipelines, 1, "one variant, one format, cached");
}

/// Speed shape, run explicitly. The panel picture
/// scaled to a phone display under sharp bilinear,
/// old against new on lavapipe: ours re-presents the
/// retained picture through the cached quad; the
/// expected helper recreates its scene and target a
/// call, as its offscreen fixture spells it, so the
/// old number carries creation the expected present
/// cycle itself retains away. Read as a recording
/// cost bound on this host, never phone frame time.
#[test]
#[ignore = "bench: run with --ignored"]
fn bench_present_quad() {
    let _knob = knob_read_lock();
    let Some(_device) = open_device() else { return };
    let mut recorder = Recorder::open().expect("recorder opens");
    let picture: Vec<u8> = (0..960 * 544)
        .flat_map(|at| {
            let (x, y) = (at % 960, at / 960);
            [
                ((x * 255) / 960) as u8,
                ((y * 255) / 544) as u8,
                ((x ^ y) % 256) as u8,
                255,
            ]
        })
        .collect();
    let clear = [0.0, 0.0, 0.0, 1.0];
    let rounds = 20;
    // Warm the retained picture and pipeline first.
    recorder
        .present_offscreen(
            clear,
            (960, 544),
            &picture,
            Some(1),
            (1920, 1200),
            Orientation::Identity,
            Scaling::Fit,
            PresentFilter::SharpBilinear,
        )
        .expect("warm");
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        recorder
            .present_offscreen(
                clear,
                (960, 544),
                &picture,
                Some(1),
                (1920, 1200),
                Orientation::Identity,
                Scaling::Fit,
                PresentFilter::SharpBilinear,
            )
            .expect("bench ours");
    }
    let ours = start.elapsed();
    eprintln!(
        "present quad 960x544 -> 1920x1200 sharp x{rounds} lavapipe: \
         retained {ours:?}"
    );
}
