//! Oracle tests for present scaling and filtering:
//! the seam, each filter's shader and scaling, the
//! push spelling and inverse seam scale, moved whole
//! from the old draw.

use ash::vk;

use super::device::Device;
use super::screen_quad::{SceneVertex, textured_wgsl};
use super::screen_quad_tests::draw_textured_scene_filtered;
use super::screen_record::{present_inv_scale, present_push};
use super::shader::wgsl_to_spirv;
use super::{open_device_or_skip, skip_without_device};

/// The present scaler is sharp-bilinear: a 2x1 black/white
/// picture scaled to 7 or 8 output pixels keeps every
/// interior pixel pure, blending across the source seam
/// over at most one output pixel, where plain bilinear
/// spreads the blend over several. The same holds with
/// the quad turned a quarter turn (1x7 and 1x8), as a
/// rotated swapchain presents it. Hosts without Vulkan
/// skip.
#[test]
fn the_host_present_scaler_blends_only_at_the_seam() {
    match Device::open() {
        Ok(device) => {
            let quad = |turned: bool| {
                let corners = [
                    (-1.0, -1.0, 0.0, 0.0),
                    (1.0, -1.0, 1.0, 0.0),
                    (-1.0, 1.0, 0.0, 1.0),
                    (1.0, -1.0, 1.0, 0.0),
                    (1.0, 1.0, 1.0, 1.0),
                    (-1.0, 1.0, 0.0, 1.0),
                ];
                corners.map(|(x, y, u, v)| SceneVertex {
                    position: [x, y, 0.5],
                    // Turned: u runs down the screen and v
                    // across it, as the inverse presentation
                    // transform leaves a quarter-turned quad.
                    uv: if turned { [v, u] } else { [u, v] },
                })
            };
            let texture = [0, 0, 0, 255, 255, 255, 255, 255];
            for turned in [false, true] {
                for size in [7, 8] {
                    let (width, height) = if turned { (1, size) } else { (size, 1) };
                    let pixels = draw_textured_scene_filtered(
                        &device,
                        width,
                        height,
                        &quad(turned),
                        2,
                        1,
                        &texture,
                        vitars_platform::knobs::PresentFilter::SharpBilinear,
                    )
                    .expect("present scaler scene on the host device");
                    let values: Vec<u8> = pixels
                        .chunks_exact(4)
                        .map(|texel| {
                            assert_eq!(
                                [texel[1], texel[2], texel[3]],
                                [texel[0], texel[0], 255],
                                "grey opaque texel"
                            );
                            texel[0]
                        })
                        .collect();
                    assert_eq!(values.len(), size as usize);
                    assert_eq!(values.first(), Some(&0), "black interior: {values:?}");
                    assert_eq!(values.last(), Some(&255), "white interior: {values:?}");
                    assert!(
                        values.windows(2).all(|pair| pair[0] <= pair[1]),
                        "one black-to-white transition: {values:?}"
                    );
                    let blended =
                        values.iter().filter(|value| **value != 0 && **value != 255).count();
                    assert!(
                        blended <= 1,
                        "at most one blended seam pixel, turned {turned} size {size}: {values:?}"
                    );
                }
            }
        }
        Err(error) => skip_without_device(error),
    }
}

/// Each present filter's pipeline carries only its own
/// filter: the default sharp-bilinear module must not
/// contain the FXAA or FSR bodies a runtime branch kept
/// reachable, and neither heavy filter carries the other.
#[test]
fn each_present_filter_shader_carries_only_its_own_filter() {
    use vitars_platform::knobs::PresentFilter;
    for filter in [
        PresentFilter::SharpBilinear,
        PresentFilter::Bilinear,
        PresentFilter::Nearest,
    ] {
        let wgsl = textured_wgsl(filter);
        assert!(!wgsl.contains("present_fxaa"), "{filter:?} carries FXAA");
        assert!(!wgsl.contains("present_fsr"), "{filter:?} carries FSR");
        let words = wgsl_to_spirv(wgsl).expect("simple present WGSL translates");
        assert!(
            words.len() < 1000,
            "{filter:?} module is {} words, not the monolith",
            words.len()
        );
    }
    let fxaa = textured_wgsl(PresentFilter::Fxaa);
    assert!(fxaa.contains("present_fxaa"), "fxaa body present");
    assert!(!fxaa.contains("present_fsr"), "fxaa carries FSR");
    let fsr = textured_wgsl(PresentFilter::Fsr);
    assert!(fsr.contains("present_fsr"), "fsr body present");
    assert!(!fsr.contains("present_fxaa"), "fsr carries FXAA");
}

#[test]
fn the_present_push_carries_the_filter_mode() {
    use vitars_platform::knobs::PresentFilter;
    for (filter, mode) in [
        (PresentFilter::SharpBilinear, 0.0f32),
        (PresentFilter::Bilinear, 1.0),
        (PresentFilter::Nearest, 2.0),
        (PresentFilter::Fxaa, 3.0),
        (PresentFilter::Fsr, 4.0),
    ] {
        let push = present_push((960, 544), filter, [2.0, 4.0]);
        let slot = |i: usize| f32::from_ne_bytes(push[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!([slot(0), slot(1)], [960.0, 544.0], "{filter:?} source");
        assert_eq!(slot(2), mode, "{filter:?} mode slot");
        assert_eq!(slot(3), 0.0, "{filter:?} spare slot stays clear");
        assert_eq!([slot(4), slot(5)], [2.0, 4.0], "{filter:?} inverse seam scale");
        assert_eq!(
            [slot(6), slot(7)],
            [1.0 / 960.0, 1.0 / 544.0],
            "{filter:?} inverse source extent"
        );
    }
    // The simple shader the pipeline builds branches on
    // that slot; the heavy variants ignore it.
    let simple = textured_wgsl(PresentFilter::SharpBilinear);
    assert!(simple.contains("push.params.z > 1.5"), "nearest branch");
    assert!(simple.contains("push.params.z > 0.5"), "bilinear branch");
}

/// The pushed inverse scale is the derivative
/// footprint inverted: a 2x1 source over 7 pixels
/// footprints 2/7 texels a pixel across and 1 down,
/// the quarter turn exchanges the axes, and triangles
/// spelling two footprints answer the fallback zero.
#[test]
fn the_present_inv_scale_spells_the_quad_footprint() {
    let quad = |turned: bool| {
        [
            (-1.0, -1.0, 0.0, 0.0),
            (1.0, -1.0, 1.0, 0.0),
            (-1.0, 1.0, 0.0, 1.0),
            (1.0, -1.0, 1.0, 0.0),
            (1.0, 1.0, 1.0, 1.0),
            (-1.0, 1.0, 0.0, 1.0),
        ]
        .map(|(x, y, u, v)| SceneVertex {
            position: [x, y, 0.5],
            uv: if turned { [v, u] } else { [u, v] },
        })
    };
    let extent = vk::Extent2D { width: 7, height: 1 };
    let inv = present_inv_scale(&quad(false), extent, (2, 1));
    assert!((inv[0] - 3.5).abs() < 1e-6, "across: {inv:?}");
    assert!((inv[1] - 1.0).abs() < 1e-6, "down capped: {inv:?}");
    let turned_extent = vk::Extent2D { width: 1, height: 7 };
    let inv = present_inv_scale(&quad(true), turned_extent, (2, 1));
    assert!((inv[0] - 3.5).abs() < 1e-6, "turned across: {inv:?}");
    assert!((inv[1] - 1.0).abs() < 1e-6, "turned down: {inv:?}");
    let mut mixed = quad(false).to_vec();
    mixed[5].uv = [0.0, 0.5];
    assert_eq!(
        present_inv_scale(&mixed, extent, (2, 1)),
        [0.0, 0.0],
        "two footprints fall back to derivatives"
    );
}

/// The sharp seam's footprint is constant over the
/// present quad, so the pushed inverse scale spells
/// it: derivatives, two lengths and two divisions a
/// panel pixel are the fallback for a scene whose
/// triangles share no one footprint, not the default
/// present's per-pixel work.
#[test]
fn the_simple_present_spells_the_pushed_seam_scale() {
    let simple = textured_wgsl(vitars_platform::knobs::PresentFilter::SharpBilinear);
    assert!(
        simple.contains("(texel - seam) * push.scale.xy"),
        "pushed inverse scale: {simple}"
    );
    assert!(
        simple.contains("* push.scale.zw"),
        "pushed inverse source extent: {simple}"
    );
}

/// Each present filter on the host device (lavapipe on the work
/// host): a 2x1 black/white picture scaled to 7 output pixels,
/// flat and quarter-turned. Nearest is pure texels with the step
/// at the seam pixel, sharp bilinear blends only that one seam
/// pixel, and plain bilinear spreads the blend over several.
/// Hosts without Vulkan skip.
#[test]
fn each_present_filter_scales_the_present_quad_its_own_way() {
    use vitars_platform::knobs::PresentFilter;
    match Device::open() {
        Ok(device) => {
            let quad = |turned: bool| {
                let corners = [
                    (-1.0, -1.0, 0.0, 0.0),
                    (1.0, -1.0, 1.0, 0.0),
                    (-1.0, 1.0, 0.0, 1.0),
                    (1.0, -1.0, 1.0, 0.0),
                    (1.0, 1.0, 1.0, 1.0),
                    (-1.0, 1.0, 0.0, 1.0),
                ];
                corners.map(|(x, y, u, v)| SceneVertex {
                    position: [x, y, 0.5],
                    uv: if turned { [v, u] } else { [u, v] },
                })
            };
            let texture = [0, 0, 0, 255, 255, 255, 255, 255];
            let scale = |filter: PresentFilter, turned: bool| -> Vec<u8> {
                let (width, height) = if turned { (1, 7) } else { (7, 1) };
                let pixels = draw_textured_scene_filtered(
                    &device,
                    width,
                    height,
                    &quad(turned),
                    2,
                    1,
                    &texture,
                    filter,
                )
                .expect("present filter scene on the host device");
                pixels
                    .chunks_exact(4)
                    .map(|texel| {
                        assert_eq!(
                            [texel[1], texel[2], texel[3]],
                            [texel[0], texel[0], 255],
                            "grey opaque texel"
                        );
                        texel[0]
                    })
                    .collect()
            };
            for turned in [false, true] {
                assert_eq!(
                    scale(PresentFilter::Nearest, turned),
                    [0, 0, 0, 255, 255, 255, 255],
                    "nearest: pure texels, the step at the seam pixel, turned {turned}"
                );
                let sharp = scale(PresentFilter::SharpBilinear, turned);
                assert_eq!(&sharp[..3], [0, 0, 0], "sharp interior black: {sharp:?}");
                assert_eq!(&sharp[4..], [255, 255, 255], "sharp interior white: {sharp:?}");
                assert!(
                    (120..=136).contains(&sharp[3]),
                    "sharp blends only the seam pixel, near half, turned {turned}: {sharp:?}"
                );
                let bilinear = scale(PresentFilter::Bilinear, turned);
                let blended = bilinear
                    .iter()
                    .filter(|value| **value != 0 && **value != 255)
                    .count();
                assert!(
                    blended >= 3,
                    "bilinear spreads the blend over several pixels, turned {turned}: {bilinear:?}"
                );
                assert!(
                    bilinear.windows(2).all(|pair| pair[0] <= pair[1]),
                    "one black-to-white transition, turned {turned}: {bilinear:?}"
                );
            }
        }
        Err(error) => skip_without_device(error),
    }
}

/// FXAA and FSR on the host device (lavapipe on the work
/// host): a diagonal staircase gains intermediate texels
/// under both where nearest steps, FSR keeps a step edge
/// sharper than bilinear, and a flat picture comes back
/// exact under both. Hosts without Vulkan skip.
#[test]
fn fxaa_and_fsr_filter_the_present_quad() {
    use vitars_platform::knobs::PresentFilter;
    let Some(device) = open_device_or_skip() else {
        return;
    };
    let quad = [
        (-1.0, -1.0, 0.0, 0.0),
        (1.0, -1.0, 1.0, 0.0),
        (-1.0, 1.0, 0.0, 1.0),
        (1.0, -1.0, 1.0, 0.0),
        (1.0, 1.0, 1.0, 1.0),
        (-1.0, 1.0, 0.0, 1.0),
    ]
    .map(|(x, y, u, v)| SceneVertex {
        position: [x, y, 0.5],
        uv: [u, v],
    });
    let grey = |pixels: &[u8]| -> Vec<u8> {
        pixels
            .chunks_exact(4)
            .map(|texel| {
                assert_eq!(
                    [texel[1], texel[2], texel[3]],
                    [texel[0], texel[0], 255],
                    "grey opaque texel"
                );
                texel[0]
            })
            .collect()
    };
    // An 8x8 diagonal half-plane scaled to 32x32.
    let mut diagonal = Vec::new();
    for y in 0..8 {
        for x in 0..8 {
            let v = if x > y { 255 } else { 0 };
            diagonal.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let scale = |filter: PresentFilter, texture: &[u8], tw: u32, th: u32, w: u32, h: u32| {
        grey(
            &draw_textured_scene_filtered(&device, w, h, &quad, tw, th, texture, filter)
                .expect("present filter scene on the host device"),
        )
    };
    let intermediate = |values: &[u8]| {
        values.iter().filter(|v| **v != 0 && **v != 255).count()
    };
    let nearest = scale(PresentFilter::Nearest, &diagonal, 8, 8, 32, 32);
    assert_eq!(intermediate(&nearest), 0, "nearest steps: {nearest:?}");
    for filter in [PresentFilter::Fxaa, PresentFilter::Fsr] {
        let values = scale(filter, &diagonal, 8, 8, 32, 32);
        assert!(
            intermediate(&values) >= 16,
            "{filter:?} smooths the diagonal staircase: {} intermediate texels",
            intermediate(&values)
        );
        assert!(values.contains(&0), "{filter:?} keeps black");
        assert!(values.contains(&255), "{filter:?} keeps white");
    }
    // A flat picture is exact under both filters.
    let flat = [128u8, 128, 128, 255].repeat(16);
    for filter in [PresentFilter::Fxaa, PresentFilter::Fsr] {
        let values = scale(filter, &flat, 4, 4, 16, 16);
        assert!(
            values.iter().all(|v| *v == 128),
            "{filter:?} flat picture exact: {values:?}"
        );
    }
    // A 2x1 step scaled to 7: FSR's transition is no wider
    // than bilinear's and its seam neighbours sit closer to
    // the extremes.
    let step = [0, 0, 0, 255, 255, 255, 255, 255];
    let bilinear = scale(PresentFilter::Bilinear, &step, 2, 1, 7, 1);
    let fsr = scale(PresentFilter::Fsr, &step, 2, 1, 7, 1);
    assert!(
        fsr.windows(2).all(|pair| pair[0] <= pair[1]),
        "fsr one transition: {fsr:?}"
    );
    assert!(
        intermediate(&fsr) <= intermediate(&bilinear),
        "fsr transition no wider than bilinear: fsr {fsr:?} bilinear {bilinear:?}"
    );
    assert!(
        fsr[2] <= bilinear[2] && fsr[4] >= bilinear[4],
        "fsr seam neighbours closer to the extremes: fsr {fsr:?} bilinear {bilinear:?}"
    );
}


#[test]
fn the_filter_variants_share_one_quad_spelling() {
    // Filter selection picks one of three shader
    // variants: the simple filters share one module,
    // FXAA and FSR each carry their own, and every
    // variant spells the same quad head - texture and
    // sampler bindings, the push struct and both entry
    // points the pipeline names.
    use vitars_platform::knobs::PresentFilter;
    let simple = textured_wgsl(PresentFilter::SharpBilinear);
    assert_eq!(textured_wgsl(PresentFilter::Bilinear), simple);
    assert_eq!(textured_wgsl(PresentFilter::Nearest), simple);
    let fxaa = textured_wgsl(PresentFilter::Fxaa);
    let fsr = textured_wgsl(PresentFilter::Fsr);
    assert_ne!(fxaa, simple);
    assert_ne!(fsr, simple);
    assert_ne!(fxaa, fsr);
    for wgsl in [simple, fxaa, fsr] {
        for spelling in [
            "@group(0) @binding(0) var tex: texture_2d<f32>;",
            "@group(0) @binding(1) var samp: sampler;",
            "struct PresentPush { params: vec4<f32>, scale: vec4<f32> }",
            "var<immediate> push: PresentPush;",
            "fn vs_main(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>)",
            "fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32>",
            "let src = max(push.params.xy, vec2<f32>(1.0));",
        ] {
            assert!(wgsl.contains(spelling), "quad spelling {spelling}");
        }
    }
}

#[test]
fn a_zero_source_push_stays_finite() {
    // The inverse source extent guards a zero source
    // to one texel, so no slot of the push carries an
    // infinity into the fragment stage.
    let push = present_push(
        (0, 0),
        vitars_platform::knobs::PresentFilter::SharpBilinear,
        [0.0, 0.0],
    );
    let slot = |i: usize| f32::from_ne_bytes(push[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!([slot(0), slot(1), slot(2), slot(3)], [0.0, 0.0, 0.0, 0.0]);
    assert_eq!([slot(4), slot(5)], [0.0, 0.0], "derivative fallback");
    assert_eq!([slot(6), slot(7)], [1.0, 1.0], "guarded inverse extent");
}

#[test]
fn a_degenerate_or_downscaled_quad_spells_its_scale() {
    // No area names no footprint, so the shader takes
    // its derivatives; a downscale caps the footprint
    // at one texel a pixel, spelling plain bilinear.
    let extent = vk::Extent2D {
        width: 7,
        height: 7,
    };
    assert_eq!(present_inv_scale(&[], extent, (2, 2)), [0.0, 0.0]);
    let point = [SceneVertex {
        position: [0.0, 0.0, 0.5],
        uv: [0.0, 0.0],
    }; 3];
    assert_eq!(present_inv_scale(&point, extent, (2, 2)), [0.0, 0.0]);
    let quad = [
        (-1.0, -1.0, 0.0, 0.0),
        (1.0, -1.0, 1.0, 0.0),
        (-1.0, 1.0, 0.0, 1.0),
        (1.0, -1.0, 1.0, 0.0),
        (1.0, 1.0, 1.0, 1.0),
        (-1.0, 1.0, 0.0, 1.0),
    ]
    .map(|(x, y, u, v)| SceneVertex {
        position: [x, y, 0.5],
        uv: [u, v],
    });
    let small = vk::Extent2D {
        width: 2,
        height: 2,
    };
    assert_eq!(present_inv_scale(&quad, small, (960, 544)), [1.0, 1.0]);
}
