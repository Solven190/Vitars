//! The dual-run verdict shapes on a real device, written
//! from zero for the refounded renderer: guest descriptors
//! the proven renderer judges whole, against the facts
//! extraction derives from the same descriptors. The
//! clear/triangle pixel shapes live in
//! `dual_run_device_test.rs`. Skips where no Vulkan device
//! opens, unless `VITARS_REQUIRE_VULKAN` requires one
//! (through the oracle fixtures' shared open), so a gate
//! run never reads green on a host that drew nothing.
//!
//! Sixteen refusal families spell in one scene on
//! lavapipe; each stands alone and against every other
//! family a single descriptor can spell beside it, the
//! full feasible pair matrix. Pairs no descriptor spells
//! together are named in [`INCOMPATIBLE_PAIRS`] with the
//! reason, and the five families a single scene cannot
//! spell stand in [`super::REMAINING`]. Facts come from
//! extraction, never spelled by hand beside a shape: a
//! family extraction cannot decide tallies undecided by
//! shape, and the precedence list in `eligibility` is
//! judged against the proven names the matrix measures.

use std::sync::Arc;

use vitars_platform::gpu::{GxmDraw, RenderScene};

use super::super::facts::{
    ExtractedFacts, ExtractionContext, ExtractionDevice, extract, extract_chain,
};
use super::*;
use crate::vulkan::oracle_fixtures::{
    colour_fragment, dest_kill_fragment, draw, knob_read_lock, mem_fragment_program,
    mem_vertex_program, open_device,
    sampler_fragment, sampler_vertex_program_coords, scene, textured_draw,
};
use crate::vulkan::refusal::diagnostic_knob_set;
use crate::vulkan::{Device, GxmSceneOutcome, GxmSceneRenderer};

/// One verdict shape: the guest scene the proven renderer
/// judges, and the facts extraction derives from it under
/// the single-scene entry's stated context.
struct Shape {
    name: String,
    scene: RenderScene,
    extracted: ExtractedFacts,
}

/// The proven device's answers stated whole at the
/// extraction entry, as its planner reads them: limits,
/// framebuffer counts, and per-format features, sample
/// counts and image answers for the colour kinds, depth
/// candidates and upload formats extraction names.
fn extraction_device(device: &Device) -> ExtractionDevice {
    use super::super::facts::{
        ColourFormatFacts, DepthFormatFacts, FormatFacts, UploadFormatFacts, UploadImageLimits,
    };
    let limits = device.limits();
    let counts = |flags: ash::vk::SampleCountFlags| {
        let mut mask = 0;
        for (flag, count) in [
            (ash::vk::SampleCountFlags::TYPE_1, 1),
            (ash::vk::SampleCountFlags::TYPE_2, 2),
            (ash::vk::SampleCountFlags::TYPE_4, 4),
        ] {
            if flags.contains(flag) {
                mask |= 1 << count;
            }
        }
        mask
    };
    let features = |format: ash::vk::Format| {
        let flags = device.format_features(format);
        Some(FormatFacts {
            sampled: flags.contains(ash::vk::FormatFeatureFlags::SAMPLED_IMAGE),
            colour_attachment: flags.contains(ash::vk::FormatFeatureFlags::COLOR_ATTACHMENT),
            colour_blend: flags.contains(ash::vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND),
            depth_stencil_attachment: flags
                .contains(ash::vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
            transfer_src: flags.contains(ash::vk::FormatFeatureFlags::TRANSFER_SRC),
            transfer_dst: flags.contains(ash::vk::FormatFeatureFlags::TRANSFER_DST),
            filter_linear: flags.contains(ash::vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            blit_src: flags.contains(ash::vk::FormatFeatureFlags::BLIT_SRC),
            blit_dst: flags.contains(ash::vk::FormatFeatureFlags::BLIT_DST),
        })
    };
    let usage_counts = |format: ash::vk::Format, usage: ash::vk::ImageUsageFlags| {
        device.image_sample_counts(format, usage).map(counts)
    };
    let colour_formats = [
        ash::vk::Format::R8G8B8A8_UNORM,
        ash::vk::Format::R8G8B8A8_SRGB,
        ash::vk::Format::R16G16B16A16_SFLOAT,
        ash::vk::Format::R32G32_UINT,
    ]
    .map(|format| ColourFormatFacts {
        features: features(format),
        attachment_counts: usage_counts(format, ash::vk::ImageUsageFlags::COLOR_ATTACHMENT),
        sampled_counts: usage_counts(format, ash::vk::ImageUsageFlags::SAMPLED),
        dest_input_offered: Some(
            device
                .image_format_properties(
                    format,
                    ash::vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | ash::vk::ImageUsageFlags::INPUT_ATTACHMENT
                        | ash::vk::ImageUsageFlags::TRANSFER_SRC
                        | ash::vk::ImageUsageFlags::TRANSFER_DST
                        | ash::vk::ImageUsageFlags::SAMPLED,
                    ash::vk::ImageCreateFlags::empty(),
                )
                .is_some(),
        ),
        retained_offered: Some(
            device
                .image_format_properties(
                    format,
                    ash::vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | ash::vk::ImageUsageFlags::SAMPLED
                        | ash::vk::ImageUsageFlags::TRANSFER_SRC
                        | ash::vk::ImageUsageFlags::TRANSFER_DST,
                    if format == ash::vk::Format::R16G16B16A16_SFLOAT {
                        ash::vk::ImageCreateFlags::empty()
                    } else {
                        ash::vk::ImageCreateFlags::MUTABLE_FORMAT
                    },
                )
                .is_some_and(|properties| {
                    properties
                        .sample_counts
                        .contains(ash::vk::SampleCountFlags::TYPE_1)
                }),
        ),
    });
    let depth_formats = [
        ash::vk::Format::D32_SFLOAT_S8_UINT,
        ash::vk::Format::D24_UNORM_S8_UINT,
        ash::vk::Format::D32_SFLOAT,
        ash::vk::Format::D16_UNORM,
    ]
    .map(|format| DepthFormatFacts {
        features: features(format),
        attachment_counts: usage_counts(format, ash::vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
        transfer_counts: usage_counts(
            format,
            ash::vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | ash::vk::ImageUsageFlags::TRANSFER_SRC
                | ash::vk::ImageUsageFlags::TRANSFER_DST,
        ),
    });
    let upload_limits = |format: ash::vk::Format, cube: bool, generating: bool| {
        device
            .image_format_properties(
                format,
                ash::vk::ImageUsageFlags::SAMPLED
                    | ash::vk::ImageUsageFlags::TRANSFER_DST
                    | if generating {
                        ash::vk::ImageUsageFlags::TRANSFER_SRC
                    } else {
                        ash::vk::ImageUsageFlags::empty()
                    },
                if cube {
                    ash::vk::ImageCreateFlags::CUBE_COMPATIBLE
                } else {
                    ash::vk::ImageCreateFlags::empty()
                },
            )
            .map(|properties| UploadImageLimits {
                max_width: properties.max_extent.width,
                max_height: properties.max_extent.height,
                max_levels: properties.max_mip_levels,
                max_layers: properties.max_array_layers,
            })
    };
    let upload_formats = [
        ash::vk::Format::R8G8B8A8_UNORM,
        ash::vk::Format::R8G8B8A8_SRGB,
        ash::vk::Format::R16G16B16A16_SFLOAT,
        ash::vk::Format::R32G32_SFLOAT,
        ash::vk::Format::R16G16_SFLOAT,
    ]
    .map(|format| UploadFormatFacts {
        features: features(format),
        image_limits: upload_limits(format, false, false),
        cube_image_limits: upload_limits(format, true, false),
        generating_image_limits: upload_limits(format, false, true),
        generating_cube_image_limits: upload_limits(format, true, true),
        convert_image_limits: device
            .image_format_properties(
                format,
                ash::vk::ImageUsageFlags::SAMPLED
                    | ash::vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | ash::vk::ImageUsageFlags::TRANSFER_SRC
                    | ash::vk::ImageUsageFlags::TRANSFER_DST,
                if format == ash::vk::Format::R8G8B8A8_SRGB {
                    ash::vk::ImageCreateFlags::MUTABLE_FORMAT
                } else {
                    ash::vk::ImageCreateFlags::empty()
                },
            )
            .map(|properties| UploadImageLimits {
                max_width: properties.max_extent.width,
                max_height: properties.max_extent.height,
                max_levels: properties.max_mip_levels,
                max_layers: properties.max_array_layers,
            }),
    });
    ExtractionDevice {
        max_target_width: limits
            .max_image_dimension2_d
            .min(limits.max_framebuffer_width)
            .min(limits.max_viewport_dimensions[0]),
        max_target_height: limits
            .max_image_dimension2_d
            .min(limits.max_framebuffer_height)
            .min(limits.max_viewport_dimensions[1]),
        max_image_dimension_2d: limits.max_image_dimension2_d,
        max_image_dimension_cube: limits.max_image_dimension_cube,
        max_image_array_layers: limits.max_image_array_layers,
        max_bound_descriptor_sets: limits.max_bound_descriptor_sets,
        max_vertex_input_attributes: limits.max_vertex_input_attributes,
        max_vertex_input_binding_stride: limits.max_vertex_input_binding_stride,
        max_vertex_input_attribute_offset: limits.max_vertex_input_attribute_offset,
        max_draw_indexed_index_value: limits.max_draw_indexed_index_value,
        max_per_stage_samplers: limits.max_per_stage_descriptor_samplers,
        max_per_stage_sampled_images: limits.max_per_stage_descriptor_sampled_images,
        max_set_samplers: limits.max_descriptor_set_samplers,
        max_set_sampled_images: limits.max_descriptor_set_sampled_images,
        max_per_stage_uniform_buffers: limits.max_per_stage_descriptor_uniform_buffers,
        max_set_uniform_buffers: limits.max_descriptor_set_uniform_buffers,
        max_uniform_buffer_range: limits.max_uniform_buffer_range,
        max_storage_buffer_range: limits.max_storage_buffer_range,
        max_per_stage_storage_buffers: limits.max_per_stage_descriptor_storage_buffers,
        max_set_storage_buffers: limits.max_descriptor_set_storage_buffers,
        max_per_stage_input_attachments: limits.max_per_stage_descriptor_input_attachments,
        max_set_input_attachments: limits.max_descriptor_set_input_attachments,
        viewport_limits: super::super::transform::ViewportLimits {
            max_width: limits.max_viewport_dimensions[0],
            max_height: limits.max_viewport_dimensions[1],
            bounds_min: limits.viewport_bounds_range[0].ceil() as i32,
            bounds_max: limits.viewport_bounds_range[1].floor() as i32,
        },
        framebuffer_colour_counts: counts(limits.framebuffer_color_sample_counts),
        framebuffer_depth_counts: counts(limits.framebuffer_depth_sample_counts),
        framebuffer_stencil_counts: counts(limits.framebuffer_stencil_sample_counts),
        shader_float16: Some(device.shader_float16()),
        dual_source_blend: Some(device.dual_src_blend()),
        sample_rate_shading: Some(device.sample_rate_shading()),
        colour_formats,
        depth_formats,
        upload_formats,
    }
}

fn shape(name: String, scene: RenderScene, device: &Device) -> Shape {
    // The single-scene entry stated whole, matching the
    // proven run beside it: a fresh renderer (empty
    // caches, no retained colour or depth), a clear
    // start loading nothing, no depth sample retained,
    // and the knobs the proven planner reads.
    let zls_on = vitars_platform::knobs::var("VITARS_GXM_ZLS")
        .map(|value| value.trim() != "0")
        .unwrap_or(true);
    let extent = scene
        .target
        .as_ref()
        .map(|target| (target.width, target.height))
        .or(scene.depth_extent)
        .unwrap_or((0, 0));
    let handoff = super::super::facts::DepthHandoffFacts {
        store: zls_on
            && scene.depth_addr != 0
            && !scene.draws.is_empty()
            && scene.zls_control & 0x4 != 0,
        load_served: false,
        sample_store: false,
        load_mismatch: false,
        load_addr: scene.depth_load_addr,
        load_width: extent.0,
        load_height: extent.1,
        samples: 1,
        transfer_ok: None,
        msaa_transfer_ok: None,
    };
    let retained: [(u32, u64); 0] = [];
    let context = ExtractionContext {
        msaa_mode: vitars_platform::knobs::msaa_mode(),
        diagnostic_knob: diagnostic_knob_set(),
        single_scene: true,
        depth_has_stencil: None,
        device: Some(extraction_device(device)),
        depth_handoff: Some(handoff),
        retained_colour: Some(&retained),
        colour_loads: Some(false),
        self_window_possible: Some(scene.target.as_ref().is_some_and(|target| {
            scene.draws.iter().any(|draw| {
                draw.gxp.as_ref().is_some_and(|gxp| {
                    gxp.textures
                        .iter()
                        .chain(gxp.vertex_textures.iter())
                        .any(|bound| bound.tex.data_addr == target.data_addr)
                })
            })
        })),
        retain_depth_sample: Some(false),
        zls_on: Some(zls_on),
        dest_input_enabled: Some(!vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST")),
        resources: Some(super::super::facts::ResourceState::default()),
        retain_colour: Some(false),
        guest_mip_levels: Some(
            vitars_platform::knobs::var("VITARS_GXP_MIPS_GUEST_LEVELS")
                .ok()
                .as_deref()
                != Some("0"),
        ),
        generated_mips: Some(
            vitars_platform::knobs::var("VITARS_GXP_MIPS")
                .ok()
                .as_deref()
                != Some("0"),
        ),
        earlier_colour: Some(&[]),
        chain_colour: Some(&[]),
        earlier_depth_ranges: Some(&[]),
        earlier_depth_planes: Some(&[]),
        self_window_on: Some(crate::gpu_state::self_window_sampling()),
        retained_depth: Some(&[]),
        disposition: None,
        store_complete: true,
    };
    let extracted = extract(&scene, &context);
    Shape {
        name,
        scene,
        extracted,
    }
}

/// One refusal family as a descriptor fault, applied to a
/// base scene. Faults compose in list order within a
/// pair, so a textured base stands before the mutations
/// that ride it and scene gates apply last.
struct Fault {
    name: &'static str,
    family: IneligibleReason,
    apply: fn(&mut RenderScene),
}

fn first_draw(scene: &mut RenderScene) -> &mut GxmDraw {
    &mut scene.draws[0]
}

/// Give the first draw a bound fragment texture where it
/// carries none, preserving the faults already applied to
/// its shader pair by reapplying their spellings is the
/// pair builder's ordering job: textured faults stand
/// first in the fault list.
fn ensure_textured(scene: &mut RenderScene) {
    if first_draw(scene)
        .gxp
        .as_ref()
        .is_some_and(|gxp| gxp.textures.is_empty() && gxp.vertex_textures.is_empty())
    {
        scene.draws[0] = textured_draw(2, 0.0, 1.0);
    }
}

const FAULTS: &[Fault] = &[
    Fault {
        name: "vertex sampler",
        family: IneligibleReason::VertexSampler,
        apply: |scene| {
            ensure_textured(scene);
            let gxp = first_draw(scene).gxp.as_mut().expect("gxp");
            gxp.vprog = sampler_vertex_program_coords(3, false).into();
            gxp.fprog = colour_fragment().into();
            gxp.vertex_textures = gxp.textures.clone();
            gxp.textures = Arc::from([]);
        },
    },
    Fault {
        name: "texture",
        family: IneligibleReason::Texture,
        apply: |scene| {
            ensure_textured(scene);
            first_draw(scene).gxp.as_mut().expect("gxp").fprog = sampler_fragment(3, false).into();
        },
    },
    Fault {
        name: "sampler state",
        family: IneligibleReason::SamplerState,
        apply: |scene| {
            ensure_textured(scene);
            let gxp = first_draw(scene).gxp.as_mut().expect("gxp");
            for bound in Arc::make_mut(&mut gxp.textures)
                .iter_mut()
                .chain(Arc::make_mut(&mut gxp.vertex_textures).iter_mut())
            {
                bound.tex.addr_mode_u = 8;
            }
        },
    },
    Fault {
        name: "draw without gxp",
        family: IneligibleReason::DrawWithoutGxp,
        apply: |scene| {
            let draw = first_draw(scene);
            draw.gxp = None;
            draw.index_count = 3;
        },
    },
    Fault {
        name: "primitive",
        family: IneligibleReason::Primitive,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").primitive = 0x1800_0000;
        },
    },
    Fault {
        name: "memory window",
        family: IneligibleReason::MemoryWindow,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").vprog = mem_vertex_program().into();
        },
    },
    Fault {
        name: "store window",
        family: IneligibleReason::StoreWindow,
        apply: |scene| {
            first_draw(scene)
                .gxp
                .as_mut()
                .expect("gxp")
                .frag_store_windows = vec![(0x9000, vec![0u8; 16].into())];
        },
    },
    Fault {
        name: "link failed",
        family: IneligibleReason::LinkFailed,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").vprog = vec![0u8; 64].into();
        },
    },
    Fault {
        name: "attribute",
        family: IneligibleReason::Attribute,
        apply: |scene| {
            let gxp = first_draw(scene).gxp.as_mut().expect("gxp");
            Arc::make_mut(&mut gxp.attributes)[0].gxm_format = 11;
        },
    },
    Fault {
        name: "index",
        family: IneligibleReason::Index,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").index_count += 3;
        },
    },
    Fault {
        name: "blend state",
        family: IneligibleReason::BlendState,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").blend_state = [15, 1, 1, 11, 5, 4, 5];
        },
    },
    Fault {
        name: "viewport",
        family: IneligibleReason::Viewport,
        apply: |scene| {
            let draw = first_draw(scene);
            draw.gxp.as_mut().expect("gxp").viewport =
                [20000.0, 20000.0, 20000.0, -20000.0, 0.5, 0.5];
            draw.viewport = draw.gxp.as_ref().expect("gxp").viewport;
        },
    },
    Fault {
        name: "destination blend",
        family: IneligibleReason::DestinationBlend,
        apply: |scene| {
            first_draw(scene).gxp.as_mut().expect("gxp").fprog = dest_kill_fragment().into();
            scene.target = None;
            scene.depth_addr = 0x4000;
            scene.stencil_addr = 0x5000;
            scene.depth_extent = Some((8, 4));
            scene.zls_control = 0x0006_6000 | 0x4;
        },
    },
    Fault {
        name: "no target",
        family: IneligibleReason::NoTarget,
        apply: |scene| {
            scene.target = None;
        },
    },
    Fault {
        name: "target msaa",
        family: IneligibleReason::TargetMsaa,
        apply: |scene| {
            scene.target.as_mut().expect("target").multisample = 3;
        },
    },
    Fault {
        name: "resource limit",
        family: IneligibleReason::ResourceLimit,
        apply: |scene| {
            let target = scene.target.as_mut().expect("target");
            target.width = 1_000_000;
            target.stride_px = 1_000_000;
        },
    },
];

/// Pairs no single descriptor spells together, by fault
/// name, with the reason each cannot stand: the matrix
/// covers every other pair, and a pair silently dropped
/// would read as coverage it does not have.
const INCOMPATIBLE_PAIRS: &[(&str, &str, &str)] = &[
    (
        "no target",
        "target msaa",
        "no target carries no multisample mode",
    ),
    ("no target", "resource limit", "no target carries no extent"),
    (
        "no target",
        "destination blend",
        "the depth-only extent that spells destination blend is a target",
    ),
    (
        "target msaa",
        "destination blend",
        "a depth-only pass captures no multisample mode",
    ),
    (
        "resource limit",
        "destination blend",
        "a depth-only extent past the cap spells no pass at all",
    ),
    (
        "memory window",
        "vertex sampler",
        "one vertex program spells one of the two",
    ),
    (
        "memory window",
        "link failed",
        "one vertex program spells one of the two",
    ),
    (
        "vertex sampler",
        "link failed",
        "one vertex program spells one of the two",
    ),
    (
        "texture",
        "destination blend",
        "one fragment program spells one of the two",
    ),
];

/// Whether two faults can stand in one descriptor. A draw
/// without a shader pair carries no per-draw fault, so it
/// pairs with the scene gates alone.
fn compatible(a: &Fault, b: &Fault) -> bool {
    let scene_gate = |fault: &Fault| {
        matches!(
            fault.family,
            IneligibleReason::NoTarget
                | IneligibleReason::TargetMsaa
                | IneligibleReason::ResourceLimit
        )
    };
    if (a.family == IneligibleReason::DrawWithoutGxp && !scene_gate(b))
        || (b.family == IneligibleReason::DrawWithoutGxp && !scene_gate(a))
    {
        return false;
    }
    !INCOMPATIBLE_PAIRS
        .iter()
        .any(|(x, y, _)| (*x == a.name && *y == b.name) || (*x == b.name && *y == a.name))
}

fn fault_scene(faults: &[&Fault]) -> RenderScene {
    let mut scene = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    for fault in faults {
        (fault.apply)(&mut scene);
    }
    scene
}

/// The eligible shapes, every family alone, and every
/// feasible pair: the matrix the precedence list is
/// judged against.
fn verdict_shapes(device: &Device) -> Vec<Shape> {
    let mut shapes = vec![
        shape(
            "eligible solid".to_string(),
            scene(vec![draw([1.0, 0.0, 0.0, 1.0])]),
            device,
        ),
        shape("eligible empty".to_string(), scene(vec![]), device),
        // Eligible windows in either stage and a textured
        // draw: the window overlap and packing and the
        // texture staging pricing decide whole at the
        // stated entry beside the plain shapes.
        shape(
            "eligible vertex window".to_string(),
            window_shape(true),
            device,
        ),
        shape(
            "eligible fragment window".to_string(),
            window_shape(false),
            device,
        ),
        shape(
            "eligible textured".to_string(),
            scene(vec![textured_draw(2, 0.25, 0.75)]),
            device,
        ),
    ];
    for fault in FAULTS {
        shapes.push(shape(fault.name.to_string(), fault_scene(&[fault]), device));
    }
    for (index, a) in FAULTS.iter().enumerate() {
        for b in &FAULTS[index + 1..] {
            if compatible(a, b) {
                shapes.push(shape(
                    format!("{} and {}", a.name, b.name),
                    fault_scene(&[a, b]),
                    device,
                ));
            }
        }
    }
    shapes
}


/// One eligible memory-window scene in the named stage,
/// its window meeting no own or earlier surface.
fn window_shape(vertex: bool) -> RenderScene {
    let mut d = draw([1.0, 0.0, 0.0, 1.0]);
    {
        let gxp = d.gxp.as_mut().expect("gxp");
        if vertex {
            gxp.vprog = mem_vertex_program().into();
            gxp.mem_windows = vec![(0x8000, vec![0u8; 64].into())];
        } else {
            gxp.fprog = mem_fragment_program().into();
            gxp.frag_mem_windows = vec![(0x8000, vec![0u8; 64].into())];
        }
    }
    scene(vec![d])
}

/// The proven refusal log lines one shape spells, captured
/// on this thread: the detail word extraction derives
/// stands against the line the proven renderer logs for
/// the same descriptor, never a spelling copied beside
/// it. Unique addresses keep the process-wide dedup from
/// swallowing a line another shape already logged.
fn proven_log_lines(device: &Device, shape: &Shape) -> Vec<String> {
    capture_lines(|| {
        let _ = proven_reason(device, shape);
    })
}

fn capture_lines(run: impl FnOnce()) -> Vec<String> {
    use std::sync::{Arc as StdArc, Mutex};
    struct Capture(StdArc<Mutex<Vec<String>>>);
    struct Visitor(String);
    impl tracing::field::Visit for Visitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.0 = value.to_string();
            }
        }
    }
    impl tracing::Subscriber for Capture {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut visitor = Visitor(String::new());
            event.record(&mut visitor);
            if !visitor.0.is_empty() {
                self.0.lock().expect("capture").push(visitor.0);
            }
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }
    let lines = StdArc::new(Mutex::new(Vec::new()));
    tracing::subscriber::with_default(Capture(lines.clone()), run);
    lines.lock().expect("capture").clone()
}

/// The chain entry stated whole beside a fresh proven
/// renderer: empty pre-chain store, the proven device,
/// and the knobs the proven planner reads.
fn chain_context(device: &Device) -> ExtractionContext<'static> {
    ExtractionContext {
        msaa_mode: vitars_platform::knobs::msaa_mode(),
        diagnostic_knob: diagnostic_knob_set(),
        single_scene: false,
        depth_has_stencil: None,
        device: Some(extraction_device(device)),
        depth_handoff: None,
        retained_colour: Some(&[]),
        colour_loads: Some(false),
        self_window_possible: Some(false),
        retain_depth_sample: Some(false),
        zls_on: Some(true),
        dest_input_enabled: Some(!vitars_platform::knobs::flag("VITARS_GXM_NO_INPUT_DEST")),
        resources: Some(super::super::facts::ResourceState::default()),
        retain_colour: Some(false),
        guest_mip_levels: Some(true),
        generated_mips: Some(true),
        earlier_colour: Some(&[]),
        chain_colour: Some(&[]),
        earlier_depth_ranges: Some(&[]),
        earlier_depth_planes: Some(&[]),
        self_window_on: Some(crate::gpu_state::self_window_sampling()),
        retained_depth: Some(&[]),
        disposition: None,
        store_complete: true,
    }
}

#[test]
fn detail_words_match_the_proven_log_lines() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    // A window over its own target at a unique address,
    // a store window at another, and a primitive no
    // spelling carries: each extraction detail word
    // stands inside the proven log line whole.
    let mut own = window_shape(true);
    own.target.as_mut().expect("target").data_addr = 0x1357_0000;
    own.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .mem_windows = vec![(0x1357_0000, vec![0u8; 64].into())];
    let mut store = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    store.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .frag_store_windows = vec![(0x2468_0000, vec![0u8; 16].into())];
    let mut primitive = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    primitive.draws[0].gxp.as_mut().expect("gxp").primitive = 0x1800_1234;
    for (name, scene) in [
        ("own window", own),
        ("store window", store),
        ("primitive", primitive),
    ] {
        let shape = shape(name.to_string(), scene, &device);
        let reason = shape.extracted.reason().expect("refusing shape");
        let word = shape
            .extracted
            .detail_word(reason)
            .expect("detail word")
            .to_string();
        let lines = proven_log_lines(&device, &shape);
        assert!(
            lines.iter().any(|line| line.contains(&word)),
            "{name}: word {word:?} not in proven lines {lines:?}"
        );
    }
    // A chain window over an earlier pass's depth plane
    // at unique addresses: the plane-writer detail word
    // extraction derives stands inside the proven
    // chain's refusal line whole, writer and claims
    // included.
    let mut writer = scene(vec![draw([1.0, 0.0, 0.0, 1.0])]);
    writer.target.as_mut().expect("target").data_addr = 0x1358_0000;
    writer.depth_addr = 0x1359_0000;
    writer.zls_control = 0x4;
    let mut reader = window_shape(false);
    reader.target.as_mut().expect("target").data_addr = 0x135a_0000;
    reader.draws[0]
        .gxp
        .as_mut()
        .expect("gxp")
        .frag_mem_windows = vec![(0x1359_0000, vec![0u8; 64].into())];
    let chain = [writer, reader];
    let context = chain_context(&device);
    let extracted = extract_chain(&chain, &context);
    let reason = extracted.reason().expect("chain window refuses");
    let word = extracted
        .detail_word(reason)
        .expect("chain detail word")
        .to_string();
    let lines = capture_lines(|| {
        let mut renderer = GxmSceneRenderer::new(&device);
        let _ = renderer.draw_chain(&device, &chain, [0.0, 0.0, 0.0, 1.0], 0);
    });
    assert!(
        lines.iter().any(|line| line.contains(&word)),
        "chain window: word {word:?} not in proven lines {lines:?}"
    );
}

fn proven_reason(device: &Device, shape: &Shape) -> Option<IneligibleReason> {
    let mut renderer = GxmSceneRenderer::new(device);
    match renderer
        .draw_scene(device, &shape.scene, [0.0, 0.0, 0.0, 1.0])
        .expect("dual-run proven scene")
    {
        GxmSceneOutcome::Drawn(_) => None,
        GxmSceneOutcome::Ineligible(reason) => Some(reason),
    }
}

#[test]
fn verdict_matrix_agrees_where_extraction_decides() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let shapes = verdict_shapes(&device);
    // Five eligible, sixteen families alone, and the
    // feasible pairs of sixteen: 120 pairs less the 21 no
    // descriptor spells together (nine named above and
    // twelve a draw without a shader pair cannot carry).
    assert_eq!(shapes.len(), 120, "dual-run verdict shape count");

    let mut report = DualRunReport::new();
    for shape in &shapes {
        let proven = proven_reason(&device, shape);
        report.record_extracted(&shape.name, &shape.extracted, proven);
    }

    eprintln!("{}", report.summary());
    for difference in report.precedence_differences() {
        eprintln!(
            "dual-run precedence difference: {} proven {:?} refounded {:?}",
            difference.shape, difference.proven, difference.refounded
        );
    }
    for difference in report.undecided() {
        eprintln!(
            "dual-run undecided: {} proven {:?} refounded {:?}",
            difference.shape, difference.proven, difference.refounded
        );
    }
    assert!(
        report.eligibility_differences().is_empty(),
        "eligibility differences: {:?}",
        report.eligibility_differences()
    );
    // The precedence differences the matrix measures,
    // pinned exactly: a new difference, or one of these
    // closing, fails here and is decided in the open,
    // never by editing this list to match whatever
    // happened. See EXPECTED_PRECEDENCE_DIFFERENCES.
    assert_eq!(
        report
            .precedence_differences()
            .iter()
            .map(|difference| (
                difference.shape.as_str(),
                difference.proven,
                difference.refounded
            ))
            .collect::<Vec<_>>(),
        EXPECTED_PRECEDENCE_DIFFERENCES,
        "{}",
        report.summary()
    );
    assert_eq!(report.shapes(), 120);
    assert_eq!(
        report.agreements() + report.precedence_differences().len() + report.undecided().len(),
        120
    );
    // The undecided tally extraction honestly carries:
    // none. The entry states the proven device whole -
    // limits, format features and image answers, a fresh
    // renderer's cache occupancy and retained stores,
    // and the single-scene start - so the eligible
    // shapes decide beside the refusing ones, pinned so
    // a shape reopening moves this count in the open.
    assert_eq!(
        report.undecided().len(),
        EXPECTED_UNDECIDED,
        "{}",
        report.summary()
    );
}

/// No precedence difference stands in the measured
/// matrix (2026-12-28): extraction links each draw and
/// judges its verdict at the first refusing site in
/// proven order, so the multi-site families (blend
/// state at cull judgement and at the equation, link
/// failed at the link and at pipeline judgement) name
/// the site that fires, never a family list's guess.
const EXPECTED_PRECEDENCE_DIFFERENCES: &[(
    &str,
    Option<IneligibleReason>,
    Option<IneligibleReason>,
)] = &[];

/// Undecided shapes in the measured matrix, pinned with
/// the difference above: none, where the entry states
/// the proven device and the single-scene start whole.
/// Every shape's family extraction decides.
const EXPECTED_UNDECIDED: usize = 0;

#[test]
fn multi_draw_verdicts_name_the_first_refusing_draw() {
    let _knob = knob_read_lock();
    let Some(device) = open_device() else { return };
    let fault = |name: &str| {
        FAULTS
            .iter()
            .find(|fault| fault.name == name)
            .expect("fault")
    };
    let two = |a: &str, b: &str| {
        let mut first = draw([1.0, 0.0, 0.0, 1.0]);
        let mut second = draw([0.0, 1.0, 0.0, 1.0]);
        // Apply each fault to its own draw through a
        // one-draw scene, then stand them in guest order.
        let mut one = scene(vec![first.clone()]);
        (fault(a).apply)(&mut one);
        first = one.draws.remove(0);
        let mut other = scene(vec![second.clone()]);
        (fault(b).apply)(&mut other);
        second = other.draws.remove(0);
        shape(format!("{a} then {b}"), scene(vec![first, second]), &device)
    };
    for (a, b, proven) in [
        ("viewport", "primitive", IneligibleReason::Viewport),
        ("primitive", "viewport", IneligibleReason::Primitive),
        ("blend state", "link failed", IneligibleReason::BlendState),
        ("link failed", "blend state", IneligibleReason::LinkFailed),
        ("texture", "attribute", IneligibleReason::Texture),
        ("attribute", "texture", IneligibleReason::Attribute),
        ("index", "store window", IneligibleReason::Index),
        ("store window", "index", IneligibleReason::StoreWindow),
    ] {
        let shape = two(a, b);
        assert_eq!(
            proven_reason(&device, &shape),
            Some(proven),
            "{a} then {b} proven"
        );
        let mut report = DualRunReport::new();
        assert_eq!(
            report.record_extracted(&shape.name, &shape.extracted, Some(proven)),
            Agreement::Agree,
            "{a} then {b}: {}",
            report.summary()
        );
    }
}
