//! The device-owning recorder, written from zero for the
//! refounded renderer (`docs/vulkan-restructure.md`, restart
//! 2026-12-27). This is the first non-test file in the tree
//! that names an ash handle: everything before it judged,
//! this file executes the judgements.
//!
//! Ownership, one lifetime each:
//!
//! - the recorder owns the entry, instance, device, graphics
//!   queue, the prerender and render command pools with one
//!   buffer each, the submission fence, the render pass, the
//!   two shape pipelines, the descriptor pool and sampler,
//!   and the cached target and vertex buffer. Nothing else
//!   in the refounded tree creates or destroys a Vulkan
//!   object;
//! - a plan is governed before it records: the device was
//!   chosen by `device::select_device` over plain candidate
//!   values read off the driver, the scene lifecycle is
//!   admitted step by step by `scene::SceneRecorder`, and
//!   the plan itself is validated whole (extent inside the
//!   judged device limit, texel counts exact, every float
//!   finite) so a refused plan records nothing;
//! - positions arrive in corrected clip space (the
//!   `transform` judgement upstream owns guest orientation);
//!   this file spells them into a vertex buffer and never
//!   re-judges geometry;
//! - submission is the prerender/render pair in the fixed
//!   order `scene` names, one fence, waited before pixels
//!   read back and before any per-scene object dies. One
//!   scene in flight is this slice's honest shape; the
//!   frame ring's pipelining wires when guest submission
//!   does, and nothing here pretends otherwise;
//! - where an Android surface opens behind the knob, the
//!   same device and queue own it and its swapchain, so a
//!   guest final image can later present without crossing
//!   devices; the present quad, its retained picture and
//!   the offscreen dual-run target are child modules by
//!   lifetime, rewritten only after the present fence.
//!
//! Shapes recorded today: clear (the pass load), solid
//! triangles and textured quads, pixel-exact against the
//! proven renderer on lavapipe in the test below, and one
//! eligible guest scene shape end to end through
//! `guest_record`: guest SPIR-V, packed attributes,
//! clamped indices, SA and clip blocks, sampler pairs
//! and judged state over colour, depth-stencil and
//! multisample-resolve attachments, planned by `guest`,
//! with retained colour and depth surfaces and the raw
//! multisample grid owned by `guest_surface`, and
//! destination reads in place as the colour
//! attachment's own input attachment, and the present
//! quad and clear through a colour-only pass, offscreen
//! for the dual-run and into a swapchain where a surface
//! stands. The rest of the judged state joins as its
//! recording wires; until then this
//! recorder is the Android default where direct Vulkan
//! presentation is on ([`Recorder::open_android`]);
//! Vulkan stays fallback.

use std::collections::HashMap;

use ash::vk;

use super::device::{
    Candidate, DeviceDecision, DeviceKind, DeviceLimits, FeatureBits, QueueFamily, select_device,
};
use super::facts::ExtractionDevice;
use super::guest_window::WindowLimits;
use super::scene::SceneRecorder;
use super::state::ColourKind;
use super::texture::{FormatFeatures, ImageUse, TextureLimits, UploadFormat};
use super::uniforms::UniformLimits;
use super::vertex::VertexLimits;
use super::driver_cache::{DriverCacheStore, create_driver_cache};

/// One draw in a governed plan. Positions are corrected
/// clip space, x right and y down, as `transform` spells
/// them; colours and texels are linear RGBA.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanDraw {
    /// One solid triangle at one colour.
    SolidTriangle {
        positions: [[f32; 2]; 3],
        colour: [f32; 4],
    },
    /// One textured quad: four corners in order around the
    /// quad (top-left, top-right, bottom-right, bottom-left
    /// in clip space), one uv per corner, and the RGBA8
    /// texels sampled nearest with clamp addressing.
    TexturedQuad {
        corners: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        texel_width: u32,
        texel_height: u32,
        texels: Vec<u8>,
    },
}

/// One governed recording: an extent, the clear the pass
/// loads, and the draws in submission order.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordPlan {
    pub width: u32,
    pub height: u32,
    pub clear: [f32; 4],
    pub draws: Vec<PlanDraw>,
}

/// Why a plan refused before recording. Named so the log
/// spells the condition; a refused plan records nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanRefusal {
    /// Zero extent, or past the judged device limit.
    Extent,
    /// Texel bytes do not match the declared texel extent.
    TexelCount,
    /// A position, colour or uv is not finite.
    NonFinite,
    /// More textured draws than the descriptor pool holds.
    TooManyTextured,
    /// A guest plan the attachments cannot spell: depth
    /// or stencil state with no depth attachment standing,
    /// a sample count outside one, two and four, or counts
    /// that do not assemble whole triangles. The detail
    /// names the exact site and the values that refused,
    /// `site;key=value;...`, so a phone log identifies
    /// the condition instead of one family for every
    /// site; it allocates only on the refusal path.
    GuestShape(String),
    /// The guest pipeline cache stands at its hard cap
    /// and this draw's pipeline is not held: creation
    /// refuses whole instead of growing without bound.
    PipelineCacheFull,
}

impl PlanRefusal {
    /// The site-and-values detail a `GuestShape`
    /// refusal carries, where it carries one.
    pub fn detail(&self) -> Option<&str> {
        match self {
            PlanRefusal::GuestShape(detail) => Some(detail),
            _ => None,
        }
    }
}

/// Why the recorder could not open or execute.
#[derive(Debug)]
pub enum RecorderError {
    /// No enumerated candidate can render.
    NoDevice,
    /// The plan refused whole; nothing recorded.
    Refused(PlanRefusal),
    /// The scene lifecycle refused a step.
    Scene(super::scene::SceneRefusal),
    /// A Vulkan call failed, named by its result.
    Vulkan(vk::Result),
    /// The presentation surface is lost: the native
    /// window may still stand connected, so no backend
    /// may rebuild a surface on it in place.
    SurfaceLost,
    /// A shape shader did not translate.
    Shader(String),
    /// Present judgement refused whole; nothing was
    /// acquired or recorded.
    PresentRefused(super::present::PresentRefusal),
    /// Present cannot run as asked, named.
    Present(&'static str),
    /// A guest chain is submitted and unfinished: the
    /// one command pair and fence it owns cannot record
    /// another scene until its finish drains them.
    ChainPending,
}

impl From<vk::Result> for RecorderError {
    fn from(result: vk::Result) -> Self {
        match result {
            vk::Result::ERROR_SURFACE_LOST_KHR | vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => {
                RecorderError::SurfaceLost
            }
            _ => RecorderError::Vulkan(result),
        }
    }
}

impl From<super::scene::SceneRefusal> for RecorderError {
    fn from(refusal: super::scene::SceneRefusal) -> Self {
        RecorderError::Scene(refusal)
    }
}

/// Whether one framebuffer extent stands inside the
/// device's framebuffer limits whole: width, height and
/// layers each named and none past its own limit. A
/// destination image and a whole-extent viewport can
/// both stand inside their limits beside a framebuffer
/// extent past this one, so this judgement stands its
/// own. Pure, so refusal is testable without a device.
pub(super) fn framebuffer_stands(width: u32, height: u32, layers: u32, max: [u32; 3]) -> bool {
    width > 0
        && height > 0
        && layers > 0
        && width <= max[0]
        && height <= max[1]
        && layers <= max[2]
}

/// Whether one more device-memory allocation stands
/// inside the count the opened device spells whole:
/// every image and buffer this recorder creates stands
/// on its own allocation, so the live set - resident
/// textures, servings, retained surfaces and pooled
/// buffers alike, each capped by bytes or shape alone
/// before - answers to the count together or the
/// driver refuses a chain whole at whichever
/// allocation crosses it. A count spelling zero
/// carries no allocation whole. Pure, so refusal is
/// testable without a device.
pub(super) fn allocation_stands(live: u32, max: u32) -> bool {
    live < max
}

/// Whether one allocation stands inside the single
/// size the opened device spells whole: a surface,
/// texture or arena past that size refuses by its own
/// result before the driver, where the count judgement
/// beside it answered for how many allocations stand
/// and never how large one stands. A maximum spelling
/// zero carries no allocation whole. Pure, so refusal
/// is testable without a device.
pub(super) fn allocation_size_stands(size: u64, max: u64) -> bool {
    size <= max
}

/// The live count a chain or scene opens at or below:
/// the device count less a reserve for the transient
/// allocations recording stands - attachments, staged
/// textures, arenas - an eighth of a narrow count and
/// at most 512 of a wide one, so idle holders trim
/// before recording instead of the chain refusing at
/// its first allocation past the count whole.
pub(super) fn allocation_pressure_target(max: u32) -> u32 {
    max.saturating_sub((max / 8).clamp(1, 512))
}

/// The live bytes one heap opens a chain or scene at
/// or below: the heap size less a reserve for the
/// transient allocations recording stands on it, an
/// eighth of a narrow heap and at most 256 MiB of a
/// wide one, so idle holders standing on a pressured
/// heap trim before recording instead of the chain
/// refusing at an allocation past the heap whole.
/// A heap spelling zero carries no live bytes whole.
pub(super) fn heap_pressure_target(size: u64) -> u64 {
    size.saturating_sub((size / 8).clamp(1, 256 * 1024 * 1024))
}

/// Judge a plan whole against the device limit the opening
/// decision carries. Pure, so refusal is testable without a
/// device and recording never discovers a fault half-way.
pub fn judge_plan(plan: &RecordPlan, max_image_dimension_2d: u32) -> Result<(), PlanRefusal> {
    if plan.width == 0
        || plan.height == 0
        || plan.width > max_image_dimension_2d
        || plan.height > max_image_dimension_2d
    {
        return Err(PlanRefusal::Extent);
    }
    let textured = plan
        .draws
        .iter()
        .filter(|draw| matches!(draw, PlanDraw::TexturedQuad { .. }))
        .count();
    if textured > MAX_TEXTURED_DRAWS as usize {
        return Err(PlanRefusal::TooManyTextured);
    }
    if !plan.clear.iter().all(|value| value.is_finite()) {
        return Err(PlanRefusal::NonFinite);
    }
    for draw in &plan.draws {
        match draw {
            PlanDraw::SolidTriangle { positions, colour } => {
                let finite = positions
                    .iter()
                    .flatten()
                    .chain(colour)
                    .all(|v| v.is_finite());
                if !finite {
                    return Err(PlanRefusal::NonFinite);
                }
            }
            PlanDraw::TexturedQuad {
                corners,
                uvs,
                texel_width,
                texel_height,
                texels,
            } => {
                let finite = corners.iter().chain(uvs).flatten().all(|v| v.is_finite());
                if !finite {
                    return Err(PlanRefusal::NonFinite);
                }
                let wanted = (*texel_width as u64)
                    .checked_mul(*texel_height as u64)
                    .and_then(|count| count.checked_mul(4));
                if *texel_width == 0 || *texel_height == 0 || wanted != Some(texels.len() as u64) {
                    return Err(PlanRefusal::TexelCount);
                }
            }
        }
    }
    Ok(())
}

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// The attachment format one colour kind rasterises
/// into, retained and transient alike.
pub(super) fn colour_format(kind: ColourKind) -> vk::Format {
    vk::Format::from_raw(kind.format_word() as i32)
}

/// The Vulkan usage spelling of the destination
/// judgement's colour uses, whole: the format query
/// and the attachment creation read the same named
/// set, so neither drifts past the other.
pub(super) fn vk_colour_usage(required: super::input::ColourUsage) -> vk::ImageUsageFlags {
    use super::input::ColourUsage;
    let mut usage = vk::ImageUsageFlags::empty();
    for (bit, flag) in [
        (
            ColourUsage::COLOUR_ATTACHMENT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
        (
            ColourUsage::INPUT_ATTACHMENT,
            vk::ImageUsageFlags::INPUT_ATTACHMENT,
        ),
        (
            ColourUsage::TRANSFER_SRC,
            vk::ImageUsageFlags::TRANSFER_SRC,
        ),
        (
            ColourUsage::TRANSFER_DST,
            vk::ImageUsageFlags::TRANSFER_DST,
        ),
        (ColourUsage::SAMPLED, vk::ImageUsageFlags::SAMPLED),
        (
            ColourUsage::TRANSIENT_ATTACHMENT,
            vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
        ),
    ] {
        if required.contains(bit) {
            usage |= flag;
        }
    }
    usage
}

/// The Vulkan spelling of one judged upload format.
pub(super) fn vk_upload_format(format: UploadFormat) -> vk::Format {
    match format {
        UploadFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        UploadFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        UploadFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        UploadFormat::Rg32Float => vk::Format::R32G32_SFLOAT,
        UploadFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
    }
}

/// The Vulkan usage spelling of one judged image use,
/// whole: the gate and the creation read the same
/// named uses, so neither drifts past the other.
pub(super) fn vk_image_use(image_use: ImageUse) -> vk::ImageUsageFlags {
    let mut usage = vk::ImageUsageFlags::empty();
    if image_use.sampled {
        usage |= vk::ImageUsageFlags::SAMPLED;
    }
    if image_use.colour_attachment {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if image_use.transfer_src {
        usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if image_use.transfer_dst {
        usage |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    usage
}

/// The device answers fact extraction judges against,
/// read whole at opening from the same limit and format
/// queries the proven planner reads at its gates: limits,
/// framebuffer counts, and per-format features, sample
/// counts and image answers for the colour kinds, depth
/// candidates and upload formats extraction names.
#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
fn extraction_device(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    limits: vk::PhysicalDeviceLimits,
    framebuffer_counts: (u32, u32, u32),
    decision: DeviceDecision,
) -> ExtractionDevice {
    let features = |format: vk::Format| {
        let flags = unsafe { instance.get_physical_device_format_properties(physical, format) }
            .optimal_tiling_features;
        Some(super::facts::FormatFacts {
            sampled: flags.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            colour_attachment: flags.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
            colour_blend: flags.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND),
            depth_stencil_attachment: flags
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
            transfer_src: flags.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
            transfer_dst: flags.contains(vk::FormatFeatureFlags::TRANSFER_DST),
            filter_linear: flags.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            blit_src: flags.contains(vk::FormatFeatureFlags::BLIT_SRC),
            blit_dst: flags.contains(vk::FormatFeatureFlags::BLIT_DST),
        })
    };
    let image_properties =
        |format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags| {
            unsafe {
                instance.get_physical_device_image_format_properties(
                    physical,
                    format,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    usage,
                    flags,
                )
            }
            .ok()
        };
    let counts = |format: vk::Format, usage: vk::ImageUsageFlags| {
        image_properties(format, usage, vk::ImageCreateFlags::empty()).map(|properties| {
            let mut mask = 0;
            for (flag, count) in [
                (vk::SampleCountFlags::TYPE_1, 1),
                (vk::SampleCountFlags::TYPE_2, 2),
                (vk::SampleCountFlags::TYPE_4, 4),
            ] {
                if properties.sample_counts.contains(flag) {
                    mask |= 1 << count;
                }
            }
            mask
        })
    };
    let colour_formats = [
        ColourKind::Unorm8,
        ColourKind::Srgb8,
        ColourKind::Float16,
        ColourKind::Raw64,
    ]
    .map(|kind| {
        let format = colour_format(kind);
        super::facts::ColourFormatFacts {
            features: features(format),
            attachment_counts: counts(format, vk::ImageUsageFlags::COLOR_ATTACHMENT),
            sampled_counts: counts(format, vk::ImageUsageFlags::SAMPLED),
            // The in-place spelling's exact asks, as
            // `input` judges them per shape: the retained
            // picture's uses at one sample beside the
            // transient attachment's at two and four, and
            // the raw pending attachment's beside them.
            // A query refusing its usage whole answers
            // no count for that shape, never a wider ask
            // standing in for it.
            dest_input_counts: {
                let retained = counts(
                    format,
                    vk_colour_usage(super::input::ColourUsage::required_for_input(1, false)),
                );
                let transient = counts(
                    format,
                    vk_colour_usage(super::input::ColourUsage::required_for_input(4, false)),
                );
                match (retained, transient) {
                    (None, None) => None,
                    (retained, transient) => Some(
                        (retained.unwrap_or(0) & (1 << 1))
                            | (transient.unwrap_or(0) & ((1 << 2) | (1 << 4))),
                    ),
                }
            },
            dest_input_raw_counts: counts(
                format,
                vk_colour_usage(super::input::ColourUsage::required_for_input(4, true)),
            )
            .map(|mask| mask & ((1 << 2) | (1 << 4))),
            retained_offered: Some(
                image_properties(
                    format,
                    vk::ImageUsageFlags::COLOR_ATTACHMENT
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    if matches!(
                        kind,
                        ColourKind::Unorm8 | ColourKind::Srgb8 | ColourKind::Raw64
                    ) {
                        vk::ImageCreateFlags::MUTABLE_FORMAT
                    } else {
                        vk::ImageCreateFlags::empty()
                    },
                )
                .is_some_and(|properties| {
                    properties
                        .sample_counts
                        .contains(vk::SampleCountFlags::TYPE_1)
                }),
            ),
        }
    });
    let depth_formats = [
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT,
        vk::Format::D16_UNORM,
    ]
    .map(|format| super::facts::DepthFormatFacts {
        features: features(format),
        attachment_counts: counts(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
        transfer_counts: counts(
            format,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        ),
    });
    let upload_limits = |format: vk::Format, cube: bool, generating: bool| {
        image_properties(
            format,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_DST
                | if generating {
                    vk::ImageUsageFlags::TRANSFER_SRC
                } else {
                    vk::ImageUsageFlags::empty()
                },
            if cube {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            },
        )
        .map(|properties| super::facts::UploadImageLimits {
            max_width: properties.max_extent.width,
            max_height: properties.max_extent.height,
            max_levels: properties.max_mip_levels,
            max_layers: properties.max_array_layers,
        })
    };
    // A conversion destination attaches where it
    // samples, transferring both ways beside a chain:
    // the widest spelling extraction asks whole, a
    // gamma image standing mutable as its creation
    // spells it.
    let convert_limits = |format: vk::Format| {
        image_properties(
            format,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            if format == vk::Format::R8G8B8A8_SRGB {
                vk::ImageCreateFlags::MUTABLE_FORMAT
            } else {
                vk::ImageCreateFlags::empty()
            },
        )
        .map(|properties| super::facts::UploadImageLimits {
            max_width: properties.max_extent.width,
            max_height: properties.max_extent.height,
            max_levels: properties.max_mip_levels,
            max_layers: properties.max_array_layers,
        })
    };
    let upload_formats = [
        UploadFormat::Rgba8Unorm,
        UploadFormat::Rgba8Srgb,
        UploadFormat::Rgba16Float,
        UploadFormat::Rg32Float,
        UploadFormat::Rg16Float,
    ]
    .map(|format| {
        let vk_format = vk_upload_format(format);
        super::facts::UploadFormatFacts {
            features: features(vk_format),
            image_limits: upload_limits(vk_format, false, false),
            cube_image_limits: upload_limits(vk_format, true, false),
            generating_image_limits: upload_limits(vk_format, false, true),
            generating_cube_image_limits: upload_limits(vk_format, true, true),
            convert_image_limits: convert_limits(vk_format),
        }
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
        // The bounds range rounds inward whole, so a
        // rectangle judged inside it stands inside the
        // float range the device named.
        viewport_limits: super::transform::ViewportLimits {
            max_width: limits.max_viewport_dimensions[0],
            max_height: limits.max_viewport_dimensions[1],
            bounds_min: limits.viewport_bounds_range[0].ceil() as i32,
            bounds_max: limits.viewport_bounds_range[1].floor() as i32,
        },
        framebuffer_colour_counts: framebuffer_counts.0,
        framebuffer_depth_counts: framebuffer_counts.1,
        framebuffer_stencil_counts: framebuffer_counts.2,
        shader_float16: Some(decision.features.shader_float16),
        dual_source_blend: Some(decision.features.dual_source_blend),
        sample_rate_shading: Some(decision.features.sample_rate_shading),
        colour_formats,
        depth_formats,
        upload_formats,
    }
}

/// Position (vec2) plus payload (vec4: colour, or uv in xy).
const VERTEX_BYTES: u64 = 24;
const MAX_TEXTURED_DRAWS: u32 = 64;

#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
const SOLID_VERTEX: &str = "@vertex fn vs(@location(0) pos: vec2<f32>, \
    @location(1) colour: vec4<f32>) -> VsOut {\n\
    var out: VsOut;\n\
    out.position = vec4<f32>(pos, 0.0, 1.0);\n\
    out.colour = colour;\n\
    return out; }\n\
    struct VsOut { @builtin(position) position: vec4<f32>, \
    @location(0) colour: vec4<f32> }";
#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
const SOLID_FRAGMENT: &str = "@fragment fn fs(@location(0) colour: vec4<f32>) \
    -> @location(0) vec4<f32> { return colour; }";
#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
const TEXTURED_VERTEX: &str = "@vertex fn vs(@location(0) pos: vec2<f32>, \
    @location(1) payload: vec4<f32>) -> VsOut {\n\
    var out: VsOut;\n\
    out.position = vec4<f32>(pos, 0.0, 1.0);\n\
    out.uv = payload.xy;\n\
    return out; }\n\
    struct VsOut { @builtin(position) position: vec4<f32>, \
    @location(0) uv: vec2<f32> }";
#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
const TEXTURED_FRAGMENT: &str = "@group(0) @binding(0) var tex: texture_2d<f32>;\n\
    @group(0) @binding(1) var samp: sampler;\n\
    @fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
    return textureSample(tex, samp, uv); }";

fn spirv(wgsl: &str, stage: naga::ShaderStage, entry: &str) -> Result<Vec<u32>, RecorderError> {
    let module =
        naga::front::wgsl::parse_str(wgsl).map_err(|why| RecorderError::Shader(why.to_string()))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|why| RecorderError::Shader(why.to_string()))?;
    let mut options = naga::back::spv::Options {
        lang_version: (1, 0),
        // The SPIR-V rules stand here as in `shader`:
        // no coordinate adjustment, and loop bounding
        // never forced, which changes the words a
        // filter loop compiles to.
        force_loop_bounding: false,
        ..Default::default()
    };
    options
        .flags
        .remove(naga::back::spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry.to_string(),
    };
    naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|why| RecorderError::Shader(why.to_string()))
}

/// The cached colour target and its readback, recreated
/// only when the extent changes.
struct Target {
    width: u32,
    height: u32,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    readback: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    readback_mapped: usize,
}

/// One textured draw's per-scene objects; all die after the
/// fence, never before.
struct TextureObjects {
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    view: vk::ImageView,
    staging: vk::Buffer,
    staging_memory: vk::DeviceMemory,
    staging_mapped: usize,
    set: vk::DescriptorSet,
}

/// One host-visible buffer a guest scene binds or stages
/// through, pooled by size class and usage past the
/// fence that last named it: a steady scene allocates
/// none, however many draws it carries. `size` is the
/// capacity the buffer stands at, the size class at or
/// above the request that created it; every caller
/// names its own byte count in descriptor ranges and
/// copy extents, so the slack past a request is never
/// read or written by the GPU. `mapped` is the
/// persistent host mapping of the whole capacity as an
/// address, zero only where the device refused the
/// standing map and each access maps transiently as
/// before; it is unmapped only where the buffer dies,
/// never between writes, and a pooled buffer returns
/// to the pool still mapped for its next scene.
pub(super) struct HostBuffer {
    /// The buffer object's own identity, minted once
    /// at creation and standing through every pool
    /// round trip, so a descriptor naming it can prove
    /// it names this same living buffer and not a
    /// recycled handle; zero never stands.
    pub id: u64,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub usage: vk::BufferUsageFlags,
    pub mapped: usize,
}

/// The capacity one host request stands at: powers of
/// two through the small class, eighth steps above it,
/// so a request whose size drifts a little chain to
/// chain - a staging upload, a patch entry list, a
/// body arena - lands in the class its predecessor
/// retired instead of creating anew at its exact size.
/// Waste stands at most the whole small request and an
/// eighth of a large one, where the pool's byte caps
/// count the capacity whole.
fn host_size_class(size: u64) -> u64 {
    let size = size.max(256);
    if size <= HOST_POOL_SMALL_MAX_BYTES {
        return size.next_power_of_two();
    }
    let floor = 1u64 << (63 - size.leading_zeros());
    let step = floor / 8;
    size.div_ceil(step) * step
}

/// Pool caps, by size class: a many-draw chain holds
/// thousands of small uniform, window and geometry
/// buffers live at once, so the small class carries a
/// whole chain of them; large staging and readback
/// buffers stand few and heavy, capped apart so their
/// bytes never starve the small class out of the pool.
const HOST_POOL_SMALL_MAX_BYTES: u64 = 64 * 1024;
const HOST_POOL_SMALL_BUFFERS: usize = 2048;
const HOST_POOL_SMALL_BYTES: u64 = 8 * 1024 * 1024;
const HOST_POOL_LARGE_BUFFERS: usize = 16;
const HOST_POOL_LARGE_BYTES: u64 = 32 * 1024 * 1024;
const HOST_POOL_PER_SHAPE: usize = 1024;

/// The recorder: sole owner of the refounded renderer's
/// Vulkan objects. See the module note for lifetimes.
pub struct Recorder {
    // Held so the loader outlives the instance.
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    framebuffer_counts: (u32, u32, u32),
    input_attachment_limits: (u32, u32),
    window_limits: WindowLimits,
    /// The uniform range and offset alignments the
    /// opened device spells, read once at opening:
    /// SA banks, window blocks and clip blocks stand
    /// judged and placed at these, never a fixed
    /// range or alignment a narrower or wider device
    /// does not spell.
    uniform_limits: UniformLimits,
    vertex_limits: VertexLimits,
    /// Sampler descriptor limits: per-stage samplers,
    /// per-stage sampled images, set samplers, set
    /// sampled images, read once at opening.
    sampler_limits: (u32, u32, u32, u32),
    /// Dynamic descriptor limits per set: uniform and
    /// storage, read once at opening. Where they carry
    /// the counts a guest set needs, its buffer bindings
    /// spell dynamic and draws share sets by offset.
    dynamic_limits: (u32, u32),
    /// The device-memory allocation count the opened
    /// device spells, read once at opening, with the
    /// live allocations this recorder stands and their
    /// peak whole: every allocation crosses the one
    /// allocate site and every free its pair, so the
    /// count answers for resident, retained, pooled
    /// and transient holders together, where each
    /// cache's own byte cap answered for itself alone
    /// and their sum could cross the count whole.
    /// Idle holders trimmed at a chain or scene open
    /// under pressure and allocations refused at the
    /// count before the driver stand counted beside
    /// them, named in the summary whole.
    alloc_max: u32,
    alloc_live: std::cell::Cell<u32>,
    alloc_peak: std::cell::Cell<u32>,
    alloc_trimmed: std::cell::Cell<u64>,
    alloc_refused: std::cell::Cell<u64>,
    /// The single-allocation size the opened device
    /// spells, read once at opening where maintenance3
    /// stands in core, with the allocations refused at
    /// that size or past every heap their type stands
    /// on before the driver, named in the summary
    /// beside the count whole.
    alloc_size_max: u64,
    alloc_size_refused: std::cell::Cell<u64>,
    /// Live bytes standing on each heap whole, with
    /// every standing allocation's heap and size by
    /// handle beside them: the count and the single
    /// size answered for themselves alone, where the
    /// holders' byte caps together could cross one
    /// heap cumulatively and the driver would refuse
    /// whichever allocation crossed it unnamed. The
    /// peak live share of any heap in permille and
    /// the allocations refused past every heap
    /// cumulatively stand named in the summary whole.
    alloc_heap_live: std::cell::RefCell<[u64; 16]>,
    alloc_standing: std::cell::RefCell<HashMap<u64, (u32, u64)>>,
    alloc_heap_peak_permille: std::cell::Cell<u64>,
    alloc_heap_refused: std::cell::Cell<u64>,
    /// Destination copies judged whole as one sampled
    /// image in the fragment stage beside the sampler
    /// pairs, named in the summary beside the stage
    /// sampled-image limit.
    dest_sampled_checked: std::cell::Cell<u64>,
    /// Physical-device format queries planning asked
    /// the driver whole, named in the summary beside
    /// the plan families they stand inside. The opened
    /// device's answers stand fixed whole, so each
    /// format's optimal-tiling features and each
    /// format-and-usage pair's sample counts stand
    /// asked once and replayed beside every scene and
    /// draw judgement that names them.
    device_format_queries: std::cell::Cell<u64>,
    format_features: std::cell::RefCell<HashMap<i32, u32>>,
    image_sample_flags: std::cell::RefCell<HashMap<(i32, u32), Option<u32>>>,
    /// The compute workgroup count limits the opened
    /// device spells in x and y, read once at opening:
    /// a patch dispatch stands its grid inside these
    /// whole, never one row past the x limit however
    /// many entries the patch carries.
    compute_group_max: [u32; 2],
    /// Patch dispatches judged whole against those
    /// limits before their descriptor set stands,
    /// named in the summary beside the viewport gate.
    patch_dispatch_checked: std::cell::Cell<u64>,
    /// The storage buffer range the opened device
    /// spells, read once at opening: a patch's scratch
    /// stands judged inside it whole and its entries
    /// stand in chunks inside it, never one descriptor
    /// range past it however wide the surface stands.
    storage_range: u64,
    /// Patches whose scratch and entry ranges stood
    /// judged whole against that range before their
    /// descriptor sets stand, named in the summary
    /// beside the dispatch gate.
    patch_storage_checked: std::cell::Cell<u64>,
    /// The framebuffer width, height and layer limits
    /// the opened device spells, read once at opening:
    /// every framebuffer extent stands judged inside
    /// these whole before it stands, however wide its
    /// destination image and viewport already judged.
    framebuffer_max: [u32; 3],
    /// Framebuffer extents judged whole against those
    /// limits, named in the summary beside the
    /// viewport gate.
    framebuffer_checked: std::cell::Cell<u64>,
    /// Draw geometries judged whole against the opened
    /// device's indexed-index limit, named in the
    /// summary beside that limit and the full-range
    /// feature creation enabled.
    indexed_index_checked: std::cell::Cell<u64>,
    /// The device answers fact extraction judges
    /// against, read once at opening whole.
    extraction_device: ExtractionDevice,
    device: ash::Device,
    /// The driver pipeline cache every pipeline this
    /// recorder creates goes through whole, guest, aux
    /// and present alike, so the driver keeps each
    /// compiled program instead of recompiling it on
    /// every miss the in-memory cache evicted. Null
    /// only where creation itself failed.
    driver_pipeline_cache: vk::PipelineCache,
    /// Persistence for that cache where a cache
    /// directory stands: loaded at open, saved as
    /// pipelines accumulate and at drop.
    driver_cache_store: std::cell::RefCell<Option<DriverCacheStore>>,
    /// Pipelines created through the driver cache
    /// whole; the save cadence counts from it.
    pipelines_created: std::cell::Cell<u64>,
    queue: vk::Queue,
    decision: DeviceDecision,
    max_image_dimension_2d: u32,
    max_image_dimension_cube: u32,
    max_image_array_layers: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    prerender_pool: vk::CommandPool,
    render_pool: vk::CommandPool,
    prerender: vk::CommandBuffer,
    render: vk::CommandBuffer,
    fence: vk::Fence,
    render_pass: vk::RenderPass,
    solid_layout: vk::PipelineLayout,
    solid_pipeline: vk::Pipeline,
    textured_set_layout: vk::DescriptorSetLayout,
    textured_layout: vk::PipelineLayout,
    textured_pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    sampler: vk::Sampler,
    target: Option<Target>,
    guest_surfaces: guest_surface::GuestSurfaceStore,
    guest_passes: Vec<guest_pass::GuestPass>,
    vertex_buffer: vk::Buffer,
    vertex_memory: vk::DeviceMemory,
    vertex_capacity: u64,
    vertex_mapped: usize,
    scene: SceneRecorder,
    guest_pipelines: Vec<guest_record::GuestPipeline>,
    /// Pipeline buckets by probe mix, the head place
    /// each chain stands at beside the entries.
    guest_pipeline_index: vitars_platform::fasthash::FxHashMap<u64, usize>,
    /// Descriptor set and pipeline layouts shared by
    /// binding shape whole, as the proven cache shares
    /// them: pipeline eviction destroys no layout a
    /// held set names, and a variant of a held shape
    /// creates the pipeline alone.
    guest_layouts: Vec<(
        super::shader::BindingShape,
        [vk::DescriptorSetLayout; 4],
        vk::PipelineLayout,
    )>,
    guest_pipeline_clock: u64,
    guest_pipeline_hits: u64,
    guest_pipeline_misses: u64,
    /// Cache entries a pipeline probe compared whole:
    /// the bucket chain it walked, never the cache.
    guest_pipeline_scanned: u64,
    guest_pipeline_evicted: u64,
    /// Record attribute-list allocations whole: the
    /// pipeline key's spelling and the creation
    /// descriptions beside it, the payload bytes they
    /// hold, and the draws a standing key answered
    /// without spelling its list again. One spelling a
    /// pipeline created is the shape, never one a draw
    /// recorded.
    guest_pipeline_attr_allocs: u64,
    guest_pipeline_attr_bytes: u64,
    guest_pipeline_attr_shared: u64,
    /// Draws recorded shading per sample: a
    /// multisampled destination reader the dual-source
    /// lowering did not take, named in the summary so
    /// a phone log proves the spelling stands.
    guest_sample_shaded_draws: u64,
    /// Draws recorded in a pass carrying a resolve
    /// attachment, named in the summary beside the
    /// pipeline count so a phone log proves the
    /// resolved spelling stands apart from a raw
    /// pass's own pipeline.
    guest_resolve_draws: u64,
    /// The device answers one image spelling stands
    /// judged against, cached by format, usage and
    /// creation flags whole: the format features and
    /// the image limits that spelling carries, `None`
    /// where the image query refuses it whole. A
    /// spelling stands judged once however many images
    /// create under it.
    guest_image_use_answers: Vec<(
        vk::Format,
        vk::ImageUsageFlags,
        vk::ImageCreateFlags,
        Option<(vk::FormatFeatureFlags, vk::ImageFormatProperties)>,
    )>,
    /// Images judged whole at their exact usage
    /// before creation or pooled reuse, named in the
    /// summary so a phone log proves the gate stands
    /// on the shapes that create them.
    guest_format_use_checked: u64,
    /// Draw viewports judged whole against the opened
    /// device's viewport limits at the recorded scale,
    /// named in the summary beside the image gate.
    guest_viewport_checked: u64,
    /// Whole-extent viewports judged whole against the
    /// opened device's viewport limits before the
    /// auxiliary, present and plan passes record them,
    /// named in the summary beside the draw gate.
    whole_viewport_checked: u64,
    /// Plain uploaded textures kept resident across
    /// scenes, and the evicted or invalidated ones
    /// awaiting the finish fence in the graveyard.
    guest_textures: Vec<guest_record::ResidentTexture>,
    guest_texture_graveyard: Vec<guest_record::ResidentTexture>,
    /// Where each resident key last stood whole, by
    /// direct slot: a lookup verifies the entry at
    /// that place by key and proof whole and falls
    /// back to the scan where the cache moved it, so
    /// a hit late in the cache answers its place
    /// instead of pricing every entry ahead of it a
    /// binding, in planning and at record alike.
    guest_texture_places:
        [Option<(guest_record::ResidentKey, usize)>; guest_record::GUEST_TEXTURE_PLACES],
    guest_texture_bytes: u64,
    guest_texture_epoch: u64,
    guest_texture_clock: u64,
    guest_texture_hits: u64,
    guest_texture_misses: u64,
    guest_texture_uploads: u64,
    guest_texture_evicted: u64,
    guest_texture_invalidated: u64,
    guest_texture_servings: u64,
    guest_texture_serving_dedup: u64,
    guest_texture_staged: u64,
    /// Resident entries a lookup compared whole, in
    /// planning and at record alike: a hit standing
    /// late in the cache priced every binding before
    /// it a scan of the entries ahead of it.
    guest_texture_scanned: u64,
    /// Retained servings kept across chains whole:
    /// the pool a chain seeds from and a finished
    /// chain returns its owned servings to, with the
    /// cross-chain hit and eviction counts.
    guest_serving_pool: Vec<guest_record::GuestServing>,
    guest_serving_graveyard: Vec<guest_record::GuestServing>,
    /// Owned texture images a finished chain returned
    /// whole, held by exact shape for a later chain's
    /// conversion, depth conversion or window image:
    /// a source rewritten every chain rebuilds its
    /// decode every chain, but the destination image,
    /// its memory and view stand pooled past the fence
    /// instead of creating and destroying beside every
    /// rebuild. The standing shapes name every live
    /// owned image whole, so a return pools by the
    /// shape it was created under. Created and reused
    /// counts stand beside them for the summary.
    guest_texture_image_pool: Vec<guest_record::PooledTextureImage>,
    guest_texture_image_shapes: Vec<(vk::Image, guest_record::TextureImageShape)>,
    guest_texture_image_created: u64,
    guest_texture_image_reused: u64,
    /// Auxiliary framebuffers a finished conversion
    /// returned, held by pass, destination view and
    /// extent: the pooled destination view stands
    /// stable across chains, so its framebuffer stands
    /// beside it instead of creating beside every
    /// rebuild. Created and reused counts beside them.
    guest_aux_framebuffers: Vec<guest_surface_aux::PooledAuxFramebuffer>,
    guest_aux_framebuffer_created: u64,
    guest_aux_framebuffer_reused: u64,
    guest_serving_hits: u64,
    guest_serving_evicted: u64,
    /// Whole-plan serving compares a binding priced,
    /// past the mix answer whole.
    guest_serving_scanned: u64,
    /// Pipeline barriers recorded on the guest path,
    /// counted at each site whole.
    guest_barriers: std::cell::Cell<u64>,
    /// Guest pass segments recorded under the
    /// attachment-stage dependencies, named in the
    /// summary so a phone log proves the spelling
    /// stands on every pass it records.
    guest_attachment_passes: u64,
    /// Per-draw state binds skipped because the state
    /// already stood bound from the draw before, in
    /// the guest draw loop whole.
    guest_bind_skips: std::cell::Cell<u64>,
    /// Auxiliary draws recorded by family, counted
    /// at each record site whole, in `AuxCount`
    /// order beside the barrier count.
    guest_aux_counts: std::cell::Cell<[u64; guest_surface_aux::AuxCount::COUNT]>,
    /// CPU time building guest passes whole -
    /// attachments, objects, pipelines - and recording
    /// their command pairs, split at the record call
    /// inside the build, for the summary line.
    guest_build_total: std::time::Duration,
    guest_record_pass_total: std::time::Duration,
    /// GPU timestamp state: the query pool and its
    /// two stamp buffers where the submitting queue
    /// family supports timestamps, that family's
    /// valid-bit count the stamps mask to, the period
    /// in nanoseconds, and the accumulated chain GPU
    /// time in milliseconds.
    guest_timestamp_pool: vk::QueryPool,
    guest_timestamp_buffers: Option<(vk::CommandBuffer, vk::CommandBuffer)>,
    guest_timestamp_valid_bits: u32,
    guest_timestamp_period_ns: f32,
    guest_gpu_ms_total: f64,
    /// Samplers kept by their exact state, with the
    /// clock of their last use for the cap's eviction
    /// and the descriptor identity each entry minted.
    guest_samplers: Vec<(super::texture::SamplerState, vk::Sampler, u64, u64)>,
    present: Option<present_swapchain::PresentState>,
    present_quad: Option<present_quad::PresentQuad>,
    present_offscreen: Option<present_offscreen::PresentOffscreen>,
    present_resolved: Option<present_final::PresentResolved>,
    /// The offscreen present's own command buffer and
    /// fence, apart from the guest pair: a predicted
    /// final image presents queued behind its deferred
    /// chain, so the present must not reset the command
    /// buffer or fence that chain still owns.
    present_command: Option<(vk::CommandBuffer, vk::Fence)>,
    /// A guest scene stands submitted and unfinished,
    /// owning the command pair and fence until its
    /// finish drains them.
    guest_flight: bool,
    /// A guest chain stands recording pass by pass into
    /// its own command pairs, not yet submitted: caches
    /// recorded work names must not clear under it, and
    /// no other scene records beside it.
    guest_chain_open: bool,
    /// Guest queue submissions behind the fence: one a
    /// chain, however many passes it carried.
    guest_submissions: u64,
    /// Command pairs a finished or aborted chain
    /// returned, reused by later chain passes instead
    /// of allocating a pair a pass a chain.
    guest_pair_pool: Vec<(vk::CommandBuffer, vk::CommandBuffer)>,
    /// Descriptor pools finished passes returned reset,
    /// held at their exact shape for a later pass
    /// spelling it whole, with the pool and draw-set
    /// call counts the summary names.
    guest_desc_pools: Vec<guest_record::GuestDescriptorPool>,
    guest_desc_pools_created: u64,
    guest_desc_pools_reused: u64,
    guest_desc_set_allocs: u64,
    guest_desc_set_updates: u64,
    /// Draw-set bundles finished passes returned whole,
    /// held at their exact layout sequence for a later
    /// pass spelling it, with the sets reused and
    /// allocated whole the summary names.
    guest_desc_sets: Vec<guest_record::GuestDescriptorSets>,
    guest_desc_sets_reused: u64,
    guest_desc_sets_allocated: u64,
    /// The descriptor write lists standing cleared
    /// between passes, their capacity reused whole,
    /// with the allocation events, allocated capacity
    /// bytes and passes a standing capacity answered
    /// with no allocation beside it.
    guest_desc_writes: guest_record::GuestDescriptorWrites,
    guest_desc_write_allocs: u64,
    guest_desc_write_bytes: u64,
    guest_desc_write_reused: u64,
    /// Descriptor writes the passes desired whole,
    /// the writes the update calls actually spelled,
    /// and the desired writes skipped where the
    /// retained bundle already stood spelling them
    /// whole, beside the identity mint below.
    guest_desc_writes_desired: u64,
    guest_desc_writes_written: u64,
    guest_desc_writes_skipped: u64,
    /// The next descriptor identity to mint: one
    /// counter names every buffer, sampler, resident
    /// texture and serving a descriptor may name, so
    /// no identity ever names two objects and a
    /// skipped write proves the same living object.
    guest_desc_identity_next: u64,
    /// Per-draw object list shells finished passes
    /// returned empty, held for a later draw of the
    /// same shape: each draw's host-buffer list and
    /// texture list, and each pass's object list
    /// beside them, with the lists' allocation events,
    /// allocated capacity bytes and takes a standing
    /// capacity answered with no allocation beside it.
    /// A shell returns only where the finish fence,
    /// the idle or the unsubmitted abort proved
    /// nothing submitted names its contents.
    guest_object_buffer_shells: Vec<Vec<HostBuffer>>,
    guest_object_texture_shells: Vec<Vec<guest_record::GuestTextureObjects>>,
    guest_objects_shells: Vec<Vec<guest_record::GuestObjects>>,
    guest_object_allocs: u64,
    guest_object_bytes: u64,
    guest_object_reused: u64,
    /// Per-pass pipeline list shells finished passes
    /// returned empty, held for a later pass of the
    /// same shape, with the pass lists' allocation
    /// events, allocated capacity bytes and takes a
    /// standing capacity or an in-place comparison
    /// answered with no allocation beside it: the
    /// pipeline list, the draw pool sizes and the
    /// auxiliary pool shape beside them.
    guest_pipeline_shells: Vec<Vec<usize>>,
    guest_pass_list_allocs: u64,
    guest_pass_list_bytes: u64,
    guest_pass_list_reused: u64,
    /// The patch entry bytes standing cleared between
    /// groups, their capacity reused whole: a plane
    /// injection's and a byte group's entries alike
    /// spell into it exact and cross into their host
    /// buffer before the next group stands, with the
    /// allocation events, allocated capacity bytes and
    /// groups a standing capacity answered with no
    /// allocation beside it.
    guest_patch_entry_scratch: Vec<u8>,
    guest_patch_entry_allocs: u64,
    guest_patch_entry_bytes: u64,
    guest_patch_entry_reused: u64,
    /// Per-texture inner list shells finished passes
    /// returned empty, held for a later texture of
    /// the same shape: its crops, its aspect views
    /// and its patch and byte group lists beside
    /// them, with the lists' allocation events,
    /// allocated capacity bytes and takes a standing
    /// capacity answered with no allocation beside
    /// it. A shell returns only where the finish
    /// fence, the idle or the unsubmitted abort
    /// proved nothing submitted names its contents,
    /// as the object list shells beside them spell.
    guest_crop_shells: Vec<Vec<(vk::Image, GuestTextureCrop)>>,
    guest_view_shells: Vec<Vec<vk::ImageView>>,
    guest_patch_group_shells: Vec<Vec<guest_record::GuestPatchGroup>>,
    guest_byte_group_shells: Vec<Vec<guest_record::GuestByteGroup>>,
    guest_inner_list_allocs: u64,
    guest_inner_list_bytes: u64,
    guest_inner_list_reused: u64,
    /// Planning-side plan list shells finished passes
    /// returned empty, held for a later plan of the
    /// same shape: a texture's or seed's crops, its
    /// overlay or seed byte groups, its plane
    /// injections and the segment lists inside those
    /// groups beside them, with the lists' allocation
    /// events, allocated capacity bytes and takes a
    /// standing capacity answered with no allocation
    /// beside it. A shell returns only where the
    /// finish fence, the idle, the unsubmitted abort
    /// or a build failure proved nothing submitted
    /// names its contents, as the inner list shells
    /// beside them spell; a plan a refusal dropped
    /// in planning returns nothing and its next take
    /// allocates counted whole.
    guest_plan_crop_shells: Vec<Vec<GuestTextureCrop>>,
    guest_plan_group_shells: Vec<Vec<guest_pass::GuestSeedBytes>>,
    guest_plan_injection_shells: Vec<Vec<guest_pass::GuestPlaneInjection>>,
    guest_plan_segment_shells: Vec<Vec<(usize, usize, usize)>>,
    guest_texture_plan_shells: Vec<Vec<GuestTexturePlan>>,
    guest_sampler_list_allocs: u64,
    guest_sampler_list_bytes: u64,
    guest_sampler_list_reused: u64,
    guest_plan_list_allocs: u64,
    guest_plan_list_bytes: u64,
    guest_plan_list_reused: u64,
    /// Serving and staged plan list shells whole
    /// beside the plan list shells above: the upload
    /// copies, proof-less texels and colour and depth
    /// source lists a held serving key or a staged
    /// skeleton stands in, returned where its serving
    /// retires or its staged scene plans past, with
    /// the cloned lists' allocation events, allocated
    /// capacity bytes and takes a standing capacity
    /// answered with no allocation beside it. The
    /// crops, groups, injections and segments beside
    /// them stand in their own shells below, counted
    /// here where a clone fills them, so a held key
    /// never takes a shell planning or extraction
    /// stands its next list in.
    guest_plan_copy_shells: Vec<Vec<super::texture::Copy>>,
    guest_serving_crop_shells: Vec<Vec<GuestTextureCrop>>,
    guest_serving_group_shells: Vec<Vec<guest_pass::GuestSeedBytes>>,
    guest_serving_injection_shells: Vec<Vec<guest_pass::GuestPlaneInjection>>,
    guest_serving_segment_shells: Vec<Vec<(usize, usize, usize)>>,
    guest_serving_texel_shells: Vec<Vec<u8>>,
    guest_serving_colour_shells: Vec<Vec<(super::retained::ColourKey, Option<vk::Image>)>>,
    guest_serving_depth_shells: Vec<Vec<(super::retained::DepthKey, bool, Option<vk::Image>)>>,
    guest_serving_plan_allocs: u64,
    guest_serving_plan_bytes: u64,
    guest_serving_plan_reused: u64,
    /// The covered-interval shell standing empty
    /// across scenes whole, with the row and cover
    /// temporaries' allocation events, allocated
    /// capacity bytes and takes the standing shell
    /// answered with no allocation beside it: the row
    /// sets generate where walked, so this shell and
    /// a cover fallback past its standing spelling
    /// are the lists that still allocate beside them.
    guest_row_cover_scratch: super::retained::RowCoverScratch,
    guest_row_cover_allocs: u64,
    guest_row_cover_bytes: u64,
    guest_row_cover_reused: u64,
    guest_texel_shells: Vec<Vec<u8>>,
    guest_texel_allocs: u64,
    guest_texel_bytes: u64,
    guest_texel_reused: u64,
    /// Scene list shells planning returned whole,
    /// held for a later pass of the same shape: the
    /// linked judgement and destination answer each
    /// rasterising draw stands under, the dual-source
    /// verdict beside them and the written rectangles
    /// the reader judgement walks, with the lists'
    /// allocation events, allocated capacity bytes
    /// and takes a standing capacity answered with
    /// no allocation beside it. A shell returns
    /// where planning spent it whole, nothing
    /// submitted naming its contents; a plan a
    /// refusal dropped in planning returns nothing
    /// and its next take allocates counted whole,
    /// as the draw plan shells beside them spell.
    /// The rasterising and feed lists beside them
    /// borrow the scene's draws, so no standing
    /// shell holds them as they stand.
    guest_judgement_shells: Vec<Vec<Option<super::facts::LinkedJudgement>>>,
    guest_answer_shells: Vec<Vec<Option<super::facts::DestAnswer>>>,
    guest_dual_shells: Vec<Vec<bool>>,
    guest_written_shells: Vec<Vec<(f32, f32, f32, f32)>>,
    guest_scene_list_allocs: u64,
    guest_scene_list_bytes: u64,
    guest_scene_list_reused: u64,
    /// Window block and list shells finished passes
    /// and planning returned whole, held for a later
    /// window of the same shape: a stage's packed
    /// block bytes and their placements, a draw's
    /// retained-surface fill list, the captured fill
    /// lists and addresses planning gathers beside
    /// them and the placed spans a per-draw set
    /// spells, with the lists' allocation events,
    /// allocated capacity bytes and takes a standing
    /// capacity answered with no allocation beside
    /// it. A plan shell returns only where the finish
    /// fence, the idle, the unsubmitted abort or a
    /// build failure proved nothing submitted names
    /// its contents, as the draw plan shells beside
    /// them spell; a planning shell returns where
    /// planning spent it whole, beside a refusal it
    /// named beside them. The surface, key and copy
    /// scratches beside them stand cleared between
    /// windows whole.
    guest_window_byte_shells: Vec<Vec<u8>>,
    guest_window_data_shells: Vec<Vec<(u64, u64)>>,
    guest_window_fill_shells: Vec<Vec<guest_pass::GuestWindowFill>>,
    guest_window_outer_shells:
        Vec<Vec<Vec<(super::retained::ColourKey, super::guest_window::FillCopy)>>>,
    guest_window_captured_shells:
        Vec<Vec<(super::retained::ColourKey, super::guest_window::FillCopy)>>,
    guest_window_addr_shells: Vec<Vec<u32>>,
    guest_window_placed_shells: Vec<Vec<(u64, u64, u32)>>,
    guest_window_surfaces: Vec<super::guest_window::FillSurface>,
    guest_window_surface_keys: Vec<super::retained::ColourKey>,
    guest_window_copies: Vec<super::guest_window::FillCopy>,
    guest_window_list_allocs: u64,
    guest_window_list_bytes: u64,
    guest_window_list_reused: u64,
    /// Retired guest host buffers awaiting a scene of
    /// the same exact shape, bucketed by that shape and
    /// capped by count and bytes per size class, each
    /// bucket a queue in return order so a repeated
    /// chain's scenes and draws meet their own buffers
    /// again whole.
    host_pool: HashMap<(u64, u32), std::collections::VecDeque<HostBuffer>>,
    host_pool_held: usize,
    host_pool_small_bytes: u64,
    host_pool_large_held: usize,
    host_pool_large_bytes: u64,
    host_pool_created: u64,
    host_pool_reused: u64,
    /// Standing and transient host maps taken, and the
    /// writes and reads served through a mapping: the
    /// maps stand at the creations where the standing
    /// map holds, however many writes follow.
    host_maps: std::cell::Cell<u64>,
    host_writes: std::cell::Cell<u64>,
    host_reads: std::cell::Cell<u64>,
    /// Pass body arenas taken whole, and their bytes:
    /// one a pass a chain in the steady shape, where
    /// every draw took its own uniform and geometry
    /// buffers before.
    guest_body_arenas: u64,
    guest_body_arena_bytes: u64,
    /// Bodies and clip blocks kept resident across
    /// chains whole, by allocation and by clip bytes,
    /// with the bodies and clips one chain placed in
    /// its arena remembered beside them for promotion
    /// at their next naming. Trimmed only at a chain
    /// or scene open, where no recorded or submitted
    /// work names what evicts.
    guest_body_resident:
        vitars_platform::fasthash::FxHashMap<(usize, u64), guest_record::ResidentBody>,
    guest_body_chunks: Vec<guest_record::ResidentChunk>,
    guest_body_chunk_next: u64,
    guest_clip_resident:
        vitars_platform::fasthash::FxHashMap<[u8; 112], guest_record::ResidentClip>,
    guest_body_seen:
        vitars_platform::fasthash::FxHashMap<(usize, u64), guest_record::SeenBody>,
    guest_clip_seen: vitars_platform::fasthash::FxHashMap<[u8; 112], u64>,
    guest_body_resident_bytes: u64,
    guest_body_seen_bytes: u64,
    guest_body_clock: u64,
    guest_body_resident_hits: u64,
    guest_body_resident_promoted: u64,
    guest_body_resident_evicted: u64,
    scenes_executed: u64,
    draws_executed: u64,
}

/// The API version the instance declares: the newest
/// this code uses that the loader offers, capped at
/// 1.3. Declaring the 1.0 floor hid every 1.1+ feature
/// query behind it - native shader float16 above all,
/// which guest fragment programs are mostly spelled
/// in - and declaring past the loader fails creation.
#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
fn declared_api_version(entry: &ash::Entry) -> u32 {
    // SAFETY: the entry points were just resolved from
    // the loaded library.
    unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .unwrap_or(vk::API_VERSION_1_0)
        .min(vk::API_VERSION_1_3)
}

#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
impl Recorder {
    /// Open on the device `device::select_device` judges
    /// best among the enumerated candidates. Headless: no
    /// surface, present joins when the swap wires it.
    /// Headless opening for tests inside the crate;
    /// production reaches the recorder through
    /// [`Recorder::open_android`].
    #[cfg(test)]
    pub(crate) fn open() -> Result<Self, RecorderError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|_| RecorderError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let loader_version = declared_api_version(&entry);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(
                    &vk::ApplicationInfo::default().api_version(loader_version),
                ),
                None,
            )
        }?;
        Self::open_on(entry, instance, loader_version, None, None)
    }

    /// Headless opening whose driver pipeline cache
    /// persists in `cache_dir`, for the persistence
    /// test; production reaches a cache directory
    /// through the Android opening whole.
    #[cfg(test)]
    pub(crate) fn open_with_cache_dir(
        cache_dir: &std::path::Path,
    ) -> Result<Self, RecorderError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|_| RecorderError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let loader_version = declared_api_version(&entry);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(
                    &vk::ApplicationInfo::default().api_version(loader_version),
                ),
                None,
            )
        }?;
        Self::open_on(entry, instance, loader_version, None, Some(cache_dir))
    }

    /// Persisted driver-cache bytes loaded at open;
    /// zero cold, rejected or without a directory.
    #[cfg(test)]
    pub(crate) fn driver_cache_loaded_bytes(&self) -> usize {
        self.driver_cache_store
            .borrow()
            .as_ref()
            .map_or(0, |store| store.loaded_bytes())
    }

    /// Open presenting on an Android native window.
    /// The window reference stays the
    /// caller's: Vulkan keeps its own reference while
    /// the surface lives, and the caller releases its
    /// reference after this drops. One queue draws and
    /// presents, chosen among the candidates that can
    /// do both from one family with the swapchain
    /// extension; a device that cannot is not opened
    /// for present at all.
    #[cfg(target_os = "android")]
    pub fn open_android(
        window: *mut std::ffi::c_void,
        width: u32,
        height: u32,
        cache_dir: &std::path::Path,
    ) -> Result<Self, RecorderError> {
        if window.is_null() {
            return Err(RecorderError::Present("native window pointer is null"));
        }
        let entry = unsafe { ash::Entry::load() }
            .map_err(|_| RecorderError::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        let extensions = [vk::KHR_SURFACE_NAME, vk::KHR_ANDROID_SURFACE_NAME];
        let loader_version = declared_api_version(&entry);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(
                        &vk::ApplicationInfo::default().api_version(loader_version),
                    )
                    .enabled_extension_names(&extensions.map(|name| name.as_ptr())),
                None,
            )
        }?;
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let android_loader = ash::khr::android_surface::Instance::new(&entry, &instance);
        let create_info =
            vk::AndroidSurfaceCreateInfoKHR::default().window(window.cast::<vk::ANativeWindow>());
        // SAFETY: window is the caller's live
        // ANativeWindow reference, and create_info
        // outlives the call.
        let surface = match unsafe { android_loader.create_android_surface(&create_info, None) } {
            Ok(surface) => surface,
            Err(why) => {
                unsafe { instance.destroy_instance(None) };
                return Err(why.into());
            }
        };
        // The surface is destroyed inside on every
        // error path, before the instance can drop.
        let cache_dir = (!cache_dir.as_os_str().is_empty()).then_some(cache_dir);
        let mut recorder =
            Self::open_on(entry, instance, loader_version, Some((surface_loader.clone(), surface)), cache_dir)?;
        recorder.attach_present(surface_loader, surface, width, height)?;
        Ok(recorder)
    }

    fn open_on(
        entry: ash::Entry,
        instance: ash::Instance,
        loader_version: u32,
        surface: Option<(ash::khr::surface::Instance, vk::SurfaceKHR)>,
        cache_dir: Option<&std::path::Path>,
    ) -> Result<Self, RecorderError> {
        // Read every candidate as plain values; judgement
        // lives in `device`, creation reads its decision.
        let physicals = match unsafe { instance.enumerate_physical_devices() } {
            Ok(physicals) => physicals,
            Err(why) => {
                if let Some((loader, surface)) = &surface {
                    unsafe { loader.destroy_surface(*surface, None) };
                }
                unsafe { instance.destroy_instance(None) };
                return Err(why.into());
            }
        };
        let mut candidates = Vec::new();
        for physical in &physicals {
            let properties = unsafe { instance.get_physical_device_properties(*physical) };
            let features = unsafe { instance.get_physical_device_features(*physical) };
            let memory = unsafe { instance.get_physical_device_memory_properties(*physical) };
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(*physical) };
            let device_memory_bytes = memory.memory_heaps[..memory.memory_heap_count as usize]
                .iter()
                .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|heap| heap.size)
                .sum();
            // Present support is judged per family where
            // a surface stands; headless, no family
            // presents and selection is unchanged.
            let mut queues: Vec<QueueFamily> = Vec::new();
            for (index, family) in families.iter().enumerate() {
                let present = match &surface {
                    Some((loader, surface)) => match unsafe {
                        loader.get_physical_device_surface_support(
                            *physical,
                            index as u32,
                            *surface,
                        )
                    } {
                        Ok(present) => present,
                        Err(why) => {
                            unsafe { loader.destroy_surface(*surface, None) };
                            unsafe { instance.destroy_instance(None) };
                            return Err(why.into());
                        }
                    },
                    None => false,
                };
                queues.push(QueueFamily {
                    graphics: family.queue_flags.contains(vk::QueueFlags::GRAPHICS),
                    present,
                    queue_count: family.queue_count,
                    timestamp_valid_bits: family.timestamp_valid_bits,
                });
            }
            // The usable version is the lesser of what
            // the instance declared and what the device
            // offers: the 1.2 float16 promotion and the
            // SPIR-V 1.3 spelling only count where both
            // reach them.
            let effective_version = loader_version.min(properties.api_version);
            let extensions =
                unsafe { instance.enumerate_device_extension_properties(*physical) }
                    .unwrap_or_default();
            let offers = |name: &std::ffi::CStr| {
                extensions
                    .iter()
                    .any(|property| property.extension_name_as_c_str().unwrap_or(c"") == name)
            };
            let float16_extension_offered = offers(vk::KHR_SHADER_FLOAT16_INT8_NAME);
            let mirror_clamp_extension_offered =
                offers(vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME);
            // Mirror clamp, where the device offers it:
            // the guest address mode spells the exact
            // Vulkan mode, which is valid only with the
            // 1.2 feature enabled or its extension below
            // the promotion. The extension alone carries
            // the support below 1.2; at 1.2 the feature
            // struct answers.
            let sampler_mirror_clamp_to_edge = if effective_version >= vk::API_VERSION_1_2 {
                let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut features2 =
                    vk::PhysicalDeviceFeatures2::default().push_next(&mut vulkan12);
                // SAFETY: physical came from this
                // instance's enumeration, the instance
                // declared 1.2 or newer above, and
                // features2 with its chain outlives
                // the call.
                unsafe {
                    instance.get_physical_device_features2(*physical, &mut features2)
                };
                vulkan12.sampler_mirror_clamp_to_edge == vk::TRUE
            } else {
                mirror_clamp_extension_offered
            };
            // Native shader float16, where the device
            // offers it: guest fragment programs are
            // mostly f16, and without the feature every
            // f16 store narrows through portable bit
            // arithmetic inlined per store. The query
            // needs Vulkan 1.1; below 1.2 it also needs
            // its extension offered. The knob is the
            // proven chain's own arm back to the
            // portable narrowing.
            let float16_offered = effective_version >= vk::API_VERSION_1_1
                && (effective_version >= vk::API_VERSION_1_2 || float16_extension_offered)
                && {
                    let mut float16 =
                        vk::PhysicalDeviceShaderFloat16Int8Features::default();
                    let mut features2 = vk::PhysicalDeviceFeatures2::default()
                        .push_next(&mut float16);
                    // SAFETY: physical came from this
                    // instance's enumeration, the instance
                    // declared 1.1 or newer above, and
                    // features2 with its chain outlives
                    // the call.
                    unsafe {
                        instance.get_physical_device_features2(*physical, &mut features2)
                    };
                    float16.shader_float16 == vk::TRUE
                };
            let shader_float16 = float16_offered
                && vitars_platform::knobs::var("VITARS_GXP_NATIVE_F16")
                    .map(|value| value.trim() != "0")
                    .unwrap_or(true);
            if surface.is_some() {
                // One queue draws and presents, and the
                // swapchain extension is part of
                // selection: a candidate without either
                // cannot shadow one with both.
                let shared = queues
                    .iter()
                    .any(|family| family.graphics && family.present && family.queue_count > 0);
                if !shared || !offers(vk::KHR_SWAPCHAIN_NAME) {
                    for family in &mut queues {
                        family.graphics = false;
                    }
                }
            }
            candidates.push(Candidate {
                kind: match properties.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
                    vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
                    _ => DeviceKind::Other,
                },
                api_version: (
                    vk::api_version_major(effective_version),
                    vk::api_version_minor(effective_version),
                ),
                queues,
                features: FeatureBits {
                    dual_source_blend: features.dual_src_blend != 0,
                    shader_float16,
                    depth_clamp: features.depth_clamp != 0,
                    sample_rate_shading: features.sample_rate_shading != 0,
                    sampler_anisotropy: features.sampler_anisotropy != 0,
                    sampler_mirror_clamp_to_edge,
                    full_draw_index_uint32: features.full_draw_index_uint32 != 0,
                },
                float16_extension_offered,
                mirror_clamp_extension_offered,
                limits: DeviceLimits {
                    max_sampler_anisotropy: properties.limits.max_sampler_anisotropy,
                    max_image_dimension_2d: properties.limits.max_image_dimension2_d,
                },
                device_memory_bytes,
            });
        }
        let Some(decision) = select_device(&candidates) else {
            if let Some((loader, surface)) = &surface {
                unsafe { loader.destroy_surface(*surface, None) };
            }
            unsafe { instance.destroy_instance(None) };
            return Err(if surface.is_some() {
                RecorderError::Present("no device can draw and present from one queue")
            } else {
                RecorderError::NoDevice
            });
        };
        let physical = physicals[decision.candidate_index];
        let limits = unsafe { instance.get_physical_device_properties(physical) }.limits;
        let count_mask = |flags: vk::SampleCountFlags| {
            let mut mask = 0;
            for (flag, count) in [
                (vk::SampleCountFlags::TYPE_1, 1),
                (vk::SampleCountFlags::TYPE_2, 2),
                (vk::SampleCountFlags::TYPE_4, 4),
            ] {
                if flags.contains(flag) {
                    mask |= 1 << count;
                }
            }
            mask
        };
        let framebuffer_counts = (
            count_mask(limits.framebuffer_color_sample_counts),
            count_mask(limits.framebuffer_depth_sample_counts),
            count_mask(limits.framebuffer_stencil_sample_counts),
        );
        let input_attachment_limits = (
            limits.max_per_stage_descriptor_input_attachments,
            limits.max_descriptor_set_input_attachments,
        );
        let window_limits = WindowLimits {
            max_uniform_range: u64::from(limits.max_uniform_buffer_range),
            max_storage_range: u64::from(limits.max_storage_buffer_range),
            per_stage_storage: limits.max_per_stage_descriptor_storage_buffers,
            set_storage: limits.max_descriptor_set_storage_buffers,
        };
        let max_image_dimension_2d = candidates[decision.candidate_index]
            .limits
            .max_image_dimension_2d;
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        let enabled = decision.features;
        let features = vk::PhysicalDeviceFeatures::default()
            .dual_src_blend(enabled.dual_source_blend)
            .depth_clamp(enabled.depth_clamp)
            .sample_rate_shading(enabled.sample_rate_shading)
            .sampler_anisotropy(enabled.sampler_anisotropy > 1.0)
            .full_draw_index_uint32(enabled.full_draw_index_uint32);
        let priorities = [1.0f32];
        let family = decision.queues.graphics_family as u32;
        let mut device_extensions: Vec<*const std::ffi::c_char> = if surface.is_some() {
            vec![vk::KHR_SWAPCHAIN_NAME.as_ptr()]
        } else {
            Vec::new()
        };
        if enabled.shader_float16_extension {
            device_extensions.push(vk::KHR_SHADER_FLOAT16_INT8_NAME.as_ptr());
        }
        if enabled.sampler_mirror_clamp_to_edge_extension {
            device_extensions.push(vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME.as_ptr());
        }
        let mut float16_features = vk::PhysicalDeviceShaderFloat16Int8Features::default()
            .shader_float16(enabled.shader_float16);
        let mut vulkan12_features = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(enabled.sampler_mirror_clamp_to_edge)
            .shader_float16(enabled.shader_float16);
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&device_extensions)
            .enabled_features(&features);
        // The 1.2 feature struct chains only at the
        // promotion; below it the extension enabled
        // above carries mirror clamp whole. Where the
        // 1.2 struct stands it carries float16 too: the
        // promoted struct beside it is invalid, so the
        // separate struct chains only without it.
        let vulkan12_chained = enabled.sampler_mirror_clamp_to_edge
            && !enabled.sampler_mirror_clamp_to_edge_extension;
        if enabled.shader_float16 && !vulkan12_chained {
            create_info = create_info.push_next(&mut float16_features);
        }
        if vulkan12_chained {
            create_info = create_info.push_next(&mut vulkan12_features);
        }
        let device = match unsafe { instance.create_device(physical, &create_info, None) } {
            Ok(device) => device,
            Err(why) => {
                if let Some((loader, surface)) = &surface {
                    unsafe { loader.destroy_surface(*surface, None) };
                }
                unsafe { instance.destroy_instance(None) };
                return Err(why.into());
            }
        };
        let queue = unsafe { device.get_device_queue(family, 0) };

        // From here a failure must not leak the device; the
        // builder below destroys what it made on the way out.
        match Self::build(
            entry,
            instance.clone(),
            physical,
            framebuffer_counts,
            input_attachment_limits,
            window_limits,
            device.clone(),
            queue,
            decision,
            max_image_dimension_2d,
            memory,
            family,
            cache_dir,
        ) {
            Ok(recorder) => Ok(recorder),
            Err(why) => {
                // Partial objects die with the device; the
                // instance outlives it by one call.
                unsafe {
                    device.destroy_device(None);
                    if let Some((loader, surface)) = &surface {
                        loader.destroy_surface(*surface, None);
                    }
                    instance.destroy_instance(None);
                }
                Err(why)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        entry: ash::Entry,
        instance: ash::Instance,
        physical: vk::PhysicalDevice,
        framebuffer_counts: (u32, u32, u32),
        input_attachment_limits: (u32, u32),
        window_limits: WindowLimits,
        device: ash::Device,
        queue: vk::Queue,
        decision: DeviceDecision,
        max_image_dimension_2d: u32,
        memory: vk::PhysicalDeviceMemoryProperties,
        family: u32,
        cache_dir: Option<&std::path::Path>,
    ) -> Result<Self, RecorderError> {
        if decision.features.dual_source_blend {
            // The linker's dual-source plan gate, raised
            // before any draw is classified, as the proven
            // device opening raises it: extraction and the
            // guest plan judge the lowering from it.
            vitars_shader::module::set_dual_source_blend(true);
        }
        // The f16 narrowing arm, set before any program
        // is linked on this device: the link memo keys
        // on the arm through the emission epoch, so a
        // module linked for the other arm is never
        // served here. Set either way, so falling back
        // to a device without the feature cannot inherit
        // this one's arm.
        vitars_shader::wgsl::set_native_f16(decision.features.shader_float16);
        tracing::info!(
            target: "vitars::gxm",
            "gxm vulkan: refounded shader float16 {}",
            if decision.features.shader_float16 {
                "ON (native f16 narrowing)"
            } else {
                "OFF (portable narrowing)"
            }
        );
        // The driver cache stands before the first
        // pipeline this recorder creates, loaded from
        // the cache directory where one stands, so no
        // creation compiles outside it.
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let (driver_pipeline_cache, driver_cache_store) = create_driver_cache(
            &device,
            (
                properties.vendor_id,
                properties.device_id,
                properties.pipeline_cache_uuid,
            ),
            cache_dir,
        );
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(family);
        let prerender_pool = unsafe { device.create_command_pool(&pool_info, None) }?;
        let render_pool = unsafe { device.create_command_pool(&pool_info, None) }?;
        let allocate = |pool: vk::CommandPool| unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        };
        let prerender = allocate(prerender_pool)?[0];
        let render = allocate(render_pool)?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let render_pass = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[vk::AttachmentDescription::default()
                        .format(FORMAT)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)])
                    .subpasses(&[vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&[vk::AttachmentReference {
                            attachment: 0,
                            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        }])]),
                None,
            )
        }?;

        let textured_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::FRAGMENT),
                ]),
                None,
            )
        }?;
        let solid_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
        }?;
        let textured_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[textured_set_layout]),
                None,
            )
        }?;
        let solid_pipeline = Self::pipeline(
            &device,
            driver_pipeline_cache,
            render_pass,
            solid_layout,
            SOLID_VERTEX,
            SOLID_FRAGMENT,
        )?;
        let textured_pipeline = Self::pipeline(
            &device,
            driver_pipeline_cache,
            render_pass,
            textured_layout,
            TEXTURED_VERTEX,
            TEXTURED_FRAGMENT,
        )?;
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(MAX_TEXTURED_DRAWS)
                    .pool_sizes(&[
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::SAMPLED_IMAGE,
                            descriptor_count: MAX_TEXTURED_DRAWS,
                        },
                        vk::DescriptorPoolSize {
                            ty: vk::DescriptorType::SAMPLER,
                            descriptor_count: MAX_TEXTURED_DRAWS,
                        },
                    ]),
                None,
            )
        }?;
        let sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }?;

        let limits = unsafe { instance.get_physical_device_properties(physical) }.limits;
        // The single-allocation size, where maintenance3
        // stands in core at effective 1.1: below it no
        // size stands spelled and the heap judgement at
        // the allocate site answers alone, so the size
        // stands unbounded here rather than guessed. A
        // size spelling zero stands unadvertised the
        // same way, never a refusal of every allocation.
        let alloc_size_max = if decision.features.spirv_1_3 {
            let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut properties2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut maintenance3);
            // SAFETY: physical came from this instance's
            // enumeration, the instance declared 1.1 or
            // newer where spirv_1_3 stands, and
            // properties2 with its chain outlives the
            // call.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties2) };
            match maintenance3.max_memory_allocation_size {
                0 => u64::MAX,
                size => size,
            }
        } else {
            u64::MAX
        };
        let extraction_device =
            extraction_device(&instance, physical, limits, framebuffer_counts, decision);
        Ok(Self {
            _entry: entry,
            instance,
            physical,
            framebuffer_counts,
            input_attachment_limits,
            window_limits,
            uniform_limits: UniformLimits {
                max_uniform_range: u64::from(limits.max_uniform_buffer_range),
                min_uniform_align: limits.min_uniform_buffer_offset_alignment,
                min_storage_align: limits.min_storage_buffer_offset_alignment,
            },
            vertex_limits: VertexLimits {
                max_attributes: limits.max_vertex_input_attributes,
                max_binding_stride: limits.max_vertex_input_binding_stride,
                max_attribute_offset: limits.max_vertex_input_attribute_offset,
                max_draw_indexed_index_value: limits.max_draw_indexed_index_value,
            },
            sampler_limits: (
                limits.max_per_stage_descriptor_samplers,
                limits.max_per_stage_descriptor_sampled_images,
                limits.max_descriptor_set_samplers,
                limits.max_descriptor_set_sampled_images,
            ),
            dynamic_limits: (
                limits.max_descriptor_set_uniform_buffers_dynamic,
                limits.max_descriptor_set_storage_buffers_dynamic,
            ),
            alloc_max: limits.max_memory_allocation_count,
            alloc_live: std::cell::Cell::new(0),
            alloc_peak: std::cell::Cell::new(0),
            alloc_trimmed: std::cell::Cell::new(0),
            alloc_refused: std::cell::Cell::new(0),
            alloc_size_max,
            alloc_size_refused: std::cell::Cell::new(0),
            alloc_heap_live: std::cell::RefCell::new([0; 16]),
            alloc_standing: std::cell::RefCell::new(HashMap::new()),
            alloc_heap_peak_permille: std::cell::Cell::new(0),
            alloc_heap_refused: std::cell::Cell::new(0),
            dest_sampled_checked: std::cell::Cell::new(0),
            device_format_queries: std::cell::Cell::new(0),
            format_features: std::cell::RefCell::new(HashMap::new()),
            image_sample_flags: std::cell::RefCell::new(HashMap::new()),
            compute_group_max: [
                limits.max_compute_work_group_count[0],
                limits.max_compute_work_group_count[1],
            ],
            patch_dispatch_checked: std::cell::Cell::new(0),
            storage_range: u64::from(limits.max_storage_buffer_range),
            patch_storage_checked: std::cell::Cell::new(0),
            framebuffer_max: [
                limits.max_framebuffer_width,
                limits.max_framebuffer_height,
                limits.max_framebuffer_layers,
            ],
            framebuffer_checked: std::cell::Cell::new(0),
            indexed_index_checked: std::cell::Cell::new(0),
            extraction_device,
            device,
            driver_pipeline_cache,
            driver_cache_store: std::cell::RefCell::new(driver_cache_store),
            pipelines_created: std::cell::Cell::new(2),
            queue,
            decision,
            max_image_dimension_2d,
            max_image_dimension_cube: limits.max_image_dimension_cube,
            max_image_array_layers: limits.max_image_array_layers,
            memory,
            prerender_pool,
            render_pool,
            prerender,
            render,
            fence,
            render_pass,
            solid_layout,
            solid_pipeline,
            textured_set_layout,
            textured_layout,
            textured_pipeline,
            descriptor_pool,
            sampler,
            target: None,
            guest_surfaces: guest_surface::GuestSurfaceStore::default(),
            guest_passes: Vec::new(),
            vertex_buffer: vk::Buffer::null(),
            vertex_memory: vk::DeviceMemory::null(),
            vertex_capacity: 0,
            vertex_mapped: 0,
            scene: SceneRecorder::new(),
            guest_pipelines: Vec::new(),
            guest_pipeline_index: vitars_platform::fasthash::FxHashMap::default(),
            guest_layouts: Vec::new(),
            guest_pipeline_clock: 0,
            guest_pipeline_hits: 0,
            guest_pipeline_misses: 0,
            guest_pipeline_scanned: 0,
            guest_pipeline_evicted: 0,
            guest_pipeline_attr_allocs: 0,
            guest_pipeline_attr_bytes: 0,
            guest_pipeline_attr_shared: 0,
            guest_sample_shaded_draws: 0,
            guest_resolve_draws: 0,
            guest_image_use_answers: Vec::new(),
            guest_format_use_checked: 0,
            guest_viewport_checked: 0,
            whole_viewport_checked: 0,
            guest_textures: Vec::new(),
            guest_texture_graveyard: Vec::new(),
            guest_texture_places: [None; guest_record::GUEST_TEXTURE_PLACES],
            guest_texture_bytes: 0,
            guest_texture_epoch: 0,
            guest_texture_clock: 0,
            guest_texture_hits: 0,
            guest_texture_misses: 0,
            guest_texture_uploads: 0,
            guest_texture_evicted: 0,
            guest_texture_invalidated: 0,
            guest_texture_servings: 0,
            guest_texture_serving_dedup: 0,
            guest_texture_staged: 0,
            guest_texture_scanned: 0,
            guest_serving_pool: Vec::new(),
            guest_serving_graveyard: Vec::new(),
            guest_texture_image_pool: Vec::new(),
            guest_texture_image_shapes: Vec::new(),
            guest_texture_image_created: 0,
            guest_texture_image_reused: 0,
            guest_aux_framebuffers: Vec::new(),
            guest_aux_framebuffer_created: 0,
            guest_aux_framebuffer_reused: 0,
            guest_serving_hits: 0,
            guest_serving_evicted: 0,
            guest_serving_scanned: 0,
            guest_barriers: std::cell::Cell::new(0),
            guest_attachment_passes: 0,
            guest_bind_skips: std::cell::Cell::new(0),
            guest_aux_counts: std::cell::Cell::new([0; guest_surface_aux::AuxCount::COUNT]),
            guest_build_total: std::time::Duration::ZERO,
            guest_record_pass_total: std::time::Duration::ZERO,
            guest_timestamp_pool: vk::QueryPool::null(),
            guest_timestamp_buffers: None,
            guest_timestamp_valid_bits: 0,
            guest_timestamp_period_ns: 0.0,
            guest_gpu_ms_total: 0.0,
            guest_samplers: Vec::new(),
            present: None,
            present_quad: None,
            present_offscreen: None,
            present_resolved: None,
            present_command: None,
            guest_flight: false,
            guest_chain_open: false,
            guest_submissions: 0,
            guest_pair_pool: Vec::new(),
            guest_desc_pools: Vec::new(),
            guest_desc_pools_created: 0,
            guest_desc_pools_reused: 0,
            guest_desc_set_allocs: 0,
            guest_desc_set_updates: 0,
            guest_desc_sets: Vec::new(),
            guest_desc_sets_reused: 0,
            guest_desc_sets_allocated: 0,
            guest_desc_writes: Default::default(),
            guest_desc_write_allocs: 0,
            guest_desc_write_bytes: 0,
            guest_desc_write_reused: 0,
            guest_desc_writes_desired: 0,
            guest_desc_writes_written: 0,
            guest_desc_writes_skipped: 0,
            guest_desc_identity_next: 0,
            guest_object_buffer_shells: Vec::new(),
            guest_object_texture_shells: Vec::new(),
            guest_objects_shells: Vec::new(),
            guest_object_allocs: 0,
            guest_object_bytes: 0,
            guest_object_reused: 0,
            guest_pipeline_shells: Vec::new(),
            guest_pass_list_allocs: 0,
            guest_pass_list_bytes: 0,
            guest_pass_list_reused: 0,
            guest_patch_entry_scratch: Vec::new(),
            guest_patch_entry_allocs: 0,
            guest_patch_entry_bytes: 0,
            guest_patch_entry_reused: 0,
            guest_crop_shells: Vec::new(),
            guest_view_shells: Vec::new(),
            guest_patch_group_shells: Vec::new(),
            guest_byte_group_shells: Vec::new(),
            guest_inner_list_allocs: 0,
            guest_inner_list_bytes: 0,
            guest_inner_list_reused: 0,
            guest_plan_crop_shells: Vec::new(),
            guest_plan_group_shells: Vec::new(),
            guest_plan_injection_shells: Vec::new(),
            guest_plan_segment_shells: Vec::new(),
            guest_texture_plan_shells: Vec::new(),
            guest_sampler_list_allocs: 0,
            guest_sampler_list_bytes: 0,
            guest_sampler_list_reused: 0,
            guest_plan_list_allocs: 0,
            guest_plan_list_bytes: 0,
            guest_plan_list_reused: 0,
            guest_plan_copy_shells: Vec::new(),
            guest_serving_crop_shells: Vec::new(),
            guest_serving_group_shells: Vec::new(),
            guest_serving_injection_shells: Vec::new(),
            guest_serving_segment_shells: Vec::new(),
            guest_serving_texel_shells: Vec::new(),
            guest_serving_colour_shells: Vec::new(),
            guest_serving_depth_shells: Vec::new(),
            guest_serving_plan_allocs: 0,
            guest_serving_plan_bytes: 0,
            guest_serving_plan_reused: 0,
            guest_row_cover_scratch: super::retained::RowCoverScratch::default(),
            guest_row_cover_allocs: 0,
            guest_row_cover_bytes: 0,
            guest_row_cover_reused: 0,
            guest_texel_shells: Vec::new(),
            guest_texel_allocs: 0,
            guest_texel_bytes: 0,
            guest_texel_reused: 0,
            guest_judgement_shells: Vec::new(),
            guest_answer_shells: Vec::new(),
            guest_dual_shells: Vec::new(),
            guest_written_shells: Vec::new(),
            guest_scene_list_allocs: 0,
            guest_scene_list_bytes: 0,
            guest_scene_list_reused: 0,
            guest_window_byte_shells: Vec::new(),
            guest_window_data_shells: Vec::new(),
            guest_window_fill_shells: Vec::new(),
            guest_window_outer_shells: Vec::new(),
            guest_window_captured_shells: Vec::new(),
            guest_window_addr_shells: Vec::new(),
            guest_window_placed_shells: Vec::new(),
            guest_window_surfaces: Vec::new(),
            guest_window_surface_keys: Vec::new(),
            guest_window_copies: Vec::new(),
            guest_window_list_allocs: 0,
            guest_window_list_bytes: 0,
            guest_window_list_reused: 0,
            host_pool: HashMap::new(),
            host_pool_held: 0,
            host_pool_small_bytes: 0,
            host_pool_large_held: 0,
            host_pool_large_bytes: 0,
            host_pool_created: 0,
            host_pool_reused: 0,
            host_maps: std::cell::Cell::new(0),
            host_writes: std::cell::Cell::new(0),
            host_reads: std::cell::Cell::new(0),
            guest_body_arenas: 0,
            guest_body_arena_bytes: 0,
            guest_body_resident: Default::default(),
            guest_body_chunks: Vec::new(),
            guest_body_chunk_next: 0,
            guest_clip_resident: Default::default(),
            guest_body_seen: Default::default(),
            guest_clip_seen: Default::default(),
            guest_body_resident_bytes: 0,
            guest_body_seen_bytes: 0,
            guest_body_clock: 0,
            guest_body_resident_hits: 0,
            guest_body_resident_promoted: 0,
            guest_body_resident_evicted: 0,
            scenes_executed: 0,
            draws_executed: 0,
        })
    }

    fn pipeline(
        device: &ash::Device,
        cache: vk::PipelineCache,
        render_pass: vk::RenderPass,
        layout: vk::PipelineLayout,
        vertex_wgsl: &str,
        fragment_wgsl: &str,
    ) -> Result<vk::Pipeline, RecorderError> {
        let mut modules = Vec::new();
        for (wgsl, stage, entry) in [
            (vertex_wgsl, naga::ShaderStage::Vertex, "vs"),
            (fragment_wgsl, naga::ShaderStage::Fragment, "fs"),
        ] {
            let words = spirv(wgsl, stage, entry)?;
            modules.push(unsafe {
                device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }?);
        }
        let bindings = [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(VERTEX_BYTES as u32)
            .input_rate(vk::VertexInputRate::VERTEX)];
        let attributes = [
            vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(8),
        ];
        let (vs_name, fs_name) = (c"vs", c"fs");
        let created = unsafe {
            device.create_graphics_pipelines(
                cache,
                &[vk::GraphicsPipelineCreateInfo::default()
                    .stages(&[
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::VERTEX)
                            .module(modules[0])
                            .name(vs_name),
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::FRAGMENT)
                            .module(modules[1])
                            .name(fs_name),
                    ])
                    .vertex_input_state(
                        &vk::PipelineVertexInputStateCreateInfo::default()
                            .vertex_binding_descriptions(&bindings)
                            .vertex_attribute_descriptions(&attributes),
                    )
                    .input_assembly_state(
                        &vk::PipelineInputAssemblyStateCreateInfo::default()
                            .topology(vk::PrimitiveTopology::TRIANGLE_LIST),
                    )
                    .viewport_state(
                        &vk::PipelineViewportStateCreateInfo::default()
                            .viewport_count(1)
                            .scissor_count(1),
                    )
                    .dynamic_state(
                        &vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
                            vk::DynamicState::VIEWPORT,
                            vk::DynamicState::SCISSOR,
                        ]),
                    )
                    .rasterization_state(
                        &vk::PipelineRasterizationStateCreateInfo::default()
                            .polygon_mode(vk::PolygonMode::FILL)
                            .cull_mode(vk::CullModeFlags::NONE)
                            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                            .line_width(1.0),
                    )
                    .multisample_state(
                        &vk::PipelineMultisampleStateCreateInfo::default()
                            .rasterization_samples(vk::SampleCountFlags::TYPE_1),
                    )
                    .color_blend_state(
                        &vk::PipelineColorBlendStateCreateInfo::default()
                            .attachments(&[vk::PipelineColorBlendAttachmentState::default()
                                .color_write_mask(vk::ColorComponentFlags::RGBA)]),
                    )
                    .layout(layout)
                    .render_pass(render_pass)],
                None,
            )
        };
        for module in modules {
            unsafe { device.destroy_shader_module(module, None) };
        }
        match created {
            Ok(pipelines) => Ok(pipelines[0]),
            Err((pipelines, why)) => {
                for pipeline in pipelines {
                    if pipeline != vk::Pipeline::null() {
                        unsafe { device.destroy_pipeline(pipeline, None) };
                    }
                }
                Err(why.into())
            }
        }
    }

    /// The opening judgement this recorder executes under.
    pub fn decision(&self) -> DeviceDecision {
        self.decision
    }

    /// One pipeline created through the driver cache:
    /// counted whole, and the persisted cache saves
    /// where the cadence earns it, so a loading burst
    /// of guest compiles reaches disk before a kill
    /// can lose it.
    pub(super) fn note_pipeline_created(&self) {
        let created = self.pipelines_created.get() + 1;
        self.pipelines_created.set(created);
        if let Some(store) = &mut *self.driver_cache_store.borrow_mut() {
            store.save_if_due(&self.device, self.driver_pipeline_cache, created);
        }
    }

    /// The device answers fact extraction judges a
    /// guest scene against, as plain values.
    pub(crate) fn extraction_device(&self) -> ExtractionDevice {
        self.extraction_device
    }

    /// The judged device limit plans spell against.
    pub fn max_image_dimension_2d(&self) -> u32 {
        self.max_image_dimension_2d
    }

    /// The judged texture limits the descriptor
    /// judgement spells against, cube extent and array
    /// layers included, read once at opening.
    pub(crate) fn texture_limits(&self) -> TextureLimits {
        TextureLimits {
            max_dimension_2d: self.max_image_dimension_2d,
            max_dimension_cube: self.max_image_dimension_cube,
            max_array_layers: self.max_image_array_layers,
        }
    }

    /// What one upload format's optimal tiling carries
    /// on this device, as the plain values the texture
    /// judgement reads.
    pub(crate) fn upload_format_features(&self, format: UploadFormat) -> FormatFeatures {
        let flags = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical, vk_upload_format(format))
        }
        .optimal_tiling_features;
        FormatFeatures {
            sampled: flags.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            colour_attachment: flags.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
            transfer_src: flags.contains(vk::FormatFeatureFlags::TRANSFER_SRC),
            transfer_dst: flags.contains(vk::FormatFeatureFlags::TRANSFER_DST),
            filter_linear: flags.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            blit_src: flags.contains(vk::FormatFeatureFlags::BLIT_SRC),
            blit_dst: flags.contains(vk::FormatFeatureFlags::BLIT_DST),
        }
    }

    /// Whether this device's image answer carries one
    /// upload shape whole: extent, levels and layers
    /// at exactly the usage its spelling creates the
    /// image with, a gamma image standing mutable as
    /// its creation spells it.
    pub(crate) fn upload_image_fits(
        &self,
        format: UploadFormat,
        width: u32,
        height: u32,
        levels: u32,
        image_use: ImageUse,
        layers: u32,
        cube: bool,
    ) -> bool {
        let properties = unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.physical,
                vk_upload_format(format),
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                vk_image_use(image_use),
                (if cube {
                    vk::ImageCreateFlags::CUBE_COMPATIBLE
                } else {
                    vk::ImageCreateFlags::empty()
                }) | if format == UploadFormat::Rgba8Srgb {
                    vk::ImageCreateFlags::MUTABLE_FORMAT
                } else {
                    vk::ImageCreateFlags::empty()
                },
            )
        };
        properties.is_ok_and(|properties| {
            width <= properties.max_extent.width
                && height <= properties.max_extent.height
                && levels <= properties.max_mip_levels
                && properties.max_array_layers >= layers
        })
    }

    /// Judge one image whole at the exact usage
    /// and creation flags it stands created with,
    /// before creation or pooled reuse: every usage
    /// bit's format feature beside the image answer's
    /// extent, levels, layers and sample count at that
    /// same spelling, refusing named where the device
    /// carries any of it short rather than creating an
    /// image a strict driver refuses or reads wrong.
    /// The answer caches by spelling whole, so a shape
    /// a scene recreates judges from the standing
    /// answer, never a fresh driver query.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn judge_image_use(
        &mut self,
        format: vk::Format,
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
        samples: u32,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
    ) -> Result<(), RecorderError> {
        let answer = match self
            .guest_image_use_answers
            .iter()
            .find(|(held_format, held_usage, held_flags, _)| {
                *held_format == format && *held_usage == usage && *held_flags == flags
            }) {
            Some((_, _, _, answer)) => *answer,
            None => {
                let features = unsafe {
                    self.instance
                        .get_physical_device_format_properties(self.physical, format)
                }
                .optimal_tiling_features;
                let answer = unsafe {
                    self.instance.get_physical_device_image_format_properties(
                        self.physical,
                        format,
                        vk::ImageType::TYPE_2D,
                        vk::ImageTiling::OPTIMAL,
                        usage,
                        flags,
                    )
                }
                .ok()
                .map(|properties| (features, properties));
                self.guest_image_use_answers
                    .push((format, usage, flags, answer));
                answer
            }
        };
        // Every usage bit names its format feature
        // whole; an input attachment names none of its
        // own and stands on the image answer beside
        // the attachment use it rides with, and a
        // transient attachment likewise.
        let wanted = [
            (
                vk::ImageUsageFlags::SAMPLED,
                vk::FormatFeatureFlags::SAMPLED_IMAGE,
                "sampled",
            ),
            (
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
                vk::FormatFeatureFlags::COLOR_ATTACHMENT,
                "colour_attachment",
            ),
            (
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
                "depth_stencil_attachment",
            ),
            (
                vk::ImageUsageFlags::TRANSFER_SRC,
                vk::FormatFeatureFlags::TRANSFER_SRC,
                "transfer_src",
            ),
            (
                vk::ImageUsageFlags::TRANSFER_DST,
                vk::FormatFeatureFlags::TRANSFER_DST,
                "transfer_dst",
            ),
            (
                vk::ImageUsageFlags::STORAGE,
                vk::FormatFeatureFlags::STORAGE_IMAGE,
                "storage",
            ),
        ];
        let missing_any = wanted.iter().any(|(use_bit, feature, _)| {
            usage.contains(*use_bit)
                && answer.is_none_or(|(features, _)| !features.contains(*feature))
        });
        let fits = answer.is_some_and(|(_, properties)| {
            width <= properties.max_extent.width
                && height <= properties.max_extent.height
                && levels.max(1) <= properties.max_mip_levels
                && layers.max(1) <= properties.max_array_layers
                && properties
                    .sample_counts
                    .contains(vk::SampleCountFlags::from_raw(
                        super::msaa::sample_flag_word(samples),
                    ))
        });
        if missing_any || !fits {
            let missing: Vec<&str> = wanted
                .iter()
                .filter(|(use_bit, feature, _)| {
                    usage.contains(*use_bit)
                        && answer.is_none_or(|(features, _)| !features.contains(*feature))
                })
                .map(|(_, _, name)| *name)
                .collect();
            return Err(RecorderError::Refused(PlanRefusal::GuestShape(format!(
                "record.image_format_use;format={};usage={};flags={};extent={}x{};levels={};layers={};samples={};missing=[{}];image_answer={}",
                format.as_raw(),
                usage.as_raw(),
                flags.as_raw(),
                width,
                height,
                levels,
                layers,
                samples,
                missing.join(","),
                u8::from(answer.is_some()),
            ))));
        }
        self.guest_format_use_checked += 1;
        Ok(())
    }

    /// Images judged whole at their exact usage, for
    /// the summary line.
    pub(crate) fn guest_format_use_checked(&self) -> u64 {
        self.guest_format_use_checked
    }

    /// One draw's viewport stood judged whole against
    /// the opened device's limits at its recorded
    /// scale, as planning spells it.
    pub(crate) fn note_viewport_checked(&mut self) {
        self.guest_viewport_checked += 1;
    }

    /// Draw viewports judged whole, for the summary
    /// line.
    pub(crate) fn guest_viewport_checked(&self) -> u64 {
        self.guest_viewport_checked
    }

    /// Judge one whole-extent viewport whole against
    /// the opened device's viewport limits before the
    /// pass recording it stands: the auxiliary passes
    /// and the present quad rasterise at their
    /// destination extent entire, so a destination past
    /// the device's viewport dimensions or its bounds
    /// range refuses by name here instead of recording
    /// a viewport no device spells, however narrow
    /// every guest draw's own rectangle stood.
    pub(crate) fn judge_whole_viewport(
        &mut self,
        site: &str,
        width: u32,
        height: u32,
    ) -> Result<(), RecorderError> {
        let limits = self.extraction_device.viewport_limits;
        if !limits.carries_extent(width, height) {
            return Err(RecorderError::Refused(PlanRefusal::GuestShape(format!(
                "{site}.viewport;extent={width}x{height};max={}x{};bounds={}..{}",
                limits.max_width, limits.max_height, limits.bounds_min, limits.bounds_max
            ))));
        }
        self.whole_viewport_checked += 1;
        Ok(())
    }

    /// Whole-extent viewports judged whole, for the
    /// summary line.
    pub(crate) fn whole_viewport_checked(&self) -> u64 {
        self.whole_viewport_checked
    }

    /// Whether one framebuffer extent stands inside
    /// the opened device's framebuffer limits whole,
    /// as a caller choosing between spellings reads it
    /// before either stands.
    pub(crate) fn framebuffer_carries(&self, width: u32, height: u32) -> bool {
        framebuffer_stands(width, height, 1, self.framebuffer_max)
    }

    /// Judge one framebuffer extent whole against the
    /// opened device's framebuffer limits before the
    /// framebuffer stands: a conversion destination or
    /// a display extent can stand inside the image and
    /// viewport limits beside a framebuffer extent
    /// past these, and recording it would spell a
    /// framebuffer no such device carries.
    pub(crate) fn judge_framebuffer(
        &self,
        site: &str,
        width: u32,
        height: u32,
        layers: u32,
    ) -> Result<(), RecorderError> {
        if !framebuffer_stands(width, height, layers, self.framebuffer_max) {
            return Err(RecorderError::Refused(PlanRefusal::GuestShape(format!(
                "{site}.framebuffer;extent={width}x{height}x{layers};max={}x{}x{}",
                self.framebuffer_max[0], self.framebuffer_max[1], self.framebuffer_max[2]
            ))));
        }
        self.framebuffer_checked
            .set(self.framebuffer_checked.get() + 1);
        Ok(())
    }

    /// Framebuffer extents judged whole, for the
    /// summary line.
    pub(crate) fn framebuffer_checked(&self) -> u64 {
        self.framebuffer_checked.get()
    }

    /// The framebuffer limits the opened device
    /// spells, as the summary names them.
    pub(crate) fn framebuffer_max(&self) -> [u32; 3] {
        self.framebuffer_max
    }

    /// One draw's geometry stood judged whole against
    /// the opened device's indexed-index limit, as
    /// planning spells it.
    pub(crate) fn note_indexed_index_checked(&self) {
        self.indexed_index_checked
            .set(self.indexed_index_checked.get() + 1);
    }

    /// Draw geometries judged whole against that
    /// limit, for the summary line.
    pub(crate) fn indexed_index_checked(&self) -> u64 {
        self.indexed_index_checked.get()
    }

    /// Whether creation enabled the full 32-bit
    /// indexed-draw range, as the device judgement
    /// spelled it.
    pub(crate) fn full_draw_index_uint32(&self) -> bool {
        self.decision.features.full_draw_index_uint32
    }

    /// The compute workgroup count limits the opened
    /// device spells in x and y, as patch preparation
    /// judges its dispatch grid against them and the
    /// summary names them.
    pub(crate) fn compute_group_max(&self) -> [u32; 2] {
        self.compute_group_max
    }

    /// Patch dispatches judged whole against those
    /// limits, for the summary line.
    pub(crate) fn patch_dispatch_checked(&self) -> u64 {
        self.patch_dispatch_checked.get()
    }

    /// The storage buffer range the opened device
    /// spells, as patch preparation judges its scratch
    /// and entry ranges against it and the summary
    /// names it.
    pub(crate) fn storage_range(&self) -> u64 {
        self.storage_range
    }

    /// Patches whose storage ranges stood judged whole
    /// against that range, for the summary line.
    pub(crate) fn patch_storage_checked(&self) -> u64 {
        self.patch_storage_checked.get()
    }

    /// The viewport limits the opened device spells,
    /// as present judgement reads them beside the
    /// image limit it already judges against.
    pub(crate) fn viewport_limits(&self) -> super::transform::ViewportLimits {
        self.extraction_device.viewport_limits
    }

    /// The anisotropy ceiling creation enabled, floored
    /// at the single sample every sampler may spell.
    pub(crate) fn anisotropy_ceiling(&self) -> f32 {
        self.decision.features.sampler_anisotropy.max(1.0)
    }

    pub fn scenes_executed(&self) -> u64 {
        self.scenes_executed
    }

    pub fn draws_executed(&self) -> u64 {
        self.draws_executed
    }

    /// Retained guest surfaces standing: colour count,
    /// depth count, accounted bytes.
    pub fn guest_surfaces_held(&self) -> (usize, usize, u64) {
        self.guest_surface_summary()
    }

    /// Whether the opened device shades per sample, as
    /// the device judgement enabled it.
    pub(crate) fn sample_rate_shading(&self) -> bool {
        self.decision.features.sample_rate_shading
    }

    /// Whether creation enabled mirror clamp, as the
    /// device judgement spelled it: the sampler judge
    /// degrades the guest mode where this stands false.
    pub(crate) fn sampler_mirror_clamp_to_edge(&self) -> bool {
        self.decision.features.sampler_mirror_clamp_to_edge
    }

    fn memory_type(
        &self,
        bits: u32,
        wanted: vk::MemoryPropertyFlags,
        size: u64,
        heap_live: &[u64],
    ) -> Option<u32> {
        // Scored whole, not first match: a host-visible
        // allocation prefers a cached type, then a
        // device-local one, where the first coherent type
        // a driver lists is commonly the uncached one and
        // every arena, staging and readback byte crosses
        // the CPU through this choice; a GPU-only
        // allocation prefers the pure device-local type
        // over the host-visible cached one a
        // unified-memory driver lists first, and a lazily
        // allocated or protected type stands only where
        // the ask named it.
        super::memory_type::choose_memory_type(
            bits,
            wanted,
            size,
            &self.memory.memory_types[..self.memory.memory_type_count as usize],
            &self.memory.memory_heaps[..self.memory.memory_heap_count as usize],
            heap_live,
        )
    }

    /// The host and device memory types the opened
    /// device spells whole, for the summary line: the
    /// type a host-visible ask and a device-local ask
    /// each stand on where every type stands usable,
    /// -1 where the device offers none.
    pub(crate) fn memory_type_summary(&self) -> (i64, i64) {
        let named = |wanted: vk::MemoryPropertyFlags| {
            self.memory_type(u32::MAX, wanted, 1, &[]).map_or(-1, i64::from)
        };
        (
            named(
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            ),
            named(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        )
    }

    /// The one allocation site every image and buffer
    /// this recorder creates crosses whole, judged
    /// against the opened device's allocation count
    /// and single-allocation size before the driver:
    /// at either limit the allocation refuses by its
    /// own result and no driver call stands past it,
    /// where the caches' byte caps together could
    /// cross the count unnamed and one wide surface
    /// could cross the size alone. The memory type
    /// stands only where its heap holds the size
    /// beside the live bytes already standing there
    /// whole, falling to the next scored type on a
    /// heap that holds the sum; past every heap the
    /// allocation refuses by its size where one
    /// allocation alone crosses each heap, and by
    /// the cumulative heap where the sum crosses it,
    /// counted apart whole. A landed allocation
    /// stands live in count and heap bytes and
    /// raises both peaks whole; `free_allocation`
    /// is its pair at every free site.
    fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        wanted: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory, RecorderError> {
        if !allocation_stands(self.alloc_live.get(), self.alloc_max) {
            self.alloc_refused.set(self.alloc_refused.get() + 1);
            return Err(vk::Result::ERROR_TOO_MANY_OBJECTS.into());
        }
        if !allocation_size_stands(requirements.size, self.alloc_size_max) {
            self.alloc_size_refused
                .set(self.alloc_size_refused.get() + 1);
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into());
        }
        let heap_live = *self.alloc_heap_live.borrow();
        let index = match self.memory_type(
            requirements.memory_type_bits,
            wanted,
            requirements.size,
            &heap_live,
        ) {
            Some(index) => index,
            // A type on a heap holding the size alone
            // stands, but the live bytes standing on
            // every such heap cross it cumulatively:
            // the refusal is the heap sum whole.
            None if self
                .memory_type(requirements.memory_type_bits, wanted, requirements.size, &[])
                .is_some() =>
            {
                self.alloc_heap_refused
                    .set(self.alloc_heap_refused.get() + 1);
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into());
            }
            // A type carrying the ask stands, but no heap
            // under one holds the size whole: the refusal
            // is the size, not a missing feature.
            None if self
                .memory_type(requirements.memory_type_bits, wanted, 1, &[])
                .is_some() =>
            {
                self.alloc_size_refused
                    .set(self.alloc_size_refused.get() + 1);
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into());
            }
            None => return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT.into()),
        };
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(index),
                None,
            )
        }?;
        let live = self.alloc_live.get() + 1;
        self.alloc_live.set(live);
        self.alloc_peak.set(self.alloc_peak.get().max(live));
        let heap = self.memory.memory_types[index as usize].heap_index;
        self.alloc_standing.borrow_mut().insert(
            ash::vk::Handle::as_raw(memory),
            (heap, requirements.size),
        );
        let heap_live = {
            let mut standing = self.alloc_heap_live.borrow_mut();
            standing[heap as usize] += requirements.size;
            standing[heap as usize]
        };
        let heap_size = self.memory.memory_heaps[heap as usize].size;
        if heap_size > 0 {
            let permille = (u128::from(heap_live) * 1000 / u128::from(heap_size)) as u64;
            self.alloc_heap_peak_permille
                .set(self.alloc_heap_peak_permille.get().max(permille));
        }
        Ok(memory)
    }

    /// Free one allocation `allocate` landed, the pair
    /// every free site crosses whole so the live count
    /// and heap bytes answer for the set standing now.
    /// A null handle stands no allocation and frees
    /// nothing, as the driver spells it.
    pub(super) fn free_allocation(&self, memory: vk::DeviceMemory) {
        if memory == vk::DeviceMemory::null() {
            return;
        }
        debug_assert!(self.alloc_live.get() > 0, "free past the live set");
        self.alloc_live
            .set(self.alloc_live.get().saturating_sub(1));
        let standing = self
            .alloc_standing
            .borrow_mut()
            .remove(&ash::vk::Handle::as_raw(memory));
        debug_assert!(standing.is_some(), "free past the standing set");
        if let Some((heap, size)) = standing {
            let mut heap_live = self.alloc_heap_live.borrow_mut();
            heap_live[heap as usize] = heap_live[heap as usize].saturating_sub(size);
        }
        unsafe { self.device.free_memory(memory, None) };
    }

    /// Whether any heap's live bytes stand past its
    /// pressure target whole, as chain and scene
    /// opening judge the idle trim beside the count.
    pub(super) fn heap_pressure_stands(&self) -> bool {
        let heap_live = self.alloc_heap_live.borrow();
        self.memory.memory_heaps[..self.memory.memory_heap_count as usize]
            .iter()
            .enumerate()
            .any(|(heap, spelled)| heap_live[heap] > heap_pressure_target(spelled.size))
    }

    /// Whether one standing allocation stands on a
    /// heap past its pressure target whole: the idle
    /// trim under heap pressure alone evicts holders
    /// on a pressured heap, never useful holders a
    /// wide heap beside it carries whole. An
    /// allocation the standing set does not name
    /// stands pressured, as the count trim spells it.
    pub(super) fn allocation_on_pressured_heap(&self, memory: vk::DeviceMemory) -> bool {
        let Some(&(heap, _)) = self
            .alloc_standing
            .borrow()
            .get(&ash::vk::Handle::as_raw(memory))
        else {
            return true;
        };
        let size = self.memory.memory_heaps[heap as usize].size;
        self.alloc_heap_live.borrow()[heap as usize] > heap_pressure_target(size)
    }

    /// Live and peak allocations, the opened device's
    /// count whole, the idle holders trimmed and
    /// allocations refused at that count, the
    /// single-allocation size whole with the
    /// allocations refused at it, and the peak live
    /// heap share in permille with the allocations
    /// refused past every heap cumulatively, for the
    /// summary line.
    pub(crate) fn allocation_summary(&self) -> (u32, u32, u32, u64, u64, u64, u64, u64, u64) {
        (
            self.alloc_live.get(),
            self.alloc_peak.get(),
            self.alloc_max,
            self.alloc_trimmed.get(),
            self.alloc_refused.get(),
            self.alloc_size_max,
            self.alloc_size_refused.get(),
            self.alloc_heap_peak_permille.get(),
            self.alloc_heap_refused.get(),
        )
    }

    /// Allocate preferring one memory kind whole and
    /// falling back to another where the device offers
    /// no type of the preferred kind for this
    /// resource: a transient attachment asks lazily
    /// allocated first, so a tiler keeps its contents
    /// in tile memory with no backing allocation, and
    /// stands device-local where no lazy type stands.
    /// A preferred allocation that fails for any other
    /// reason falls back the same way, the fallback's
    /// own failure answering whole.
    fn allocate_preferring(
        &self,
        requirements: vk::MemoryRequirements,
        preferred: vk::MemoryPropertyFlags,
        fallback: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory, RecorderError> {
        if allocation_stands(self.alloc_live.get(), self.alloc_max)
            && allocation_size_stands(requirements.size, self.alloc_size_max)
            && self
                .memory_type(
                    requirements.memory_type_bits,
                    preferred,
                    requirements.size,
                    &*self.alloc_heap_live.borrow(),
                )
                .is_some()
            && let Ok(memory) = self.allocate(requirements, preferred)
        {
            return Ok(memory);
        }
        self.allocate(requirements, fallback)
    }

    /// One host-visible, host-coherent buffer bound at
    /// offset zero and mapped whole for its lifetime:
    /// the standing map every write and read then
    /// crosses without a map or unmap of its own. A
    /// refused standing map leaves the address zero and
    /// each access maps transiently instead, so a
    /// buffer the GPU alone writes still stands where
    /// the driver will not keep it mapped.
    fn host_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory, usize), RecorderError> {
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )
        }?;
        let memory = match self.allocate(
            unsafe { self.device.get_buffer_memory_requirements(buffer) },
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(memory) => memory,
            Err(why) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(why);
            }
        };
        if let Err(why) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.free_allocation(memory);
            }
            return Err(why.into());
        }
        let mapped = match unsafe {
            self.device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(mapped) => {
                self.host_maps.set(self.host_maps.get() + 1);
                mapped as usize
            }
            Err(_) => 0,
        };
        Ok((buffer, memory, mapped))
    }

    /// Mint one descriptor identity whole: the count
    /// only ever rises, so an identity names one
    /// object for the recorder's whole life and zero
    /// stands for no identity at all.
    pub(super) fn next_desc_identity(&mut self) -> u64 {
        self.guest_desc_identity_next += 1;
        self.guest_desc_identity_next
    }

    /// Unmap one standing host mapping where it
    /// stands, before its memory frees: freeing mapped
    /// memory is the one order the standing map
    /// forbids, so every death unmaps first.
    pub(super) fn unmap_host(&self, memory: vk::DeviceMemory, mapped: usize) {
        if mapped != 0 {
            unsafe { self.device.unmap_memory(memory) };
        }
    }

    /// Destroy one pooled host buffer whole, unmapping
    /// its standing map first.
    pub(super) fn destroy_host_buffer(&self, held: HostBuffer) {
        self.unmap_host(held.memory, held.mapped);
        unsafe {
            self.device.destroy_buffer(held.buffer, None);
            self.free_allocation(held.memory);
        }
    }

    /// A host buffer serving `size` bytes at `usage`:
    /// the smallest retired buffer of that usage whose
    /// capacity covers the request, within twice it or
    /// the small class whole, so a larger neighbour
    /// serves a drifted size instead of a creation and
    /// no staging request takes an arena's buffer;
    /// created at its size class where none stands,
    /// falling back to the exact size where the class
    /// allocation itself fails. Usage matches whole,
    /// never widened, and the buffer stands at offset
    /// zero as every descriptor and copy names it. The
    /// caller owns it until it releases it past the
    /// fence that named it: only retired buffers stand
    /// in the pool, so nothing in flight is ever taken
    /// or overwritten through its standing map.
    pub(super) fn take_host_buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<HostBuffer, RecorderError> {
        let size = size.max(1);
        let bound = size
            .saturating_mul(2)
            .max(HOST_POOL_SMALL_MAX_BYTES)
            .max(host_size_class(size));
        let shape = self
            .host_pool
            .keys()
            .filter(|&&(capacity, held_usage)| {
                held_usage == usage.as_raw() && capacity >= size && capacity <= bound
            })
            .min_by_key(|&&(capacity, _)| capacity)
            .copied();
        if let Some(shape) = shape {
            let held = self
                .host_pool
                .get_mut(&shape)
                .and_then(std::collections::VecDeque::pop_front)
                .expect("pooled shape stands");
            if self
                .host_pool
                .get(&shape)
                .is_some_and(std::collections::VecDeque::is_empty)
            {
                self.host_pool.remove(&shape);
            }
            self.host_pool_held -= 1;
            if held.size > HOST_POOL_SMALL_MAX_BYTES {
                self.host_pool_large_held -= 1;
                self.host_pool_large_bytes -= held.size;
            } else {
                self.host_pool_small_bytes -= held.size;
            }
            self.host_pool_reused += 1;
            return Ok(held);
        }
        let class = host_size_class(size);
        let (buffer, memory, mapped, size) = match self.host_buffer(class, usage) {
            Ok((buffer, memory, mapped)) => (buffer, memory, mapped, class),
            Err(why) if class > size => {
                let (buffer, memory, mapped) = self.host_buffer(size, usage).map_err(|_| why)?;
                (buffer, memory, mapped, size)
            }
            Err(why) => return Err(why),
        };
        self.host_pool_created += 1;
        let id = self.next_desc_identity();
        Ok(HostBuffer {
            id,
            buffer,
            memory,
            size,
            usage,
            mapped,
        })
    }

    /// Retire one host buffer into the pool, still
    /// mapped, where the caps carry its capacity; past
    /// them it destroys at once. Only past the fence
    /// that last named it: a pooled buffer's next
    /// scene overwrites it through the standing map.
    pub(super) fn release_host_buffer(&mut self, held: HostBuffer) {
        let large = held.size > HOST_POOL_SMALL_MAX_BYTES;
        let (class_held, class_bytes, max_buffers, max_bytes) = if large {
            (
                self.host_pool_large_held,
                self.host_pool_large_bytes,
                HOST_POOL_LARGE_BUFFERS,
                HOST_POOL_LARGE_BYTES,
            )
        } else {
            (
                self.host_pool_held - self.host_pool_large_held,
                self.host_pool_small_bytes,
                HOST_POOL_SMALL_BUFFERS,
                HOST_POOL_SMALL_BYTES,
            )
        };
        let shape_held = self
            .host_pool
            .get(&(held.size, held.usage.as_raw()))
            .map_or(0, |held| held.len());
        if shape_held < HOST_POOL_PER_SHAPE
            && class_held < max_buffers
            && class_bytes.saturating_add(held.size) <= max_bytes
        {
            if large {
                self.host_pool_large_held += 1;
                self.host_pool_large_bytes += held.size;
            } else {
                self.host_pool_small_bytes += held.size;
            }
            self.host_pool_held += 1;
            self.host_pool
                .entry((held.size, held.usage.as_raw()))
                .or_default()
                .push_back(held);
        } else {
            self.destroy_host_buffer(held);
        }
    }

    /// Pooled host buffers held, created, reused and
    /// their held capacity, beside the maps taken and
    /// the writes and reads served, for the summary
    /// line.
    pub(super) fn guest_host_pool_summary(&self) -> (usize, u64, u64, u64, u64, u64, u64) {
        (
            self.host_pool_held,
            self.host_pool_created,
            self.host_pool_reused,
            self.host_pool_small_bytes + self.host_pool_large_bytes,
            self.host_maps.get(),
            self.host_writes.get(),
            self.host_reads.get(),
        )
    }

    /// Pass body arenas taken and their bytes whole,
    /// for the summary line.
    pub(super) fn guest_body_arena_summary(&self) -> (u64, u64, usize, u64, u64) {
        (
            self.guest_body_arenas,
            self.guest_body_arena_bytes,
            self.guest_body_resident.len() + self.guest_clip_resident.len(),
            self.guest_body_resident_hits,
            self.guest_body_resident_bytes,
        )
    }

    /// The host address one access crosses: the
    /// standing map where it stands, a transient map
    /// of the named span where the device refused the
    /// standing one. The caller unmaps only a
    /// transient map, through `unmap_transient_host`.
    /// The memory is host-coherent whole, so no flush
    /// or invalidate stands between the access and
    /// the submission or fence that already orders it.
    pub(super) fn map_host(
        &self,
        mapped: usize,
        memory: vk::DeviceMemory,
        size: u64,
    ) -> Result<(*mut u8, bool), RecorderError> {
        if mapped != 0 {
            return Ok((mapped as *mut u8, false));
        }
        let transient = unsafe {
            self.device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())?
        };
        self.host_maps.set(self.host_maps.get() + 1);
        Ok((transient.cast::<u8>(), true))
    }

    pub(super) fn unmap_transient_host(&self, memory: vk::DeviceMemory, transient: bool) {
        if transient {
            unsafe { self.device.unmap_memory(memory) };
        }
    }

    /// Write bytes at offset zero through the standing
    /// map, mapping transiently only where none
    /// stands. The caller orders the write before the
    /// submission that reads it, as it always did.
    pub(super) fn write_host(
        &self,
        mapped: usize,
        memory: vk::DeviceMemory,
        bytes: &[u8],
    ) -> Result<(), RecorderError> {
        let (base, transient) = self.map_host(mapped, memory, bytes.len() as u64)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base, bytes.len());
        }
        self.unmap_transient_host(memory, transient);
        self.host_writes.set(self.host_writes.get() + 1);
        Ok(())
    }

    /// Read bytes at offset zero through the standing
    /// map, mapping transiently only where none
    /// stands. The caller reads past the fence that
    /// wrote them, as it always did.
    pub(super) fn read_host(
        &self,
        mapped: usize,
        memory: vk::DeviceMemory,
        size: usize,
    ) -> Result<Vec<u8>, RecorderError> {
        let (base, transient) = self.map_host(mapped, memory, size as u64)?;
        let bytes = unsafe { std::slice::from_raw_parts(base, size).to_vec() };
        self.unmap_transient_host(memory, transient);
        self.host_reads.set(self.host_reads.get() + 1);
        Ok(bytes)
    }

    fn ensure_target(&mut self, width: u32, height: u32) -> Result<(), RecorderError> {
        if self
            .target
            .as_ref()
            .is_some_and(|target| target.width == width && target.height == height)
        {
            return Ok(());
        }
        self.judge_framebuffer("plan", width, height, 1)?;
        if let Some(target) = self.target.take() {
            self.destroy_target(target);
        }
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(FORMAT)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                    )
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let image_memory = self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        unsafe { self.device.bind_image_memory(image, image_memory, 0) }?;
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(FORMAT)
                    .subresource_range(colour_range()),
                None,
            )
        }?;
        let framebuffer = unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(&[view])
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }?;
        let (readback, readback_memory, readback_mapped) = self.host_buffer(
            u64::from(width) * u64::from(height) * 4,
            vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        self.target = Some(Target {
            width,
            height,
            image,
            image_memory,
            view,
            framebuffer,
            readback,
            readback_memory,
            readback_mapped,
        });
        Ok(())
    }

    fn destroy_target(&self, target: Target) {
        self.unmap_host(target.readback_memory, target.readback_mapped);
        unsafe {
            self.device.destroy_framebuffer(target.framebuffer, None);
            self.device.destroy_image_view(target.view, None);
            self.device.destroy_image(target.image, None);
            self.free_allocation(target.image_memory);
            self.device.destroy_buffer(target.readback, None);
            self.free_allocation(target.readback_memory);
        }
    }

    fn ensure_vertices(&mut self, bytes: &[u8]) -> Result<(), RecorderError> {
        if (bytes.len() as u64) > self.vertex_capacity {
            if self.vertex_buffer != vk::Buffer::null() {
                self.unmap_host(self.vertex_memory, self.vertex_mapped);
                unsafe {
                    self.device.destroy_buffer(self.vertex_buffer, None);
                    self.free_allocation(self.vertex_memory);
                }
                self.vertex_buffer = vk::Buffer::null();
                self.vertex_memory = vk::DeviceMemory::null();
                self.vertex_capacity = 0;
                self.vertex_mapped = 0;
            }
            let capacity = (bytes.len() as u64).next_power_of_two().max(4096);
            let (buffer, memory, mapped) =
                self.host_buffer(capacity, vk::BufferUsageFlags::VERTEX_BUFFER)?;
            self.vertex_buffer = buffer;
            self.vertex_memory = memory;
            self.vertex_capacity = capacity;
            self.vertex_mapped = mapped;
        }
        if !bytes.is_empty() {
            self.write_host(self.vertex_mapped, self.vertex_memory, bytes)?;
        }
        Ok(())
    }

    fn texture_objects(
        &self,
        width: u32,
        height: u32,
        texels: &[u8],
    ) -> Result<TextureObjects, RecorderError> {
        let (staging, staging_memory, staging_mapped) =
            self.host_buffer(texels.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
        self.write_host(staging_mapped, staging_memory, texels)?;
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(FORMAT)
                    .extent(vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            )
        }?;
        let image_memory = self.allocate(
            unsafe { self.device.get_image_memory_requirements(image) },
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        unsafe { self.device.bind_image_memory(image, image_memory, 0) }?;
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(FORMAT)
                    .subresource_range(colour_range()),
                None,
            )
        }?;
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.textured_set_layout]),
            )
        }?[0];
        let image_info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.sampler)];
        unsafe {
            self.device.update_descriptor_sets(
                &[
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&image_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&sampler_info),
                ],
                &[],
            );
        }
        Ok(TextureObjects {
            image,
            image_memory,
            view,
            staging,
            staging_memory,
            staging_mapped,
            set,
        })
    }

    fn destroy_texture(&self, texture: TextureObjects) {
        self.unmap_host(texture.staging_memory, texture.staging_mapped);
        unsafe {
            self.device.destroy_image_view(texture.view, None);
            self.device.destroy_image(texture.image, None);
            self.free_allocation(texture.image_memory);
            self.device.destroy_buffer(texture.staging, None);
            self.free_allocation(texture.staging_memory);
        }
    }

    /// One unfinished guest chain at a time: while its
    /// flight stands submitted, recording, a CPU
    /// picture or clear present, and a swapchain resize
    /// refuse by name, because each would rewrite or
    /// retire what the held submission and its present
    /// still name. Presenting the held chain's
    /// predicted final image is the one present allowed
    /// beside it, queued behind it on the same queue.
    pub(super) fn refuse_while_guest_flight(&self) -> Result<(), RecorderError> {
        if self.guest_flight || self.guest_chain_open {
            return Err(RecorderError::ChainPending);
        }
        Ok(())
    }

    /// Record one governed plan into the command pair,
    /// submit it behind the fence and read the picture back
    /// exact. A refused plan records and submits nothing.
    pub fn execute(&mut self, plan: &RecordPlan) -> Result<Vec<u8>, RecorderError> {
        self.refuse_while_guest_flight()?;
        judge_plan(plan, self.max_image_dimension_2d).map_err(RecorderError::Refused)?;
        self.ensure_target(plan.width, plan.height)?;

        // Spell the vertices once: solid triangles as three
        // rows, textured quads as two triangles over the
        // corner order the plan names.
        let mut vertices: Vec<u8> = Vec::new();
        let mut spans: Vec<(u32, u32)> = Vec::new(); // first, count
        let push = |vertices: &mut Vec<u8>, position: [f32; 2], payload: [f32; 4]| {
            for value in position.into_iter().chain(payload) {
                vertices.extend_from_slice(&value.to_le_bytes());
            }
        };
        for draw in &plan.draws {
            let first = (vertices.len() as u64 / VERTEX_BYTES) as u32;
            match draw {
                PlanDraw::SolidTriangle { positions, colour } => {
                    for position in positions {
                        push(&mut vertices, *position, *colour);
                    }
                }
                PlanDraw::TexturedQuad { corners, uvs, .. } => {
                    for index in [0usize, 1, 2, 0, 2, 3] {
                        let uv = uvs[index];
                        push(&mut vertices, corners[index], [uv[0], uv[1], 0.0, 1.0]);
                    }
                }
            }
            let count = (vertices.len() as u64 / VERTEX_BYTES) as u32 - first;
            spans.push((first, count));
        }
        self.ensure_vertices(&vertices)?;

        let mut textures: Vec<Option<TextureObjects>> = Vec::new();
        for draw in &plan.draws {
            match draw {
                PlanDraw::SolidTriangle { .. } => textures.push(None),
                PlanDraw::TexturedQuad {
                    texel_width,
                    texel_height,
                    texels,
                    ..
                } => match self.texture_objects(*texel_width, *texel_height, texels) {
                    Ok(objects) => textures.push(Some(objects)),
                    Err(why) => {
                        for texture in textures.into_iter().flatten() {
                            self.destroy_texture(texture);
                        }
                        unsafe {
                            let _ = self.device.reset_descriptor_pool(
                                self.descriptor_pool,
                                vk::DescriptorPoolResetFlags::empty(),
                            );
                        }
                        return Err(why);
                    }
                },
            }
        }

        let outcome = self.record_and_submit(plan, &spans, &textures);
        // Per-scene objects die only after the fence (or the
        // idle wait a failure forces), never while recorded
        // work may still read them.
        if outcome.is_err() {
            unsafe {
                let _ = self.device.device_wait_idle();
            }
        }
        for texture in textures.into_iter().flatten() {
            self.destroy_texture(texture);
        }
        unsafe {
            let _ = self
                .device
                .reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty());
            let _ = self
                .device
                .reset_command_buffer(self.prerender, vk::CommandBufferResetFlags::empty());
            let _ = self
                .device
                .reset_command_buffer(self.render, vk::CommandBufferResetFlags::empty());
            let _ = self.device.reset_fences(&[self.fence]);
        }
        let pixels = outcome?;
        self.scenes_executed += 1;
        self.draws_executed += plan.draws.len() as u64;
        Ok(pixels)
    }

    fn record_and_submit(
        &mut self,
        plan: &RecordPlan,
        spans: &[(u32, u32)],
        textures: &[Option<TextureObjects>],
    ) -> Result<Vec<u8>, RecorderError> {
        let (width, height) = (plan.width, plan.height);
        self.judge_whole_viewport("plan", width, height)?;
        let target = self.target.as_ref().expect("target ensured");
        let barrier = |image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(colour_range())
        };

        // The lifecycle admits each step as it records.
        self.scene.begin()?;
        let recorded = (|| -> Result<(), RecorderError> {
            unsafe {
                self.device
                    .begin_command_buffer(self.prerender, &vk::CommandBufferBeginInfo::default())?;
                // Texture uploads and the target transition
                // are prerender work; render reads both.
                for (draw, texture) in plan.draws.iter().zip(textures) {
                    let (
                        Some(texture),
                        PlanDraw::TexturedQuad {
                            texel_width,
                            texel_height,
                            ..
                        },
                    ) = (texture, draw)
                    else {
                        continue;
                    };
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            texture.image,
                            vk::ImageLayout::UNDEFINED,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        )
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                    );
                    self.device.cmd_copy_buffer_to_image(
                        self.prerender,
                        texture.staging,
                        texture.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: *texel_width,
                                height: *texel_height,
                                depth: 1,
                            })],
                    );
                    self.guest_barriers.set(self.guest_barriers.get() + 1);
                    self.device.cmd_pipeline_barrier(
                        self.prerender,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::FRAGMENT_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[barrier(
                            texture.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                    );
                    self.scene.note_prerender_op()?;
                }
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.prerender,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        target.image,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    )
                    .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)],
                );
                self.device.end_command_buffer(self.prerender)?;
            }
            self.scene.note_prerender_op()?;
            self.scene.finish_prerender()?;

            unsafe {
                self.device
                    .begin_command_buffer(self.render, &vk::CommandBufferBeginInfo::default())?;
                self.device.cmd_begin_render_pass(
                    self.render,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(self.render_pass)
                        .framebuffer(target.framebuffer)
                        .render_area(vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D { width, height },
                        })
                        .clear_values(&[vk::ClearValue {
                            color: vk::ClearColorValue {
                                float32: plan.clear,
                            },
                        }]),
                    vk::SubpassContents::INLINE,
                );
            }
            self.scene.begin_pass()?;
            unsafe {
                self.device.cmd_set_viewport(
                    self.render,
                    0,
                    &[vk::Viewport {
                        x: 0.0,
                        y: 0.0,
                        width: width as f32,
                        height: height as f32,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    }],
                );
                self.device.cmd_set_scissor(
                    self.render,
                    0,
                    &[vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width, height },
                    }],
                );
                if !plan.draws.is_empty() {
                    self.device.cmd_bind_vertex_buffers(
                        self.render,
                        0,
                        &[self.vertex_buffer],
                        &[0],
                    );
                }
                for ((draw, texture), (first, count)) in plan.draws.iter().zip(textures).zip(spans)
                {
                    match (draw, texture) {
                        (PlanDraw::SolidTriangle { .. }, _) => {
                            self.device.cmd_bind_pipeline(
                                self.render,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.solid_pipeline,
                            );
                        }
                        (PlanDraw::TexturedQuad { .. }, Some(texture)) => {
                            self.device.cmd_bind_pipeline(
                                self.render,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.textured_pipeline,
                            );
                            self.device.cmd_bind_descriptor_sets(
                                self.render,
                                vk::PipelineBindPoint::GRAPHICS,
                                self.textured_layout,
                                0,
                                &[texture.set],
                                &[],
                            );
                        }
                        (PlanDraw::TexturedQuad { .. }, None) => {
                            return Err(RecorderError::Vulkan(
                                vk::Result::ERROR_INITIALIZATION_FAILED,
                            ));
                        }
                    }
                    self.device.cmd_draw(self.render, *count, 1, *first, 0);
                    self.scene.note_draw()?;
                }
                self.device.cmd_end_render_pass(self.render);
            }
            self.scene.end_pass()?;
            unsafe {
                self.guest_barriers.set(self.guest_barriers.get() + 1);
                self.device.cmd_pipeline_barrier(
                    self.render,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        target.image,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    )
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                );
                self.device.cmd_copy_image_to_buffer(
                    self.render,
                    target.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    target.readback,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        })],
                );
                self.device.end_command_buffer(self.render)?;
            }
            self.scene.end_scene()?;
            let order = self.scene.submit_order()?;
            debug_assert_eq!(order.len(), 2);
            unsafe {
                self.device.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&[self.prerender, self.render])],
                    self.fence,
                )?;
                self.device.wait_for_fences(&[self.fence], true, u64::MAX)?;
            }
            self.scene.mark_submitted()?;
            Ok(())
        })();
        if let Err(why) = recorded {
            // Nothing half-submitted stands: abandon the
            // lifecycle; the caller idles the device and
            // resets the buffers before reuse.
            let _ = self.scene.abandon();
            return Err(why);
        }

        let size = (width * height * 4) as usize;
        self.read_host(target.readback_mapped, target.readback_memory, size)
    }
}

fn colour_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(target) = self.target.take() {
                self.destroy_target(target);
            }
            self.destroy_present();
            self.destroy_present_offscreen_state();
            self.destroy_present_resolved();
            self.destroy_present_quad();
            self.destroy_guest_surfaces();
            for held in self.guest_desc_pools.drain(..) {
                held.destroy(&self.device);
            }
            for held in self.guest_desc_sets.drain(..) {
                held.destroy(&self.device);
            }
            let pooled: Vec<HostBuffer> =
                self.host_pool.drain().flat_map(|(_, held)| held).collect();
            for held in pooled {
                self.destroy_host_buffer(held);
            }
            let chunks = std::mem::take(&mut self.guest_body_chunks);
            for chunk in chunks {
                self.destroy_host_buffer(chunk.held);
            }
            for held in self.guest_passes.drain(..) {
                self.device.destroy_render_pass(held.pass, None);
            }
            if self.vertex_buffer != vk::Buffer::null() {
                self.unmap_host(self.vertex_memory, self.vertex_mapped);
                self.device.destroy_buffer(self.vertex_buffer, None);
                self.free_allocation(self.vertex_memory);
            }
            let textures: Vec<_> = self
                .guest_textures
                .drain(..)
                .chain(self.guest_texture_graveyard.drain(..))
                .collect();
            for entry in textures {
                self.device.destroy_image_view(entry.view, None);
                self.device.destroy_image(entry.image, None);
                self.free_allocation(entry.memory);
            }
            let servings: Vec<_> = self
                .guest_serving_pool
                .drain(..)
                .chain(self.guest_serving_graveyard.drain(..))
                .collect();
            for entry in servings {
                entry.destroy_owned(self);
            }
            for held in self.guest_aux_framebuffers.drain(..) {
                self.device.destroy_framebuffer(held.framebuffer, None);
            }
            let pooled_images = std::mem::take(&mut self.guest_texture_image_pool);
            for held in pooled_images {
                self.device.destroy_image_view(held.view, None);
                self.device.destroy_image(held.image, None);
                self.free_allocation(held.memory);
            }
            self.guest_texture_image_shapes.clear();
            if self.guest_timestamp_pool != vk::QueryPool::null() {
                self.device
                    .destroy_query_pool(self.guest_timestamp_pool, None);
            }
            for (_, sampler, _, _) in self.guest_samplers.drain(..) {
                self.device.destroy_sampler(sampler, None);
            }
            for entry in self.guest_pipelines.drain(..) {
                self.device.destroy_pipeline(entry.pipeline, None);
            }
            for (_, set_layouts, layout) in self.guest_layouts.drain(..) {
                self.device.destroy_pipeline_layout(layout, None);
                for set_layout in set_layouts {
                    self.device.destroy_descriptor_set_layout(set_layout, None);
                }
            }
            self.device.destroy_sampler(self.sampler, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_pipeline(self.textured_pipeline, None);
            self.device.destroy_pipeline(self.solid_pipeline, None);
            self.device
                .destroy_pipeline_layout(self.textured_layout, None);
            self.device.destroy_pipeline_layout(self.solid_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.textured_set_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);
            if let Some(store) = &mut *self.driver_cache_store.borrow_mut() {
                store.save_final(
                    &self.device,
                    self.driver_pipeline_cache,
                    self.pipelines_created.get(),
                );
            }
            if self.driver_pipeline_cache != vk::PipelineCache::null() {
                self.device
                    .destroy_pipeline_cache(self.driver_pipeline_cache, None);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.render_pool, None);
            self.device.destroy_command_pool(self.prerender_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[path = "guest_depth_record.rs"]
mod guest_depth_record;
#[path = "guest_pass.rs"]
mod guest_pass;
#[path = "guest_record.rs"]
mod guest_record;
#[path = "guest_surface.rs"]
mod guest_surface;
#[path = "guest_surface_aux.rs"]
mod guest_surface_aux;
#[path = "present_final.rs"]
mod present_final;
#[path = "present_offscreen.rs"]
mod present_offscreen;
#[path = "present_quad.rs"]
mod present_quad;
#[path = "present_swapchain.rs"]
mod present_swapchain;

pub use guest_pass::{
    GuestAttributePlan, GuestDepthPlan, GuestDepthSample, GuestDirectConvert, GuestDrawPlan,
    GuestPlaneInjection,
    GuestResidentIdentity, SaBank, GuestScenePlan, GuestSeedBytes, GuestSeedDecode,
    GuestTextureCrop, GuestTexturePlan, GuestWindowFill, MAX_GUEST_DRAWS, MAX_SEED_SEGMENTS,
    MAX_TEXTURE_CROPS, ServingProof,
};
pub(crate) use guest_pass::{byte_segments_cover, crops_cover};
pub use guest_record::{GuestChainRecording, GuestFlight};
#[cfg(test)]
pub(crate) use guest_record::{GuestObjects, GuestTextureObjects};

#[cfg(test)]
#[path = "present_test.rs"]
mod present_tests;
#[cfg(test)]
#[path = "recorder_test.rs"]
mod tests;
