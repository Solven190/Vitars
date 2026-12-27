//! Direct Vulkan backend, built beside the wgpu renderer.
//!
//! Stage 3 moves GXM rendering onto Vulkan directly, one proven slice at a
//! time, and removes wgpu only after the direct path carries the frame. This
//! module loads the system Vulkan loader, enumerates the physical devices,
//! picks the one the direct renderer will use and opens its logical device
//! with one graphics queue. It also creates the window surface
//! and its swapchain (see `screen`) for Android and for Win32, Xlib,
//! Xcb and Wayland desktop windows, which presents a cleared frame
//! or a textured GXM scene drawn into the acquired image as a
//! scaled, filtered quad, and `draw` records each guest draw.
//! The Android frame loop wires it in by default
//! (`VITARS_VULKAN_PRESENT=0` opts out):
//! the direct path takes the window over before any wgpu surface exists
//! and falls back to wgpu on the same window if it cannot open or a
//! present fails, so a host without Vulkan - and every run with the
//! setting off - renders exactly as before. A CPU frame and a fresh guest GXM
//! frame present as a textured quad. `gxm` draws eligible guest
//! scenes whole through recompiled-shader Vulkan pipelines into an
//! offscreen target, refused whole with a named reason otherwise;
//! the Android loop routes a fresh single-scene frame through it and
//! keeps every other frame on the whole-frame software picture.

use ash::vk;

mod descriptor_plan;
#[cfg(test)]
mod descriptor_plan_tests;
pub(crate) mod descriptor_scene;
pub(crate) mod descriptors;
#[cfg(test)]
mod descriptors_tests;
mod device;
mod device_formats;
mod device_instance;
pub(crate) mod device_resources;
pub(crate) mod draw;
mod draw_sync;
pub(crate) mod driver_cache;
pub(crate) mod frame;
mod gxm;
#[cfg(test)]
pub(crate) mod oracle_fixtures;
pub(crate) mod pipeline_cache;
#[cfg(test)]
mod pipeline_cache_tests;
pub(crate) mod pipeline_key;
pub(crate) mod pipeline_spirv;
pub(crate) mod refusal;
pub(crate) mod scene;
pub(crate) mod scene_alpha_fix_record;
pub(crate) mod scene_aux;
pub(crate) mod scene_byte_view_plan;
pub(crate) mod scene_chain_commit;
pub(crate) mod scene_chain_deferral;
pub(crate) mod scene_chain_draw;
pub(crate) mod scene_chain_entry;
pub(crate) mod scene_chain_materialise;
pub(crate) mod scene_chain_pending;
pub(crate) mod scene_chain_probe;
pub(crate) mod scene_chain_register;
pub(crate) mod scene_chain_retention;
pub(crate) mod scene_chain_shape;
pub(crate) mod scene_chain_start;
pub(crate) mod scene_chain_substitute;
pub(crate) mod scene_chain_timing;
pub(crate) mod scene_clip_verdict;
pub(crate) mod scene_colour_convert;
pub(crate) mod scene_colour_store_record;
pub(crate) mod scene_conversion_count;
pub(crate) mod scene_convert_bind;
pub(crate) mod scene_convert_chain;
pub(crate) mod scene_convert_finish;
pub(crate) mod scene_convert_plan;
pub(crate) mod scene_convert_record;
pub(crate) mod scene_convert_support;
pub(crate) mod scene_converted_pool;
pub(crate) mod scene_depth_expand;
pub(crate) mod scene_depth_handoff;
pub(crate) mod scene_depth_image;
pub(crate) mod scene_depth_load_record;
pub(crate) mod scene_depth_plan;
pub(crate) mod scene_depth_readback;
pub(crate) mod scene_depth_store;
pub(crate) mod scene_depth_store_record;
pub(crate) mod scene_direct_plan;
pub(crate) mod scene_direct_return_record;
pub(crate) mod scene_direct_sample;
pub(crate) mod scene_draw_gate;
pub(crate) mod scene_draw_host;
pub(crate) mod scene_draw_loop;
pub(crate) mod scene_draw_plan;
pub(crate) mod scene_draw_record;
pub(crate) mod scene_draw_shape;
pub(crate) mod scene_draw_state;
pub(crate) mod scene_draw_state_plan;
#[cfg(test)]
mod scene_draw_tests;
pub(crate) mod scene_draw_vertex_pack;
pub(crate) mod scene_draw_vertices;
pub(crate) mod scene_draw_window;
pub(crate) mod scene_dry_run;
pub(crate) mod scene_earlier_pass;
pub(crate) mod scene_expand_record;
pub(crate) mod scene_finish;
pub(crate) mod scene_gates;
#[cfg(test)]
mod scene_gates_tests;
pub(crate) mod scene_guest_decode;
pub(crate) mod scene_guest_encode;
pub(crate) mod scene_live_state;
pub(crate) mod scene_mixed_overlay;
pub(crate) mod scene_mixed_patch;
pub(crate) mod scene_mixed_sample;
pub(crate) mod scene_msaa_raw;
pub(crate) mod scene_overlay_cover;
pub(crate) mod scene_overlay_seed;
#[cfg(test)]
mod scene_ownership_tests;
pub(crate) mod scene_pass_cache;
pub(crate) mod scene_pass_shape;
pub(crate) mod scene_pipeline_entry;
pub(crate) mod scene_plan;
pub(crate) mod scene_plan_depth;
pub(crate) mod scene_plan_entry;
pub(crate) mod scene_plan_host;
pub(crate) mod scene_plan_plane;
pub(crate) mod scene_plan_scene;
pub(crate) mod scene_plan_sequence;
#[cfg(test)]
mod scene_plan_sequence_tests;
pub(crate) mod scene_plan_shape;
pub(crate) mod scene_plan_spares;
pub(crate) mod scene_plan_state;
pub(crate) mod scene_plan_surface;
pub(crate) mod scene_plan_texture;
pub(crate) mod scene_plane_geometry;
pub(crate) mod scene_plane_patch;
pub(crate) mod scene_readback;
pub(crate) mod scene_record;
pub(crate) mod scene_record_barriers;
pub(crate) mod scene_record_host;
#[cfg(test)]
mod scene_record_tests;
pub(crate) mod scene_renderer;
pub(crate) mod scene_resident_blob;
pub(crate) mod scene_resource_pool;
pub(crate) mod scene_resource_shape;
pub(crate) mod scene_resources;
pub(crate) mod scene_retained_colour;
pub(crate) mod scene_retained_images;
pub(crate) mod scene_retained_targets;
pub(crate) mod scene_sample_plan;
pub(crate) mod scene_scratch_record;
pub(crate) mod scene_seed_draw_record;
pub(crate) mod scene_seed_pipeline;
pub(crate) mod scene_seed_plan;
pub(crate) mod scene_seed_record;
pub(crate) mod scene_seed_setup;
pub(crate) mod scene_self_convert;
pub(crate) mod scene_self_start_record;
pub(crate) mod scene_self_window;
pub(crate) mod scene_self_window_plan;
pub(crate) mod scene_set_infos;
pub(crate) mod scene_sets;
pub(crate) mod scene_shape_detail;
pub(crate) mod scene_state;
pub(crate) mod scene_submit;
pub(crate) mod scene_substitute_clone;
pub(crate) mod scene_substitute_memo;
pub(crate) mod scene_substitute_overlay;
pub(crate) mod scene_substitute_retained;
pub(crate) mod scene_substitute_scan;
pub(crate) mod scene_substitute_touch;
pub(crate) mod scene_substitute_windows;
pub(crate) mod scene_surface_diag;
pub(crate) mod scene_surface_gates;
#[cfg(test)]
mod scene_surface_gates_tests;
pub(crate) mod scene_surface_stats;
pub(crate) mod scene_tail;
pub(crate) mod scene_target_encode;
pub(crate) mod scene_target_spelling;
pub(crate) mod scene_target_texel_decode;
pub(crate) mod scene_texel_spelling;
pub(crate) mod scene_texture_hit;
pub(crate) mod scene_texture_host;
pub(crate) mod scene_texture_images;
pub(crate) mod scene_texture_plan;
pub(crate) mod scene_texture_shape;
pub(crate) mod scene_texture_stage;
#[cfg(test)]
mod scene_texture_tests;
pub(crate) mod scene_texture_upload_record;
pub(crate) mod scene_vertex_cache;
pub(crate) mod scene_window_fill_record;
pub(crate) mod screen;
#[cfg(test)]
mod screen_filter_tests;
mod screen_open;
mod screen_present;
#[cfg(test)]
mod screen_present_tests;
pub(crate) mod screen_quad;
#[cfg(test)]
pub(crate) mod screen_quad_tests;
mod screen_record;
mod screen_scene;
mod screen_swapchain;
#[cfg(test)]
mod screen_tests;
pub(crate) mod shader;
pub(crate) mod surface_cache;
mod swapchain;
pub(crate) mod texture_cache;
#[cfg(test)]
mod texture_cache_tests;
pub(crate) mod translate;

#[cfg(test)]
pub(crate) use descriptor_plan::{
    Binding as ProvenBufferBinding, DrawBinding as ProvenDrawBinding, SetPlanSpares,
    plan_scene_sets,
};
pub use device::{Device, DeviceCandidate, ProbeReport, choose_device, probe};
#[cfg(test)]
pub(crate) use device::{open_device_or_skip, skip_without_device};
pub use refusal::IneligibleReason;
pub use scene_chain_pending::{ChainSubmission, PendingChain};
pub use scene_renderer::{
    GxmChainOutcome, GxmChainTarget, GxmDepthWriteback, GxmFinalImage, GxmSceneOutcome,
    GxmSceneRenderer,
};
pub use screen::{PresentOutcome, PresentTransform, Presentation, Swapchain};
pub use screen_quad::SceneVertex;

/// Why the direct Vulkan path could not open a usable device.
#[derive(Debug)]
pub enum VulkanError {
    /// The system Vulkan loader is absent or unloadable on this host.
    LoaderUnavailable(String),
    /// A Vulkan call returned an error code.
    Vulkan(vk::Result),
    /// The loader answered, but no physical device has a graphics queue.
    NoGraphicsDevice,
    /// A required instance or device extension is not offered.
    MissingExtension(&'static str),
    /// No device can both draw and present to the surface from one queue.
    NoPresentDevice,
    /// The native window handed over for the surface was null.
    NullWindow,
    /// This window system has no direct Vulkan surface opener yet.
    UnsupportedWindow(&'static str),
    /// The surface reports a zero extent: not sized yet, retry later.
    SurfaceUnsized,
    /// The surface offers no geometric presentation transform to
    /// draw against, only the platform-determined inherit.
    UnsupportedTransform,
    /// A WGSL shader did not parse, validate or translate to SPIR-V.
    Shader(String),
    /// No memory type carries the properties a resource requires.
    NoMemoryType,
    /// A draw target extent was zero in some dimension.
    InvalidExtent,
    /// The draw's own inputs cannot form the draw asked for.
    InvalidDraw(&'static str),
}

impl std::fmt::Display for VulkanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LoaderUnavailable(why) => write!(f, "Vulkan loader unavailable: {why}"),
            Self::Vulkan(code) => write!(f, "Vulkan call failed: {code:?}"),
            Self::NoGraphicsDevice => write!(f, "no Vulkan device with a graphics queue"),
            Self::MissingExtension(name) => write!(f, "Vulkan extension {name} is not offered"),
            Self::NoPresentDevice => {
                write!(f, "no Vulkan device can draw and present from one queue")
            }
            Self::NullWindow => write!(f, "native window pointer is null"),
            Self::UnsupportedWindow(system) => {
                write!(f, "no direct Vulkan surface opener for {system} yet")
            }
            Self::SurfaceUnsized => write!(f, "Vulkan surface has no size yet"),
            Self::UnsupportedTransform => {
                write!(
                    f,
                    "Vulkan surface offers no geometric presentation transform"
                )
            }
            Self::Shader(why) => write!(f, "shader translation failed: {why}"),
            Self::NoMemoryType => write!(f, "no Vulkan memory type fits the resource"),
            Self::InvalidExtent => write!(f, "draw target extent is zero"),
            Self::InvalidDraw(why) => write!(f, "invalid draw: {why}"),
        }
    }
}

impl std::error::Error for VulkanError {}

impl From<vk::Result> for VulkanError {
    fn from(code: vk::Result) -> Self {
        match code {
            // A loader with no usable driver behind it, at any step.
            vk::Result::ERROR_INCOMPATIBLE_DRIVER | vk::Result::ERROR_INITIALIZATION_FAILED => {
                Self::LoaderUnavailable(format!("{code:?}"))
            }
            other => Self::Vulkan(other),
        }
    }
}
