//! The Vulkan renderer.
//!
//! Organised by lifetime rather than by ladder step:
//! device and frame ownership, guest judgement,
//! recording, retained surfaces, and presentation.
//! Vita3K is the organisation and performance reference
//! only; no code or assets come from it.
//!
//! This is the one GPU backend: a refused guest
//! chain keeps the whole-frame software picture
//! through this swapchain, and a present failure
//! releases the backend for the bridge to rebuild.
//!
//! The module list below is grouped the same way, so the
//! entry points are visible before the judgement and
//! recording internals they drive.

// Entry points Android drives.
pub mod chain_finish;
pub mod guest;
pub(crate) mod knobs;
pub mod present;
pub mod recorder;

// The refusal contract every judgement names.
pub mod refusal;

// Guest judgement: plain values in, named verdicts out.
pub mod clip;
pub mod eligibility;
pub mod facts;
pub mod input;
pub mod msaa;
pub mod retained;
pub mod state;
pub mod texture;
pub mod transform;
pub mod uniforms;
pub mod vertex;

// Recording and retained resources.
pub mod core;
pub mod device;
pub mod draw;
#[cfg_attr(not(any(test, target_os = "android")), allow(dead_code))]
pub(crate) mod driver_cache;
pub mod frame_ring;
pub mod guest_depth;
pub mod guest_window;
pub(crate) mod memory_type;
pub mod pipeline;
pub mod pipeline_key;
pub mod scene;
pub mod shader;
pub mod surface_cache;
pub mod surface_index;
pub mod texture_cache;

// Test fixtures, the clip oracle and the frozen golden pictures.
#[cfg(test)]
pub(crate) mod clip_oracle;
#[cfg(test)]
pub(crate) mod fixtures;
#[cfg(test)]
pub(crate) mod golden;
