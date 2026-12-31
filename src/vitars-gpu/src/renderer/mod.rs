//! The refounded Vulkan renderer.
//!
//! This is the replacement for the proven direct-Vulkan
//! renderer, organised by lifetime rather than by ladder
//! step: device and frame ownership, guest judgement,
//! recording, retained surfaces, and presentation. Vita3K
//! is the organisation and performance reference only; no
//! code or assets come from it.
//!
//! Activation is the Android default where direct Vulkan
//! presentation is on. `VITARS_RENDERER=proven` is the
//! explicit opt-out to the old direct-Vulkan renderer;
//! wgpu remains the fallback where a Vulkan backend cannot
//! open or present, and a refused guest chain keeps the
//! whole-frame software picture through the refounded
//! swapchain. The old Vulkan tree and wgpu are deleted
//! only after the phone proves the new path and refusals
//! are zero; until then their presence is a named gate,
//! not hidden progress.
//!
//! The module list below is grouped the same way, so the
//! entry points are visible before the judgement and
//! recording internals they drive.

// Entry points Android and the dual-run harness drive.
pub mod chain_finish;
pub mod dual_run;
pub mod guest;
pub mod present;
pub mod recorder;
pub mod swap_gate;

// The refusal contract every judgement names, moved here
// ahead of the old tree's deletion.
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
#[allow(dead_code)]
pub(crate) mod memory_type;
pub mod pipeline;
pub mod pipeline_key;
pub mod scene;
pub mod shader;
pub mod surface_cache;
pub mod surface_index;
pub mod texture_cache;

// Test fixtures and the frozen golden pictures recorded
// from the proven renderer.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod fixtures;
#[cfg(test)]
#[allow(dead_code)]
pub(crate) mod golden;

/// Which renderer a run selects. The refounded renderer
/// is the Android default; the proven direct-Vulkan
/// renderer is the explicit opt-out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererChoice {
    Proven,
    Refounded,
}

/// Judge a `VITARS_RENDERER` value. Absence and the exact
/// `refounded` value select the refounded default; the
/// exact `proven` opt-out and any typo keep the proven
/// renderer, so a misspelled diagnostic value cannot
/// silently change the backend under test.
pub fn select_renderer(value: Option<&str>) -> RendererChoice {
    match value {
        None | Some("refounded") => RendererChoice::Refounded,
        _ => RendererChoice::Proven,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absence_and_the_exact_value_select_the_refounded_default() {
        assert_eq!(select_renderer(None), RendererChoice::Refounded);
        assert_eq!(select_renderer(Some("")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("new")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("Refounded")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("proven")), RendererChoice::Proven);
        assert_eq!(
            select_renderer(Some("refounded")),
            RendererChoice::Refounded
        );
    }
}
