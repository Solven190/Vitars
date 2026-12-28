//! The refounded Vulkan renderer.
//!
//! This is the replacement for the proven direct-Vulkan
//! renderer, organised by lifetime rather than by ladder
//! step: device and frame ownership, guest judgement,
//! recording, retained surfaces, and presentation. Vita3K
//! is the organisation and performance reference only; no
//! code or assets come from it.
//!
//! Activation is explicit and narrow. The proven renderer
//! remains the Android default, wgpu remains the fallback,
//! and this renderer runs only behind
//! `VITARS_RENDERER=refounded`. The old Vulkan tree and
//! wgpu are deleted only after the swap gates in
//! `docs/vulkan-restructure.md` pass and the phone proves
//! the new path; until then their presence is a named gate,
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
pub mod frame_ring;
pub mod guest_depth;
pub mod guest_window;
pub mod pipeline;
pub mod pipeline_key;
pub mod scene;
pub mod shader;
pub mod surface_cache;
pub mod surface_index;
pub mod texture_cache;

/// Which renderer a run selects. The proven direct-Vulkan
/// renderer is the Android default until the swap gate; the
/// refounded one is opt-in for dual-run comparison and is
/// never selected silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererChoice {
    Proven,
    Refounded,
}

/// Judge a `VITARS_RENDERER` value. Only the exact opt-in
/// selects the refounded renderer; anything else, including
/// absence and typos, keeps the proven default.
pub fn select_renderer(value: Option<&str>) -> RendererChoice {
    match value {
        Some("refounded") => RendererChoice::Refounded,
        _ => RendererChoice::Proven,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_opt_in_selects_the_refounded_renderer() {
        assert_eq!(select_renderer(None), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("new")), RendererChoice::Proven);
        assert_eq!(select_renderer(Some("Refounded")), RendererChoice::Proven);
        assert_eq!(
            select_renderer(Some("refounded")),
            RendererChoice::Refounded
        );
    }
}
