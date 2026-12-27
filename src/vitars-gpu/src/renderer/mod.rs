//! The refounded Vulkan renderer, written from zero.
//!
//! Restarted 2026-12-27 after the move-based restructure was
//! rejected: relocating the old scene modules beside the old
//! renderer kept every duplicated ladder and grew the tree to
//! 351 files, which is organisation, not refoundation. This
//! module is the replacement, built under the rules in
//! `docs/vulkan-restructure.md`:
//!
//! - no old renderer body is moved or copied here. Behaviour
//!   is re-derived from GXM semantics, the refusal contract
//!   and the oracle tests that pin current progress;
//! - Vita3K is the reference for organisation, shape and
//!   performance only: division by lifetime, caches keyed by
//!   identity, eligibility judged once, no per-draw
//!   allocation. It is GPL and Vitars is MIT, so no code,
//!   tables or assets come from it;
//! - the old renderer stays the default and wgpu stays the
//!   fallback until dual-run pixel and refusal comparison on
//!   lavapipe, speed measurement old against new, and phone
//!   proof on the Samsung A15 all pass. The swap that deletes
//!   the old tree is one commit, after those gates;
//! - every file here owns one lifetime and stays inside the
//!   size budget the design document sets. A file that wants
//!   to grow past it is split by responsibility, never by
//!   ladder step, and the file count is reported, not hidden.
//!
//! Landed so far, the foundation the rest stands on:
//! `frame_ring` (slots in flight, fence-gated rewind,
//! allocation counting), `surface_index` (retained surfaces by
//! guest address range), `pipeline_key` (identity as a hash of
//! truncated baked state) and `eligibility` (whole-scene
//! judgement once, in refusal-contract order). None of it is
//! wired into the Android frame loop yet: the shipped default
//! is still the old renderer, and this module changes nothing
//! a phone can see until the gates above say otherwise.

pub mod eligibility;
pub mod frame_ring;
pub mod pipeline_key;
pub mod surface_index;

/// Which renderer a run selects. The old renderer is the
/// default until the swap gate; the refounded one is opt-in
/// for dual-run comparison and is never selected silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RendererChoice {
    Old,
    Refounded,
}

/// Judge a `VITARS_RENDERER` value. Only the exact opt-in
/// selects the refounded renderer; anything else, including
/// absence and typos, keeps the proven default.
pub fn select_renderer(value: Option<&str>) -> RendererChoice {
    match value {
        Some("refounded") => RendererChoice::Refounded,
        _ => RendererChoice::Old,
    }
}

/// The foundation state one renderer instance owns: the frame
/// ring, the surface index and the eligibility ledger. Device,
/// caches and recording join it file by file; nothing outside
/// this struct owns Vulkan objects in the finished renderer.
#[derive(Debug, Default)]
pub struct Foundation {
    pub frames: frame_ring::FrameRing,
    pub surfaces: surface_index::SurfaceIndex,
    pub eligibility: eligibility::EligibilityLedger,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_opt_in_selects_the_refounded_renderer() {
        assert_eq!(select_renderer(None), RendererChoice::Old);
        assert_eq!(select_renderer(Some("")), RendererChoice::Old);
        assert_eq!(select_renderer(Some("new")), RendererChoice::Old);
        assert_eq!(select_renderer(Some("Refounded")), RendererChoice::Old);
        assert_eq!(
            select_renderer(Some("refounded")),
            RendererChoice::Refounded
        );
    }

    #[test]
    fn the_foundation_starts_empty_and_old_by_default() {
        let foundation = Foundation::default();
        assert_eq!(foundation.frames.in_flight(), 0);
        assert!(foundation.surfaces.is_empty());
        assert_eq!(foundation.eligibility.judged(), 0);
    }
}
