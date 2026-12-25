//! The scene plan's scale and depth gates: whether the
//! final pass may render at twice the guest extent, and
//! whether its depth attachment has no reader at all.
//! Both judgements are pure over the facts planning
//! already holds, so each denying fact is pinned by a
//! test instead of resting on a long boolean chain in
//! the planner. The one fact each gate cannot hold
//! cheaply - the per-draw scan - stays a closure the
//! gate calls only where the cheap facts still allow,
//! exactly where the planner's chain reached it.

/// The depth attachment no reader touches: no stencil
/// plane (which already covers a named stencil surface,
/// a hand-off and a later sample), no load, store or
/// sampled retention, and no draw whose depth state
/// needs the test. The pass then spells depthless.
pub(super) struct DepthUnusedGate {
    pub(super) depth_only: bool,
    pub(super) stencil_needed: bool,
    pub(super) depth_load: bool,
    pub(super) depth_store: bool,
    pub(super) depth_sample_store: bool,
}

impl DepthUnusedGate {
    /// `draw_needs_depth` answers whether any rasterising
    /// draw lacks a program or needs the depth test; it
    /// runs only where the cheap facts still allow.
    pub(super) fn allows(self, draw_needs_depth: impl FnOnce() -> bool) -> bool {
        !self.depth_only
            && !self.stencil_needed
            && !self.depth_load
            && !self.depth_store
            && !self.depth_sample_store
            && !draw_needs_depth()
    }
}

/// Internal resolution: the final pass at twice the
/// guest extent, only where every extent the pass
/// touches is either scaled with it or provably
/// extent-free. Single sample (the scale replaces the
/// guest's multisampling question, it does not compound
/// it), byte colour (the readback box-resolves
/// exactly), no destination or self-window reads
/// (texel-space reads of the attachment), no
/// window-position or explicit-derivative reads (pixel
/// coordinates would double, per-pixel differences
/// halve), and no depth hand-off (a retained depth
/// surface names the guest extent). A GPU composition
/// seed blits upscaled in exact nearest blocks, so the
/// format must blit; a GPU seed that decodes at the
/// guest extent into the attachment whole would need
/// upscaling, so it stays native. Any other shape keeps
/// the pass native rather than refusing the chain: the
/// setting sharpens the frames it can prove and leaves
/// the rest exactly as the device drew them.
pub(super) struct ScaleGate {
    pub(super) depth_only: bool,
    pub(super) requested: bool,
    pub(super) draws_anything: bool,
    pub(super) samples: u32,
    pub(super) raw: bool,
    pub(super) byte_colour: bool,
    pub(super) self_window: bool,
    pub(super) depth_handoff: bool,
    pub(super) extent_fits: bool,
    pub(super) seed_blits: bool,
    pub(super) seed_decodes: bool,
}

impl ScaleGate {
    /// `fragment_reads` answers `(destination, window)`
    /// for the scene's rasterising draws; it runs only
    /// where the cheap facts still allow, before the
    /// extent and seed facts are judged, as the planner's
    /// chain ordered them.
    pub(super) fn allows(self, fragment_reads: impl FnOnce() -> (bool, bool)) -> bool {
        if self.depth_only
            || !self.requested
            || !self.draws_anything
            || self.samples != 1
            || self.raw
            || !self.byte_colour
            || self.self_window
            || self.depth_handoff
        {
            return false;
        }
        let (dest_read, window_dependent) = fragment_reads();
        !dest_read && !window_dependent && self.extent_fits && self.seed_blits && !self.seed_decodes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn depth_gate() -> DepthUnusedGate {
        DepthUnusedGate {
            depth_only: false,
            stencil_needed: false,
            depth_load: false,
            depth_store: false,
            depth_sample_store: false,
        }
    }

    #[test]
    fn depth_unused_allows_only_with_no_reader() {
        assert!(depth_gate().allows(|| false));
        assert!(!depth_gate().allows(|| true));
        for deny in [
            DepthUnusedGate {
                depth_only: true,
                ..depth_gate()
            },
            DepthUnusedGate {
                stencil_needed: true,
                ..depth_gate()
            },
            DepthUnusedGate {
                depth_load: true,
                ..depth_gate()
            },
            DepthUnusedGate {
                depth_store: true,
                ..depth_gate()
            },
            DepthUnusedGate {
                depth_sample_store: true,
                ..depth_gate()
            },
        ] {
            // A cheap denial never scans the draws.
            assert!(!deny.allows(|| panic!("draw scan reached")));
        }
    }

    fn scale_gate() -> ScaleGate {
        ScaleGate {
            depth_only: false,
            requested: true,
            draws_anything: true,
            samples: 1,
            raw: false,
            byte_colour: true,
            self_window: false,
            depth_handoff: false,
            extent_fits: true,
            seed_blits: true,
            seed_decodes: false,
        }
    }

    #[test]
    fn scale_allows_only_the_provable_shape() {
        assert!(scale_gate().allows(|| (false, false)));
        assert!(!scale_gate().allows(|| (true, false)));
        assert!(!scale_gate().allows(|| (false, true)));
        for deny in [
            ScaleGate {
                depth_only: true,
                ..scale_gate()
            },
            ScaleGate {
                requested: false,
                ..scale_gate()
            },
            ScaleGate {
                draws_anything: false,
                ..scale_gate()
            },
            ScaleGate {
                samples: 4,
                ..scale_gate()
            },
            ScaleGate {
                raw: true,
                ..scale_gate()
            },
            ScaleGate {
                byte_colour: false,
                ..scale_gate()
            },
            ScaleGate {
                self_window: true,
                ..scale_gate()
            },
            ScaleGate {
                depth_handoff: true,
                ..scale_gate()
            },
        ] {
            // A cheap denial never scans the fragment programs.
            assert!(!deny.allows(|| panic!("fragment scan reached")));
        }
        for deny in [
            ScaleGate {
                extent_fits: false,
                ..scale_gate()
            },
            ScaleGate {
                seed_blits: false,
                ..scale_gate()
            },
            ScaleGate {
                seed_decodes: true,
                ..scale_gate()
            },
        ] {
            assert!(!deny.allows(|| (false, false)));
        }
    }
}
