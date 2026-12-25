//! The scene plan's gates: whether the final pass may
//! render at twice the guest extent, whether its depth
//! attachment has no reader at all, whether destination
//! reads take the input attachment, whether the pass
//! renders into the retained colour image itself,
//! whether a self window may convert out of the colour
//! attachment, and which format features that attachment
//! must carry. Each
//! judgement is pure over the facts planning already
//! holds, so each denying fact is pinned by a test
//! instead of resting on a long boolean chain in the
//! planner. The facts a gate cannot hold cheaply - the
//! per-draw scans, the device format query - stay
//! closures the gate calls only where the cheap facts
//! still allow, exactly where the planner's chain
//! reached them.

use ash::vk;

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

/// Destination reads through the input attachment
/// instead of splitting the pass to copy the colour
/// surface a draw: single-sample (a multisampled read
/// keeps its per-sample copy), a colour kind that blends
/// (raw64 words keep theirs), and a device that binds
/// input attachments at all. Judged before planning, so
/// every pipeline in the scene is built against the pass
/// variant the scene will draw in; a wrong fact here
/// either binds a feedback loop the device cannot serve
/// or splits every destination reader's pass for nothing.
pub(super) struct DestInputGate {
    pub(super) depth_only: bool,
    pub(super) samples: u32,
    pub(super) raw_colour: bool,
    pub(super) per_stage_input_attachments: u32,
    pub(super) set_input_attachments: u32,
}

impl DestInputGate {
    /// `enabled` is the opt-out knob, `format_ok` the
    /// device format query and `reader` whether any
    /// rasterising draw reads the destination past the
    /// dual-source lowering; each runs only where the
    /// facts before it still allow, in the planner's
    /// original order, so no query or scan runs where
    /// the chain short-circuited before it.
    pub(super) fn allows(
        self,
        enabled: impl FnOnce() -> bool,
        format_ok: impl FnOnce() -> bool,
        reader: impl FnOnce() -> bool,
    ) -> bool {
        !self.depth_only
            && enabled()
            && self.samples == 1
            && !self.raw_colour
            && format_ok()
            && self.per_stage_input_attachments >= 1
            && self.set_input_attachments >= 1
            && reader()
    }
}

/// Rendering into the retained colour image itself
/// instead of seeding a pooled attachment from it:
/// single-sample, unscaled, retained again by this
/// pass, and not also bound as a texture here, which
/// would be a feedback loop the seed copy hid. A self
/// window converts out of the attachment, which an
/// adopted image may not sample from, so it keeps the
/// seed copy too.
pub(super) struct AdoptColourGate {
    pub(super) depth_only: bool,
    pub(super) requested: bool,
    pub(super) scale: u32,
    pub(super) self_window: bool,
    pub(super) samples: u32,
    pub(super) retain_colour: bool,
}

impl AdoptColourGate {
    /// `load_unbound` answers whether the start loads
    /// the retained GPU image and no direct bind names
    /// that image as a texture; it runs only where the
    /// cheap facts still allow.
    pub(super) fn allows(self, load_unbound: impl FnOnce() -> bool) -> bool {
        !self.depth_only
            && self.requested
            && self.scale == 1
            && !self.self_window
            && self.samples == 1
            && self.retain_colour
            && load_unbound()
    }
}

/// A self window converting out of the colour
/// attachment: single-sample with a colour target at
/// all, judged on the exact window spelling alone,
/// before planning. A binding the judgement then keeps
/// on an earlier answer costs the sampled requirement
/// below, never correctness; a window the gate misses
/// would sample an attachment whose format was never
/// required to sample.
pub(super) struct SelfWindowGate {
    pub(super) depth_only: bool,
    pub(super) samples: u32,
}

impl SelfWindowGate {
    /// `window_bound` answers whether any rasterising
    /// draw binds the target's own surface in a spelling
    /// the self window takes; it runs only where the
    /// cheap facts still allow.
    pub(super) fn allows(self, window_bound: impl FnOnce() -> bool) -> bool {
        !self.depth_only && self.samples == 1 && window_bound()
    }
}

/// The format features the colour attachment must
/// carry, judged up front so a device that cannot
/// serve the pass refuses whole instead of failing at
/// image creation: attach and read back always, blend
/// unless the colour is raw64 words, take the seeding
/// copy when composing - sampled as the seed texture
/// at a multisample count - and sample where a self
/// window converts out of it.
pub(super) struct ColourRequired {
    pub(super) raw_colour: bool,
    pub(super) loads: bool,
    pub(super) samples: u32,
    pub(super) self_window: bool,
}

impl ColourRequired {
    pub(super) fn flags(self) -> vk::FormatFeatureFlags {
        let mut required =
            vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
        if !self.raw_colour {
            required |= vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND;
        }
        if self.loads {
            required |= vk::FormatFeatureFlags::TRANSFER_DST;
            if self.samples > 1 {
                required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
        }
        if self.self_window {
            required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
        }
        required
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

    fn dest_gate() -> DestInputGate {
        DestInputGate {
            depth_only: false,
            samples: 1,
            raw_colour: false,
            per_stage_input_attachments: 1,
            set_input_attachments: 1,
        }
    }

    #[test]
    fn dest_input_allows_only_the_servable_shape() {
        assert!(dest_gate().allows(|| true, || true, || true));
        // The knob, the format and the reader each deny
        // whole, and a denial never reaches the next seam.
        assert!(!dest_gate().allows(
            || false,
            || panic!("format query reached"),
            || panic!("reader scan reached")
        ));
        assert!(!dest_gate().allows(|| true, || false, || panic!("reader scan reached")));
        assert!(!dest_gate().allows(|| true, || true, || false));
        // A depth-only pass never reads the knob.
        assert!(!DestInputGate {
            depth_only: true,
            ..dest_gate()
        }
        .allows(
            || panic!("knob read reached"),
            || panic!("format query reached"),
            || panic!("reader scan reached")
        ));
        for deny in [
            DestInputGate {
                samples: 4,
                ..dest_gate()
            },
            DestInputGate {
                raw_colour: true,
                ..dest_gate()
            },
        ] {
            // Neither shape queries the device format.
            assert!(!deny.allows(|| true, || panic!("format query reached"), || {
                panic!("reader scan reached")
            }));
        }
        for deny in [
            DestInputGate {
                per_stage_input_attachments: 0,
                ..dest_gate()
            },
            DestInputGate {
                set_input_attachments: 0,
                ..dest_gate()
            },
        ] {
            // A device binding no input attachment never
            // scans the draws for a reader.
            assert!(!deny.allows(|| true, || true, || panic!("reader scan reached")));
        }
    }

    fn adopt_gate() -> AdoptColourGate {
        AdoptColourGate {
            depth_only: false,
            requested: true,
            scale: 1,
            self_window: false,
            samples: 1,
            retain_colour: true,
        }
    }

    #[test]
    fn adopt_colour_allows_only_the_unbound_load() {
        assert!(adopt_gate().allows(|| true));
        assert!(!adopt_gate().allows(|| false));
        for deny in [
            AdoptColourGate {
                depth_only: true,
                ..adopt_gate()
            },
            AdoptColourGate {
                requested: false,
                ..adopt_gate()
            },
            AdoptColourGate {
                scale: 2,
                ..adopt_gate()
            },
            AdoptColourGate {
                self_window: true,
                ..adopt_gate()
            },
            AdoptColourGate {
                samples: 4,
                ..adopt_gate()
            },
            AdoptColourGate {
                retain_colour: false,
                ..adopt_gate()
            },
        ] {
            // A cheap denial never scans the direct binds.
            assert!(!deny.allows(|| panic!("bind scan reached")));
        }
    }

    #[test]
    fn self_window_allows_only_the_single_sample_colour_pass() {
        let gate = || SelfWindowGate {
            depth_only: false,
            samples: 1,
        };
        assert!(gate().allows(|| true));
        assert!(!gate().allows(|| false));
        for deny in [
            SelfWindowGate {
                depth_only: true,
                ..gate()
            },
            SelfWindowGate {
                samples: 4,
                ..gate()
            },
        ] {
            // A cheap denial never scans the bound textures.
            assert!(!deny.allows(|| panic!("texture scan reached")));
        }
    }

    fn colour_required() -> ColourRequired {
        ColourRequired {
            raw_colour: false,
            loads: false,
            samples: 1,
            self_window: false,
        }
    }

    #[test]
    fn colour_required_names_each_feature_fact() {
        use vk::FormatFeatureFlags as F;
        // A clearing single-sample pass attaches, blends
        // and reads back, and nothing more.
        assert_eq!(
            colour_required().flags(),
            F::COLOR_ATTACHMENT | F::TRANSFER_SRC | F::COLOR_ATTACHMENT_BLEND
        );
        // Raw64 words never blend.
        assert_eq!(
            ColourRequired {
                raw_colour: true,
                ..colour_required()
            }
            .flags(),
            F::COLOR_ATTACHMENT | F::TRANSFER_SRC
        );
        // A single-sample load takes the seeding copy;
        // a multisampled load also samples as its seed.
        assert_eq!(
            ColourRequired {
                loads: true,
                ..colour_required()
            }
            .flags(),
            F::COLOR_ATTACHMENT
                | F::TRANSFER_SRC
                | F::COLOR_ATTACHMENT_BLEND
                | F::TRANSFER_DST
        );
        assert_eq!(
            ColourRequired {
                loads: true,
                samples: 4,
                ..colour_required()
            }
            .flags(),
            F::COLOR_ATTACHMENT
                | F::TRANSFER_SRC
                | F::COLOR_ATTACHMENT_BLEND
                | F::TRANSFER_DST
                | F::SAMPLED_IMAGE
        );
        // Multisampling alone, clearing, samples nothing.
        assert_eq!(
            ColourRequired {
                samples: 4,
                ..colour_required()
            }
            .flags(),
            colour_required().flags()
        );
        // A self window samples the attachment it
        // converts out of, load or clear.
        assert_eq!(
            ColourRequired {
                self_window: true,
                ..colour_required()
            }
            .flags(),
            colour_required().flags() | F::SAMPLED_IMAGE
        );
    }
}
