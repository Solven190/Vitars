//! The scene plan's gates: whether the final pass may
//! render at twice the guest extent, whether its depth
//! attachment has no reader at all, whether destination
//! reads take the input attachment, whether the pass
//! renders into the retained colour image itself,
//! whether a self window may convert out of the colour
//! attachment, which format features that attachment
//! must carry, whether a raw multisample pass expands
//! or seeds its stored grid, whether a sampled
//! depth surface is retained for the chain, whether a
//! depth hand-off can transfer at all, whether the
//! framebuffer sample counts carry a multisample
//! guest count, what sample count the scene
//! rasterises at, and the static limits a scene
//! refuses past. Each judgement is pure over the facts
//! planning already holds, so each denying fact is
//! pinned by a test instead of resting on a long
//! boolean chain in the planner. The facts a gate
//! cannot hold cheaply - the per-draw scans, the
//! device format query - stay
//! closures the gate calls only where the cheap facts
//! still allow, exactly where the planner's chain
//! reached them.

use ash::vk;

use super::{ColourKind, DepthIntent, has_stencil, sample_flags};
#[cfg(test)]
use super::DepthKey;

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

/// The facts one scene's scale gate derives from,
/// as planning already holds them: the asked scale,
/// the colour kind, the depth intent and sampled
/// retention, the guest extent, the colour format's
/// features, and whether the seed loads the retained
/// GPU image or decodes at the guest extent.
#[derive(Clone, Copy)]
pub(super) struct ScaleGateFacts {
    pub(super) depth_only: bool,
    pub(super) requested_scale: u32,
    pub(super) draws_anything: bool,
    pub(super) samples: u32,
    pub(super) raw: bool,
    pub(super) colour: ColourKind,
    pub(super) self_window: bool,
    pub(super) depth_intent: DepthIntent,
    pub(super) depth_sample_store: bool,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) colour_features: vk::FormatFeatureFlags,
    pub(super) gpu_seed: bool,
    pub(super) decode_seed: bool,
}

impl ScaleGate {
    /// The gate for one scene: a scale past native is
    /// the request, only the byte colour kinds
    /// box-resolve exact, any depth load, store or
    /// sampled retention is the hand-off, the doubled
    /// extent must stand under the surface cap and
    /// the device's own extent, and a GPU seed blits
    /// only where the format blits both ways.
    /// `extent_ok` answers the device extent for the
    /// doubled shape; it runs only where the cap
    /// already carries it, as the planner ordered it.
    pub(super) fn assemble(
        facts: ScaleGateFacts,
        extent_ok: impl FnOnce(u32, u32) -> bool,
    ) -> Self {
        Self {
            depth_only: facts.depth_only,
            requested: facts.requested_scale > 1,
            draws_anything: facts.draws_anything,
            samples: facts.samples,
            raw: facts.raw,
            byte_colour: matches!(facts.colour, ColourKind::Unorm8 | ColourKind::Srgb8),
            self_window: facts.self_window,
            depth_handoff: facts.depth_intent.load.is_some()
                || facts.depth_intent.store.is_some()
                || facts.depth_sample_store,
            extent_fits: facts.width * 2 <= vitars_platform::gpu::MAX_SURFACE_EXTENT
                && facts.height * 2 <= vitars_platform::gpu::MAX_SURFACE_EXTENT
                && extent_ok(facts.width * 2, facts.height * 2),
            seed_blits: !facts.gpu_seed
                || facts.colour_features.contains(
                    vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST,
                ),
            seed_decodes: facts.decode_seed,
        }
    }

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

/// What a raw multisample pass does with its stored
/// grid at the end of the pass.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum RawExpand {
    /// No expansion: the pass is not raw, or its
    /// surface is not retained, so nothing reads the
    /// grid back per sample.
    Skip,
    /// The grid is retained but the colour format
    /// cannot sample per sample, so the raw grid
    /// cannot be kept exact and the scene refuses
    /// whole rather than resolving into it.
    Refuse,
    /// Expand the multisampled attachment per sample
    /// into the stored grid.
    Expand,
}

/// A raw pass retaining its surface expands the
/// multisampled attachment per sample: the format must
/// sample at the guest count, or the scene refuses by
/// name. A wrong fact here either resolves into a grid
/// the guest reads back per sample - a wrong picture -
/// or refuses a scene the device could serve exact.
pub(super) struct RawExpandGate {
    pub(super) raw: bool,
    pub(super) retain_colour: bool,
    pub(super) sampled_feature: bool,
}

impl RawExpandGate {
    /// `sampled_counts_ok` answers whether the device
    /// samples the colour format at the guest count;
    /// it runs only where the cheap facts still need
    /// the expansion, before the sampled feature is
    /// judged, as the planner's chain ordered them.
    pub(super) fn verdict(self, sampled_counts_ok: impl FnOnce() -> bool) -> RawExpand {
        if !self.raw || !self.retain_colour {
            return RawExpand::Skip;
        }
        if sampled_counts_ok() && self.sampled_feature {
            RawExpand::Expand
        } else {
            RawExpand::Refuse
        }
    }
}

/// A raw composition seed contracts the stored grid per
/// sample, naming its sample index: without sample-rate
/// shading every sample would load the same stored
/// texel, so the load refuses by name. A raw clear
/// needs no seed and still draws, and a pass that is
/// not raw seeds by the ordinary copy whatever the
/// device shades at.
pub(super) struct RawSeedGate {
    pub(super) raw: bool,
    pub(super) loads: bool,
}

impl RawSeedGate {
    /// `sample_rate_shading` answers whether the device
    /// shades per sample; it runs only where the cheap
    /// facts still need the seed.
    pub(super) fn refuses(self, sample_rate_shading: impl FnOnce() -> bool) -> bool {
        self.raw && self.loads && !sample_rate_shading()
    }
}

/// A depth surface a later pass samples is retained for
/// the chain whether or not the guest stores it, unless
/// the guest store already retains it. An unnamed depth
/// surface has no key to retain under. An empty sampled
/// depth-only pass retains its clear the same way, as
/// the wgpu chain registers its converted depth; it
/// still neither loads nor stores. A wrong fact here
/// either drops a surface a later pass samples - it
/// then reads cleared depth - or retains a second copy
/// under the store's own key.
pub(super) struct DepthSampleStoreGate {
    pub(super) retain_depth_sample: bool,
    pub(super) guest_store: bool,
    pub(super) depth_named: bool,
}

impl DepthSampleStoreGate {
    pub(super) fn allows(self) -> bool {
        self.retain_depth_sample && !self.guest_store && self.depth_named
    }
}

/// A depth hand-off copies through the depth format:
/// a guest store, a load a retained surface serves, or
/// a retention for a later sample. A load naming
/// nothing retained copies nothing and starts cleared,
/// so it is no hand-off here. At a multisample count
/// the retained image itself is per-sample and loads
/// and stores by copies between same-count attachments,
/// so the format must carry transfer usage at that
/// count; at any count the copies need the format's
/// transfer features both ways. A wrong fact here
/// either drops a surface the chain reads back - a
/// later pass then tests cleared depth - or refuses a
/// scene whose depth never leaves the attachment.
#[derive(Clone, Copy)]
pub(super) struct DepthHandoffGate {
    pub(super) samples: u32,
    pub(super) depth_store: bool,
    pub(super) depth_load: bool,
    pub(super) depth_sample_store: bool,
}

impl DepthHandoffGate {
    fn present(self) -> bool {
        self.depth_store || self.depth_load || self.depth_sample_store
    }

    /// `transfer_counts_ok` answers whether the device
    /// carries the depth format as a depth attachment
    /// with transfer usage both ways at the guest
    /// count; it runs only where a multisampled
    /// hand-off still needs it.
    pub(super) fn refuses_msaa_transfer(
        self,
        transfer_counts_ok: impl FnOnce() -> bool,
    ) -> bool {
        self.samples > 1 && self.present() && !transfer_counts_ok()
    }

    /// The format features the hand-off copies need,
    /// judged at any sample count: a single-sample
    /// hand-off copies just the same.
    pub(super) fn refuses_transfer_features(self, features: vk::FormatFeatureFlags) -> bool {
        self.present()
            && !features.contains(
                vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST,
            )
    }
}

/// A multisample pass renders its colour attachment
/// and its resolve at the guest count, so that count
/// must be one the colour format attaches at and one
/// every framebuffer attachment kind carries: colour
/// and depth always, stencil only where the depth
/// format has a stencil plane to attach. A wrong fact
/// here either creates attachments at a count the
/// device never promised - a validation failure or a
/// wrong picture - or refuses a scene the device
/// could serve exact. A single-sample pass asks none
/// of it: one sample is the count every attachment
/// already spells.
pub(super) struct MsaaFramebufferGate {
    pub(super) samples: u32,
    pub(super) sample_flag: vk::SampleCountFlags,
    pub(super) framebuffer_colour: vk::SampleCountFlags,
    pub(super) framebuffer_depth: vk::SampleCountFlags,
    pub(super) framebuffer_stencil: vk::SampleCountFlags,
    pub(super) has_stencil: bool,
}

impl MsaaFramebufferGate {
    /// The gate for one scene's count: the count's
    /// own flag, each framebuffer limit in the slot
    /// its attachment reads, and whether the depth
    /// format carries a stencil plane to carry.
    pub(super) fn assemble(
        samples: u32,
        limits: vk::PhysicalDeviceLimits,
        depth_format: vk::Format,
    ) -> Self {
        Self {
            samples,
            sample_flag: sample_flags(samples),
            framebuffer_colour: limits.framebuffer_color_sample_counts,
            framebuffer_depth: limits.framebuffer_depth_sample_counts,
            framebuffer_stencil: limits.framebuffer_stencil_sample_counts,
            has_stencil: has_stencil(depth_format),
        }
    }

    /// `colour_counts` answers the sample counts the
    /// device attaches the colour format at, or `None`
    /// where it cannot attach it at all; it runs only
    /// at a multisample count, before the framebuffer
    /// limits are judged, as the planner ordered it.
    pub(super) fn refuses(
        self,
        colour_counts: impl FnOnce() -> Option<vk::SampleCountFlags>,
    ) -> bool {
        if self.samples <= 1 {
            return false;
        }
        !colour_counts().is_some_and(|counts| counts.contains(self.sample_flag))
            || !self.framebuffer_colour.contains(self.sample_flag)
            || !self.framebuffer_depth.contains(self.sample_flag)
            || (self.has_stencil && !self.framebuffer_stencil.contains(self.sample_flag))
    }
}

/// What sample count a scene rasterises at, or the
/// refusal that decides it instead.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum SampleCount {
    Samples(u32),
    /// A diagnostic knob is set: the scene refuses
    /// whole so the knob's spelling is never mixed
    /// into a planned pass.
    RefuseDiagnostic,
    /// The guest multisample state has no exact
    /// spelling here, so the scene refuses whole
    /// rather than rasterising at an invented count.
    RefuseTargetMsaa,
}

/// The attachments' sample count. A scene that draws
/// nothing is exactly its clear at any count, so it
/// stays single-sample and its depth hand-off keeps
/// the exact single-sample spelling, and no diagnostic
/// knob refuses a clear. A depth-only pass captures no
/// count for its absent target, and a forced count
/// would invent per-sample depth no guest surface
/// holds. A raw64 surface rasterises single-sample
/// whatever the guest mode names. Every other scene
/// takes the guest count the setting decides. A wrong
/// fact here either rasterises the whole scene at a
/// count its stored grid never spelled - a wrong
/// picture - or refuses a clear no knob should touch.
pub(super) struct SampleCountGate {
    pub(super) draws_anything: bool,
    pub(super) depth_only: bool,
    pub(super) raw_colour: bool,
}

impl SampleCountGate {
    /// The gate for one scene: whether it draws,
    /// whether it is depth-only, and the colour kind
    /// the planner derived once, whose raw spelling
    /// alone keeps the scene single-sample.
    pub(super) fn assemble(draws_anything: bool, depth_only: bool, colour: ColourKind) -> Self {
        Self {
            draws_anything,
            depth_only,
            raw_colour: colour == ColourKind::Raw64,
        }
    }

    /// `diagnostic` answers whether a diagnostic knob
    /// is set and `guest_count` the count the guest
    /// mode and setting decide, or `None` where that
    /// state has no exact spelling; each runs only
    /// where the facts before it still need it, in
    /// the planner's original order, so no knob is
    /// read for a clear and no setting is read where
    /// the count is already single-sample.
    pub(super) fn verdict(
        self,
        diagnostic: impl FnOnce() -> bool,
        guest_count: impl FnOnce() -> Option<u32>,
    ) -> SampleCount {
        if !self.draws_anything {
            return SampleCount::Samples(1);
        }
        if diagnostic() {
            return SampleCount::RefuseDiagnostic;
        }
        if self.depth_only || self.raw_colour {
            return SampleCount::Samples(1);
        }
        match guest_count() {
            Some(samples) => SampleCount::Samples(samples),
            None => SampleCount::RefuseTargetMsaa,
        }
    }
}

/// The static limits a scene refuses past, judged at
/// the points the planner already reached them so
/// refusal precedence against the device queries
/// between them never moves: the target extent and
/// the draw count before anything is planned, the
/// raw stored grid once its extent is spelled, and
/// the bound descriptor sets once the device limits
/// are read. A wrong bound here either refuses a
/// scene the device could serve exact or plans one
/// past a cap its attachments or set binding cannot
/// spell.
#[derive(Clone, Copy)]
pub(super) struct SceneLimitsGate {
    pub(super) extent_cap: u32,
}

impl SceneLimitsGate {
    /// The standing limits every scene plans under:
    /// the surface extent cap the guest surfaces
    /// themselves spell.
    pub(super) fn standing() -> Self {
        Self {
            extent_cap: vitars_platform::gpu::MAX_SURFACE_EXTENT,
        }
    }

    /// The raster extent itself: an empty axis spells
    /// no surface, and either axis past the cap
    /// refuses whole.
    pub(super) fn extent_refuses(self, width: u32, height: u32) -> bool {
        width == 0 || height == 0 || width > self.extent_cap || height > self.extent_cap
    }

    /// A raw multisample surface's stored grid is an
    /// image extent of its own: past the cap it
    /// refuses by name. No empty-axis arm: the grid
    /// spells a target the extent gate already
    /// passed, scaled, so it is never empty here.
    pub(super) fn stored_extent_refuses(self, width: u32, height: u32) -> bool {
        width > self.extent_cap || height > self.extent_cap
    }

    /// The draw count bound the planner already
    /// names: past a quarter of the u32 range the
    /// scene refuses whole, at the bound it plans.
    pub(super) fn draw_count_refuses(self, draws: usize) -> bool {
        draws > (u32::MAX / 4) as usize
    }

    /// A draw binds descriptor sets 0 through 3, so a
    /// device binding fewer refuses whole before any
    /// pipeline is planned against a set it cannot
    /// bind.
    pub(super) fn descriptor_sets_refuse(self, sets: u32) -> bool {
        sets < 4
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

    fn scale_facts() -> ScaleGateFacts {
        ScaleGateFacts {
            depth_only: false,
            requested_scale: 2,
            draws_anything: true,
            samples: 1,
            raw: false,
            colour: ColourKind::Unorm8,
            self_window: false,
            depth_intent: DepthIntent {
                load: None,
                store: None,
            },
            depth_sample_store: false,
            width: 960,
            height: 544,
            colour_features: vk::FormatFeatureFlags::empty(),
            gpu_seed: false,
            decode_seed: false,
        }
    }

    #[test]
    fn scale_gate_assembly_spells_every_derivation() {
        // The provable shape assembled whole: the
        // device extent is asked at the doubled shape,
        // and no GPU seed needs no blit feature.
        let gate = ScaleGate::assemble(scale_facts(), |width, height| {
            assert_eq!((width, height), (1920, 1088));
            true
        });
        assert!(gate.requested && gate.byte_colour && !gate.depth_handoff);
        assert!(gate.extent_fits && gate.seed_blits && !gate.seed_decodes);
        assert!(gate.allows(|| (false, false)));
        // Only a scale past native is the request.
        for (scale, requested) in [(0, false), (1, false), (2, true), (3, true)] {
            let gate = ScaleGate::assemble(
                ScaleGateFacts {
                    requested_scale: scale,
                    ..scale_facts()
                },
                |_, _| true,
            );
            assert_eq!(gate.requested, requested, "scale {scale}");
        }
        // Only the byte colour kinds box-resolve exact.
        for (colour, byte) in [
            (ColourKind::Unorm8, true),
            (ColourKind::Srgb8, true),
            (ColourKind::Float16, false),
            (ColourKind::Raw64, false),
        ] {
            let gate = ScaleGate::assemble(
                ScaleGateFacts {
                    colour,
                    ..scale_facts()
                },
                |_, _| true,
            );
            assert_eq!(gate.byte_colour, byte, "{colour:?}");
        }
        // A depth load, a store and a sampled
        // retention are each the hand-off alone.
        let key = DepthKey {
            addr: 0x1000,
            width: 960,
            height: 544,
            format: 0,
            samples: 1,
        };
        for facts in [
            ScaleGateFacts {
                depth_intent: DepthIntent {
                    load: Some(key),
                    store: None,
                },
                ..scale_facts()
            },
            ScaleGateFacts {
                depth_intent: DepthIntent {
                    load: None,
                    store: Some(key),
                },
                ..scale_facts()
            },
            ScaleGateFacts {
                depth_sample_store: true,
                ..scale_facts()
            },
        ] {
            assert!(ScaleGate::assemble(facts, |_, _| true).depth_handoff);
        }
        // The doubled extent at the surface cap fits
        // where the device carries it, and past the
        // cap on either axis the device is never asked.
        let cap = vitars_platform::gpu::MAX_SURFACE_EXTENT;
        let gate = ScaleGate::assemble(
            ScaleGateFacts {
                width: cap / 2,
                height: cap / 2,
                ..scale_facts()
            },
            |width, height| {
                assert_eq!((width, height), (cap, cap));
                true
            },
        );
        assert!(gate.extent_fits);
        for facts in [
            ScaleGateFacts {
                width: cap / 2 + 1,
                ..scale_facts()
            },
            ScaleGateFacts {
                height: cap / 2 + 1,
                ..scale_facts()
            },
        ] {
            let gate = ScaleGate::assemble(facts, |_, _| panic!("device extent reached"));
            assert!(!gate.extent_fits);
        }
        let gate = ScaleGate::assemble(scale_facts(), |_, _| false);
        assert!(!gate.extent_fits);
        // A GPU seed blits only where the format
        // blits both ways; a decode seed decodes
        // whatever the blit facts say.
        for (features, blits) in [
            (vk::FormatFeatureFlags::empty(), false),
            (vk::FormatFeatureFlags::BLIT_SRC, false),
            (vk::FormatFeatureFlags::BLIT_DST, false),
            (
                vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST,
                true,
            ),
        ] {
            let gate = ScaleGate::assemble(
                ScaleGateFacts {
                    colour_features: features,
                    gpu_seed: true,
                    ..scale_facts()
                },
                |_, _| true,
            );
            assert_eq!(gate.seed_blits, blits, "{features:?}");
            assert!(!gate.seed_decodes);
        }
        let gate = ScaleGate::assemble(
            ScaleGateFacts {
                decode_seed: true,
                ..scale_facts()
            },
            |_, _| true,
        );
        assert!(gate.seed_decodes && gate.seed_blits);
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

    fn expand_gate() -> RawExpandGate {
        RawExpandGate {
            raw: true,
            retain_colour: true,
            sampled_feature: true,
        }
    }

    #[test]
    fn raw_expand_refuses_only_a_retained_grid_it_cannot_sample() {
        assert_eq!(expand_gate().verdict(|| true), RawExpand::Expand);
        // Either device fact alone refuses whole: the
        // count query runs even where the format never
        // samples, as the planner ordered it.
        assert_eq!(expand_gate().verdict(|| false), RawExpand::Refuse);
        assert_eq!(
            RawExpandGate {
                sampled_feature: false,
                ..expand_gate()
            }
            .verdict(|| true),
            RawExpand::Refuse
        );
        assert_eq!(
            RawExpandGate {
                sampled_feature: false,
                ..expand_gate()
            }
            .verdict(|| false),
            RawExpand::Refuse
        );
        for skip in [
            RawExpandGate {
                raw: false,
                ..expand_gate()
            },
            RawExpandGate {
                retain_colour: false,
                ..expand_gate()
            },
        ] {
            // A pass keeping no grid never queries the
            // device, whatever its format samples.
            assert_eq!(
                skip.verdict(|| panic!("sample count query reached")),
                RawExpand::Skip
            );
        }
    }

    fn seed_gate() -> RawSeedGate {
        RawSeedGate {
            raw: true,
            loads: true,
        }
    }

    #[test]
    fn raw_seed_refuses_only_a_load_it_cannot_shade_per_sample() {
        assert!(seed_gate().refuses(|| false));
        assert!(!seed_gate().refuses(|| true));
        for allow in [
            RawSeedGate {
                raw: false,
                ..seed_gate()
            },
            RawSeedGate {
                loads: false,
                ..seed_gate()
            },
        ] {
            // A clear, and a pass that is not raw, never
            // ask how the device shades.
            assert!(!allow.refuses(|| panic!("shading query reached")));
        }
    }

    fn sample_store_gate() -> DepthSampleStoreGate {
        DepthSampleStoreGate {
            retain_depth_sample: true,
            guest_store: false,
            depth_named: true,
        }
    }

    #[test]
    fn depth_sample_store_retains_only_an_unstored_named_surface() {
        assert!(sample_store_gate().allows());
        for deny in [
            DepthSampleStoreGate {
                retain_depth_sample: false,
                ..sample_store_gate()
            },
            DepthSampleStoreGate {
                guest_store: true,
                ..sample_store_gate()
            },
            DepthSampleStoreGate {
                depth_named: false,
                ..sample_store_gate()
            },
        ] {
            assert!(!deny.allows());
        }
    }

    fn handoff_gate() -> DepthHandoffGate {
        DepthHandoffGate {
            samples: 4,
            depth_store: true,
            depth_load: false,
            depth_sample_store: false,
        }
    }

    #[test]
    fn depth_handoff_refuses_only_a_transfer_it_cannot_serve() {
        use vk::FormatFeatureFlags as F;
        // Each hand-off arm alone copies through the
        // format, so each alone refuses both ways.
        for gate in [
            handoff_gate(),
            DepthHandoffGate {
                depth_store: false,
                depth_load: true,
                ..handoff_gate()
            },
            DepthHandoffGate {
                depth_store: false,
                depth_sample_store: true,
                ..handoff_gate()
            },
        ] {
            assert!(gate.refuses_msaa_transfer(|| false));
            assert!(!gate.refuses_msaa_transfer(|| true));
            // Either transfer direction missing refuses;
            // both together serve, extra features aside.
            assert!(gate.refuses_transfer_features(F::empty()));
            assert!(gate.refuses_transfer_features(F::TRANSFER_SRC));
            assert!(gate.refuses_transfer_features(F::TRANSFER_DST));
            assert!(!gate.refuses_transfer_features(F::TRANSFER_SRC | F::TRANSFER_DST));
            assert!(!gate
                .refuses_transfer_features(F::TRANSFER_SRC | F::TRANSFER_DST | F::SAMPLED_IMAGE));
        }
        // No hand-off copies nothing, whatever the
        // device carries, and never queries its counts.
        let none = DepthHandoffGate {
            depth_store: false,
            ..handoff_gate()
        };
        assert!(!none.refuses_msaa_transfer(|| panic!("sample count query reached")));
        assert!(!none.refuses_transfer_features(F::empty()));
        // A single-sample hand-off needs no per-sample
        // transfer count and never queries one, but its
        // copy still needs the transfer features.
        let single = DepthHandoffGate {
            samples: 1,
            ..handoff_gate()
        };
        assert!(!single.refuses_msaa_transfer(|| panic!("sample count query reached")));
        assert!(single.refuses_transfer_features(F::TRANSFER_SRC));
        assert!(!single.refuses_transfer_features(F::TRANSFER_SRC | F::TRANSFER_DST));
    }

    fn framebuffer_gate() -> MsaaFramebufferGate {
        use vk::SampleCountFlags as S;
        MsaaFramebufferGate {
            samples: 4,
            sample_flag: S::TYPE_4,
            framebuffer_colour: S::TYPE_1 | S::TYPE_2 | S::TYPE_4,
            framebuffer_depth: S::TYPE_1 | S::TYPE_2 | S::TYPE_4,
            framebuffer_stencil: S::TYPE_1 | S::TYPE_2 | S::TYPE_4,
            has_stencil: true,
        }
    }

    #[test]
    fn msaa_framebuffer_refuses_only_a_count_it_cannot_attach() {
        use vk::SampleCountFlags as S;
        // The guest count alone, or among others, serves
        // every attachment kind.
        assert!(!framebuffer_gate().refuses(|| Some(S::TYPE_4)));
        assert!(!framebuffer_gate().refuses(|| Some(S::TYPE_1 | S::TYPE_2 | S::TYPE_4)));
        // A colour format the device cannot attach at
        // all, or only at another count, refuses whole:
        // the count is exact, never at-least.
        assert!(framebuffer_gate().refuses(|| None));
        assert!(framebuffer_gate().refuses(|| Some(S::empty())));
        assert!(framebuffer_gate().refuses(|| Some(S::TYPE_1 | S::TYPE_2)));
        // Each framebuffer limit missing the count
        // refuses on its own, stencil included where
        // the depth format carries a stencil plane.
        for deny in [
            MsaaFramebufferGate {
                framebuffer_colour: S::TYPE_1 | S::TYPE_2,
                ..framebuffer_gate()
            },
            MsaaFramebufferGate {
                framebuffer_depth: S::TYPE_1 | S::TYPE_2,
                ..framebuffer_gate()
            },
            MsaaFramebufferGate {
                framebuffer_stencil: S::TYPE_1 | S::TYPE_2,
                ..framebuffer_gate()
            },
        ] {
            // The colour query still runs first, as the
            // planner ordered it, even where a limit
            // already denies the count.
            let queried = std::cell::Cell::new(false);
            assert!(deny.refuses(|| {
                queried.set(true);
                Some(S::TYPE_4)
            }));
            assert!(queried.get());
        }
        // No stencil plane, no stencil limit to carry:
        // the same missing stencil count serves.
        assert!(!MsaaFramebufferGate {
            framebuffer_stencil: S::TYPE_1 | S::TYPE_2,
            has_stencil: false,
            ..framebuffer_gate()
        }
        .refuses(|| Some(S::TYPE_4)));
        // A two-sample guest count is its own flag, not
        // served by a four-sample promise.
        let two = || MsaaFramebufferGate {
            samples: 2,
            sample_flag: S::TYPE_2,
            framebuffer_colour: S::TYPE_2,
            framebuffer_depth: S::TYPE_2,
            framebuffer_stencil: S::TYPE_2,
            ..framebuffer_gate()
        };
        assert!(!two().refuses(|| Some(S::TYPE_2)));
        assert!(two().refuses(|| Some(S::TYPE_4)));
        // A single-sample pass asks none of it and never
        // queries the colour format, whatever the
        // limits carry.
        assert!(!MsaaFramebufferGate {
            samples: 1,
            sample_flag: S::TYPE_1,
            framebuffer_colour: S::empty(),
            framebuffer_depth: S::empty(),
            framebuffer_stencil: S::empty(),
            ..framebuffer_gate()
        }
        .refuses(|| panic!("sample count query reached")));
    }

    fn sample_count_gate() -> SampleCountGate {
        SampleCountGate {
            draws_anything: true,
            depth_only: false,
            raw_colour: false,
        }
    }

    #[test]
    fn sample_count_takes_the_guest_count_only_where_it_is_spelled() {
        // The guest count stands as decided, at one
        // sample or many; an unspellable guest state
        // refuses by its own name.
        assert_eq!(
            sample_count_gate().verdict(|| false, || Some(4)),
            SampleCount::Samples(4)
        );
        assert_eq!(
            sample_count_gate().verdict(|| false, || Some(1)),
            SampleCount::Samples(1)
        );
        assert_eq!(
            sample_count_gate().verdict(|| false, || None),
            SampleCount::RefuseTargetMsaa
        );
        // A diagnostic knob refuses a drawing scene
        // whole, before any guest count is decided.
        assert_eq!(
            sample_count_gate().verdict(|| true, || panic!("guest count reached")),
            SampleCount::RefuseDiagnostic
        );
        // A depth-only pass and a raw64 surface each
        // stay single-sample and never decide a guest
        // count, knob unset.
        for single in [
            SampleCountGate {
                depth_only: true,
                ..sample_count_gate()
            },
            SampleCountGate {
                raw_colour: true,
                ..sample_count_gate()
            },
        ] {
            assert_eq!(
                single.verdict(|| false, || panic!("guest count reached")),
                SampleCount::Samples(1)
            );
        }
        // The knob still refuses those drawing scenes:
        // it is judged before the single-sample facts.
        assert_eq!(
            SampleCountGate {
                depth_only: true,
                ..sample_count_gate()
            }
            .verdict(|| true, || panic!("guest count reached")),
            SampleCount::RefuseDiagnostic
        );
        // A scene that draws nothing is exactly its
        // clear: single-sample, no knob read, no guest
        // count decided, whatever its shape.
        assert_eq!(
            SampleCountGate {
                draws_anything: false,
                ..sample_count_gate()
            }
            .verdict(
                || panic!("diagnostic knob reached"),
                || panic!("guest count reached")
            ),
            SampleCount::Samples(1)
        );
    }

    #[test]
    fn scene_limits_refuse_only_past_each_named_bound() {
        let gate = || SceneLimitsGate { extent_cap: 4096 };
        // The extent at the cap serves; an empty axis
        // or either axis one past it refuses.
        assert!(!gate().extent_refuses(1, 1));
        assert!(!gate().extent_refuses(4096, 4096));
        assert!(gate().extent_refuses(0, 544));
        assert!(gate().extent_refuses(960, 0));
        assert!(gate().extent_refuses(4097, 544));
        assert!(gate().extent_refuses(960, 4097));
        // The cap is the gate's fact, not a constant
        // spelled twice.
        let small = || SceneLimitsGate { extent_cap: 8 };
        assert!(!small().extent_refuses(8, 8));
        assert!(small().extent_refuses(9, 8));
        // The stored grid refuses past the cap on
        // either axis and serves at it; it carries no
        // empty-axis arm, as the planner spelled it.
        assert!(!gate().stored_extent_refuses(4096, 4096));
        assert!(gate().stored_extent_refuses(4097, 544));
        assert!(gate().stored_extent_refuses(960, 4097));
        assert!(!gate().stored_extent_refuses(0, 0));
        // The draw bound itself plans; one past it
        // refuses, and an empty scene never does.
        let bound = (u32::MAX / 4) as usize;
        assert!(!gate().draw_count_refuses(0));
        assert!(!gate().draw_count_refuses(bound));
        assert!(gate().draw_count_refuses(bound + 1));
        // Four bound sets serve set 3; fewer refuse.
        assert!(!gate().descriptor_sets_refuse(4));
        assert!(!gate().descriptor_sets_refuse(8));
        assert!(gate().descriptor_sets_refuse(3));
        assert!(gate().descriptor_sets_refuse(0));
    }

    #[test]
    fn head_gate_assembly_spells_every_derivation() {
        use vk::SampleCountFlags as S;
        // The standing cap is the surface cap: at it
        // a scene serves, one past it refuses.
        let cap = vitars_platform::gpu::MAX_SURFACE_EXTENT;
        assert!(!SceneLimitsGate::standing().extent_refuses(cap, cap));
        assert!(SceneLimitsGate::standing().extent_refuses(cap + 1, cap));
        // Only the raw colour kind spells the
        // single-sample fact; every other kind takes
        // the guest count the setting decides.
        assert_eq!(
            SampleCountGate::assemble(true, false, ColourKind::Raw64)
                .verdict(|| false, || panic!("guest count reached")),
            SampleCount::Samples(1)
        );
        for colour in [ColourKind::Unorm8, ColourKind::Srgb8, ColourKind::Float16] {
            assert_eq!(
                SampleCountGate::assemble(true, false, colour).verdict(|| false, || Some(4)),
                SampleCount::Samples(4),
                "{colour:?}"
            );
        }
        // Each framebuffer limit lands in its own
        // slot, the count spells its own flag, and
        // only a stencil format names a stencil plane.
        let mut limits = vk::PhysicalDeviceLimits::default();
        limits.framebuffer_color_sample_counts = S::TYPE_2;
        limits.framebuffer_depth_sample_counts = S::TYPE_4;
        limits.framebuffer_stencil_sample_counts = S::TYPE_1 | S::TYPE_4;
        let gate = MsaaFramebufferGate::assemble(4, limits, vk::Format::D24_UNORM_S8_UINT);
        assert_eq!(gate.samples, 4);
        assert_eq!(gate.sample_flag, S::TYPE_4);
        assert_eq!(gate.framebuffer_colour, S::TYPE_2);
        assert_eq!(gate.framebuffer_depth, S::TYPE_4);
        assert_eq!(gate.framebuffer_stencil, S::TYPE_1 | S::TYPE_4);
        assert!(gate.has_stencil);
        let gate = MsaaFramebufferGate::assemble(2, limits, vk::Format::D32_SFLOAT);
        assert_eq!(gate.sample_flag, S::TYPE_2);
        assert!(!gate.has_stencil);
    }
}
