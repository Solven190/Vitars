//! Scene judging: the gates that decide whether a
//! scene's surfaces, sample counts and static limits
//! can be served at all, refusing whole by name where
//! they cannot. Recorded split of `scene.rs` beside
//! `scene_gates` (the restructure's scene planning
//! and judging slice, `docs/vulkan-restructure.md`,
//! gate 3) so each file stays inside its budget; the
//! old renderer calls everything here, so refusal
//! precedence, names and counts are exactly what
//! they were before the move, spelled once instead
//! of in the old tree.
//!
//! Whether a raw multisample pass expands or seeds
//! its stored grid, whether a sampled depth surface
//! is retained for the chain, whether a depth
//! hand-off can transfer at all, whether the
//! framebuffer sample counts carry a multisample
//! guest count, what sample count the scene
//! rasterises at, and the static limits a scene
//! refuses past. Each judgement is pure over the
//! facts planning already holds, so each denying
//! fact is pinned by a test instead of resting on a
//! long boolean chain in the planner; the device
//! queries a gate cannot hold cheaply stay closures
//! it calls only where the cheap facts still allow,
//! exactly where the planner's chain reached them,
//! so refusal precedence against those queries never
//! moves.

use ash::vk;

use super::translate::{ColourKind, has_stencil, sample_flags};

/// What a raw multisample pass does with its stored
/// grid at the end of the pass.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RawExpand {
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
pub(crate) struct RawExpandGate {
    pub(crate) raw: bool,
    pub(crate) retain_colour: bool,
    pub(crate) sampled_feature: bool,
}

impl RawExpandGate {
    /// `sampled_counts_ok` answers whether the device
    /// samples the colour format at the guest count;
    /// it runs only where the cheap facts still need
    /// the expansion, before the sampled feature is
    /// judged, as the planner's chain ordered them.
    pub(crate) fn verdict(self, sampled_counts_ok: impl FnOnce() -> bool) -> RawExpand {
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
pub(crate) struct RawSeedGate {
    pub(crate) raw: bool,
    pub(crate) loads: bool,
}

impl RawSeedGate {
    /// `sample_rate_shading` answers whether the device
    /// shades per sample; it runs only where the cheap
    /// facts still need the seed.
    pub(crate) fn refuses(self, sample_rate_shading: impl FnOnce() -> bool) -> bool {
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
pub(crate) struct DepthSampleStoreGate {
    pub(crate) retain_depth_sample: bool,
    pub(crate) guest_store: bool,
    pub(crate) depth_named: bool,
}

impl DepthSampleStoreGate {
    pub(crate) fn allows(self) -> bool {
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
pub(crate) struct DepthHandoffGate {
    pub(crate) samples: u32,
    pub(crate) depth_store: bool,
    pub(crate) depth_load: bool,
    pub(crate) depth_sample_store: bool,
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
    pub(crate) fn refuses_msaa_transfer(
        self,
        transfer_counts_ok: impl FnOnce() -> bool,
    ) -> bool {
        self.samples > 1 && self.present() && !transfer_counts_ok()
    }

    /// The format features the hand-off copies need,
    /// judged at any sample count: a single-sample
    /// hand-off copies just the same.
    pub(crate) fn refuses_transfer_features(self, features: vk::FormatFeatureFlags) -> bool {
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
pub(crate) struct MsaaFramebufferGate {
    pub(crate) samples: u32,
    pub(crate) sample_flag: vk::SampleCountFlags,
    pub(crate) framebuffer_colour: vk::SampleCountFlags,
    pub(crate) framebuffer_depth: vk::SampleCountFlags,
    pub(crate) framebuffer_stencil: vk::SampleCountFlags,
    pub(crate) has_stencil: bool,
}

impl MsaaFramebufferGate {
    /// The gate for one scene's count: the count's
    /// own flag, each framebuffer limit in the slot
    /// its attachment reads, and whether the depth
    /// format carries a stencil plane to carry.
    pub(crate) fn assemble(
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
    pub(crate) fn refuses(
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
pub(crate) enum SampleCount {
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
pub(crate) struct SampleCountGate {
    pub(crate) draws_anything: bool,
    pub(crate) depth_only: bool,
    pub(crate) raw_colour: bool,
}

impl SampleCountGate {
    /// The gate for one scene: whether it draws,
    /// whether it is depth-only, and the colour kind
    /// the planner derived once, whose raw spelling
    /// alone keeps the scene single-sample.
    pub(crate) fn assemble(draws_anything: bool, depth_only: bool, colour: ColourKind) -> Self {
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
    pub(crate) fn verdict(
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
pub(crate) struct SceneLimitsGate {
    pub(crate) extent_cap: u32,
}

impl SceneLimitsGate {
    /// The standing limits every scene plans under:
    /// the surface extent cap the guest surfaces
    /// themselves spell.
    pub(crate) fn standing() -> Self {
        Self {
            extent_cap: vitars_platform::gpu::MAX_SURFACE_EXTENT,
        }
    }

    /// The raster extent itself: an empty axis spells
    /// no surface, and either axis past the cap
    /// refuses whole.
    pub(crate) fn extent_refuses(self, width: u32, height: u32) -> bool {
        width == 0 || height == 0 || width > self.extent_cap || height > self.extent_cap
    }

    /// A raw multisample surface's stored grid is an
    /// image extent of its own: past the cap it
    /// refuses by name. No empty-axis arm: the grid
    /// spells a target the extent gate already
    /// passed, scaled, so it is never empty here.
    pub(crate) fn stored_extent_refuses(self, width: u32, height: u32) -> bool {
        width > self.extent_cap || height > self.extent_cap
    }

    /// The draw count bound the planner already
    /// names: past a quarter of the u32 range the
    /// scene refuses whole, at the bound it plans.
    pub(crate) fn draw_count_refuses(self, draws: usize) -> bool {
        draws > (u32::MAX / 4) as usize
    }

    /// A draw binds descriptor sets 0 through 3, so a
    /// device binding fewer refuses whole before any
    /// pipeline is planned against a set it cannot
    /// bind.
    pub(crate) fn descriptor_sets_refuse(self, sets: u32) -> bool {
        sets < 4
    }
}
