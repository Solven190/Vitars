//! Scene judging: the gates that spell how one
//! scene's pass renders, and the plan refusal every
//! judgement answers through. Recorded split of
//! `scene.rs` (the restructure's scene planning and
//! judging slice, `docs/vulkan-restructure.md`, gate
//! 3) so each file stays inside its budget; the old
//! renderer calls everything here, so what a scene
//! spells, what it refuses by name and what the log
//! records are exactly what they were before the
//! move, spelled once instead of in the old tree.
//!
//! Whether the final pass may render at twice the
//! guest extent, whether its depth attachment has no
//! reader at all, whether destination reads take the
//! input attachment, whether the pass renders into
//! the retained colour image itself, whether a self
//! window may convert out of the colour attachment,
//! and which format features that attachment must
//! carry. Each judgement is pure over the facts
//! planning already holds, so each denying fact is
//! pinned by a test instead of resting on a long
//! boolean chain in the planner. The facts a gate
//! cannot hold cheaply - the per-draw scans, the
//! device format query - stay closures the gate calls
//! only where the cheap facts still allow, exactly
//! where the planner's chain reached them. The
//! surface, sample-count and limit gates that refuse
//! a scene by name stand in `scene_surface_gates`;
//! planning a scene whole - sequencing its draws,
//! textures, seed and stores into a planned scene -
//! stays in the old tree with the planned types it
//! names, until those types move.

use ash::vk;

use super::VulkanError;
use super::pipeline_cache::PipelineError;
use super::refusal::{IneligibleReason, note_refusal, note_refusal_keyed, refusal_site_detail};
use super::translate::ColourKind;

/// Why planning a scene stopped: a refusal the caller
/// falls back whole-frame on, named and counted, or a
/// Vulkan failure creating what the plan needed. A
/// pipeline refusal is the scene's refusal unchanged;
/// no other spelling of either exists in planning.
#[derive(Debug)]
pub(crate) enum PlanError {
    Ineligible(IneligibleReason),
    Vulkan(VulkanError),
}

impl From<IneligibleReason> for PlanError {
    fn from(reason: IneligibleReason) -> Self {
        Self::Ineligible(reason)
    }
}

impl From<VulkanError> for PlanError {
    fn from(error: VulkanError) -> Self {
        Self::Vulkan(error)
    }
}

impl From<PipelineError> for PlanError {
    fn from(error: PipelineError) -> Self {
        match error {
            PipelineError::Refused(reason) => Self::Ineligible(reason),
            PipelineError::Vulkan(error) => Self::Vulkan(error),
        }
    }
}

pub(crate) type PlanResult<T> = Result<T, PlanError>;

/// Every refusal logs its site, so no family can reach the
/// caller as a bare reason again; sites with the shape in hand
/// use [`refuse_detail`] for the exact values instead.
#[track_caller]
pub(crate) fn refuse<T>(reason: IneligibleReason) -> PlanResult<T> {
    let site = std::panic::Location::caller();
    note_refusal(reason, refusal_site_detail(site.file(), site.line()));
    Err(reason.into())
}

pub(crate) fn refuse_detail<T>(reason: IneligibleReason, detail: String) -> PlanResult<T> {
    note_refusal(reason, detail);
    Err(reason.into())
}

/// As [`refuse_detail`], deduped on the shape key.
pub(crate) fn refuse_detail_keyed<T>(
    reason: IneligibleReason,
    key: String,
    detail: impl FnOnce() -> String,
) -> PlanResult<T> {
    note_refusal_keyed(reason, key, detail);
    Err(reason.into())
}

#[track_caller]
pub(crate) fn refuse_err(reason: IneligibleReason) -> IneligibleReason {
    let site = std::panic::Location::caller();
    note_refusal(reason, refusal_site_detail(site.file(), site.line()));
    reason
}

/// The depth attachment no reader touches: no stencil
/// plane (which already covers a named stencil surface,
/// a hand-off and a later sample), no load, store or
/// sampled retention, and no draw whose depth state
/// needs the test. The pass then spells depthless.
pub(crate) struct DepthUnusedGate {
    pub(crate) depth_only: bool,
    pub(crate) stencil_needed: bool,
    pub(crate) depth_load: bool,
    pub(crate) depth_store: bool,
    pub(crate) depth_sample_store: bool,
}

impl DepthUnusedGate {
    /// `draw_needs_depth` answers whether any rasterising
    /// draw lacks a program or needs the depth test; it
    /// runs only where the cheap facts still allow.
    pub(crate) fn allows(self, draw_needs_depth: impl FnOnce() -> bool) -> bool {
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
pub(crate) struct ScaleGate {
    pub(crate) depth_only: bool,
    pub(crate) requested: bool,
    pub(crate) draws_anything: bool,
    pub(crate) samples: u32,
    pub(crate) raw: bool,
    pub(crate) byte_colour: bool,
    pub(crate) self_window: bool,
    pub(crate) depth_handoff: bool,
    pub(crate) extent_fits: bool,
    pub(crate) seed_blits: bool,
    pub(crate) seed_decodes: bool,
}

/// The facts one scene's scale gate derives from,
/// as planning already holds them: the asked scale,
/// the colour kind, whether depth loads or stores
/// and the sampled retention, the guest extent, the
/// colour format's features, and whether the seed
/// loads the retained GPU image or decodes at the
/// guest extent.
#[derive(Clone, Copy)]
pub(crate) struct ScaleGateFacts {
    pub(crate) depth_only: bool,
    pub(crate) requested_scale: u32,
    pub(crate) draws_anything: bool,
    pub(crate) samples: u32,
    pub(crate) raw: bool,
    pub(crate) colour: ColourKind,
    pub(crate) self_window: bool,
    pub(crate) depth_load: bool,
    pub(crate) depth_store: bool,
    pub(crate) depth_sample_store: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) colour_features: vk::FormatFeatureFlags,
    pub(crate) gpu_seed: bool,
    pub(crate) decode_seed: bool,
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
    pub(crate) fn assemble(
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
            depth_handoff: facts.depth_load || facts.depth_store || facts.depth_sample_store,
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
    pub(crate) fn allows(self, fragment_reads: impl FnOnce() -> (bool, bool)) -> bool {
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
pub(crate) struct DestInputGate {
    pub(crate) depth_only: bool,
    pub(crate) samples: u32,
    pub(crate) raw_colour: bool,
    pub(crate) per_stage_input_attachments: u32,
    pub(crate) set_input_attachments: u32,
}

impl DestInputGate {
    /// `enabled` is the opt-out knob, `format_ok` the
    /// device format query and `reader` whether any
    /// rasterising draw reads the destination past the
    /// dual-source lowering; each runs only where the
    /// facts before it still allow, in the planner's
    /// original order, so no query or scan runs where
    /// the chain short-circuited before it.
    pub(crate) fn allows(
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
pub(crate) struct AdoptColourGate {
    pub(crate) depth_only: bool,
    pub(crate) requested: bool,
    pub(crate) scale: u32,
    pub(crate) self_window: bool,
    pub(crate) samples: u32,
    pub(crate) retain_colour: bool,
}

impl AdoptColourGate {
    /// `load_unbound` answers whether the start loads
    /// the retained GPU image and no direct bind names
    /// that image as a texture; it runs only where the
    /// cheap facts still allow.
    pub(crate) fn allows(self, load_unbound: impl FnOnce() -> bool) -> bool {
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
pub(crate) struct SelfWindowGate {
    pub(crate) depth_only: bool,
    pub(crate) samples: u32,
}

impl SelfWindowGate {
    /// `window_bound` answers whether any rasterising
    /// draw binds the target's own surface in a spelling
    /// the self window takes; it runs only where the
    /// cheap facts still allow.
    pub(crate) fn allows(self, window_bound: impl FnOnce() -> bool) -> bool {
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
pub(crate) struct ColourRequired {
    pub(crate) raw_colour: bool,
    pub(crate) loads: bool,
    pub(crate) samples: u32,
    pub(crate) self_window: bool,
}

impl ColourRequired {
    pub(crate) fn flags(self) -> vk::FormatFeatureFlags {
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
